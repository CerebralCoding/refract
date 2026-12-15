const std = @import("std");
const core = @import("../core/mod.zig");
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const generation = @import("../generation/mod.zig");
const vision = @import("../vision/mod.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("buffer.zig").Buffer;
const StorageMode = @import("buffer.zig").StorageMode;
const photon_kernels = @import("photon_kernels.zig");
const int8_kernels = @import("int8_kernels.zig");
const vision_weights = @import("vision_weights.zig");

const BufferSlice = photon_kernels.BufferSlice;
const TransformerLayerBuffers = photon_kernels.TransformerLayerBuffers;
const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;

pub const WeightsError = error{
    LowerEncodersReleased,
    VisionTowerReleased,
    ModelDoesNotSupportVision,
    InvalidVisionConfig,
    InvalidInputShape,
    InvalidDType,
    UnsupportedCheckpointDType,
} || core.MetalError ||
    core.CoreError ||
    photon.Error ||
    generation.WeightsIoError ||
    model.ValidateError ||
    std.mem.Allocator.Error;

/// Alignment for packed FP32 tensor slices inside Metal weight buffers (matches TENSOR_ABI §2.1).
const SLICE_ALIGN_F32: u64 = 16;
/// Cacheline alignment for packed INT8 weight matrices & per-row scales (Apple Silicon L1/NAX friendly).
const SLICE_ALIGN_I8: u64 = 64;

fn alignUp(val: u64, alignment: u64) u64 {
    return (val + alignment - 1) & ~(alignment - 1);
}

fn checkedBytes(elems: usize) WeightsError!u64 {
    const b = std.math.mul(usize, elems, @sizeOf(f32)) catch return error.ByteSizeOverflow;
    return @intCast(b);
}

fn checkedTypedBytes(elems: usize, comptime elem_size: usize) WeightsError!u64 {
    const b = std.math.mul(usize, elems, elem_size) catch return error.ByteSizeOverflow;
    return @intCast(b);
}

/// Device weight storage & compute precision for `MetalPhotonWeights` and `MetalSession`.
pub const WeightPrecision = enum(u8) {
    /// Exact FP32 weights (default; 100% unchanged baseline behavior).
    f32 = 0,
    /// Symmetric per-row INT8 linear projection weights (`i8` + `f32` scales) with exact FP32
    /// RMSNorm weights, embeddings, biases, and start latents.
    /// Uses `matvec_i8_per_row_f32` (`M == 1`), Apple M5+ NAX W8A32 `matmul_i8_nax_f32` (`M >= 8`),
    /// and baseline `matmul_i8_per_row_f32` (`1 < M < 8` or non-Apple10).
    i8_row = 1,
    /// Symmetric per-row INT8 linear projection weights with FP16 activation casting on Apple M5+
    /// NAX W8A16 (`cast_f32_to_f16` + `matmul_i8_nax_f16_f32` for `M >= 8`; `matvec_i8_per_row_f32`
    /// for `M == 1` and `matmul_i8_per_row_f32` otherwise).
    i8_row_f16 = 2,

    pub fn isQuantizedI8(self: WeightPrecision) bool {
        return self == .i8_row or self == .i8_row_f16;
    }

    pub fn name(self: WeightPrecision) []const u8 {
        return switch (self) {
            .f32 => "f32",
            .i8_row => "i8",
            .i8_row_f16 => "i8-nax16",
        };
    }

    fn sliceAlign(self: WeightPrecision) u64 {
        return if (self.isQuantizedI8()) SLICE_ALIGN_I8 else SLICE_ALIGN_F32;
    }
};

pub const UploadOptions = struct {
    /// Target Metal storage mode for weight residency buffers (default `.private` GPU-resident).
    storage_mode: StorageMode = .private,
    /// Weight precision mode (default `.f32`, 100% unchanged).
    precision: WeightPrecision = .f32,
};

pub const MetalWeightsReleaseReport = struct {
    /// Exact sum of logical tensor bytes freed from `lower_encoder_group`.
    tensor_bytes_released: u64 = 0,
    /// Equivalent FP32 reference tensor bytes freed from `lower_encoder_group`.
    fp32_reference_bytes_released: u64 = 0,
    /// Metal buffer logical byte length freed (`MTLBuffer.length`).
    logical_bytes_released: u64 = 0,
    /// Metal buffer allocated byte size freed (`MTLBuffer.allocatedSize`).
    allocated_bytes_released: u64 = 0,
    /// Tracked `Device.accounting.totalAllocatedBytes()` immediately before release.
    tracked_allocated_before: u64 = 0,
    /// Tracked `Device.accounting.totalAllocatedBytes()` immediately after release.
    tracked_allocated_after: u64 = 0,
    /// Live `[MTLDevice currentAllocatedSize]` immediately before release.
    driver_allocated_before: u64 = 0,
    /// Live `[MTLDevice currentAllocatedSize]` immediately after release.
    driver_allocated_after: u64 = 0,
};

pub const WeightCompressionStats = struct {
    precision: WeightPrecision,
    /// Logical FP32 reference bytes across currently resident groups.
    fp32_reference_bytes: u64,
    /// Actual logical tensor bytes across currently resident groups (INT8 + scales + FP32 non-linear).
    resident_tensor_bytes: u64,
    /// Metal buffer logical bytes currently resident (`MTLBuffer.length`).
    resident_logical_bytes: u64,
    /// Metal buffer allocated bytes currently resident (`MTLBuffer.allocatedSize`).
    resident_allocated_bytes: u64,
    /// Exact FP32 bytes of linear matrices quantized at load time.
    linear_fp32_bytes: u64,
    /// Exact quantized (`i8` + `f32` scales) bytes of linear matrices quantized at load time.
    linear_quantized_bytes: u64,
    /// Number of linear projection matrices quantized to per-row INT8 (`0` for `.f32`).
    quantized_matrix_count: usize,
    /// Overall resident weight compression ratio (`fp32_reference_bytes / resident_tensor_bytes`).
    overall_compression_ratio: f64,
    /// Linear-only compression ratio (`linear_fp32_bytes / linear_quantized_bytes`).
    linear_compression_ratio: f64,
    /// Tracked `Device.accounting.totalAllocatedBytes()` delta added by loading these weights.
    tracked_allocated_bytes_delta: u64,
    /// Live `[MTLDevice currentAllocatedSize]` delta observed when loading these weights.
    driver_allocated_bytes_delta: u64,
};

/// Linear projection weight view in a Metal residency buffer.
pub const MetalLinearWeight = union(enum) {
    f32: BufferSlice,
    i8_row: struct {
        weights: BufferSlice,
        scales: BufferSlice,
    },
    hint8_b256: struct {
        weights: BufferSlice,
        scales: BufferSlice,
        seed: u32 = core.quant.HINT8_DEFAULT_SEED,
    },
    hint8_pc: struct {
        weights: BufferSlice,
        scales: BufferSlice,
        seed: u32 = core.quant.HINT8_DEFAULT_SEED,
    },

    /// Returns a non-owning `MetalQuantizedMatrixI8` view (`is_hint8 = true` for `.hint8_b256` / `.hint8_pc`),
    /// or `null` for `.f32`.
    pub fn asQuantizedMatrixI8(self: MetalLinearWeight, rows: usize, cols: usize) ?int8_kernels.MetalQuantizedMatrixI8 {
        return switch (self) {
            .f32 => null,
            .i8_row => |w| .{
                .weights = w.weights.buffer.*,
                .scales = w.scales.buffer.*,
                .rows = rows,
                .cols = cols,
                .scheme = .per_row,
                .group_size = cols,
                .num_groups_per_row = 1,
                .weights_offset = w.weights.offset,
                .scales_offset = w.scales.offset,
                .owns_buffers = false,
                .is_hint8 = false,
            },
            .hint8_b256 => |w| .{
                .weights = w.weights.buffer.*,
                .scales = w.scales.buffer.*,
                .rows = rows,
                .cols = cols,
                .scheme = .per_group,
                .group_size = core.quant.HINT8_BLOCK_SIZE,
                .num_groups_per_row = cols / core.quant.HINT8_BLOCK_SIZE,
                .weights_offset = w.weights.offset,
                .scales_offset = w.scales.offset,
                .owns_buffers = false,
                .is_hint8 = true,
                .hint8_seed = w.seed,
            },
            .hint8_pc => |w| .{
                .weights = w.weights.buffer.*,
                .scales = w.scales.buffer.*,
                .rows = rows,
                .cols = cols,
                .scheme = .per_row,
                .group_size = 0,
                .num_groups_per_row = 1,
                .weights_offset = w.weights.offset,
                .scales_offset = w.scales.offset,
                .owns_buffers = false,
                .is_hint8 = true,
                .hint8_seed = w.seed,
            },
        };
    }
};

/// Uploads a pre-packed canonical `hint8_b256` payload directly into a `MetalQuantizedMatrixI8`
/// (`is_hint8 = true`) without CPU dequantization or GPU rotation/quantization.
pub fn uploadHint8MatrixDirect(
    device: *Device,
    packed_bytes: []const u8,
    rows: usize,
    cols: usize,
    seed: u32,
    mode: StorageMode,
) WeightsError!int8_kernels.MetalQuantizedMatrixI8 {
    const w_bytes = try core.quant.hint8WeightBytes(rows, cols);
    const s_bytes = try core.quant.hint8ScaleBytes(rows, cols);
    const total_bytes = try core.quant.hint8TotalBytes(rows, cols);
    if (packed_bytes.len != total_bytes) return error.TensorByteSizeMismatch;

    const w_src = packed_bytes[0..w_bytes];
    const s_src = packed_bytes[w_bytes..total_bytes];
    const num_blocks = cols / core.quant.HINT8_BLOCK_SIZE;

    if (mode == .shared) {
        var w_buf = try device.allocShared(w_bytes);
        errdefer w_buf.deinit();
        @memcpy((try w_buf.asBytesMut())[0..w_bytes], w_src);

        var s_buf = try device.allocShared(s_bytes);
        errdefer s_buf.deinit();
        @memcpy((try s_buf.asBytesMut())[0..s_bytes], s_src);

        return .{
            .weights = w_buf,
            .scales = s_buf,
            .rows = rows,
            .cols = cols,
            .scheme = .per_group,
            .group_size = core.quant.HINT8_BLOCK_SIZE,
            .num_groups_per_row = num_blocks,
            .is_hint8 = true,
            .hint8_seed = seed,
        };
    }

    var w_stage = try device.allocShared(w_bytes);
    defer w_stage.deinit();
    @memcpy((try w_stage.asBytesMut())[0..w_bytes], w_src);

    var s_stage = try device.allocShared(s_bytes);
    defer s_stage.deinit();
    @memcpy((try s_stage.asBytesMut())[0..s_bytes], s_src);

    var w_priv = try device.allocPrivate(w_bytes);
    errdefer w_priv.deinit();
    var s_priv = try device.allocPrivate(s_bytes);
    errdefer s_priv.deinit();

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    try cmd.encodeBlitCopy(&w_stage, 0, &w_priv, 0, @intCast(w_bytes));
    try cmd.encodeBlitCopy(&s_stage, 0, &s_priv, 0, @intCast(s_bytes));
    _ = try cmd.commitAndWait(null, "upload_hint8_direct");

    return .{
        .weights = w_priv,
        .scales = s_priv,
        .rows = rows,
        .cols = cols,
        .scheme = .per_group,
        .group_size = core.quant.HINT8_BLOCK_SIZE,
        .num_groups_per_row = num_blocks,
        .is_hint8 = true,
        .hint8_seed = seed,
    };
}

pub const MatrixOffset = struct {
    data: u64,
    scales: u64 = 0,
    is_hint8: bool = false,
    is_hint8_pc: bool = false,
    hint8_seed: u32 = core.quant.HINT8_DEFAULT_SEED,

    pub fn linearWeight(self: MatrixOffset, buf: *const Buffer, precision: WeightPrecision) MetalLinearWeight {
        if (self.is_hint8) {
            if (self.is_hint8_pc) {
                return .{ .hint8_pc = .{
                    .weights = BufferSlice.at(buf, self.data),
                    .scales = BufferSlice.at(buf, self.scales),
                    .seed = self.hint8_seed,
                } };
            }
            return .{ .hint8_b256 = .{
                .weights = BufferSlice.at(buf, self.data),
                .scales = BufferSlice.at(buf, self.scales),
                .seed = self.hint8_seed,
            } };
        }
        return switch (precision) {
            .f32 => .{ .f32 = BufferSlice.at(buf, self.data) },
            .i8_row, .i8_row_f16 => .{ .i8_row = .{
                .weights = BufferSlice.at(buf, self.data),
                .scales = BufferSlice.at(buf, self.scales),
            } },
        };
    }
};

pub const MetalGdnLayerWeights = struct {
    attn_norm: BufferSlice,
    in_proj_qkv: MetalLinearWeight,
    in_proj_z: MetalLinearWeight,
    in_proj_b: MetalLinearWeight,
    in_proj_a: MetalLinearWeight,
    conv1d_weight: BufferSlice,
    a_log: BufferSlice,
    dt_bias: BufferSlice,
    norm_weight: BufferSlice,
    out_proj: MetalLinearWeight,
};

pub const MetalTransformerLayerWeights = struct {
    layer_kind: photon.weights.LayerKind = .full_attention,
    attn_norm: BufferSlice,
    w_q: MetalLinearWeight,
    w_k: MetalLinearWeight,
    w_v: MetalLinearWeight,
    w_o: MetalLinearWeight,
    q_bias: ?BufferSlice = null,
    k_bias: ?BufferSlice = null,
    v_bias: ?BufferSlice = null,
    q_norm: ?BufferSlice = null,
    k_norm: ?BufferSlice = null,
    gdn: ?MetalGdnLayerWeights = null,
    ffn_norm: BufferSlice,
    w_gate: MetalLinearWeight,
    w_up: MetalLinearWeight,
    w_down: MetalLinearWeight,
};

pub const MetalChunkerSlices = union(enum) {
    concat: void,
    rmsnorm_linear: struct {
        norm_weight: BufferSlice,
        proj_weight: MetalLinearWeight,
        proj_bias: BufferSlice,
    },
    pos_linear: struct {
        pos_emb: BufferSlice,
        proj_weight: MetalLinearWeight,
        proj_bias: BufferSlice,
    },
    linear: struct {
        proj_weight: MetalLinearWeight,
        proj_bias: BufferSlice,
    },
};

pub const MetalConverterSlices = struct {
    weight: MetalLinearWeight,
    bias: BufferSlice,
};

pub const MetalStackSlices = struct {
    buffer: *const Buffer,
    precision: WeightPrecision,
    has_hint8: bool = false,
    layers: []const LayerOffsets,
    final_norm_offset: u64,

    pub fn layerBuffers(self: MetalStackSlices, layer_idx: usize) TransformerLayerBuffers {
        const off = self.layers[layer_idx];
        std.debug.assert(self.precision == .f32 and !self.has_hint8 and off.layer_kind == .full_attention);
        return .{
            .attn_norm = BufferSlice.at(self.buffer, off.attn_norm),
            .w_q = BufferSlice.at(self.buffer, off.w_q.data),
            .w_k = BufferSlice.at(self.buffer, off.w_k.data),
            .w_v = BufferSlice.at(self.buffer, off.w_v.data),
            .w_o = BufferSlice.at(self.buffer, off.w_o.data),
            .q_bias = if (off.q_bias) |o| BufferSlice.at(self.buffer, o) else null,
            .k_bias = if (off.k_bias) |o| BufferSlice.at(self.buffer, o) else null,
            .v_bias = if (off.v_bias) |o| BufferSlice.at(self.buffer, o) else null,
            .q_norm = if (off.q_norm) |o| BufferSlice.at(self.buffer, o) else null,
            .k_norm = if (off.k_norm) |o| BufferSlice.at(self.buffer, o) else null,
            .ffn_norm = BufferSlice.at(self.buffer, off.ffn_norm),
            .w_gate = BufferSlice.at(self.buffer, off.w_gate.data),
            .w_up = BufferSlice.at(self.buffer, off.w_up.data),
            .w_down = BufferSlice.at(self.buffer, off.w_down.data),
        };
    }

    pub fn layerWeights(self: MetalStackSlices, layer_idx: usize) MetalTransformerLayerWeights {
        const off = self.layers[layer_idx];
        const gdn_w: ?MetalGdnLayerWeights = if (off.gdn) |go| .{
            .attn_norm = BufferSlice.at(self.buffer, off.attn_norm),
            .in_proj_qkv = go.in_proj_qkv.linearWeight(self.buffer, self.precision),
            .in_proj_z = go.in_proj_z.linearWeight(self.buffer, self.precision),
            .in_proj_b = go.in_proj_b.linearWeight(self.buffer, self.precision),
            .in_proj_a = go.in_proj_a.linearWeight(self.buffer, self.precision),
            .conv1d_weight = BufferSlice.at(self.buffer, go.conv1d_weight),
            .a_log = BufferSlice.at(self.buffer, go.a_log),
            .dt_bias = BufferSlice.at(self.buffer, go.dt_bias),
            .norm_weight = BufferSlice.at(self.buffer, go.norm_weight),
            .out_proj = go.out_proj.linearWeight(self.buffer, self.precision),
        } else null;
        return .{
            .layer_kind = off.layer_kind,
            .attn_norm = BufferSlice.at(self.buffer, off.attn_norm),
            .w_q = off.w_q.linearWeight(self.buffer, self.precision),
            .w_k = off.w_k.linearWeight(self.buffer, self.precision),
            .w_v = off.w_v.linearWeight(self.buffer, self.precision),
            .w_o = off.w_o.linearWeight(self.buffer, self.precision),
            .q_bias = if (off.q_bias) |o| BufferSlice.at(self.buffer, o) else null,
            .k_bias = if (off.k_bias) |o| BufferSlice.at(self.buffer, o) else null,
            .v_bias = if (off.v_bias) |o| BufferSlice.at(self.buffer, o) else null,
            .q_norm = if (off.q_norm) |o| BufferSlice.at(self.buffer, o) else null,
            .k_norm = if (off.k_norm) |o| BufferSlice.at(self.buffer, o) else null,
            .gdn = gdn_w,
            .ffn_norm = BufferSlice.at(self.buffer, off.ffn_norm),
            .w_gate = off.w_gate.linearWeight(self.buffer, self.precision),
            .w_up = off.w_up.linearWeight(self.buffer, self.precision),
            .w_down = off.w_down.linearWeight(self.buffer, self.precision),
        };
    }

    pub fn finalNorm(self: MetalStackSlices) BufferSlice {
        return BufferSlice.at(self.buffer, self.final_norm_offset);
    }
};

pub const GdnLayerOffsets = struct {
    in_proj_qkv: MatrixOffset,
    in_proj_z: MatrixOffset,
    in_proj_b: MatrixOffset,
    in_proj_a: MatrixOffset,
    conv1d_weight: u64,
    a_log: u64,
    dt_bias: u64,
    norm_weight: u64,
    out_proj: MatrixOffset,
};

pub const LayerOffsets = struct {
    layer_kind: photon.weights.LayerKind = .full_attention,
    attn_norm: u64,
    w_q: MatrixOffset = .{ .data = 0 },
    w_k: MatrixOffset = .{ .data = 0 },
    w_v: MatrixOffset = .{ .data = 0 },
    w_o: MatrixOffset = .{ .data = 0 },
    q_bias: ?u64 = null,
    k_bias: ?u64 = null,
    v_bias: ?u64 = null,
    q_norm: ?u64 = null,
    k_norm: ?u64 = null,
    gdn: ?GdnLayerOffsets = null,
    ffn_norm: u64,
    w_gate: MatrixOffset,
    w_up: MatrixOffset,
    w_down: MatrixOffset,
};

const StackOffsets = struct {
    layers: []LayerOffsets,
    final_norm: u64,
    has_hint8: bool = false,

    fn deinit(self: *StackOffsets, allocator: std.mem.Allocator) void {
        allocator.free(self.layers);
    }
};

const ChunkerOffsets = union(enum) {
    concat: void,
    rmsnorm_linear: struct {
        norm_weight: u64,
        proj_weight: MatrixOffset,
        proj_bias: u64,
    },
    pos_linear: struct {
        pos_emb: u64,
        proj_weight: MatrixOffset,
        proj_bias: u64,
    },
    linear: struct {
        proj_weight: MatrixOffset,
        proj_bias: u64,
    },

    fn slices(self: ChunkerOffsets, buf: *const Buffer, precision: WeightPrecision) MetalChunkerSlices {
        return switch (self) {
            .concat => .{ .concat = {} },
            .rmsnorm_linear => |o| .{ .rmsnorm_linear = .{
                .norm_weight = BufferSlice.at(buf, o.norm_weight),
                .proj_weight = o.proj_weight.linearWeight(buf, precision),
                .proj_bias = BufferSlice.at(buf, o.proj_bias),
            } },
            .pos_linear => |o| .{ .pos_linear = .{
                .pos_emb = BufferSlice.at(buf, o.pos_emb),
                .proj_weight = o.proj_weight.linearWeight(buf, precision),
                .proj_bias = BufferSlice.at(buf, o.proj_bias),
            } },
            .linear => |o| .{ .linear = .{
                .proj_weight = o.proj_weight.linearWeight(buf, precision),
                .proj_bias = BufferSlice.at(buf, o.proj_bias),
            } },
        };
    }
};

const ConverterOffsets = struct {
    weight: MatrixOffset,
    bias: u64,
};

const GroupBuilder = struct {
    precision: WeightPrecision,
    slice_align: u64,
    has_hint8: bool = false,
    cursor: u64 = 0,
    tensor_bytes: u64 = 0,
    fp32_reference_bytes: u64 = 0,
    quantized_matrix_count: usize = 0,
    linear_fp32_bytes: u64 = 0,
    linear_quantized_bytes: u64 = 0,

    fn init(precision: WeightPrecision) GroupBuilder {
        return initAligned(precision, false);
    }

    fn initAligned(precision: WeightPrecision, force_i8_align: bool) GroupBuilder {
        return .{
            .precision = precision,
            .slice_align = if (precision.isQuantizedI8() or force_i8_align) SLICE_ALIGN_I8 else SLICE_ALIGN_F32,
        };
    }

    fn reserveRaw(self: *GroupBuilder, bytes: u64) WeightsError!u64 {
        const aligned = alignUp(self.cursor, self.slice_align);
        const end = std.math.add(u64, aligned, bytes) catch return error.ByteSizeOverflow;
        self.cursor = end;
        return aligned;
    }

    fn reserveF32(self: *GroupBuilder, elems: usize) WeightsError!u64 {
        const bytes = try checkedBytes(elems);
        const aligned = try self.reserveRaw(bytes);
        self.tensor_bytes += bytes;
        self.fp32_reference_bytes += bytes;
        return aligned;
    }

    fn reserveLinear(self: *GroupBuilder, rows: usize, cols: usize) WeightsError!MatrixOffset {
        const elems = std.math.mul(usize, rows, cols) catch return error.ShapeOverflow;
        const fp32_bytes = try checkedBytes(elems);
        if (!self.precision.isQuantizedI8()) {
            const data_off = try self.reserveRaw(fp32_bytes);
            self.tensor_bytes += fp32_bytes;
            self.fp32_reference_bytes += fp32_bytes;
            return .{ .data = data_off, .scales = 0 };
        }

        const i8_bytes = try checkedTypedBytes(elems, @sizeOf(i8));
        const scale_bytes = try checkedTypedBytes(rows, @sizeOf(f32));
        const data_off = try self.reserveRaw(i8_bytes);
        const scale_off = try self.reserveRaw(scale_bytes);

        const q_bytes = i8_bytes + scale_bytes;
        self.tensor_bytes += q_bytes;
        self.fp32_reference_bytes += fp32_bytes;
        self.quantized_matrix_count += 1;
        self.linear_fp32_bytes += fp32_bytes;
        self.linear_quantized_bytes += q_bytes;

        return .{
            .data = data_off,
            .scales = scale_off,
        };
    }

    fn reserveHint8(self: *GroupBuilder, rows: usize, cols: usize) WeightsError!MatrixOffset {
        const elems = std.math.mul(usize, rows, cols) catch return error.ShapeOverflow;
        const fp32_bytes = try checkedBytes(elems);
        const w_bytes_usize = try core.quant.hint8WeightBytes(rows, cols);
        const s_bytes_usize = try core.quant.hint8ScaleBytes(rows, cols);
        const w_bytes: u64 = @intCast(w_bytes_usize);
        const s_bytes: u64 = @intCast(s_bytes_usize);

        const data_off = try self.reserveRaw(w_bytes);
        const scale_off = try self.reserveRaw(s_bytes);

        const q_bytes = w_bytes + s_bytes;
        self.tensor_bytes += q_bytes;
        self.fp32_reference_bytes += fp32_bytes;
        self.quantized_matrix_count += 1;
        self.linear_fp32_bytes += fp32_bytes;
        self.linear_quantized_bytes += q_bytes;
        self.has_hint8 = true;

        return .{
            .data = data_off,
            .scales = scale_off,
            .is_hint8 = true,
            .is_hint8_pc = false,
            .hint8_seed = core.quant.HINT8_DEFAULT_SEED,
        };
    }

    fn reserveHint8Pc(self: *GroupBuilder, rows: usize, cols: usize) WeightsError!MatrixOffset {
        const elems = std.math.mul(usize, rows, cols) catch return error.ShapeOverflow;
        const fp32_bytes = try checkedBytes(elems);
        const w_bytes_usize = try core.quant.hint8WeightBytes(rows, cols);
        const s_bytes_usize = try core.quant.hint8PcScaleBytes(rows, cols);
        const w_bytes: u64 = @intCast(w_bytes_usize);
        const s_bytes: u64 = @intCast(s_bytes_usize);

        const data_off = try self.reserveRaw(w_bytes);
        const scale_off = try self.reserveRaw(s_bytes);

        const q_bytes = w_bytes + s_bytes;
        self.tensor_bytes += q_bytes;
        self.fp32_reference_bytes += fp32_bytes;
        self.quantized_matrix_count += 1;
        self.linear_fp32_bytes += fp32_bytes;
        self.linear_quantized_bytes += q_bytes;
        self.has_hint8 = true;

        return .{
            .data = data_off,
            .scales = scale_off,
            .is_hint8 = true,
            .is_hint8_pc = true,
            .hint8_seed = core.quant.HINT8_DEFAULT_SEED,
        };
    }

    fn reserveLinearForReader(
        self: *GroupBuilder,
        reader: *const model.CheckpointReader,
        comptime fmt: []const u8,
        args: anytype,
        rows: usize,
        cols: usize,
    ) WeightsError!MatrixOffset {
        var name_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
        const name = std.fmt.bufPrint(&name_buf, fmt, args) catch return error.InvalidTensorName;
        const entry = reader.findEntry(name) orelse return error.MissingTensor;
        if (entry.dtype == .hint8_b256) {
            return self.reserveHint8(rows, cols);
        }
        if (entry.dtype == .hint8_pc) {
            return self.reserveHint8Pc(rows, cols);
        }
        return self.reserveLinear(rows, cols);
    }

    fn reserveStackForReader(
        self: *GroupBuilder,
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        n_layers: usize,
        gdn_mask: u64,
        reader: *const model.CheckpointReader,
        l1: usize,
        comptime role: []const u8,
    ) WeightsError!StackOffsets {
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;
        const gdn_conv_dim = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
        const gdn_val_dim = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;
        const gdn_hv = cfg.linear_num_value_heads;
        const gdn_dv = cfg.linear_value_head_dim;
        const gdn_ck = cfg.linear_conv_kernel_dim;

        const layers = try allocator.alloc(LayerOffsets, n_layers);
        errdefer allocator.free(layers);

        var stack_has_hint8 = false;
        for (layers, 0..) |*layer, i| {
            const is_gdn = cfg.has_gdn_layers and i < 64 and ((gdn_mask & (@as(u64, 1) << @intCast(i))) != 0);
            const attn_norm = try self.reserveF32(d);
            if (is_gdn) {
                const in_proj_qkv = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_qkv", .{ l1, i }, gdn_conv_dim, d);
                const in_proj_z = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_z", .{ l1, i }, gdn_val_dim, d);
                const in_proj_b = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_b", .{ l1, i }, gdn_hv, d);
                const in_proj_a = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_a", .{ l1, i }, gdn_hv, d);
                const conv1d_weight = try self.reserveF32(gdn_conv_dim * gdn_ck);
                const a_log = try self.reserveF32(gdn_hv);
                const dt_bias = try self.reserveF32(gdn_hv);
                const norm_weight = try self.reserveF32(gdn_dv);
                const out_proj = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.out_proj", .{ l1, i }, d, gdn_val_dim);
                const ffn_norm = try self.reserveF32(d);
                const w_gate = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_gate", .{ l1, i }, ff, d);
                const w_up = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_up", .{ l1, i }, ff, d);
                const w_down = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_down", .{ l1, i }, d, ff);

                if (in_proj_qkv.is_hint8 or in_proj_z.is_hint8 or in_proj_b.is_hint8 or in_proj_a.is_hint8 or out_proj.is_hint8 or
                    w_gate.is_hint8 or w_up.is_hint8 or w_down.is_hint8)
                {
                    stack_has_hint8 = true;
                }
                layer.* = .{
                    .layer_kind = .linear_attention,
                    .attn_norm = attn_norm,
                    .gdn = .{
                        .in_proj_qkv = in_proj_qkv,
                        .in_proj_z = in_proj_z,
                        .in_proj_b = in_proj_b,
                        .in_proj_a = in_proj_a,
                        .conv1d_weight = conv1d_weight,
                        .a_log = a_log,
                        .dt_bias = dt_bias,
                        .norm_weight = norm_weight,
                        .out_proj = out_proj,
                    },
                    .ffn_norm = ffn_norm,
                    .w_gate = w_gate,
                    .w_up = w_up,
                    .w_down = w_down,
                };
            } else {
                const w_q = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_q", .{ l1, i }, q_proj_out, d);
                const w_k = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_k", .{ l1, i }, kv_dim, d);
                const w_v = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_v", .{ l1, i }, kv_dim, d);
                const w_o = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_o", .{ l1, i }, d, q_dim);
                const q_bias = if (cfg.has_qkv_bias) try self.reserveF32(q_proj_out) else null;
                const k_bias = if (cfg.has_qkv_bias) try self.reserveF32(kv_dim) else null;
                const v_bias = if (cfg.has_qkv_bias) try self.reserveF32(kv_dim) else null;
                const q_norm = if (cfg.has_qk_norm) try self.reserveF32(cfg.head_dim) else null;
                const k_norm = if (cfg.has_qk_norm) try self.reserveF32(cfg.head_dim) else null;
                const ffn_norm = try self.reserveF32(d);
                const w_gate = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_gate", .{ l1, i }, ff, d);
                const w_up = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_up", .{ l1, i }, ff, d);
                const w_down = try self.reserveLinearForReader(reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_down", .{ l1, i }, d, ff);

                if (w_q.is_hint8 or w_k.is_hint8 or w_v.is_hint8 or w_o.is_hint8 or
                    w_gate.is_hint8 or w_up.is_hint8 or w_down.is_hint8)
                {
                    stack_has_hint8 = true;
                }
                layer.* = .{
                    .layer_kind = .full_attention,
                    .attn_norm = attn_norm,
                    .w_q = w_q,
                    .w_k = w_k,
                    .w_v = w_v,
                    .w_o = w_o,
                    .q_bias = q_bias,
                    .k_bias = k_bias,
                    .v_bias = v_bias,
                    .q_norm = q_norm,
                    .k_norm = k_norm,
                    .ffn_norm = ffn_norm,
                    .w_gate = w_gate,
                    .w_up = w_up,
                    .w_down = w_down,
                };
            }
        }
        const final_norm = try self.reserveF32(d);
        return .{
            .layers = layers,
            .final_norm = final_norm,
            .has_hint8 = stack_has_hint8,
        };
    }

    fn reserveChunkerForReader(
        self: *GroupBuilder,
        cfg: *const PhotonConfig,
        lvl: usize,
        reader: *const model.CheckpointReader,
    ) WeightsError!ChunkerOffsets {
        const l1 = lvl + 1;
        const c_l = cfg.chunk_sizes[lvl];
        const d_in = cfg.chunkerInputDim(lvl);
        const d_out = cfg.d_model;
        const flat_in = c_l * d_in;

        return switch (cfg.chunkerTypeAt(lvl)) {
            .concat => .{ .concat = {} },
            .rmsnorm_linear => .{ .rmsnorm_linear = .{
                .norm_weight = try self.reserveF32(flat_in),
                .proj_weight = try self.reserveLinearForReader(reader, "level.{d}.chunker.proj.weight", .{l1}, d_out, flat_in),
                .proj_bias = try self.reserveF32(d_out),
            } },
            .pos_linear => .{ .pos_linear = .{
                .pos_emb = try self.reserveF32(c_l * d_in),
                .proj_weight = try self.reserveLinearForReader(reader, "level.{d}.chunker.proj.weight", .{l1}, d_out, flat_in),
                .proj_bias = try self.reserveF32(d_out),
            } },
            .linear => .{ .linear = .{
                .proj_weight = try self.reserveLinearForReader(reader, "level.{d}.chunker.proj.weight", .{l1}, d_out, flat_in),
                .proj_bias = try self.reserveF32(d_out),
            } },
        };
    }

    fn reserveConverterForReader(
        self: *GroupBuilder,
        cfg: *const PhotonConfig,
        lvl: usize,
        reader: *const model.CheckpointReader,
    ) WeightsError!ConverterOffsets {
        const l1 = lvl + 1;
        const expanded = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
        return .{
            .weight = try self.reserveLinearForReader(reader, "level.{d}.converter.weight", .{l1}, expanded, cfg.d_model),
            .bias = try self.reserveF32(expanded),
        };
    }

    fn reserveStack(self: *GroupBuilder, allocator: std.mem.Allocator, cfg: *const PhotonConfig, n_layers: usize, gdn_mask: u64) WeightsError!StackOffsets {
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;
        const gdn_conv_dim = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
        const gdn_val_dim = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;
        const gdn_hv = cfg.linear_num_value_heads;
        const gdn_dv = cfg.linear_value_head_dim;
        const gdn_ck = cfg.linear_conv_kernel_dim;

        const layers = try allocator.alloc(LayerOffsets, n_layers);
        errdefer allocator.free(layers);

        for (layers, 0..) |*layer, i| {
            const is_gdn = cfg.has_gdn_layers and i < 64 and ((gdn_mask & (@as(u64, 1) << @intCast(i))) != 0);
            const attn_norm = try self.reserveF32(d);
            if (is_gdn) {
                layer.* = .{
                    .layer_kind = .linear_attention,
                    .attn_norm = attn_norm,
                    .gdn = .{
                        .in_proj_qkv = try self.reserveLinear(gdn_conv_dim, d),
                        .in_proj_z = try self.reserveLinear(gdn_val_dim, d),
                        .in_proj_b = try self.reserveLinear(gdn_hv, d),
                        .in_proj_a = try self.reserveLinear(gdn_hv, d),
                        .conv1d_weight = try self.reserveF32(gdn_conv_dim * gdn_ck),
                        .a_log = try self.reserveF32(gdn_hv),
                        .dt_bias = try self.reserveF32(gdn_hv),
                        .norm_weight = try self.reserveF32(gdn_dv),
                        .out_proj = try self.reserveLinear(d, gdn_val_dim),
                    },
                    .ffn_norm = try self.reserveF32(d),
                    .w_gate = try self.reserveLinear(ff, d),
                    .w_up = try self.reserveLinear(ff, d),
                    .w_down = try self.reserveLinear(d, ff),
                };
            } else {
                layer.* = .{
                    .layer_kind = .full_attention,
                    .attn_norm = attn_norm,
                    .w_q = try self.reserveLinear(q_proj_out, d),
                    .w_k = try self.reserveLinear(kv_dim, d),
                    .w_v = try self.reserveLinear(kv_dim, d),
                    .w_o = try self.reserveLinear(d, q_dim),
                    .q_bias = if (cfg.has_qkv_bias) try self.reserveF32(q_proj_out) else null,
                    .k_bias = if (cfg.has_qkv_bias) try self.reserveF32(kv_dim) else null,
                    .v_bias = if (cfg.has_qkv_bias) try self.reserveF32(kv_dim) else null,
                    .q_norm = if (cfg.has_qk_norm) try self.reserveF32(cfg.head_dim) else null,
                    .k_norm = if (cfg.has_qk_norm) try self.reserveF32(cfg.head_dim) else null,
                    .ffn_norm = try self.reserveF32(d),
                    .w_gate = try self.reserveLinear(ff, d),
                    .w_up = try self.reserveLinear(ff, d),
                    .w_down = try self.reserveLinear(d, ff),
                };
            }
        }
        const final_norm = try self.reserveF32(d);
        return .{
            .layers = layers,
            .final_norm = final_norm,
        };
    }

    fn reserveChunker(self: *GroupBuilder, cfg: *const PhotonConfig, lvl: usize) WeightsError!ChunkerOffsets {
        const c_l = cfg.chunk_sizes[lvl];
        const d_in = cfg.chunkerInputDim(lvl);
        const d_out = cfg.d_model;
        const flat_in = c_l * d_in;

        return switch (cfg.chunkerTypeAt(lvl)) {
            .concat => .{ .concat = {} },
            .rmsnorm_linear => .{ .rmsnorm_linear = .{
                .norm_weight = try self.reserveF32(flat_in),
                .proj_weight = try self.reserveLinear(d_out, flat_in),
                .proj_bias = try self.reserveF32(d_out),
            } },
            .pos_linear => .{ .pos_linear = .{
                .pos_emb = try self.reserveF32(c_l * d_in),
                .proj_weight = try self.reserveLinear(d_out, flat_in),
                .proj_bias = try self.reserveF32(d_out),
            } },
            .linear => .{ .linear = .{
                .proj_weight = try self.reserveLinear(d_out, flat_in),
                .proj_bias = try self.reserveF32(d_out),
            } },
        };
    }

    fn reserveConverter(self: *GroupBuilder, cfg: *const PhotonConfig, lvl: usize) WeightsError!ConverterOffsets {
        const expanded = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
        return .{
            .weight = try self.reserveLinear(expanded, cfg.d_model),
            .bias = try self.reserveF32(expanded),
        };
    }

    fn totalLogicalBytes(self: GroupBuilder) usize {
        return @intCast(@max(alignUp(self.cursor, self.slice_align), self.slice_align));
    }
};

fn writeHostTensorAt(dst_bytes: []u8, offset: u64, tensor: *const core.HostTensor) WeightsError!void {
    const src = tensor.rawBytesConst();
    const off: usize = @intCast(offset);
    if (off + src.len > dst_bytes.len) return error.BufferTooSmall;
    @memcpy(dst_bytes[off .. off + src.len], src);
}

fn writeLinearF32SliceAt(
    allocator: std.mem.Allocator,
    dst_bytes: []u8,
    offset: MatrixOffset,
    precision: WeightPrecision,
    f32_weights: []const f32,
    rows: usize,
    cols: usize,
) WeightsError!void {
    if (!precision.isQuantizedI8()) {
        const src = std.mem.sliceAsBytes(f32_weights);
        const off: usize = @intCast(offset.data);
        if (off + src.len > dst_bytes.len) return error.BufferTooSmall;
        @memcpy(dst_bytes[off .. off + src.len], src);
        return;
    }

    var q = try core.quant.quantizeRowWiseI8(allocator, f32_weights, rows, cols);
    defer q.deinit();

    const data_src = std.mem.sliceAsBytes(q.data);
    const data_off: usize = @intCast(offset.data);
    if (data_off + data_src.len > dst_bytes.len) return error.BufferTooSmall;
    @memcpy(dst_bytes[data_off .. data_off + data_src.len], data_src);

    const scale_src = std.mem.sliceAsBytes(q.scales);
    const scale_off: usize = @intCast(offset.scales);
    if (scale_off + scale_src.len > dst_bytes.len) return error.BufferTooSmall;
    @memcpy(dst_bytes[scale_off .. scale_off + scale_src.len], scale_src);
}

fn writeHostLinearAt(
    allocator: std.mem.Allocator,
    dst_bytes: []u8,
    offset: MatrixOffset,
    precision: WeightPrecision,
    tensor: *const core.HostTensor,
    rows: usize,
    cols: usize,
) WeightsError!void {
    if (!precision.isQuantizedI8()) {
        return writeHostTensorAt(dst_bytes, offset.data, tensor);
    }
    const f32_slice = try tensor.asSliceConst(f32);
    return writeLinearF32SliceAt(allocator, dst_bytes, offset, precision, f32_slice, rows, cols);
}

fn writeStackFromPhoton(
    allocator: std.mem.Allocator,
    dst_bytes: []u8,
    offsets: *const StackOffsets,
    stack: *const photon.TransformerStackWeights,
    cfg: *const PhotonConfig,
    precision: WeightPrecision,
) WeightsError!void {
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const q_proj_out = cfg.qProjOutDim();
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const ff = cfg.d_ff;
    const gdn_conv_dim = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
    const gdn_val_dim = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;
    const gdn_hv = cfg.linear_num_value_heads;

    for (stack.layers, offsets.layers) |*layer, lo| {
        try writeHostTensorAt(dst_bytes, lo.attn_norm, &layer.attn_norm);
        if (lo.layer_kind == .linear_attention) {
            const go = lo.gdn.?;
            const gdn = &layer.gdn.?;
            try writeHostLinearAt(allocator, dst_bytes, go.in_proj_qkv, precision, &gdn.in_proj_qkv, gdn_conv_dim, d);
            try writeHostLinearAt(allocator, dst_bytes, go.in_proj_z, precision, &gdn.in_proj_z, gdn_val_dim, d);
            try writeHostLinearAt(allocator, dst_bytes, go.in_proj_b, precision, &gdn.in_proj_b, gdn_hv, d);
            try writeHostLinearAt(allocator, dst_bytes, go.in_proj_a, precision, &gdn.in_proj_a, gdn_hv, d);
            try writeHostTensorAt(dst_bytes, go.conv1d_weight, &gdn.conv1d_weight);
            try writeHostTensorAt(dst_bytes, go.a_log, &gdn.a_log);
            try writeHostTensorAt(dst_bytes, go.dt_bias, &gdn.dt_bias);
            try writeHostTensorAt(dst_bytes, go.norm_weight, &gdn.norm_weight);
            try writeHostLinearAt(allocator, dst_bytes, go.out_proj, precision, &gdn.out_proj, d, gdn_val_dim);
        } else {
            try writeHostLinearAt(allocator, dst_bytes, lo.w_q, precision, &layer.w_q, q_proj_out, d);
            try writeHostLinearAt(allocator, dst_bytes, lo.w_k, precision, &layer.w_k, kv_dim, d);
            try writeHostLinearAt(allocator, dst_bytes, lo.w_v, precision, &layer.w_v, kv_dim, d);
            try writeHostLinearAt(allocator, dst_bytes, lo.w_o, precision, &layer.w_o, d, q_dim);
            if (lo.q_bias) |off| try writeHostTensorAt(dst_bytes, off, &layer.q_bias.?);
            if (lo.k_bias) |off| try writeHostTensorAt(dst_bytes, off, &layer.k_bias.?);
            if (lo.v_bias) |off| try writeHostTensorAt(dst_bytes, off, &layer.v_bias.?);
            if (lo.q_norm) |off| try writeHostTensorAt(dst_bytes, off, &layer.q_norm.?);
            if (lo.k_norm) |off| try writeHostTensorAt(dst_bytes, off, &layer.k_norm.?);
        }
        try writeHostTensorAt(dst_bytes, lo.ffn_norm, &layer.ffn_norm);
        try writeHostLinearAt(allocator, dst_bytes, lo.w_gate, precision, &layer.w_gate, ff, d);
        try writeHostLinearAt(allocator, dst_bytes, lo.w_up, precision, &layer.w_up, ff, d);
        try writeHostLinearAt(allocator, dst_bytes, lo.w_down, precision, &layer.w_down, d, ff);
    }
    try writeHostTensorAt(dst_bytes, offsets.final_norm, &stack.final_norm);
}

fn writeChunkerFromPhoton(
    allocator: std.mem.Allocator,
    dst_bytes: []u8,
    offsets: ChunkerOffsets,
    chunker: *const photon.ChunkerWeights,
    cfg: *const PhotonConfig,
    lvl: usize,
    precision: WeightPrecision,
) WeightsError!void {
    const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
    const d_out = cfg.d_model;

    switch (offsets) {
        .concat => {},
        .rmsnorm_linear => |o| {
            const w = chunker.rmsnorm_linear;
            try writeHostTensorAt(dst_bytes, o.norm_weight, &w.norm_weight);
            try writeHostLinearAt(allocator, dst_bytes, o.proj_weight, precision, &w.proj_weight, d_out, flat_in);
            try writeHostTensorAt(dst_bytes, o.proj_bias, &w.proj_bias);
        },
        .pos_linear => |o| {
            const w = chunker.pos_linear;
            try writeHostTensorAt(dst_bytes, o.pos_emb, &w.pos_emb);
            try writeHostLinearAt(allocator, dst_bytes, o.proj_weight, precision, &w.proj_weight, d_out, flat_in);
            try writeHostTensorAt(dst_bytes, o.proj_bias, &w.proj_bias);
        },
        .linear => |o| {
            const w = chunker.linear;
            try writeHostLinearAt(allocator, dst_bytes, o.proj_weight, precision, &w.proj_weight, d_out, flat_in);
            try writeHostTensorAt(dst_bytes, o.proj_bias, &w.proj_bias);
        },
    }
}

fn writeReaderTensorAt(
    dst_bytes: []u8,
    offset: u64,
    reader: *const model.CheckpointReader,
    comptime fmt: []const u8,
    args: anytype,
    expected_shape: []const usize,
) WeightsError!void {
    var name_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
    const name = std.fmt.bufPrint(&name_buf, fmt, args) catch return error.InvalidTensorName;

    const entry = reader.findEntry(name) orelse return error.MissingTensor;
    if (entry.dtype != .f32) return error.TensorDTypeMismatch;
    const expected = try core.Shape.init(expected_shape);
    if (!entry.shape.eql(expected)) return error.TensorShapeMismatch;

    const src = try reader.tensorBytes(name);
    const off: usize = @intCast(offset);
    if (off + src.len > dst_bytes.len) return error.BufferTooSmall;
    @memcpy(dst_bytes[off .. off + src.len], src);
}

fn writeReaderLinearAt(
    allocator: std.mem.Allocator,
    dst_bytes: []u8,
    offset: MatrixOffset,
    precision: WeightPrecision,
    reader: *const model.CheckpointReader,
    comptime fmt: []const u8,
    args: anytype,
    rows: usize,
    cols: usize,
) WeightsError!void {
    var name_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
    const name = std.fmt.bufPrint(&name_buf, fmt, args) catch return error.InvalidTensorName;

    const entry = reader.findEntry(name) orelse return error.MissingTensor;
    const expected = try core.Shape.init(&.{ rows, cols });
    if (!entry.shape.eql(expected)) return error.TensorShapeMismatch;

    // Direct zero-repack HINT8 path (`hint8_b256` & `hint8_pc`): slice raw payload directly into
    // `[w_i8, scales]` without CPU dequantization or GPU rotation/quantization.
    if (entry.dtype == .hint8_b256 or entry.dtype == .hint8_pc) {
        std.debug.assert(offset.is_hint8);
        std.debug.assert(offset.is_hint8_pc == (entry.dtype == .hint8_pc));
        const src = try reader.tensorBytes(name);
        const w_bytes = try core.quant.hint8WeightBytes(rows, cols);
        const s_bytes = if (entry.dtype == .hint8_pc)
            try core.quant.hint8PcScaleBytes(rows, cols)
        else
            try core.quant.hint8ScaleBytes(rows, cols);
        const total_bytes = if (entry.dtype == .hint8_pc)
            try core.quant.hint8PcTotalBytes(rows, cols)
        else
            try core.quant.hint8TotalBytes(rows, cols);
        if (src.len != total_bytes) return error.TensorByteSizeMismatch;

        const data_off: usize = @intCast(offset.data);
        if (data_off + w_bytes > dst_bytes.len) return error.BufferTooSmall;
        @memcpy(dst_bytes[data_off .. data_off + w_bytes], src[0..w_bytes]);

        const scale_off: usize = @intCast(offset.scales);
        if (scale_off + s_bytes > dst_bytes.len) return error.BufferTooSmall;
        @memcpy(dst_bytes[scale_off .. scale_off + s_bytes], src[w_bytes..total_bytes]);
        return;
    }

    if (!precision.isQuantizedI8()) {
        if (entry.dtype != .f32) return error.TensorDTypeMismatch;
        const src = try reader.tensorBytes(name);
        const off: usize = @intCast(offset.data);
        if (off + src.len > dst_bytes.len) return error.BufferTooSmall;
        @memcpy(dst_bytes[off .. off + src.len], src);
        return;
    }

    if (entry.dtype != .f32) return error.TensorDTypeMismatch;

    const src = try reader.tensorBytes(name);
    const total = std.math.mul(usize, rows, cols) catch return error.ShapeOverflow;
    if (src.len != total * @sizeOf(f32)) return error.ElementCountMismatch;

    if (std.mem.isAligned(@intFromPtr(src.ptr), @alignOf(f32))) {
        const aligned: []align(@alignOf(f32)) const u8 = @alignCast(src);
        const f32_slice = std.mem.bytesAsSlice(f32, aligned);
        return writeLinearF32SliceAt(allocator, dst_bytes, offset, precision, f32_slice, rows, cols);
    }

    const tmp = try allocator.alloc(f32, total);
    defer allocator.free(tmp);
    @memcpy(std.mem.sliceAsBytes(tmp), src);
    return writeLinearF32SliceAt(allocator, dst_bytes, offset, precision, tmp, rows, cols);
}

fn writeStackFromReader(
    allocator: std.mem.Allocator,
    dst_bytes: []u8,
    offsets: *const StackOffsets,
    reader: *const model.CheckpointReader,
    cfg: *const PhotonConfig,
    l1: usize,
    comptime role: []const u8,
    precision: WeightPrecision,
) WeightsError!void {
    const d = cfg.d_model;
    const q_dim = cfg.n_heads * cfg.head_dim;
    const q_proj_out = cfg.qProjOutDim();
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const ff = cfg.d_ff;
    const gdn_conv_dim = if (cfg.has_gdn_layers) cfg.gdnConvDim() else 0;
    const gdn_val_dim = if (cfg.has_gdn_layers) cfg.gdnValueDim() else 0;
    const gdn_hv = cfg.linear_num_value_heads;
    const gdn_dv = cfg.linear_value_head_dim;
    const gdn_ck = cfg.linear_conv_kernel_dim;

    for (offsets.layers, 0..) |lo, i| {
        try writeReaderTensorAt(dst_bytes, lo.attn_norm, reader, "level.{d}." ++ role ++ ".layers.{d}.attn_norm.weight", .{ l1, i }, &.{d});
        if (lo.layer_kind == .linear_attention) {
            const go = lo.gdn.?;
            try writeReaderLinearAt(allocator, dst_bytes, go.in_proj_qkv, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_qkv", .{ l1, i }, gdn_conv_dim, d);
            try writeReaderLinearAt(allocator, dst_bytes, go.in_proj_z, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_z", .{ l1, i }, gdn_val_dim, d);
            try writeReaderLinearAt(allocator, dst_bytes, go.in_proj_b, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_b", .{ l1, i }, gdn_hv, d);
            try writeReaderLinearAt(allocator, dst_bytes, go.in_proj_a, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.in_proj_a", .{ l1, i }, gdn_hv, d);
            try writeReaderTensorAt(dst_bytes, go.conv1d_weight, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.conv1d.weight", .{ l1, i }, &.{ gdn_conv_dim, gdn_ck });
            try writeReaderTensorAt(dst_bytes, go.a_log, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.a_log", .{ l1, i }, &.{gdn_hv});
            try writeReaderTensorAt(dst_bytes, go.dt_bias, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.dt_bias", .{ l1, i }, &.{gdn_hv});
            try writeReaderTensorAt(dst_bytes, go.norm_weight, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.norm.weight", .{ l1, i }, &.{gdn_dv});
            try writeReaderLinearAt(allocator, dst_bytes, go.out_proj, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.gdn.out_proj", .{ l1, i }, d, gdn_val_dim);
        } else {
            try writeReaderLinearAt(allocator, dst_bytes, lo.w_q, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_q", .{ l1, i }, q_proj_out, d);
            try writeReaderLinearAt(allocator, dst_bytes, lo.w_k, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_k", .{ l1, i }, kv_dim, d);
            try writeReaderLinearAt(allocator, dst_bytes, lo.w_v, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_v", .{ l1, i }, kv_dim, d);
            try writeReaderLinearAt(allocator, dst_bytes, lo.w_o, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_o", .{ l1, i }, d, q_dim);
            if (lo.q_bias) |off| try writeReaderTensorAt(dst_bytes, off, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.q_bias", .{ l1, i }, &.{q_proj_out});
            if (lo.k_bias) |off| try writeReaderTensorAt(dst_bytes, off, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.k_bias", .{ l1, i }, &.{kv_dim});
            if (lo.v_bias) |off| try writeReaderTensorAt(dst_bytes, off, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.v_bias", .{ l1, i }, &.{kv_dim});
            if (lo.q_norm) |off| try writeReaderTensorAt(dst_bytes, off, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.q_norm", .{ l1, i }, &.{cfg.head_dim});
            if (lo.k_norm) |off| try writeReaderTensorAt(dst_bytes, off, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.k_norm", .{ l1, i }, &.{cfg.head_dim});
        }
        try writeReaderTensorAt(dst_bytes, lo.ffn_norm, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn_norm.weight", .{ l1, i }, &.{d});
        try writeReaderLinearAt(allocator, dst_bytes, lo.w_gate, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_gate", .{ l1, i }, ff, d);
        try writeReaderLinearAt(allocator, dst_bytes, lo.w_up, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_up", .{ l1, i }, ff, d);
        try writeReaderLinearAt(allocator, dst_bytes, lo.w_down, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_down", .{ l1, i }, d, ff);
    }
    try writeReaderTensorAt(dst_bytes, offsets.final_norm, reader, "level.{d}." ++ role ++ ".final_norm.weight", .{l1}, &.{d});
}

fn writeChunkerFromReader(
    allocator: std.mem.Allocator,
    dst_bytes: []u8,
    offsets: ChunkerOffsets,
    reader: *const model.CheckpointReader,
    cfg: *const PhotonConfig,
    lvl: usize,
    precision: WeightPrecision,
) WeightsError!void {
    const l1 = lvl + 1;
    const c_l = cfg.chunk_sizes[lvl];
    const d_in = cfg.chunkerInputDim(lvl);
    const d_out = cfg.d_model;
    const flat_in = c_l * d_in;

    switch (offsets) {
        .concat => {},
        .rmsnorm_linear => |o| {
            try writeReaderTensorAt(dst_bytes, o.norm_weight, reader, "level.{d}.chunker.norm.weight", .{l1}, &.{flat_in});
            try writeReaderLinearAt(allocator, dst_bytes, o.proj_weight, precision, reader, "level.{d}.chunker.proj.weight", .{l1}, d_out, flat_in);
            try writeReaderTensorAt(dst_bytes, o.proj_bias, reader, "level.{d}.chunker.proj.bias", .{l1}, &.{d_out});
        },
        .pos_linear => |o| {
            try writeReaderTensorAt(dst_bytes, o.pos_emb, reader, "level.{d}.chunker.pos_emb", .{l1}, &.{ c_l, d_in });
            try writeReaderLinearAt(allocator, dst_bytes, o.proj_weight, precision, reader, "level.{d}.chunker.proj.weight", .{l1}, d_out, flat_in);
            try writeReaderTensorAt(dst_bytes, o.proj_bias, reader, "level.{d}.chunker.proj.bias", .{l1}, &.{d_out});
        },
        .linear => |o| {
            try writeReaderLinearAt(allocator, dst_bytes, o.proj_weight, precision, reader, "level.{d}.chunker.proj.weight", .{l1}, d_out, flat_in);
            try writeReaderTensorAt(dst_bytes, o.proj_bias, reader, "level.{d}.chunker.proj.bias", .{l1}, &.{d_out});
        },
    }
}

fn finalizeGroupBuffer(
    device: *Device,
    staging: *Buffer,
    storage_mode: StorageMode,
) WeightsError!Buffer {
    if (storage_mode == .shared) {
        const out = staging.*;
        staging.handle = null; // transfer ownership
        return out;
    }

    var private_buf = try device.allocPrivate(@intCast(staging.logical_bytes));
    errdefer private_buf.deinit();

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    try cmd.encodeBlitCopy(staging, 0, &private_buf, 0, staging.logical_bytes);
    _ = try cmd.commitAndWait(null, "upload_weights_blit");
    return private_buf;
}

/// GPU-resident PHOTON weight container split into two explicit Metal residency groups (PHOTON_SPEC §6.5):
/// - `lower_encoder_group`: `enc_embed`, `chunker[0..L-2]`, `encoder[0..L-2]`
/// - `core_decode_group`: `chunker[L-1]`, `encoder[L-1]`, `converter[0..L-1]`, `decoder[0..L-1]`,
///   `dec_embed`, `lm_head`, `start_latent`
///
/// Supports both exact `.f32` storage (default) and symmetric per-row INT8 quantization
/// (`.i8_row` / `.i8_row_f16`), quantizing all linear projection matrices while keeping RMSNorm
/// weights, embeddings, biases, and start latents in exact FP32.
///
/// Calling `releaseLowerEncoders()` physically releases the Metal `MTLBuffer` backing
/// `lower_encoder_group` (setting its handle to `null`), making accidental GPU access to lower
/// encoder weights structurally impossible and measurably reducing Metal GPU memory residency.
pub const MetalPhotonWeights = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    config: PhotonConfig,
    storage_mode: StorageMode,
    precision: WeightPrecision,
    has_hint8_weights: bool = false,
    is_synthetic_fixture: bool,
    /// Checkpoint-declared maximum supported context length from RFRT Section B (`0` = runtime-chosen).
    /// Decoupled from runtime `SessionConfig.max_context_tokens`: sessions allocate strictly for the
    /// requested capacity while rejecting requests exceeding a nonzero checkpoint maximum.
    checkpoint_max_seq_len: u32 = 0,

    // Residency Group 1 (releasable for RecGen): enc_embed, chunker[0..L-2], encoder[0..L-2]
    lower_encoder_buf: ?Buffer,
    enc_embed_offset: u64,
    lower_chunker_offsets: []ChunkerOffsets, // length L - 1
    lower_encoder_offsets: []StackOffsets, // length L - 1

    // Residency Group 2 (always resident): top chunker/encoder, all converters/decoders, dec_embed, lm_head, start_latent
    core_decode_buf: Buffer,
    top_chunker_offset: ChunkerOffsets,
    top_encoder_offset: StackOffsets,
    converter_offsets: []ConverterOffsets, // length L
    decoder_offsets: []StackOffsets, // length L
    dec_embed_offset: u64,
    lm_head_offset: MatrixOffset,
    start_latent_offset: u64,
    indexer_w_q_offset: u64 = 0,
    indexer_w_k_offset: u64 = 0,
    indexer_w_head_offset: u64 = 0,

    // Residency Group 3 (optional, releasable after multimodal prefill per ADR-0001 §2.5):
    // SigLIP ViT + multimodal projector (`WeightGroup.vision_tower = 3`, null for text-only models).
    vision_tower_group: ?vision_weights.MetalVisionWeights = null,
    vision_bytes_released: u64 = 0,
    vision_tensor_bytes_released: u64 = 0,

    // Exact byte & compression accounting
    lower_encoder_tensor_bytes: u64,
    core_decode_tensor_bytes: u64,
    lower_encoder_fp32_reference_bytes: u64,
    core_decode_fp32_reference_bytes: u64,
    linear_fp32_bytes: u64,
    linear_quantized_bytes: u64,
    quantized_matrix_count: usize,
    tracked_allocated_bytes_delta: u64,
    driver_allocated_bytes_delta: u64,
    lower_encoder_bytes_released: u64,
    lower_encoder_tensor_bytes_released: u64,
    lower_encoders_released: bool,

    const LayoutPlan = struct {
        lower_builder: GroupBuilder,
        core_builder: GroupBuilder,
        enc_embed_offset: u64,
        lower_chunker_offsets: []ChunkerOffsets,
        lower_encoder_offsets: []StackOffsets,
        top_chunker_offset: ChunkerOffsets,
        top_encoder_offset: StackOffsets,
        converter_offsets: []ConverterOffsets,
        decoder_offsets: []StackOffsets,
        dec_embed_offset: u64,
        lm_head_offset: MatrixOffset,
        start_latent_offset: u64,
        indexer_w_q_offset: u64,
        indexer_w_k_offset: u64,
        indexer_w_head_offset: u64,

        fn init(allocator: std.mem.Allocator, cfg: *const PhotonConfig, precision: WeightPrecision) WeightsError!LayoutPlan {
            const num_levels = cfg.num_levels;
            const top_lvl = num_levels - 1;

            var lower = GroupBuilder.init(precision);
            var core_b = GroupBuilder.init(precision);

            // Lower encoder group: enc_embed + chunker[0..L-2] + encoder[0..L-2]
            const enc_embed_offset = try lower.reserveF32(cfg.vocab_size * cfg.d_0_enc);

            const lower_chunkers = try allocator.alloc(ChunkerOffsets, top_lvl);
            errdefer allocator.free(lower_chunkers);

            const lower_encoders = try allocator.alloc(StackOffsets, top_lvl);
            var le_init: usize = 0;
            errdefer {
                for (lower_encoders[0..le_init]) |*s| s.deinit(allocator);
                allocator.free(lower_encoders);
            }

            for (0..top_lvl) |lvl| {
                lower_chunkers[lvl] = try lower.reserveChunker(cfg, lvl);
                lower_encoders[lvl] = try lower.reserveStack(allocator, cfg, cfg.encLayersAt(lvl), cfg.enc_gdn_mask[lvl]);
                le_init += 1;
            }

            // Core decode group: top chunker/encoder, all converters/decoders, dec_embed, lm_head, start_latent
            const top_chunker_offset = try core_b.reserveChunker(cfg, top_lvl);
            var top_encoder_offset = try core_b.reserveStack(allocator, cfg, cfg.encLayersAt(top_lvl), cfg.enc_gdn_mask[top_lvl]);
            errdefer top_encoder_offset.deinit(allocator);

            const converters = try allocator.alloc(ConverterOffsets, num_levels);
            errdefer allocator.free(converters);

            const decoders = try allocator.alloc(StackOffsets, num_levels);
            var dec_init: usize = 0;
            errdefer {
                for (decoders[0..dec_init]) |*s| s.deinit(allocator);
                allocator.free(decoders);
            }

            for (0..num_levels) |lvl| {
                converters[lvl] = try core_b.reserveConverter(cfg, lvl);
                decoders[lvl] = try core_b.reserveStack(allocator, cfg, cfg.decLayersAt(lvl), cfg.dec_gdn_mask[lvl]);
                dec_init += 1;
            }

            const dec_embed_offset = try core_b.reserveF32(cfg.vocab_size * cfg.d0Dec());
            const lm_head_offset = try core_b.reserveLinear(cfg.vocab_size, cfg.d0Dec());
            // Always allocate a `[d_model]` FP32 slot for start_latent (zero-filled when `.zeros`).
            const start_latent_offset = try core_b.reserveF32(cfg.d_model);
            // Lightning Indexer weights stay exact FP32 in core_decode_group (< 0.1% params, zero quant noise).
            const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
            const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
            const indexer_w_q_offset = try core_b.reserveF32(d_idx * cfg.d_model);
            const indexer_w_k_offset = try core_b.reserveF32(d_idx * cfg.d_model);
            const indexer_w_head_offset = try core_b.reserveF32(h_idx);

            return .{
                .lower_builder = lower,
                .core_builder = core_b,
                .enc_embed_offset = enc_embed_offset,
                .lower_chunker_offsets = lower_chunkers,
                .lower_encoder_offsets = lower_encoders,
                .top_chunker_offset = top_chunker_offset,
                .top_encoder_offset = top_encoder_offset,
                .converter_offsets = converters,
                .decoder_offsets = decoders,
                .dec_embed_offset = dec_embed_offset,
                .lm_head_offset = lm_head_offset,
                .start_latent_offset = start_latent_offset,
                .indexer_w_q_offset = indexer_w_q_offset,
                .indexer_w_k_offset = indexer_w_k_offset,
                .indexer_w_head_offset = indexer_w_head_offset,
            };
        }

        fn initForReader(
            allocator: std.mem.Allocator,
            cfg: *const PhotonConfig,
            precision: WeightPrecision,
            reader: *const model.CheckpointReader,
        ) WeightsError!LayoutPlan {
            const num_levels = cfg.num_levels;
            const top_lvl = num_levels - 1;

            var any_hint8 = reader.hasHint8Weights();
            if (!any_hint8) {
                for (reader.entries()) |e| {
                    if (e.dtype == .hint8_b256 or e.dtype == .hint8_pc) {
                        any_hint8 = true;
                        break;
                    }
                }
            }

            var lower = GroupBuilder.initAligned(precision, any_hint8);
            var core_b = GroupBuilder.initAligned(precision, any_hint8);

            // Lower encoder group: enc_embed + chunker[0..L-2] + encoder[0..L-2]
            const enc_embed_offset = try lower.reserveF32(cfg.vocab_size * cfg.d_0_enc);

            const lower_chunkers = try allocator.alloc(ChunkerOffsets, top_lvl);
            errdefer allocator.free(lower_chunkers);

            const lower_encoders = try allocator.alloc(StackOffsets, top_lvl);
            var le_init: usize = 0;
            errdefer {
                for (lower_encoders[0..le_init]) |*s| s.deinit(allocator);
                allocator.free(lower_encoders);
            }

            for (0..top_lvl) |lvl| {
                lower_chunkers[lvl] = try lower.reserveChunkerForReader(cfg, lvl, reader);
                lower_encoders[lvl] = try lower.reserveStackForReader(allocator, cfg, cfg.encLayersAt(lvl), cfg.enc_gdn_mask[lvl], reader, lvl + 1, "encoder");
                le_init += 1;
            }

            // Core decode group: top chunker/encoder, all converters/decoders, dec_embed, lm_head, start_latent
            const top_chunker_offset = try core_b.reserveChunkerForReader(cfg, top_lvl, reader);
            var top_encoder_offset = try core_b.reserveStackForReader(allocator, cfg, cfg.encLayersAt(top_lvl), cfg.enc_gdn_mask[top_lvl], reader, top_lvl + 1, "encoder");
            errdefer top_encoder_offset.deinit(allocator);

            const converters = try allocator.alloc(ConverterOffsets, num_levels);
            errdefer allocator.free(converters);

            const decoders = try allocator.alloc(StackOffsets, num_levels);
            var dec_init: usize = 0;
            errdefer {
                for (decoders[0..dec_init]) |*s| s.deinit(allocator);
                allocator.free(decoders);
            }

            for (0..num_levels) |lvl| {
                converters[lvl] = try core_b.reserveConverterForReader(cfg, lvl, reader);
                decoders[lvl] = try core_b.reserveStackForReader(allocator, cfg, cfg.decLayersAt(lvl), cfg.dec_gdn_mask[lvl], reader, lvl + 1, "decoder");
                dec_init += 1;
            }

            const dec_embed_offset = try core_b.reserveF32(cfg.vocab_size * cfg.d0Dec());
            const lm_head_offset = try core_b.reserveLinearForReader(reader, "lm_head.weight", .{}, cfg.vocab_size, cfg.d0Dec());
            const start_latent_offset = try core_b.reserveF32(cfg.d_model);
            const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
            const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
            const indexer_w_q_offset = try core_b.reserveF32(d_idx * cfg.d_model);
            const indexer_w_k_offset = try core_b.reserveF32(d_idx * cfg.d_model);
            const indexer_w_head_offset = try core_b.reserveF32(h_idx);

            return .{
                .lower_builder = lower,
                .core_builder = core_b,
                .enc_embed_offset = enc_embed_offset,
                .lower_chunker_offsets = lower_chunkers,
                .lower_encoder_offsets = lower_encoders,
                .top_chunker_offset = top_chunker_offset,
                .top_encoder_offset = top_encoder_offset,
                .converter_offsets = converters,
                .decoder_offsets = decoders,
                .dec_embed_offset = dec_embed_offset,
                .lm_head_offset = lm_head_offset,
                .start_latent_offset = start_latent_offset,
                .indexer_w_q_offset = indexer_w_q_offset,
                .indexer_w_k_offset = indexer_w_k_offset,
                .indexer_w_head_offset = indexer_w_head_offset,
            };
        }

        fn deinit(self: *LayoutPlan, allocator: std.mem.Allocator) void {
            allocator.free(self.lower_chunker_offsets);
            for (self.lower_encoder_offsets) |*s| s.deinit(allocator);
            allocator.free(self.lower_encoder_offsets);
            self.top_encoder_offset.deinit(allocator);
            allocator.free(self.converter_offsets);
            for (self.decoder_offsets) |*s| s.deinit(allocator);
            allocator.free(self.decoder_offsets);
        }
    };

    /// Uploads in-memory FP32 `photon.PhotonWeights` into explicit Metal residency groups,
    /// optionally quantizing all linear projections to symmetric per-row INT8 (`options.precision`).
    pub fn uploadFromPhotonWeights(
        allocator: std.mem.Allocator,
        device: *Device,
        src: *const PhotonWeights,
        options: UploadOptions,
    ) WeightsError!MetalPhotonWeights {
        try src.config.validate();
        const cfg = src.config;
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const precision = options.precision;

        var plan = try LayoutPlan.init(allocator, &cfg, precision);
        errdefer plan.deinit(allocator);

        const tracked_before = device.accounting.totalAllocatedBytes();
        const driver_before = device.driverCurrentAllocatedBytes();

        const finalized = blk: {
            var lower_staging = try device.allocShared(plan.lower_builder.totalLogicalBytes());
            defer lower_staging.deinit();
            const lower_bytes = try lower_staging.asBytesMut();
            @memset(lower_bytes, 0);

            try writeHostTensorAt(lower_bytes, plan.enc_embed_offset, &src.enc_embed);
            for (0..top_lvl) |lvl| {
                try writeChunkerFromPhoton(allocator, lower_bytes, plan.lower_chunker_offsets[lvl], &src.levels[lvl].chunker, &cfg, lvl, precision);
                try writeStackFromPhoton(allocator, lower_bytes, &plan.lower_encoder_offsets[lvl], &src.levels[lvl].encoder, &cfg, precision);
            }

            var core_staging = try device.allocShared(plan.core_builder.totalLogicalBytes());
            defer core_staging.deinit();
            const core_bytes = try core_staging.asBytesMut();
            @memset(core_bytes, 0);

            try writeChunkerFromPhoton(allocator, core_bytes, plan.top_chunker_offset, &src.levels[top_lvl].chunker, &cfg, top_lvl, precision);
            try writeStackFromPhoton(allocator, core_bytes, &plan.top_encoder_offset, &src.levels[top_lvl].encoder, &cfg, precision);
            for (0..num_levels) |lvl| {
                const expanded = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
                try writeHostLinearAt(allocator, core_bytes, plan.converter_offsets[lvl].weight, precision, &src.levels[lvl].converter.weight, expanded, cfg.d_model);
                try writeHostTensorAt(core_bytes, plan.converter_offsets[lvl].bias, &src.levels[lvl].converter.bias);
                try writeStackFromPhoton(allocator, core_bytes, &plan.decoder_offsets[lvl], &src.levels[lvl].decoder, &cfg, precision);
            }
            try writeHostTensorAt(core_bytes, plan.dec_embed_offset, &src.dec_embed);
            try writeHostLinearAt(allocator, core_bytes, plan.lm_head_offset, precision, &src.lm_head, cfg.vocab_size, cfg.d0Dec());
            if (src.start_latent) |*sl| {
                try writeHostTensorAt(core_bytes, plan.start_latent_offset, sl);
            }
            try writeHostTensorAt(core_bytes, plan.indexer_w_q_offset, &src.indexer_w_q);
            try writeHostTensorAt(core_bytes, plan.indexer_w_k_offset, &src.indexer_w_k);
            try writeHostTensorAt(core_bytes, plan.indexer_w_head_offset, &src.indexer_w_head);

            var lower_buf = try finalizeGroupBuffer(device, &lower_staging, options.storage_mode);
            errdefer lower_buf.deinit();
            var core_buf = try finalizeGroupBuffer(device, &core_staging, options.storage_mode);
            errdefer core_buf.deinit();
            break :blk .{ .lower = lower_buf, .core = core_buf };
        };

        const tracked_after = device.accounting.totalAllocatedBytes();
        const driver_after = device.driverCurrentAllocatedBytes();

        const start_latent_omit = if (cfg.start_latent_mode == .zeros) try checkedBytes(cfg.d_model) else 0;
        const core_tensor_bytes = plan.core_builder.tensor_bytes - start_latent_omit;
        const core_fp32_bytes = plan.core_builder.fp32_reference_bytes - start_latent_omit;

        return .{
            .allocator = allocator,
            .device = device,
            .config = cfg,
            .storage_mode = options.storage_mode,
            .precision = precision,
            .is_synthetic_fixture = src.is_synthetic_fixture,
            .lower_encoder_buf = finalized.lower,
            .enc_embed_offset = plan.enc_embed_offset,
            .lower_chunker_offsets = plan.lower_chunker_offsets,
            .lower_encoder_offsets = plan.lower_encoder_offsets,
            .core_decode_buf = finalized.core,
            .top_chunker_offset = plan.top_chunker_offset,
            .top_encoder_offset = plan.top_encoder_offset,
            .converter_offsets = plan.converter_offsets,
            .decoder_offsets = plan.decoder_offsets,
            .dec_embed_offset = plan.dec_embed_offset,
            .lm_head_offset = plan.lm_head_offset,
            .start_latent_offset = plan.start_latent_offset,
            .indexer_w_q_offset = plan.indexer_w_q_offset,
            .indexer_w_k_offset = plan.indexer_w_k_offset,
            .indexer_w_head_offset = plan.indexer_w_head_offset,
            .lower_encoder_tensor_bytes = plan.lower_builder.tensor_bytes,
            .core_decode_tensor_bytes = core_tensor_bytes,
            .lower_encoder_fp32_reference_bytes = plan.lower_builder.fp32_reference_bytes,
            .core_decode_fp32_reference_bytes = core_fp32_bytes,
            .linear_fp32_bytes = plan.lower_builder.linear_fp32_bytes + plan.core_builder.linear_fp32_bytes,
            .linear_quantized_bytes = plan.lower_builder.linear_quantized_bytes + plan.core_builder.linear_quantized_bytes,
            .quantized_matrix_count = plan.lower_builder.quantized_matrix_count + plan.core_builder.quantized_matrix_count,
            .tracked_allocated_bytes_delta = tracked_after -| tracked_before,
            .driver_allocated_bytes_delta = driver_after -| driver_before,
            .lower_encoder_bytes_released = 0,
            .lower_encoder_tensor_bytes_released = 0,
            .lower_encoders_released = false,
        };
    }

    /// Convenience helper: uploads in-memory FP32 `PhotonWeights` with symmetric per-row INT8
    /// quantization (`.i8_row`) into explicit Metal residency groups.
    pub fn uploadQuantizedI8(
        allocator: std.mem.Allocator,
        device: *Device,
        src: *const PhotonWeights,
        storage_mode: StorageMode,
    ) WeightsError!MetalPhotonWeights {
        return uploadFromPhotonWeights(allocator, device, src, .{
            .storage_mode = storage_mode,
            .precision = .i8_row,
        });
    }

    /// Streams and validates tensors directly from an `RFRT` v1 `CheckpointReader` into Metal
    /// residency groups without materializing an intermediate host `PhotonWeights` copy.
    /// Quantizes linear projection weights on the fly when `options.precision.isQuantizedI8()`.
    pub fn uploadFromCheckpointReader(
        allocator: std.mem.Allocator,
        device: *Device,
        reader: *const model.CheckpointReader,
        options: UploadOptions,
    ) WeightsError!MetalPhotonWeights {
        const meta = reader.meta();
        const cfg = try generation.metaToConfig(meta);
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();
        const precision = options.precision;

        var plan = try LayoutPlan.initForReader(allocator, &cfg, precision, reader);
        errdefer plan.deinit(allocator);

        const start_latent_omit = if (cfg.start_latent_mode == .zeros) try checkedBytes(d_model) else 0;
        const expected_core_tensor_bytes = plan.core_builder.tensor_bytes - start_latent_omit;
        const expected_core_fp32_bytes = plan.core_builder.fp32_reference_bytes - start_latent_omit;
        const expected_lm_params = (plan.lower_builder.fp32_reference_bytes + expected_core_fp32_bytes) / @sizeOf(f32);
        const meta_lm_params = try meta.totalParameters();
        if (expected_lm_params != meta_lm_params) {
            return error.ParameterCountMismatch;
        }

        const tracked_before = device.accounting.totalAllocatedBytes();
        const driver_before = device.driverCurrentAllocatedBytes();

        const finalized = blk: {
            var lower_buf = lower_blk: {
                var lower_staging = try device.allocShared(plan.lower_builder.totalLogicalBytes());
                defer lower_staging.deinit();
                const lower_bytes = try lower_staging.asBytesMut();
                @memset(lower_bytes, 0);

                try writeReaderTensorAt(lower_bytes, plan.enc_embed_offset, reader, "enc_embed.weight", .{}, &.{ cfg.vocab_size, cfg.d_0_enc });
                for (0..top_lvl) |lvl| {
                    try writeChunkerFromReader(allocator, lower_bytes, plan.lower_chunker_offsets[lvl], reader, &cfg, lvl, precision);
                    try writeStackFromReader(allocator, lower_bytes, &plan.lower_encoder_offsets[lvl], reader, &cfg, lvl + 1, "encoder", precision);
                }
                break :lower_blk try finalizeGroupBuffer(device, &lower_staging, options.storage_mode);
            };
            errdefer lower_buf.deinit();

            var core_buf = core_blk: {
                var core_staging = try device.allocShared(plan.core_builder.totalLogicalBytes());
                defer core_staging.deinit();
                const core_bytes = try core_staging.asBytesMut();
                @memset(core_bytes, 0);

                try writeChunkerFromReader(allocator, core_bytes, plan.top_chunker_offset, reader, &cfg, top_lvl, precision);
                try writeStackFromReader(allocator, core_bytes, &plan.top_encoder_offset, reader, &cfg, top_lvl + 1, "encoder", precision);
                for (0..num_levels) |lvl| {
                    const l1 = lvl + 1;
                    const expanded = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
                    try writeReaderLinearAt(allocator, core_bytes, plan.converter_offsets[lvl].weight, precision, reader, "level.{d}.converter.weight", .{l1}, expanded, d_model);
                    try writeReaderTensorAt(core_bytes, plan.converter_offsets[lvl].bias, reader, "level.{d}.converter.bias", .{l1}, &.{expanded});
                    try writeStackFromReader(allocator, core_bytes, &plan.decoder_offsets[lvl], reader, &cfg, l1, "decoder", precision);
                }
                try writeReaderTensorAt(core_bytes, plan.dec_embed_offset, reader, "dec_embed.weight", .{}, &.{ cfg.vocab_size, d_0_dec });
                try writeReaderLinearAt(allocator, core_bytes, plan.lm_head_offset, precision, reader, "lm_head.weight", .{}, cfg.vocab_size, d_0_dec);
                if (cfg.start_latent_mode == .learned) {
                    try writeReaderTensorAt(core_bytes, plan.start_latent_offset, reader, "start_latent", .{}, &.{d_model});
                }
                {
                    const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                    const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                    try writeReaderTensorAt(core_bytes, plan.indexer_w_q_offset, reader, "indexer.w_q", .{}, &.{ d_idx, d_model });
                    try writeReaderTensorAt(core_bytes, plan.indexer_w_k_offset, reader, "indexer.w_k", .{}, &.{ d_idx, d_model });
                    try writeReaderTensorAt(core_bytes, plan.indexer_w_head_offset, reader, "indexer.w_head", .{}, &.{h_idx});
                }
                break :core_blk try finalizeGroupBuffer(device, &core_staging, options.storage_mode);
            };
            errdefer core_buf.deinit();
            break :blk .{ .lower = lower_buf, .core = core_buf };
        };

        var vision_group: ?vision_weights.MetalVisionWeights = if (reader.hasVision())
            try vision_weights.MetalVisionWeights.uploadFromCheckpointReader(allocator, device, reader, options)
        else
            null;
        errdefer if (vision_group) |*vg| vg.deinit();

        const tracked_after = device.accounting.totalAllocatedBytes();
        const driver_after = device.driverCurrentAllocatedBytes();

        return .{
            .allocator = allocator,
            .device = device,
            .config = cfg,
            .storage_mode = options.storage_mode,
            .precision = precision,
            .has_hint8_weights = plan.lower_builder.has_hint8 or plan.core_builder.has_hint8,
            .is_synthetic_fixture = reader.provenance().is_synthetic_fixture,
            .checkpoint_max_seq_len = meta.max_seq_len,
            .lower_encoder_buf = finalized.lower,
            .enc_embed_offset = plan.enc_embed_offset,
            .lower_chunker_offsets = plan.lower_chunker_offsets,
            .lower_encoder_offsets = plan.lower_encoder_offsets,
            .core_decode_buf = finalized.core,
            .top_chunker_offset = plan.top_chunker_offset,
            .top_encoder_offset = plan.top_encoder_offset,
            .converter_offsets = plan.converter_offsets,
            .decoder_offsets = plan.decoder_offsets,
            .dec_embed_offset = plan.dec_embed_offset,
            .lm_head_offset = plan.lm_head_offset,
            .start_latent_offset = plan.start_latent_offset,
            .indexer_w_q_offset = plan.indexer_w_q_offset,
            .indexer_w_k_offset = plan.indexer_w_k_offset,
            .indexer_w_head_offset = plan.indexer_w_head_offset,
            .vision_tower_group = vision_group,
            .lower_encoder_tensor_bytes = plan.lower_builder.tensor_bytes,
            .core_decode_tensor_bytes = expected_core_tensor_bytes,
            .lower_encoder_fp32_reference_bytes = plan.lower_builder.fp32_reference_bytes,
            .core_decode_fp32_reference_bytes = expected_core_fp32_bytes,
            .linear_fp32_bytes = plan.lower_builder.linear_fp32_bytes + plan.core_builder.linear_fp32_bytes,
            .linear_quantized_bytes = plan.lower_builder.linear_quantized_bytes + plan.core_builder.linear_quantized_bytes,
            .quantized_matrix_count = plan.lower_builder.quantized_matrix_count + plan.core_builder.quantized_matrix_count,
            .tracked_allocated_bytes_delta = tracked_after -| tracked_before,
            .driver_allocated_bytes_delta = driver_after -| driver_before,
            .lower_encoder_bytes_released = 0,
            .lower_encoder_tensor_bytes_released = 0,
            .lower_encoders_released = false,
        };
    }

    /// Convenience helper: streams a validated `RFRT` v1 checkpoint directly into Metal residency
    /// groups with explicit `WeightPrecision` (`.f32`, `.i8_row`, or `.i8_row_f16`).
    pub fn uploadFromCheckpointWithPrecision(
        allocator: std.mem.Allocator,
        device: *Device,
        reader: *const model.CheckpointReader,
        precision: WeightPrecision,
        storage_mode: StorageMode,
    ) WeightsError!MetalPhotonWeights {
        return uploadFromCheckpointReader(allocator, device, reader, .{
            .storage_mode = storage_mode,
            .precision = precision,
        });
    }

    /// Convenience helper: opens a validated `RFRT` v1 byte buffer and uploads directly to Metal.
    pub fn uploadFromCheckpointBytes(
        allocator: std.mem.Allocator,
        device: *Device,
        bytes: []const u8,
        options: UploadOptions,
    ) WeightsError!MetalPhotonWeights {
        var reader = try model.CheckpointReader.openBorrowed(allocator, bytes);
        defer reader.deinit();
        return uploadFromCheckpointReader(allocator, device, &reader, options);
    }

    pub fn deinit(self: *MetalPhotonWeights) void {
        if (self.vision_tower_group) |*vg| {
            vg.deinit();
            self.vision_tower_group = null;
        }
        if (self.lower_encoder_buf) |*buf| {
            buf.deinit();
            self.lower_encoder_buf = null;
        }
        self.core_decode_buf.deinit();

        self.allocator.free(self.lower_chunker_offsets);
        for (self.lower_encoder_offsets) |*s| s.deinit(self.allocator);
        self.allocator.free(self.lower_encoder_offsets);

        self.top_encoder_offset.deinit(self.allocator);
        self.allocator.free(self.converter_offsets);
        for (self.decoder_offsets) |*s| s.deinit(self.allocator);
        self.allocator.free(self.decoder_offsets);
    }

    /// Physically releases the Metal buffer backing `lower_encoder_group` (`enc_embed`,
    /// `chunker[0..L-2]`, `encoder[0..L-2]`), setting its handle to `null`, recording exact
    /// released byte counts, and capturing both tracked and live Metal driver residency.
    /// Idempotent: subsequent calls report `0` newly released bytes.
    pub fn releaseLowerEncoders(self: *MetalPhotonWeights) MetalWeightsReleaseReport {
        const tracked_before = self.device.accounting.totalAllocatedBytes();
        const driver_before = self.device.driverCurrentAllocatedBytes();

        var report = MetalWeightsReleaseReport{
            .tracked_allocated_before = tracked_before,
            .tracked_allocated_after = tracked_before,
            .driver_allocated_before = driver_before,
            .driver_allocated_after = driver_before,
        };

        if (self.lower_encoder_buf) |*buf| {
            report.tensor_bytes_released = self.lower_encoder_tensor_bytes;
            report.fp32_reference_bytes_released = self.lower_encoder_fp32_reference_bytes;
            report.logical_bytes_released = buf.logical_bytes;
            report.allocated_bytes_released = buf.allocated_bytes;

            buf.deinit();
            self.lower_encoder_buf = null;

            self.lower_encoder_bytes_released += report.allocated_bytes_released;
            self.lower_encoder_tensor_bytes_released += report.tensor_bytes_released;
            self.lower_encoder_tensor_bytes = 0;
            self.lower_encoder_fp32_reference_bytes = 0;
        }

        self.lower_encoders_released = true;
        report.tracked_allocated_after = self.device.accounting.totalAllocatedBytes();
        report.driver_allocated_after = self.device.driverCurrentAllocatedBytes();
        return report;
    }

    /// Attaches a host `vision.VisionWeights` tower as the 3rd Metal residency group (`vision_tower_group`).
    pub fn attachVisionWeights(
        self: *MetalPhotonWeights,
        host_vision: *const vision.VisionWeights,
        options: UploadOptions,
    ) WeightsError!void {
        const uploaded = try vision_weights.MetalVisionWeights.uploadFromHost(self.allocator, self.device, host_vision, options);
        if (self.vision_tower_group) |*existing| existing.deinit();
        self.vision_tower_group = uploaded;
    }

    pub fn hasVision(self: *const MetalPhotonWeights) bool {
        return self.vision_tower_group != null;
    }

    pub fn visionTowerReleased(self: *const MetalPhotonWeights) bool {
        if (self.vision_tower_group) |*vg| return vg.isReleased();
        return false;
    }

    pub fn visionAllocatedBytes(self: *const MetalPhotonWeights) u64 {
        if (self.vision_tower_group) |*vg| return vg.residentAllocatedBytes();
        return 0;
    }

    pub fn visionLogicalBytes(self: *const MetalPhotonWeights) u64 {
        if (self.vision_tower_group) |*vg| return vg.residentLogicalBytes();
        return 0;
    }

    pub fn visionTensorBytes(self: *const MetalPhotonWeights) u64 {
        if (self.vision_tower_group) |*vg| return if (vg.isReleased()) 0 else vg.tensor_bytes;
        return 0;
    }

    /// Physically releases the Metal `vision_tower_group` weight buffer (ADR-0001 §2.5).
    /// Idempotent: subsequent calls report `0` newly released bytes.
    pub fn releaseVisionTower(self: *MetalPhotonWeights) vision_weights.MetalVisionReleaseReport {
        if (self.vision_tower_group) |*vg| {
            const rep = vg.release();
            self.vision_bytes_released += rep.allocated_bytes_released;
            self.vision_tensor_bytes_released += rep.tensor_bytes_released;
            return rep;
        }
        const tracked = self.device.accounting.totalAllocatedBytes();
        const driver = self.device.driverCurrentAllocatedBytes();
        return .{
            .tracked_allocated_before = tracked,
            .tracked_allocated_after = tracked,
            .driver_allocated_before = driver,
            .driver_allocated_after = driver,
        };
    }

    pub fn lowerEncodersReleased(self: *const MetalPhotonWeights) bool {
        return self.lower_encoders_released or self.lower_encoder_buf == null;
    }

    /// Currently resident Metal `allocatedSize` bytes owned by `lower_encoder_group` (`0` after release).
    pub fn lowerEncoderAllocatedBytes(self: *const MetalPhotonWeights) u64 {
        return if (self.lower_encoder_buf) |*b| b.allocated_bytes else 0;
    }

    /// Currently resident Metal `allocatedSize` bytes owned by `core_decode_group`.
    pub fn coreDecodeAllocatedBytes(self: *const MetalPhotonWeights) u64 {
        return self.core_decode_buf.allocated_bytes;
    }

    /// Total tracked Metal `allocatedSize` bytes currently held by this weight container.
    pub fn allocatedBytes(self: *const MetalPhotonWeights) u64 {
        return self.visionAllocatedBytes() + self.lowerEncoderAllocatedBytes() + self.coreDecodeAllocatedBytes();
    }

    /// Total Metal `length` (logical buffer size) bytes currently held by this weight container.
    pub fn logicalBytes(self: *const MetalPhotonWeights) u64 {
        const lower_len: u64 = if (self.lower_encoder_buf) |*b| b.logical_bytes else 0;
        return self.visionLogicalBytes() + lower_len + self.core_decode_buf.logical_bytes;
    }

    /// Exact logical tensor bytes currently resident across live groups.
    pub fn tensorBytes(self: *const MetalPhotonWeights) u64 {
        return self.visionTensorBytes() + self.lower_encoder_tensor_bytes + self.core_decode_tensor_bytes;
    }

    /// Equivalent FP32 reference tensor bytes currently resident across live groups.
    pub fn fp32ReferenceBytes(self: *const MetalPhotonWeights) u64 {
        const vis_fp32: u64 = if (self.vision_tower_group) |*vg| (if (vg.isReleased()) 0 else vg.fp32_reference_bytes) else 0;
        return vis_fp32 + self.lower_encoder_fp32_reference_bytes + self.core_decode_fp32_reference_bytes;
    }

    /// Overall resident weight compression ratio (`fp32ReferenceBytes / tensorBytes`).
    pub fn compressionRatio(self: *const MetalPhotonWeights) f64 {
        const actual = self.tensorBytes();
        if (actual == 0) return 1.0;
        return @as(f64, @floatFromInt(self.fp32ReferenceBytes())) / @as(f64, @floatFromInt(actual));
    }

    /// Detailed FP32-vs-INT8 compression and Metal residency telemetry.
    pub fn compressionStats(self: *const MetalPhotonWeights) WeightCompressionStats {
        const fp32_ref = self.fp32ReferenceBytes();
        const res_tensor = self.tensorBytes();
        const overall_ratio: f64 = if (res_tensor > 0)
            @as(f64, @floatFromInt(fp32_ref)) / @as(f64, @floatFromInt(res_tensor))
        else
            1.0;
        const linear_ratio: f64 = if (self.linear_quantized_bytes > 0)
            @as(f64, @floatFromInt(self.linear_fp32_bytes)) / @as(f64, @floatFromInt(self.linear_quantized_bytes))
        else
            1.0;

        return .{
            .precision = self.precision,
            .fp32_reference_bytes = fp32_ref,
            .resident_tensor_bytes = res_tensor,
            .resident_logical_bytes = self.logicalBytes(),
            .resident_allocated_bytes = self.allocatedBytes(),
            .linear_fp32_bytes = self.linear_fp32_bytes,
            .linear_quantized_bytes = self.linear_quantized_bytes,
            .quantized_matrix_count = self.quantized_matrix_count,
            .overall_compression_ratio = overall_ratio,
            .linear_compression_ratio = linear_ratio,
            .tracked_allocated_bytes_delta = self.tracked_allocated_bytes_delta,
            .driver_allocated_bytes_delta = self.driver_allocated_bytes_delta,
        };
    }

    /// Live Metal driver residency `[MTLDevice currentAllocatedSize]`.
    pub fn driverCurrentAllocatedBytes(self: *const MetalPhotonWeights) u64 {
        return self.device.driverCurrentAllocatedBytes();
    }

    // --- Typed BufferSlice accessors (structurally reject lower-encoder access after release) ---

    pub fn encEmbed(self: *const MetalPhotonWeights) error{LowerEncodersReleased}!BufferSlice {
        const buf = if (self.lower_encoder_buf) |*b| b else return error.LowerEncodersReleased;
        return BufferSlice.at(buf, self.enc_embed_offset);
    }

    pub fn chunker(self: *const MetalPhotonWeights, lvl: usize) error{LowerEncodersReleased}!MetalChunkerSlices {
        const top_lvl = self.config.num_levels - 1;
        std.debug.assert(lvl <= top_lvl);
        if (lvl == top_lvl) return self.topChunker();
        const buf = if (self.lower_encoder_buf) |*b| b else return error.LowerEncodersReleased;
        return self.lower_chunker_offsets[lvl].slices(buf, self.precision);
    }

    pub fn encoder(self: *const MetalPhotonWeights, lvl: usize) error{LowerEncodersReleased}!MetalStackSlices {
        const top_lvl = self.config.num_levels - 1;
        std.debug.assert(lvl <= top_lvl);
        if (lvl == top_lvl) return self.topEncoder();
        const buf = if (self.lower_encoder_buf) |*b| b else return error.LowerEncodersReleased;
        const stack = &self.lower_encoder_offsets[lvl];
        return .{
            .buffer = buf,
            .precision = self.precision,
            .has_hint8 = stack.has_hint8,
            .layers = stack.layers,
            .final_norm_offset = stack.final_norm,
        };
    }

    pub fn topChunker(self: *const MetalPhotonWeights) MetalChunkerSlices {
        return self.top_chunker_offset.slices(&self.core_decode_buf, self.precision);
    }

    pub fn topEncoder(self: *const MetalPhotonWeights) MetalStackSlices {
        return .{
            .buffer = &self.core_decode_buf,
            .precision = self.precision,
            .has_hint8 = self.top_encoder_offset.has_hint8,
            .layers = self.top_encoder_offset.layers,
            .final_norm_offset = self.top_encoder_offset.final_norm,
        };
    }

    pub fn converter(self: *const MetalPhotonWeights, lvl: usize) MetalConverterSlices {
        const o = self.converter_offsets[lvl];
        return .{
            .weight = o.weight.linearWeight(&self.core_decode_buf, self.precision),
            .bias = BufferSlice.at(&self.core_decode_buf, o.bias),
        };
    }

    pub fn decoder(self: *const MetalPhotonWeights, lvl: usize) MetalStackSlices {
        const stack = &self.decoder_offsets[lvl];
        return .{
            .buffer = &self.core_decode_buf,
            .precision = self.precision,
            .has_hint8 = stack.has_hint8,
            .layers = stack.layers,
            .final_norm_offset = stack.final_norm,
        };
    }

    pub fn decEmbed(self: *const MetalPhotonWeights) BufferSlice {
        return BufferSlice.at(&self.core_decode_buf, self.dec_embed_offset);
    }

    pub fn lmHead(self: *const MetalPhotonWeights) BufferSlice {
        std.debug.assert(self.precision == .f32 and !self.lm_head_offset.is_hint8);
        return BufferSlice.at(&self.core_decode_buf, self.lm_head_offset.data);
    }

    pub fn lmHeadWeight(self: *const MetalPhotonWeights) MetalLinearWeight {
        return self.lm_head_offset.linearWeight(&self.core_decode_buf, self.precision);
    }

    pub fn startLatent(self: *const MetalPhotonWeights) BufferSlice {
        return BufferSlice.at(&self.core_decode_buf, self.start_latent_offset);
    }

    pub fn indexerWQ(self: *const MetalPhotonWeights) BufferSlice {
        return BufferSlice.at(&self.core_decode_buf, self.indexer_w_q_offset);
    }

    pub fn indexerWK(self: *const MetalPhotonWeights) BufferSlice {
        return BufferSlice.at(&self.core_decode_buf, self.indexer_w_k_offset);
    }

    pub fn indexerWHead(self: *const MetalPhotonWeights) BufferSlice {
        return BufferSlice.at(&self.core_decode_buf, self.indexer_w_head_offset);
    }
};
