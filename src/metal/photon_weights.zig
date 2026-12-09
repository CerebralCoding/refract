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
};

pub const MatrixOffset = struct {
    data: u64,
    scales: u64 = 0,

    pub fn linearWeight(self: MatrixOffset, buf: *const Buffer, precision: WeightPrecision) MetalLinearWeight {
        return switch (precision) {
            .f32 => .{ .f32 = BufferSlice.at(buf, self.data) },
            .i8_row, .i8_row_f16 => .{ .i8_row = .{
                .weights = BufferSlice.at(buf, self.data),
                .scales = BufferSlice.at(buf, self.scales),
            } },
        };
    }
};

pub const MetalMoeLayerWeights = struct {
    router: BufferSlice, // [E, D] exact FP32
    routed_w_gate: MetalLinearWeight, // stacked [E * D_exp, D]
    routed_w_up: MetalLinearWeight, // stacked [E * D_exp, D]
    routed_w_down: MetalLinearWeight, // stacked [E * D, D_exp]
    buffer: *const Buffer,
    precision: WeightPrecision,
    shared_w_gate: []const MatrixOffset,
    shared_w_up: []const MatrixOffset,
    shared_w_down: []const MatrixOffset,

    pub fn sharedGate(self: MetalMoeLayerWeights, idx: usize) MetalLinearWeight {
        return self.shared_w_gate[idx].linearWeight(self.buffer, self.precision);
    }

    pub fn sharedUp(self: MetalMoeLayerWeights, idx: usize) MetalLinearWeight {
        return self.shared_w_up[idx].linearWeight(self.buffer, self.precision);
    }

    pub fn sharedDown(self: MetalMoeLayerWeights, idx: usize) MetalLinearWeight {
        return self.shared_w_down[idx].linearWeight(self.buffer, self.precision);
    }
};

pub const MetalTransformerLayerWeights = struct {
    attn_norm: BufferSlice,
    w_q: MetalLinearWeight,
    w_k: MetalLinearWeight,
    w_v: MetalLinearWeight,
    w_o: MetalLinearWeight,
    ffn_norm: BufferSlice,
    w_gate: MetalLinearWeight,
    w_up: MetalLinearWeight,
    w_down: MetalLinearWeight,
    moe: ?MetalMoeLayerWeights = null,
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
    layers: []const LayerOffsets,
    final_norm_offset: u64,

    pub fn layerBuffers(self: MetalStackSlices, layer_idx: usize) TransformerLayerBuffers {
        std.debug.assert(self.precision == .f32);
        const off = self.layers[layer_idx];
        return .{
            .attn_norm = BufferSlice.at(self.buffer, off.attn_norm),
            .w_q = BufferSlice.at(self.buffer, off.w_q.data),
            .w_k = BufferSlice.at(self.buffer, off.w_k.data),
            .w_v = BufferSlice.at(self.buffer, off.w_v.data),
            .w_o = BufferSlice.at(self.buffer, off.w_o.data),
            .ffn_norm = BufferSlice.at(self.buffer, off.ffn_norm),
            .w_gate = BufferSlice.at(self.buffer, off.w_gate.data),
            .w_up = BufferSlice.at(self.buffer, off.w_up.data),
            .w_down = BufferSlice.at(self.buffer, off.w_down.data),
        };
    }

    pub fn layerWeights(self: MetalStackSlices, layer_idx: usize) MetalTransformerLayerWeights {
        const off = self.layers[layer_idx];
        const moe: ?MetalMoeLayerWeights = if (off.moe) |mo| .{
            .router = BufferSlice.at(self.buffer, mo.router),
            .routed_w_gate = mo.routed_w_gate.linearWeight(self.buffer, self.precision),
            .routed_w_up = mo.routed_w_up.linearWeight(self.buffer, self.precision),
            .routed_w_down = mo.routed_w_down.linearWeight(self.buffer, self.precision),
            .buffer = self.buffer,
            .precision = self.precision,
            .shared_w_gate = mo.shared_w_gate,
            .shared_w_up = mo.shared_w_up,
            .shared_w_down = mo.shared_w_down,
        } else null;
        return .{
            .attn_norm = BufferSlice.at(self.buffer, off.attn_norm),
            .w_q = off.w_q.linearWeight(self.buffer, self.precision),
            .w_k = off.w_k.linearWeight(self.buffer, self.precision),
            .w_v = off.w_v.linearWeight(self.buffer, self.precision),
            .w_o = off.w_o.linearWeight(self.buffer, self.precision),
            .ffn_norm = BufferSlice.at(self.buffer, off.ffn_norm),
            .w_gate = off.w_gate.linearWeight(self.buffer, self.precision),
            .w_up = off.w_up.linearWeight(self.buffer, self.precision),
            .w_down = off.w_down.linearWeight(self.buffer, self.precision),
            .moe = moe,
        };
    }

    pub fn finalNorm(self: MetalStackSlices) BufferSlice {
        return BufferSlice.at(self.buffer, self.final_norm_offset);
    }
};

pub const MoeLayerOffsets = struct {
    router: u64,
    routed_w_gate: MatrixOffset,
    routed_w_up: MatrixOffset,
    routed_w_down: MatrixOffset,
    shared_w_gate: []MatrixOffset,
    shared_w_up: []MatrixOffset,
    shared_w_down: []MatrixOffset,

    fn deinit(self: *MoeLayerOffsets, allocator: std.mem.Allocator) void {
        if (self.shared_w_gate.len > 0) allocator.free(self.shared_w_gate);
        if (self.shared_w_up.len > 0) allocator.free(self.shared_w_up);
        if (self.shared_w_down.len > 0) allocator.free(self.shared_w_down);
    }
};

pub const LayerOffsets = struct {
    attn_norm: u64,
    w_q: MatrixOffset,
    w_k: MatrixOffset,
    w_v: MatrixOffset,
    w_o: MatrixOffset,
    ffn_norm: u64,
    w_gate: MatrixOffset,
    w_up: MatrixOffset,
    w_down: MatrixOffset,
    moe: ?MoeLayerOffsets = null,
};

const StackOffsets = struct {
    layers: []LayerOffsets,
    final_norm: u64,

    fn deinit(self: *StackOffsets, allocator: std.mem.Allocator) void {
        for (self.layers) |*l| {
            if (l.moe) |*m| m.deinit(allocator);
        }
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
    cursor: u64 = 0,
    tensor_bytes: u64 = 0,
    fp32_reference_bytes: u64 = 0,
    quantized_matrix_count: usize = 0,
    linear_fp32_bytes: u64 = 0,
    linear_quantized_bytes: u64 = 0,

    fn init(precision: WeightPrecision) GroupBuilder {
        return .{
            .precision = precision,
            .slice_align = precision.sliceAlign(),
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

    fn reserveStack(self: *GroupBuilder, allocator: std.mem.Allocator, cfg: *const PhotonConfig) WeightsError!StackOffsets {
        return self.reserveStackWithMoE(allocator, cfg, false);
    }

    fn reserveStackWithMoE(self: *GroupBuilder, allocator: std.mem.Allocator, cfg: *const PhotonConfig, use_moe: bool) WeightsError!StackOffsets {
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;
        const is_moe = use_moe and cfg.moe_num_experts > 0;

        const layers = try allocator.alloc(LayerOffsets, cfg.n_layers);
        var layers_init: usize = 0;
        errdefer {
            for (layers[0..layers_init]) |*l| {
                if (l.moe) |*m| m.deinit(allocator);
            }
            allocator.free(layers);
        }

        for (layers) |*layer| {
            const attn_norm = try self.reserveF32(d);
            const w_q = try self.reserveLinear(q_dim, d);
            const w_k = try self.reserveLinear(kv_dim, d);
            const w_v = try self.reserveLinear(kv_dim, d);
            const w_o = try self.reserveLinear(d, q_dim);
            const ffn_norm = try self.reserveF32(d);
            if (is_moe) {
                const n_exp: usize = @intCast(cfg.moe_num_experts);
                const n_shared: usize = @intCast(cfg.moe_num_shared_experts);
                const d_exp: usize = @intCast(cfg.moe_intermediate_size);

                // Router stays exact FP32 (tiny `[E, D]` matrix, zero routing quantization drift).
                const router = try self.reserveF32(n_exp * d);
                const routed_w_gate = try self.reserveLinear(n_exp * d_exp, d);
                const routed_w_up = try self.reserveLinear(n_exp * d_exp, d);
                const routed_w_down = try self.reserveLinear(n_exp * d, d_exp);

                const shared_w_gate: []MatrixOffset = if (n_shared > 0) try allocator.alloc(MatrixOffset, n_shared) else &.{};
                errdefer if (shared_w_gate.len > 0) allocator.free(shared_w_gate);
                const shared_w_up: []MatrixOffset = if (n_shared > 0) try allocator.alloc(MatrixOffset, n_shared) else &.{};
                errdefer if (shared_w_up.len > 0) allocator.free(shared_w_up);
                const shared_w_down: []MatrixOffset = if (n_shared > 0) try allocator.alloc(MatrixOffset, n_shared) else &.{};
                errdefer if (shared_w_down.len > 0) allocator.free(shared_w_down);

                for (0..n_shared) |s| {
                    shared_w_gate[s] = try self.reserveLinear(d_exp, d);
                    shared_w_up[s] = try self.reserveLinear(d_exp, d);
                    shared_w_down[s] = try self.reserveLinear(d, d_exp);
                }

                layer.* = .{
                    .attn_norm = attn_norm,
                    .w_q = w_q,
                    .w_k = w_k,
                    .w_v = w_v,
                    .w_o = w_o,
                    .ffn_norm = ffn_norm,
                    .w_gate = .{ .data = 0, .scales = 0 },
                    .w_up = .{ .data = 0, .scales = 0 },
                    .w_down = .{ .data = 0, .scales = 0 },
                    .moe = .{
                        .router = router,
                        .routed_w_gate = routed_w_gate,
                        .routed_w_up = routed_w_up,
                        .routed_w_down = routed_w_down,
                        .shared_w_gate = shared_w_gate,
                        .shared_w_up = shared_w_up,
                        .shared_w_down = shared_w_down,
                    },
                };
            } else {
                layer.* = .{
                    .attn_norm = attn_norm,
                    .w_q = w_q,
                    .w_k = w_k,
                    .w_v = w_v,
                    .w_o = w_o,
                    .ffn_norm = ffn_norm,
                    .w_gate = try self.reserveLinear(ff, d),
                    .w_up = try self.reserveLinear(ff, d),
                    .w_down = try self.reserveLinear(d, ff),
                    .moe = null,
                };
            }
            layers_init += 1;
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
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const ff = cfg.d_ff;

    for (stack.layers, offsets.layers) |*layer, lo| {
        try writeHostTensorAt(dst_bytes, lo.attn_norm, &layer.attn_norm);
        try writeHostLinearAt(allocator, dst_bytes, lo.w_q, precision, &layer.w_q, q_dim, d);
        try writeHostLinearAt(allocator, dst_bytes, lo.w_k, precision, &layer.w_k, kv_dim, d);
        try writeHostLinearAt(allocator, dst_bytes, lo.w_v, precision, &layer.w_v, kv_dim, d);
        try writeHostLinearAt(allocator, dst_bytes, lo.w_o, precision, &layer.w_o, d, q_dim);
        try writeHostTensorAt(dst_bytes, lo.ffn_norm, &layer.ffn_norm);
        if (lo.moe) |mo| {
            const src_moe = &(layer.moe orelse return error.MissingTensor);
            const d_exp: usize = @intCast(cfg.moe_intermediate_size);
            try writeHostTensorAt(dst_bytes, mo.router, &src_moe.router);
            const elem_bytes: u64 = if (precision.isQuantizedI8()) @sizeOf(i8) else @sizeOf(f32);
            const gu_data_stride: u64 = @as(u64, @intCast(d_exp * d)) * elem_bytes;
            const gu_scale_stride: u64 = @as(u64, @intCast(d_exp)) * @sizeOf(f32);
            const dn_data_stride: u64 = @as(u64, @intCast(d * d_exp)) * elem_bytes;
            const dn_scale_stride: u64 = @as(u64, @intCast(d)) * @sizeOf(f32);
            for (src_moe.experts, 0..) |*exp_w, e| {
                const e_u64: u64 = @intCast(e);
                try writeHostLinearAt(allocator, dst_bytes, .{
                    .data = mo.routed_w_gate.data + e_u64 * gu_data_stride,
                    .scales = if (precision.isQuantizedI8()) mo.routed_w_gate.scales + e_u64 * gu_scale_stride else 0,
                }, precision, &exp_w.w_gate, d_exp, d);
                try writeHostLinearAt(allocator, dst_bytes, .{
                    .data = mo.routed_w_up.data + e_u64 * gu_data_stride,
                    .scales = if (precision.isQuantizedI8()) mo.routed_w_up.scales + e_u64 * gu_scale_stride else 0,
                }, precision, &exp_w.w_up, d_exp, d);
                try writeHostLinearAt(allocator, dst_bytes, .{
                    .data = mo.routed_w_down.data + e_u64 * dn_data_stride,
                    .scales = if (precision.isQuantizedI8()) mo.routed_w_down.scales + e_u64 * dn_scale_stride else 0,
                }, precision, &exp_w.w_down, d, d_exp);
            }
            for (src_moe.shared_experts, 0..) |*sh_w, s| {
                try writeHostLinearAt(allocator, dst_bytes, mo.shared_w_gate[s], precision, &sh_w.w_gate, d_exp, d);
                try writeHostLinearAt(allocator, dst_bytes, mo.shared_w_up[s], precision, &sh_w.w_up, d_exp, d);
                try writeHostLinearAt(allocator, dst_bytes, mo.shared_w_down[s], precision, &sh_w.w_down, d, d_exp);
            }
        } else {
            try writeHostLinearAt(allocator, dst_bytes, lo.w_gate, precision, &layer.w_gate, ff, d);
            try writeHostLinearAt(allocator, dst_bytes, lo.w_up, precision, &layer.w_up, ff, d);
            try writeHostLinearAt(allocator, dst_bytes, lo.w_down, precision, &layer.w_down, d, ff);
        }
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
    if (!precision.isQuantizedI8()) {
        return writeReaderTensorAt(dst_bytes, offset.data, reader, fmt, args, &.{ rows, cols });
    }

    var name_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
    const name = std.fmt.bufPrint(&name_buf, fmt, args) catch return error.InvalidTensorName;

    const entry = reader.findEntry(name) orelse return error.MissingTensor;
    if (entry.dtype != .f32) return error.TensorDTypeMismatch;
    const expected = try core.Shape.init(&.{ rows, cols });
    if (!entry.shape.eql(expected)) return error.TensorShapeMismatch;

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
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const ff = cfg.d_ff;

    for (offsets.layers, 0..) |lo, i| {
        try writeReaderTensorAt(dst_bytes, lo.attn_norm, reader, "level.{d}." ++ role ++ ".layers.{d}.attn_norm.weight", .{ l1, i }, &.{d});
        try writeReaderLinearAt(allocator, dst_bytes, lo.w_q, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_q", .{ l1, i }, q_dim, d);
        try writeReaderLinearAt(allocator, dst_bytes, lo.w_k, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_k", .{ l1, i }, kv_dim, d);
        try writeReaderLinearAt(allocator, dst_bytes, lo.w_v, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_v", .{ l1, i }, kv_dim, d);
        try writeReaderLinearAt(allocator, dst_bytes, lo.w_o, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.attn.w_o", .{ l1, i }, d, q_dim);
        try writeReaderTensorAt(dst_bytes, lo.ffn_norm, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn_norm.weight", .{ l1, i }, &.{d});
        if (lo.moe) |mo| {
            const n_exp: usize = @intCast(cfg.moe_num_experts);
            const n_shared: usize = @intCast(cfg.moe_num_shared_experts);
            const d_exp: usize = @intCast(cfg.moe_intermediate_size);
            try writeReaderTensorAt(dst_bytes, mo.router, reader, "level.{d}." ++ role ++ ".layers.{d}.moe.router.weight", .{ l1, i }, &.{ n_exp, d });
            const elem_bytes: u64 = if (precision.isQuantizedI8()) @sizeOf(i8) else @sizeOf(f32);
            const gu_data_stride: u64 = @as(u64, @intCast(d_exp * d)) * elem_bytes;
            const gu_scale_stride: u64 = @as(u64, @intCast(d_exp)) * @sizeOf(f32);
            const dn_data_stride: u64 = @as(u64, @intCast(d * d_exp)) * elem_bytes;
            const dn_scale_stride: u64 = @as(u64, @intCast(d)) * @sizeOf(f32);
            for (0..n_exp) |e| {
                const e_u64: u64 = @intCast(e);
                try writeReaderLinearAt(allocator, dst_bytes, .{
                    .data = mo.routed_w_gate.data + e_u64 * gu_data_stride,
                    .scales = if (precision.isQuantizedI8()) mo.routed_w_gate.scales + e_u64 * gu_scale_stride else 0,
                }, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.moe.experts.{d}.w_gate", .{ l1, i, e }, d_exp, d);
                try writeReaderLinearAt(allocator, dst_bytes, .{
                    .data = mo.routed_w_up.data + e_u64 * gu_data_stride,
                    .scales = if (precision.isQuantizedI8()) mo.routed_w_up.scales + e_u64 * gu_scale_stride else 0,
                }, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.moe.experts.{d}.w_up", .{ l1, i, e }, d_exp, d);
                try writeReaderLinearAt(allocator, dst_bytes, .{
                    .data = mo.routed_w_down.data + e_u64 * dn_data_stride,
                    .scales = if (precision.isQuantizedI8()) mo.routed_w_down.scales + e_u64 * dn_scale_stride else 0,
                }, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.moe.experts.{d}.w_down", .{ l1, i, e }, d, d_exp);
            }
            for (0..n_shared) |s| {
                try writeReaderLinearAt(allocator, dst_bytes, mo.shared_w_gate[s], precision, reader, "level.{d}." ++ role ++ ".layers.{d}.moe.shared.{d}.w_gate", .{ l1, i, s }, d_exp, d);
                try writeReaderLinearAt(allocator, dst_bytes, mo.shared_w_up[s], precision, reader, "level.{d}." ++ role ++ ".layers.{d}.moe.shared.{d}.w_up", .{ l1, i, s }, d_exp, d);
                try writeReaderLinearAt(allocator, dst_bytes, mo.shared_w_down[s], precision, reader, "level.{d}." ++ role ++ ".layers.{d}.moe.shared.{d}.w_down", .{ l1, i, s }, d, d_exp);
            }
        } else {
            try writeReaderLinearAt(allocator, dst_bytes, lo.w_gate, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_gate", .{ l1, i }, ff, d);
            try writeReaderLinearAt(allocator, dst_bytes, lo.w_up, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_up", .{ l1, i }, ff, d);
            try writeReaderLinearAt(allocator, dst_bytes, lo.w_down, precision, reader, "level.{d}." ++ role ++ ".layers.{d}.ffn.w_down", .{ l1, i }, d, ff);
        }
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
    is_synthetic_fixture: bool,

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
    top_enc_loop_in_alpha_offset: u64 = 0,
    top_enc_loop_out_alpha_offset: u64 = 0,
    mtp_head_proj_offsets: []MatrixOffset = &.{},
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
        top_enc_loop_in_alpha_offset: u64,
        top_enc_loop_out_alpha_offset: u64,
        mtp_head_proj_offsets: []MatrixOffset,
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
                lower_encoders[lvl] = try lower.reserveStack(allocator, cfg);
                le_init += 1;
            }

            // Core decode group: top chunker/encoder (including enc[L] MoE if enabled), all converters/decoders, dec_embed, lm_head, start_latent
            const top_chunker_offset = try core_b.reserveChunker(cfg, top_lvl);
            var top_encoder_offset = try core_b.reserveStackWithMoE(allocator, cfg, cfg.moe_num_experts > 0);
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
                decoders[lvl] = try core_b.reserveStack(allocator, cfg);
                dec_init += 1;
            }

            const dec_embed_offset = try core_b.reserveF32(cfg.vocab_size * cfg.d0Dec());
            const lm_head_offset = try core_b.reserveLinear(cfg.vocab_size, cfg.d0Dec());
            // Always allocate a `[d_model]` FP32 slot for start_latent (zero-filled when `.zeros`).
            const start_latent_offset = try core_b.reserveF32(cfg.d_model);
            const top_enc_loop_in_alpha_offset = if (cfg.top_encoder_loops > 1) try core_b.reserveF32(1) else 0;
            const top_enc_loop_out_alpha_offset = if (cfg.top_encoder_loops > 1) try core_b.reserveF32(1) else 0;
            const mtp_head_proj_offsets: []MatrixOffset = if (cfg.mtp_num_heads > 0) blk: {
                const k: usize = @intCast(cfg.mtp_num_heads);
                const offs = try allocator.alloc(MatrixOffset, k);
                errdefer allocator.free(offs);
                const d_dec = cfg.d0Dec();
                for (offs) |*o| {
                    o.* = try core_b.reserveLinear(d_dec, 2 * d_dec);
                }
                break :blk offs;
            } else &.{};
            errdefer if (mtp_head_proj_offsets.len > 0) allocator.free(mtp_head_proj_offsets);
            // Lightning Indexer weights stay exact FP32 in core_decode_group (< 0.1% params, zero quant noise).
            const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
            const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
            const indexer_w_q_offset = if (d_idx > 0) try core_b.reserveF32(d_idx * cfg.d_model) else 0;
            const indexer_w_k_offset = if (d_idx > 0) try core_b.reserveF32(d_idx * cfg.d_model) else 0;
            const indexer_w_head_offset = if (d_idx > 0) try core_b.reserveF32(h_idx) else 0;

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
                .top_enc_loop_in_alpha_offset = top_enc_loop_in_alpha_offset,
                .top_enc_loop_out_alpha_offset = top_enc_loop_out_alpha_offset,
                .mtp_head_proj_offsets = mtp_head_proj_offsets,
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
            if (self.mtp_head_proj_offsets.len > 0) allocator.free(self.mtp_head_proj_offsets);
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
            if (cfg.top_encoder_loops > 1) {
                try writeHostTensorAt(core_bytes, plan.top_enc_loop_in_alpha_offset, &src.top_enc_loop_in_alpha.?);
                try writeHostTensorAt(core_bytes, plan.top_enc_loop_out_alpha_offset, &src.top_enc_loop_out_alpha.?);
            }
            if (cfg.mtp_num_heads > 0) {
                const projs = src.mtp_head_projs orelse return error.MissingTensor;
                const d_dec = cfg.d0Dec();
                for (plan.mtp_head_proj_offsets, 0..) |mo, head_i| {
                    try writeHostLinearAt(allocator, core_bytes, mo, precision, &projs[head_i], d_dec, 2 * d_dec);
                }
            }
            if (cfg.lightning_indexer_dim > 0) {
                const wq = src.indexer_w_q orelse return error.MissingTensor;
                const wk = src.indexer_w_k orelse return error.MissingTensor;
                const wh = src.indexer_w_head orelse return error.MissingTensor;
                try writeHostTensorAt(core_bytes, plan.indexer_w_q_offset, &wq);
                try writeHostTensorAt(core_bytes, plan.indexer_w_k_offset, &wk);
                try writeHostTensorAt(core_bytes, plan.indexer_w_head_offset, &wh);
            }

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
            .top_enc_loop_in_alpha_offset = plan.top_enc_loop_in_alpha_offset,
            .top_enc_loop_out_alpha_offset = plan.top_enc_loop_out_alpha_offset,
            .mtp_head_proj_offsets = plan.mtp_head_proj_offsets,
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

        var plan = try LayoutPlan.init(allocator, &cfg, precision);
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
            var lower_staging = try device.allocShared(plan.lower_builder.totalLogicalBytes());
            defer lower_staging.deinit();
            const lower_bytes = try lower_staging.asBytesMut();
            @memset(lower_bytes, 0);

            try writeReaderTensorAt(lower_bytes, plan.enc_embed_offset, reader, "enc_embed.weight", .{}, &.{ cfg.vocab_size, cfg.d_0_enc });
            for (0..top_lvl) |lvl| {
                try writeChunkerFromReader(allocator, lower_bytes, plan.lower_chunker_offsets[lvl], reader, &cfg, lvl, precision);
                try writeStackFromReader(allocator, lower_bytes, &plan.lower_encoder_offsets[lvl], reader, &cfg, lvl + 1, "encoder", precision);
            }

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
            if (cfg.top_encoder_loops > 1) {
                try writeReaderTensorAt(core_bytes, plan.top_enc_loop_in_alpha_offset, reader, "top_enc_loop.in_alpha", .{}, &.{1});
                try writeReaderTensorAt(core_bytes, plan.top_enc_loop_out_alpha_offset, reader, "top_enc_loop.out_alpha", .{}, &.{1});
            }
            if (cfg.mtp_num_heads > 0) {
                for (plan.mtp_head_proj_offsets, 0..) |mo, head_i| {
                    try writeReaderLinearAt(allocator, core_bytes, mo, precision, reader, "mtp.head.{d}.proj", .{head_i}, d_0_dec, 2 * d_0_dec);
                }
            }
            if (cfg.lightning_indexer_dim > 0) {
                const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                try writeReaderTensorAt(core_bytes, plan.indexer_w_q_offset, reader, "indexer.w_q", .{}, &.{ d_idx, d_model });
                try writeReaderTensorAt(core_bytes, plan.indexer_w_k_offset, reader, "indexer.w_k", .{}, &.{ d_idx, d_model });
                try writeReaderTensorAt(core_bytes, plan.indexer_w_head_offset, reader, "indexer.w_head", .{}, &.{h_idx});
            }

            var lower_buf = try finalizeGroupBuffer(device, &lower_staging, options.storage_mode);
            errdefer lower_buf.deinit();
            var core_buf = try finalizeGroupBuffer(device, &core_staging, options.storage_mode);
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
            .is_synthetic_fixture = reader.provenance().is_synthetic_fixture,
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
            .top_enc_loop_in_alpha_offset = plan.top_enc_loop_in_alpha_offset,
            .top_enc_loop_out_alpha_offset = plan.top_enc_loop_out_alpha_offset,
            .mtp_head_proj_offsets = plan.mtp_head_proj_offsets,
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

    /// Streams deterministic synthetic benchmark weights (`is_synthetic_fixture = true`) directly
    /// into Metal residency groups without materializing a full FP32 host weight copy.
    /// Intended strictly for on-device hardware throughput & memory benchmarks (e.g. multi-billion MoE).
    pub fn uploadSyntheticBenchWeights(
        allocator: std.mem.Allocator,
        device: *Device,
        cfg: PhotonConfig,
        seed: u64,
        options: UploadOptions,
    ) WeightsError!MetalPhotonWeights {
        try cfg.validate();
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d = cfg.d_model;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ff = cfg.d_ff;
        const precision = options.precision;

        var plan = try LayoutPlan.init(allocator, &cfg, precision);
        errdefer plan.deinit(allocator);

        const Helper = struct {
            fn nextU64(state: *u64) u64 {
                state.* +%= 0x9e3779b97f4a7c15;
                var z = state.*;
                z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
                z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
                return z ^ (z >> 31);
            }
            fn fillF32(dst_bytes: []u8, offset: u64, count: usize, scale: f32, state: *u64) void {
                const off: usize = @intCast(offset);
                const slice: []f32 = @alignCast(std.mem.bytesAsSlice(f32, dst_bytes[off .. off + count * @sizeOf(f32)]));
                for (slice) |*v| {
                    const bits: u32 = @truncate(nextU64(state) >> 40);
                    const u: f32 = (@as(f32, @floatFromInt(bits)) / 16777215.0) * 2.0 - 1.0;
                    v.* = u * scale;
                }
            }
            fn fillOnes(dst_bytes: []u8, offset: u64, count: usize) void {
                const off: usize = @intCast(offset);
                const slice: []f32 = @alignCast(std.mem.bytesAsSlice(f32, dst_bytes[off .. off + count * @sizeOf(f32)]));
                @memset(slice, 1.0);
            }
            fn fillLinear(dst_bytes: []u8, mo: MatrixOffset, prec: WeightPrecision, rows: usize, cols: usize, scale: f32, state: *u64) void {
                const total = rows * cols;
                if (!prec.isQuantizedI8()) {
                    fillF32(dst_bytes, mo.data, total, scale, state);
                    return;
                }
                const d_off: usize = @intCast(mo.data);
                const q_dst = dst_bytes[d_off .. d_off + total];
                // Fill 8 bytes at a time from SplitMix64 (fast for multi-billion matrices; keeps weights in [-96, 95]).
                var i: usize = 0;
                while (i + 8 <= total) : (i += 8) {
                    var r = nextU64(state);
                    inline for (0..8) |b| {
                        const raw: u8 = @truncate(r);
                        const signed_val: i8 = @as(i8, @intCast(@as(i16, @intCast(raw % 191)) - 95));
                        q_dst[i + b] = @bitCast(signed_val);
                        r >>= 8;
                    }
                }
                while (i < total) : (i += 1) {
                    const raw: u8 = @truncate(nextU64(state));
                    const signed_val: i8 = @as(i8, @intCast(@as(i16, @intCast(raw % 191)) - 95));
                    q_dst[i] = @bitCast(signed_val);
                }
                const s_off: usize = @intCast(mo.scales);
                const s_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, dst_bytes[s_off .. s_off + rows * @sizeOf(f32)]));
                const row_scale = scale / 127.0;
                @memset(s_dst, row_scale);
            }
            fn fillStack(dst_bytes: []u8, stack: *const StackOffsets, c: *const PhotonConfig, prec: WeightPrecision, state: *u64) void {
                const sd: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(c.d_model)));
                const sff: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(c.d_ff)));
                const qd = c.n_heads * c.head_dim;
                const kvd = c.n_kv_heads * c.head_dim;
                for (stack.layers) |lo| {
                    fillOnes(dst_bytes, lo.attn_norm, c.d_model);
                    fillLinear(dst_bytes, lo.w_q, prec, qd, c.d_model, sd, state);
                    fillLinear(dst_bytes, lo.w_k, prec, kvd, c.d_model, sd, state);
                    fillLinear(dst_bytes, lo.w_v, prec, kvd, c.d_model, sd, state);
                    fillLinear(dst_bytes, lo.w_o, prec, c.d_model, qd, sd, state);
                    fillOnes(dst_bytes, lo.ffn_norm, c.d_model);
                    if (lo.moe) |mo| {
                        const n_exp: usize = @intCast(c.moe_num_experts);
                        const d_exp: usize = @intCast(c.moe_intermediate_size);
                        const sexp: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(d_exp)));
                        fillF32(dst_bytes, mo.router, n_exp * c.d_model, sd, state);
                        fillLinear(dst_bytes, mo.routed_w_gate, prec, n_exp * d_exp, c.d_model, sd, state);
                        fillLinear(dst_bytes, mo.routed_w_up, prec, n_exp * d_exp, c.d_model, sd, state);
                        fillLinear(dst_bytes, mo.routed_w_down, prec, n_exp * c.d_model, d_exp, sexp, state);
                        for (0..mo.shared_w_gate.len) |s| {
                            fillLinear(dst_bytes, mo.shared_w_gate[s], prec, d_exp, c.d_model, sd, state);
                            fillLinear(dst_bytes, mo.shared_w_up[s], prec, d_exp, c.d_model, sd, state);
                            fillLinear(dst_bytes, mo.shared_w_down[s], prec, c.d_model, d_exp, sexp, state);
                        }
                    } else {
                        fillLinear(dst_bytes, lo.w_gate, prec, c.d_ff, c.d_model, sd, state);
                        fillLinear(dst_bytes, lo.w_up, prec, c.d_ff, c.d_model, sd, state);
                        fillLinear(dst_bytes, lo.w_down, prec, c.d_model, c.d_ff, sff, state);
                    }
                }
                fillOnes(dst_bytes, stack.final_norm, c.d_model);
            }
            fn fillChunker(dst_bytes: []u8, co: ChunkerOffsets, c: *const PhotonConfig, lvl: usize, prec: WeightPrecision, state: *u64) void {
                const flat_in = c.chunk_sizes[lvl] * c.chunkerInputDim(lvl);
                const sc: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(flat_in)));
                switch (co) {
                    .concat => {},
                    .rmsnorm_linear => |o| {
                        fillOnes(dst_bytes, o.norm_weight, flat_in);
                        fillLinear(dst_bytes, o.proj_weight, prec, c.d_model, flat_in, sc, state);
                        fillF32(dst_bytes, o.proj_bias, c.d_model, 0.02, state);
                    },
                    .pos_linear => |o| {
                        fillF32(dst_bytes, o.pos_emb, flat_in, 0.02, state);
                        fillLinear(dst_bytes, o.proj_weight, prec, c.d_model, flat_in, sc, state);
                        fillF32(dst_bytes, o.proj_bias, c.d_model, 0.02, state);
                    },
                    .linear => |o| {
                        fillLinear(dst_bytes, o.proj_weight, prec, c.d_model, flat_in, sc, state);
                        fillF32(dst_bytes, o.proj_bias, c.d_model, 0.02, state);
                    },
                }
            }
        };

        var rng_state: u64 = seed;
        _ = q_dim;
        _ = kv_dim;
        _ = ff;

        const tracked_before = device.accounting.totalAllocatedBytes();
        const driver_before = device.driverCurrentAllocatedBytes();

        const finalized = blk: {
            var lower_staging = try device.allocShared(plan.lower_builder.totalLogicalBytes());
            defer lower_staging.deinit();
            const lower_bytes = try lower_staging.asBytesMut();
            @memset(lower_bytes, 0);

            Helper.fillF32(lower_bytes, plan.enc_embed_offset, cfg.vocab_size * cfg.d_0_enc, 0.05, &rng_state);
            for (0..top_lvl) |lvl| {
                Helper.fillChunker(lower_bytes, plan.lower_chunker_offsets[lvl], &cfg, lvl, precision, &rng_state);
                Helper.fillStack(lower_bytes, &plan.lower_encoder_offsets[lvl], &cfg, precision, &rng_state);
            }

            var core_staging = try device.allocShared(plan.core_builder.totalLogicalBytes());
            defer core_staging.deinit();
            const core_bytes = try core_staging.asBytesMut();
            @memset(core_bytes, 0);

            Helper.fillChunker(core_bytes, plan.top_chunker_offset, &cfg, top_lvl, precision, &rng_state);
            Helper.fillStack(core_bytes, &plan.top_encoder_offset, &cfg, precision, &rng_state);
            for (0..num_levels) |lvl| {
                const expanded = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
                Helper.fillLinear(core_bytes, plan.converter_offsets[lvl].weight, precision, expanded, d, 0.5 / @sqrt(@as(f32, @floatFromInt(d))), &rng_state);
                Helper.fillF32(core_bytes, plan.converter_offsets[lvl].bias, expanded, 0.02, &rng_state);
                Helper.fillStack(core_bytes, &plan.decoder_offsets[lvl], &cfg, precision, &rng_state);
            }
            Helper.fillF32(core_bytes, plan.dec_embed_offset, cfg.vocab_size * cfg.d0Dec(), 0.05, &rng_state);
            Helper.fillLinear(core_bytes, plan.lm_head_offset, precision, cfg.vocab_size, cfg.d0Dec(), 0.05, &rng_state);
            if (cfg.start_latent_mode == .learned) {
                Helper.fillF32(core_bytes, plan.start_latent_offset, d, 0.02, &rng_state);
            }

            var lower_buf = try finalizeGroupBuffer(device, &lower_staging, options.storage_mode);
            errdefer lower_buf.deinit();
            var core_buf = try finalizeGroupBuffer(device, &core_staging, options.storage_mode);
            errdefer core_buf.deinit();
            break :blk .{ .lower = lower_buf, .core = core_buf };
        };

        const tracked_after = device.accounting.totalAllocatedBytes();
        const driver_after = device.driverCurrentAllocatedBytes();

        const start_latent_omit = if (cfg.start_latent_mode == .zeros) try checkedBytes(d) else 0;
        const core_tensor_bytes = plan.core_builder.tensor_bytes - start_latent_omit;
        const core_fp32_bytes = plan.core_builder.fp32_reference_bytes - start_latent_omit;

        return .{
            .allocator = allocator,
            .device = device,
            .config = cfg,
            .storage_mode = options.storage_mode,
            .precision = precision,
            .is_synthetic_fixture = true,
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
            .top_enc_loop_in_alpha_offset = plan.top_enc_loop_in_alpha_offset,
            .top_enc_loop_out_alpha_offset = plan.top_enc_loop_out_alpha_offset,
            .mtp_head_proj_offsets = plan.mtp_head_proj_offsets,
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
        if (self.mtp_head_proj_offsets.len > 0) self.allocator.free(self.mtp_head_proj_offsets);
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
            .layers = stack.layers,
            .final_norm_offset = stack.final_norm,
        };
    }

    pub fn decEmbed(self: *const MetalPhotonWeights) BufferSlice {
        return BufferSlice.at(&self.core_decode_buf, self.dec_embed_offset);
    }

    pub fn lmHead(self: *const MetalPhotonWeights) BufferSlice {
        std.debug.assert(self.precision == .f32);
        return BufferSlice.at(&self.core_decode_buf, self.lm_head_offset.data);
    }

    pub fn lmHeadWeight(self: *const MetalPhotonWeights) MetalLinearWeight {
        return self.lm_head_offset.linearWeight(&self.core_decode_buf, self.precision);
    }

    pub fn startLatent(self: *const MetalPhotonWeights) BufferSlice {
        return BufferSlice.at(&self.core_decode_buf, self.start_latent_offset);
    }

    pub fn topEncLoopInAlpha(self: *const MetalPhotonWeights) ?BufferSlice {
        if (self.config.top_encoder_loops <= 1) return null;
        return BufferSlice.at(&self.core_decode_buf, self.top_enc_loop_in_alpha_offset);
    }

    pub fn topEncLoopOutAlpha(self: *const MetalPhotonWeights) ?BufferSlice {
        if (self.config.top_encoder_loops <= 1) return null;
        return BufferSlice.at(&self.core_decode_buf, self.top_enc_loop_out_alpha_offset);
    }

    pub fn mtpHeadProj(self: *const MetalPhotonWeights, head_idx: usize) MetalLinearWeight {
        std.debug.assert(head_idx < self.mtp_head_proj_offsets.len);
        return self.mtp_head_proj_offsets[head_idx].linearWeight(&self.core_decode_buf, self.precision);
    }

    pub fn indexerWQ(self: *const MetalPhotonWeights) ?BufferSlice {
        if (self.config.lightning_indexer_dim == 0) return null;
        return BufferSlice.at(&self.core_decode_buf, self.indexer_w_q_offset);
    }

    pub fn indexerWK(self: *const MetalPhotonWeights) ?BufferSlice {
        if (self.config.lightning_indexer_dim == 0) return null;
        return BufferSlice.at(&self.core_decode_buf, self.indexer_w_k_offset);
    }

    pub fn indexerWHead(self: *const MetalPhotonWeights) ?BufferSlice {
        if (self.config.lightning_indexer_dim == 0) return null;
        return BufferSlice.at(&self.core_decode_buf, self.indexer_w_head_offset);
    }
};
