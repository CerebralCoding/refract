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
    LossyBf16Conversion,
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
    /// Verify and zero-copy alias bit-identical layers in `enc[1..L]` and `dec[2..L]` against `dec[1]`
    /// via exact per-tensor SHA-256 + dtype + shape + quant-metadata + byte-equality checks (0-ULP lossless).
    dedup_identical_layers: bool = true,
    /// Losslessly pack `dec_embed.weight` as `u16` BF16 in `core_decode_buf` whenever every FP32
    /// element has zero lower 16 mantissa bits (`isZeroPaddedBf16Bytes`). Fails closed to exact FP32
    /// if any element has a non-zero low 16-bit half.
    pack_lossless_bf16_embed: bool = true,
};

pub const LayoutOptions = struct {
    dedup_identical_layers: bool = true,
    pack_lossless_bf16_embed: bool = true,
};

/// Returns true iff every little-endian IEEE-754 f32 in `raw_f32_bytes` has zero lower 16 bits,
/// meaning BF16 (`u16` upper half) storage is 0-ULP bit-identical to the FP32 values.
pub fn isZeroPaddedBf16Bytes(raw_f32_bytes: []const u8) bool {
    if (raw_f32_bytes.len % @sizeOf(f32) != 0) return false;
    var i: usize = 0;
    const bulk_end = raw_f32_bytes.len & ~@as(usize, 7);
    while (i < bulk_end) : (i += 8) {
        const pair = std.mem.readInt(u64, raw_f32_bytes[i..][0..8], .little);
        if ((pair & 0x0000_FFFF_0000_FFFF) != 0) return false;
    }
    while (i < raw_f32_bytes.len) : (i += 4) {
        if ((raw_f32_bytes[i] | raw_f32_bytes[i + 1]) != 0) return false;
    }
    return true;
}

/// Losslessly packs little-endian zero-padded BF16-in-FP32 bytes into little-endian `u16` BF16 bytes.
/// Fails closed with `error.LossyBf16Conversion` if any element has non-zero lower 16 bits.
pub fn packF32BytesToBf16Lossless(src_f32_bytes: []const u8, dst_bf16_bytes: []u8) WeightsError!void {
    if (src_f32_bytes.len % @sizeOf(f32) != 0) return error.ElementCountMismatch;
    if (dst_bf16_bytes.len != src_f32_bytes.len / 2) return error.ElementCountMismatch;
    var si: usize = 0;
    var di: usize = 0;
    while (si < src_f32_bytes.len) : ({
        si += 4;
        di += 2;
    }) {
        if ((src_f32_bytes[si] | src_f32_bytes[si + 1]) != 0) return error.LossyBf16Conversion;
        dst_bf16_bytes[di] = src_f32_bytes[si + 2];
        dst_bf16_bytes[di + 1] = src_f32_bytes[si + 3];
    }
}

/// Returns true iff every FP32 element in `values` has zero lower 16 bits (`(bits & 0xFFFF) == 0`),
/// guaranteeing a 0-ULP lossless BF16 round-trip.
pub fn isZeroPaddedBf16(values: []const f32) bool {
    for (values) |v| {
        const bits: u32 = @bitCast(v);
        if ((bits & 0x0000_FFFF) != 0) return false;
    }
    return true;
}

/// Losslessly packs zero-padded BF16-in-FP32 values into `u16` BF16 bits.
/// Fails closed with `error.LossyBf16Conversion` if any element has a non-zero lower 16-bit mantissa.
pub fn packF32ToBf16Lossless(src: []const f32, dst: []u16) WeightsError!void {
    if (dst.len != src.len) return error.ElementCountMismatch;
    for (src, dst) |v, *out| {
        const bits: u32 = @bitCast(v);
        if ((bits & 0x0000_FFFF) != 0) return error.LossyBf16Conversion;
        out.* = @truncate(bits >> 16);
    }
}

/// Exact 0-ULP unpack from BF16 `u16` bits to IEEE-754 `f32` (`@bitCast(u32(h) << 16)`).
pub fn unpackBf16ToF32Exact(src: []const u16, dst: []f32) WeightsError!void {
    if (dst.len != src.len) return error.ElementCountMismatch;
    for (src, dst) |h, *out| {
        out.* = @bitCast(@as(u32, h) << 16);
    }
}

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

pub const MetalWeightsReloadReport = struct {
    already_resident: bool = false,
    tensor_bytes_reloaded: u64 = 0,
    fp32_reference_bytes_reloaded: u64 = 0,
    logical_bytes_reloaded: u64 = 0,
    allocated_bytes_reloaded: u64 = 0,
    tracked_allocated_before: u64 = 0,
    tracked_allocated_after: u64 = 0,
    driver_allocated_before: u64 = 0,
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
    /// Optional backing buffer for layers aliased into `core_decode_buf` (used when `buffer` is `lower_encoder_buf`).
    core_buffer: ?*const Buffer = null,
    precision: WeightPrecision,
    has_hint8: bool = false,
    layers: []const LayerOffsets,
    final_norm_offset: u64,

    inline fn layerBuffer(self: MetalStackSlices, off: LayerOffsets) *const Buffer {
        return if (off.aliased_in_core) (self.core_buffer orelse self.buffer) else self.buffer;
    }

    pub fn layerBuffers(self: MetalStackSlices, layer_idx: usize) TransformerLayerBuffers {
        const off = self.layers[layer_idx];
        const buf = self.layerBuffer(off);
        std.debug.assert(self.precision == .f32 and !self.has_hint8 and off.layer_kind == .full_attention);
        return .{
            .attn_norm = BufferSlice.at(buf, off.attn_norm),
            .w_q = BufferSlice.at(buf, off.w_q.data),
            .w_k = BufferSlice.at(buf, off.w_k.data),
            .w_v = BufferSlice.at(buf, off.w_v.data),
            .w_o = BufferSlice.at(buf, off.w_o.data),
            .q_bias = if (off.q_bias) |o| BufferSlice.at(buf, o) else null,
            .k_bias = if (off.k_bias) |o| BufferSlice.at(buf, o) else null,
            .v_bias = if (off.v_bias) |o| BufferSlice.at(buf, o) else null,
            .q_norm = if (off.q_norm) |o| BufferSlice.at(buf, o) else null,
            .k_norm = if (off.k_norm) |o| BufferSlice.at(buf, o) else null,
            .ffn_norm = BufferSlice.at(buf, off.ffn_norm),
            .w_gate = BufferSlice.at(buf, off.w_gate.data),
            .w_up = BufferSlice.at(buf, off.w_up.data),
            .w_down = BufferSlice.at(buf, off.w_down.data),
        };
    }

    pub fn layerWeights(self: MetalStackSlices, layer_idx: usize) MetalTransformerLayerWeights {
        const off = self.layers[layer_idx];
        const buf = self.layerBuffer(off);
        const gdn_w: ?MetalGdnLayerWeights = if (off.gdn) |go| .{
            .attn_norm = BufferSlice.at(buf, off.attn_norm),
            .in_proj_qkv = go.in_proj_qkv.linearWeight(buf, self.precision),
            .in_proj_z = go.in_proj_z.linearWeight(buf, self.precision),
            .in_proj_b = go.in_proj_b.linearWeight(buf, self.precision),
            .in_proj_a = go.in_proj_a.linearWeight(buf, self.precision),
            .conv1d_weight = BufferSlice.at(buf, go.conv1d_weight),
            .a_log = BufferSlice.at(buf, go.a_log),
            .dt_bias = BufferSlice.at(buf, go.dt_bias),
            .norm_weight = BufferSlice.at(buf, go.norm_weight),
            .out_proj = go.out_proj.linearWeight(buf, self.precision),
        } else null;
        return .{
            .layer_kind = off.layer_kind,
            .attn_norm = BufferSlice.at(buf, off.attn_norm),
            .w_q = off.w_q.linearWeight(buf, self.precision),
            .w_k = off.w_k.linearWeight(buf, self.precision),
            .w_v = off.w_v.linearWeight(buf, self.precision),
            .w_o = off.w_o.linearWeight(buf, self.precision),
            .q_bias = if (off.q_bias) |o| BufferSlice.at(buf, o) else null,
            .k_bias = if (off.k_bias) |o| BufferSlice.at(buf, o) else null,
            .v_bias = if (off.v_bias) |o| BufferSlice.at(buf, o) else null,
            .q_norm = if (off.q_norm) |o| BufferSlice.at(buf, o) else null,
            .k_norm = if (off.k_norm) |o| BufferSlice.at(buf, o) else null,
            .gdn = gdn_w,
            .ffn_norm = BufferSlice.at(buf, off.ffn_norm),
            .w_gate = off.w_gate.linearWeight(buf, self.precision),
            .w_up = off.w_up.linearWeight(buf, self.precision),
            .w_down = off.w_down.linearWeight(buf, self.precision),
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
    /// True iff all offsets in this layer alias a canonical `dec[1]` layer in `core_decode_buf`.
    aliased_in_core: bool = false,
    /// Canonical `dec[1]` layer index aliased by this layer (`null` when uniquely backed).
    aliased_dec0_layer: ?usize = null,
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

    fn hasHint8(self: LayerOffsets) bool {
        if (self.gdn) |go| {
            return go.in_proj_qkv.is_hint8 or go.in_proj_z.is_hint8 or go.in_proj_b.is_hint8 or
                go.in_proj_a.is_hint8 or go.out_proj.is_hint8 or
                self.w_gate.is_hint8 or self.w_up.is_hint8 or self.w_down.is_hint8;
        }
        return self.w_q.is_hint8 or self.w_k.is_hint8 or self.w_v.is_hint8 or self.w_o.is_hint8 or
            self.w_gate.is_hint8 or self.w_up.is_hint8 or self.w_down.is_hint8;
    }
};

pub const StackOffsets = struct {
    layers: []LayerOffsets,
    final_norm: u64,
    has_hint8: bool = false,

    pub fn deinit(self: *StackOffsets, allocator: std.mem.Allocator) void {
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

    fn reserveBf16(self: *GroupBuilder, elems: usize) WeightsError!u64 {
        const fp32_bytes = try checkedBytes(elems);
        const bf16_bytes = try checkedTypedBytes(elems, @sizeOf(u16));
        const aligned = try self.reserveRaw(bf16_bytes);
        self.tensor_bytes += bf16_bytes;
        self.fp32_reference_bytes += fp32_bytes;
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
        var dummy_metrics: LayerReserveMetrics = .{};
        return self.reserveStackForReaderWithDedup(allocator, cfg, n_layers, gdn_mask, reader, l1, role, null, null, &dummy_metrics);
    }

    fn reserveStackForReaderWithDedup(
        self: *GroupBuilder,
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        n_layers: usize,
        gdn_mask: u64,
        reader: *const model.CheckpointReader,
        l1: usize,
        comptime role: []const u8,
        dedup_catalog: ?*Dec0ReaderCatalog,
        per_layer_bytes_out: ?[]LayerByteCost,
        metrics_out: *LayerReserveMetrics,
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

            if (dedup_catalog) |cat| {
                if (try cat.findExactMatch(reader, cfg, self.precision, l1, role, i, is_gdn)) |matched_dec0_idx| {
                    const matched = cat.entries[matched_dec0_idx];
                    var aliased = matched.offsets;
                    aliased.aliased_in_core = true;
                    aliased.aliased_dec0_layer = matched_dec0_idx;
                    if (aliased.hasHint8()) {
                        stack_has_hint8 = true;
                    }
                    layer.* = aliased;
                    metrics_out.aliased_tensor_bytes += matched.byte_cost.tensor_bytes;
                    metrics_out.aliased_fp32_reference_bytes += matched.byte_cost.fp32_reference_bytes;
                    metrics_out.aliased_layer_count += 1;
                    if (per_layer_bytes_out) |out| {
                        out[i] = matched.byte_cost;
                    }
                    continue;
                }
            }

            const tensor_bytes_before = self.tensor_bytes;
            const fp32_bytes_before = self.fp32_reference_bytes;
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
            if (per_layer_bytes_out) |out| {
                out[i] = .{
                    .tensor_bytes = self.tensor_bytes - tensor_bytes_before,
                    .fp32_reference_bytes = self.fp32_reference_bytes - fp32_bytes_before,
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
        var dummy_metrics: LayerReserveMetrics = .{};
        return self.reserveStackWithDedup(allocator, cfg, n_layers, gdn_mask, null, null, null, &dummy_metrics);
    }

    fn reserveStackWithDedup(
        self: *GroupBuilder,
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        n_layers: usize,
        gdn_mask: u64,
        src_stack: ?*const photon.TransformerStackWeights,
        dedup_catalog: ?*Dec0HostCatalog,
        per_layer_bytes_out: ?[]LayerByteCost,
        metrics_out: *LayerReserveMetrics,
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

        for (layers, 0..) |*layer, i| {
            const is_gdn = cfg.has_gdn_layers and i < 64 and ((gdn_mask & (@as(u64, 1) << @intCast(i))) != 0);

            if (dedup_catalog) |cat| {
                if (src_stack) |stack| {
                    if (cat.findExactMatch(cfg, self.precision, &stack.layers[i], is_gdn)) |matched_dec0_idx| {
                        const matched = cat.entries[matched_dec0_idx];
                        var aliased = matched.offsets;
                        aliased.aliased_in_core = true;
                        aliased.aliased_dec0_layer = matched_dec0_idx;
                        layer.* = aliased;
                        metrics_out.aliased_tensor_bytes += matched.byte_cost.tensor_bytes;
                        metrics_out.aliased_fp32_reference_bytes += matched.byte_cost.fp32_reference_bytes;
                        metrics_out.aliased_layer_count += 1;
                        if (per_layer_bytes_out) |out| {
                            out[i] = matched.byte_cost;
                        }
                        continue;
                    }
                }
            }

            const tensor_bytes_before = self.tensor_bytes;
            const fp32_bytes_before = self.fp32_reference_bytes;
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
            if (per_layer_bytes_out) |out| {
                out[i] = .{
                    .tensor_bytes = self.tensor_bytes - tensor_bytes_before,
                    .fp32_reference_bytes = self.fp32_reference_bytes - fp32_bytes_before,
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

const LayerDigest = [32]u8;
const MAX_LAYER_TENSORS: usize = 14;

const LayerByteCost = struct {
    tensor_bytes: u64 = 0,
    fp32_reference_bytes: u64 = 0,
};

const LayerReserveMetrics = struct {
    aliased_tensor_bytes: u64 = 0,
    aliased_fp32_reference_bytes: u64 = 0,
    aliased_layer_count: usize = 0,
};

const ReaderTensorSpec = struct {
    slot: u8,
    suffix: []const u8,
    is_linear: bool,
};

fn hashU64(h: *std.crypto.hash.sha2.Sha256, v: u64) void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, v, .little);
    h.update(&buf);
}

fn hashLayerHeader(
    h: *std.crypto.hash.sha2.Sha256,
    cfg: *const PhotonConfig,
    precision: WeightPrecision,
    is_gdn: bool,
) void {
    h.update(&.{
        @as(u8, if (is_gdn) 1 else 0),
        @as(u8, if (cfg.has_qkv_bias) 1 else 0),
        @as(u8, if (cfg.has_qk_norm) 1 else 0),
        @intFromEnum(precision),
    });
}

fn buildReaderLayerSpecs(cfg: *const PhotonConfig, is_gdn: bool, out: *[MAX_LAYER_TENSORS]ReaderTensorSpec) []const ReaderTensorSpec {
    var n: usize = 0;
    out[n] = .{ .slot = 0, .suffix = "attn_norm.weight", .is_linear = false };
    n += 1;
    if (is_gdn) {
        out[n] = .{ .slot = 1, .suffix = "gdn.in_proj_qkv", .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 2, .suffix = "gdn.in_proj_z", .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 3, .suffix = "gdn.in_proj_b", .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 4, .suffix = "gdn.in_proj_a", .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 5, .suffix = "gdn.conv1d.weight", .is_linear = false };
        n += 1;
        out[n] = .{ .slot = 6, .suffix = "gdn.a_log", .is_linear = false };
        n += 1;
        out[n] = .{ .slot = 7, .suffix = "gdn.dt_bias", .is_linear = false };
        n += 1;
        out[n] = .{ .slot = 8, .suffix = "gdn.norm.weight", .is_linear = false };
        n += 1;
        out[n] = .{ .slot = 9, .suffix = "gdn.out_proj", .is_linear = true };
        n += 1;
    } else {
        out[n] = .{ .slot = 1, .suffix = "attn.w_q", .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 2, .suffix = "attn.w_k", .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 3, .suffix = "attn.w_v", .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 4, .suffix = "attn.w_o", .is_linear = true };
        n += 1;
        if (cfg.has_qkv_bias) {
            out[n] = .{ .slot = 5, .suffix = "attn.q_bias", .is_linear = false };
            n += 1;
            out[n] = .{ .slot = 6, .suffix = "attn.k_bias", .is_linear = false };
            n += 1;
            out[n] = .{ .slot = 7, .suffix = "attn.v_bias", .is_linear = false };
            n += 1;
        }
        if (cfg.has_qk_norm) {
            out[n] = .{ .slot = 8, .suffix = "attn.q_norm", .is_linear = false };
            n += 1;
            out[n] = .{ .slot = 9, .suffix = "attn.k_norm", .is_linear = false };
            n += 1;
        }
    }
    out[n] = .{ .slot = 10, .suffix = "ffn_norm.weight", .is_linear = false };
    n += 1;
    out[n] = .{ .slot = 11, .suffix = "ffn.w_gate", .is_linear = true };
    n += 1;
    out[n] = .{ .slot = 12, .suffix = "ffn.w_up", .is_linear = true };
    n += 1;
    out[n] = .{ .slot = 13, .suffix = "ffn.w_down", .is_linear = true };
    n += 1;
    return out[0..n];
}

fn readerEffectiveQuantMeta(dtype: core.DType, is_linear: bool, precision: WeightPrecision) struct { qmode: u8, seed: u32 } {
    if (!is_linear) return .{ .qmode = 0, .seed = 0 };
    return switch (dtype) {
        .hint8_b256 => .{ .qmode = 2, .seed = core.quant.HINT8_DEFAULT_SEED },
        .hint8_pc => .{ .qmode = 3, .seed = core.quant.HINT8_DEFAULT_SEED },
        else => .{ .qmode = if (precision.isQuantizedI8()) 1 else 0, .seed = 0 },
    };
}

fn hashReaderTensor(
    h: *std.crypto.hash.sha2.Sha256,
    reader: *const model.CheckpointReader,
    l1: usize,
    role: []const u8,
    layer_idx: usize,
    spec: ReaderTensorSpec,
    precision: WeightPrecision,
) WeightsError!void {
    var name_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
    const name = std.fmt.bufPrint(&name_buf, "level.{d}.{s}.layers.{d}.{s}", .{ l1, role, layer_idx, spec.suffix }) catch return error.InvalidTensorName;
    const entry = reader.findEntry(name) orelse return error.MissingTensor;
    const bytes = try reader.tensorBytes(name);
    const qm = readerEffectiveQuantMeta(entry.dtype, spec.is_linear, precision);

    h.update(&.{ spec.slot, @intFromEnum(entry.dtype), qm.qmode, @as(u8, @intCast(entry.shape.rank)) });
    hashU64(h, qm.seed);
    for (entry.shape.dims[0..entry.shape.rank]) |dim| {
        hashU64(h, dim);
    }
    hashU64(h, entry.byte_size);
    hashU64(h, bytes.len);
    h.update(bytes);
}

fn computeReaderQuickTag(
    reader: *const model.CheckpointReader,
    cfg: *const PhotonConfig,
    precision: WeightPrecision,
    l1: usize,
    role: []const u8,
    layer_idx: usize,
    is_gdn: bool,
) WeightsError!LayerDigest {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    hashLayerHeader(&h, cfg, precision, is_gdn);
    try hashReaderTensor(&h, reader, l1, role, layer_idx, .{ .slot = 0, .suffix = "attn_norm.weight", .is_linear = false }, precision);
    var digest: LayerDigest = undefined;
    h.final(&digest);
    return digest;
}

fn computeReaderFullDigest(
    reader: *const model.CheckpointReader,
    cfg: *const PhotonConfig,
    precision: WeightPrecision,
    l1: usize,
    role: []const u8,
    layer_idx: usize,
    is_gdn: bool,
) WeightsError!LayerDigest {
    var spec_buf: [MAX_LAYER_TENSORS]ReaderTensorSpec = undefined;
    const specs = buildReaderLayerSpecs(cfg, is_gdn, &spec_buf);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    hashLayerHeader(&h, cfg, precision, is_gdn);
    for (specs) |spec| {
        try hashReaderTensor(&h, reader, l1, role, layer_idx, spec, precision);
    }
    var digest: LayerDigest = undefined;
    h.final(&digest);
    return digest;
}

fn readerLayersExactEqual(
    reader: *const model.CheckpointReader,
    cfg: *const PhotonConfig,
    precision: WeightPrecision,
    dec0_layer_idx: usize,
    cand_l1: usize,
    cand_role: []const u8,
    cand_layer_idx: usize,
    is_gdn: bool,
) WeightsError!bool {
    var spec_buf: [MAX_LAYER_TENSORS]ReaderTensorSpec = undefined;
    const specs = buildReaderLayerSpecs(cfg, is_gdn, &spec_buf);

    for (specs) |spec| {
        var name_a_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
        var name_b_buf: [model.MAX_TENSOR_NAME_LEN]u8 = undefined;
        const name_a = std.fmt.bufPrint(&name_a_buf, "level.1.decoder.layers.{d}.{s}", .{ dec0_layer_idx, spec.suffix }) catch return error.InvalidTensorName;
        const name_b = std.fmt.bufPrint(&name_b_buf, "level.{d}.{s}.layers.{d}.{s}", .{ cand_l1, cand_role, cand_layer_idx, spec.suffix }) catch return error.InvalidTensorName;

        const e_a = reader.findEntry(name_a) orelse return error.MissingTensor;
        const e_b = reader.findEntry(name_b) orelse return error.MissingTensor;
        if (e_a.dtype != e_b.dtype) return false;
        if (!e_a.shape.eql(e_b.shape)) return false;
        if (e_a.byte_size != e_b.byte_size) return false;

        const qm_a = readerEffectiveQuantMeta(e_a.dtype, spec.is_linear, precision);
        const qm_b = readerEffectiveQuantMeta(e_b.dtype, spec.is_linear, precision);
        if (qm_a.qmode != qm_b.qmode or qm_a.seed != qm_b.seed) return false;

        const bytes_a = try reader.tensorBytes(name_a);
        const bytes_b = try reader.tensorBytes(name_b);
        if (bytes_a.len != bytes_b.len) return false;
        if (!std.mem.eql(u8, bytes_a, bytes_b)) return false;
    }
    return true;
}

const Dec0ReaderEntry = struct {
    dec0_layer_idx: usize,
    is_gdn: bool,
    quick_tag: LayerDigest,
    full_digest: ?LayerDigest = null,
    offsets: LayerOffsets,
    byte_cost: LayerByteCost,
};

const Dec0ReaderCatalog = struct {
    allocator: std.mem.Allocator,
    entries: []Dec0ReaderEntry,

    fn init(
        allocator: std.mem.Allocator,
        reader: *const model.CheckpointReader,
        cfg: *const PhotonConfig,
        precision: WeightPrecision,
        dec0_offsets: *const StackOffsets,
        dec0_costs: []const LayerByteCost,
    ) WeightsError!Dec0ReaderCatalog {
        const entries = try allocator.alloc(Dec0ReaderEntry, dec0_offsets.layers.len);
        errdefer allocator.free(entries);

        for (dec0_offsets.layers, dec0_costs, 0..) |lo, cost, i| {
            const is_gdn = lo.layer_kind == .linear_attention;
            entries[i] = .{
                .dec0_layer_idx = i,
                .is_gdn = is_gdn,
                .quick_tag = try computeReaderQuickTag(reader, cfg, precision, 1, "decoder", i, is_gdn),
                .full_digest = null,
                .offsets = lo,
                .byte_cost = cost,
            };
        }
        return .{ .allocator = allocator, .entries = entries };
    }

    fn deinit(self: *Dec0ReaderCatalog) void {
        self.allocator.free(self.entries);
    }

    fn findExactMatch(
        self: *Dec0ReaderCatalog,
        reader: *const model.CheckpointReader,
        cfg: *const PhotonConfig,
        precision: WeightPrecision,
        cand_l1: usize,
        cand_role: []const u8,
        cand_layer_idx: usize,
        is_gdn: bool,
    ) WeightsError!?usize {
        const cand_quick = try computeReaderQuickTag(reader, cfg, precision, cand_l1, cand_role, cand_layer_idx, is_gdn);
        var cand_full: ?LayerDigest = null;

        for (self.entries, 0..) |*entry, idx| {
            if (entry.is_gdn != is_gdn) continue;
            if (!std.mem.eql(u8, &entry.quick_tag, &cand_quick)) continue;

            if (entry.full_digest == null) {
                entry.full_digest = try computeReaderFullDigest(reader, cfg, precision, 1, "decoder", entry.dec0_layer_idx, is_gdn);
            }
            if (cand_full == null) {
                cand_full = try computeReaderFullDigest(reader, cfg, precision, cand_l1, cand_role, cand_layer_idx, is_gdn);
            }
            if (!std.mem.eql(u8, &entry.full_digest.?, &cand_full.?)) continue;

            if (try readerLayersExactEqual(reader, cfg, precision, entry.dec0_layer_idx, cand_l1, cand_role, cand_layer_idx, is_gdn)) {
                return idx;
            }
        }
        return null;
    }
};

const HostTensorSlot = struct {
    slot: u8,
    tensor: *const core.HostTensor,
    is_linear: bool,
};

fn buildHostLayerSlots(
    cfg: *const PhotonConfig,
    layer: *const photon.TransformerLayerWeights,
    is_gdn: bool,
    out: *[MAX_LAYER_TENSORS]HostTensorSlot,
) []const HostTensorSlot {
    var n: usize = 0;
    out[n] = .{ .slot = 0, .tensor = &layer.attn_norm, .is_linear = false };
    n += 1;
    if (is_gdn) {
        const gdn = &layer.gdn.?;
        out[n] = .{ .slot = 1, .tensor = &gdn.in_proj_qkv, .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 2, .tensor = &gdn.in_proj_z, .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 3, .tensor = &gdn.in_proj_b, .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 4, .tensor = &gdn.in_proj_a, .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 5, .tensor = &gdn.conv1d_weight, .is_linear = false };
        n += 1;
        out[n] = .{ .slot = 6, .tensor = &gdn.a_log, .is_linear = false };
        n += 1;
        out[n] = .{ .slot = 7, .tensor = &gdn.dt_bias, .is_linear = false };
        n += 1;
        out[n] = .{ .slot = 8, .tensor = &gdn.norm_weight, .is_linear = false };
        n += 1;
        out[n] = .{ .slot = 9, .tensor = &gdn.out_proj, .is_linear = true };
        n += 1;
    } else {
        out[n] = .{ .slot = 1, .tensor = &layer.w_q, .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 2, .tensor = &layer.w_k, .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 3, .tensor = &layer.w_v, .is_linear = true };
        n += 1;
        out[n] = .{ .slot = 4, .tensor = &layer.w_o, .is_linear = true };
        n += 1;
        if (cfg.has_qkv_bias) {
            out[n] = .{ .slot = 5, .tensor = &layer.q_bias.?, .is_linear = false };
            n += 1;
            out[n] = .{ .slot = 6, .tensor = &layer.k_bias.?, .is_linear = false };
            n += 1;
            out[n] = .{ .slot = 7, .tensor = &layer.v_bias.?, .is_linear = false };
            n += 1;
        }
        if (cfg.has_qk_norm) {
            out[n] = .{ .slot = 8, .tensor = &layer.q_norm.?, .is_linear = false };
            n += 1;
            out[n] = .{ .slot = 9, .tensor = &layer.k_norm.?, .is_linear = false };
            n += 1;
        }
    }
    out[n] = .{ .slot = 10, .tensor = &layer.ffn_norm, .is_linear = false };
    n += 1;
    out[n] = .{ .slot = 11, .tensor = &layer.w_gate, .is_linear = true };
    n += 1;
    out[n] = .{ .slot = 12, .tensor = &layer.w_up, .is_linear = true };
    n += 1;
    out[n] = .{ .slot = 13, .tensor = &layer.w_down, .is_linear = true };
    n += 1;
    return out[0..n];
}

fn hashHostTensorSlot(
    h: *std.crypto.hash.sha2.Sha256,
    slot: HostTensorSlot,
    precision: WeightPrecision,
) void {
    const t = slot.tensor;
    const bytes = t.rawBytesConst();
    const qm = readerEffectiveQuantMeta(t.desc.dtype, slot.is_linear, precision);
    h.update(&.{ slot.slot, @intFromEnum(t.desc.dtype), qm.qmode, @as(u8, @intCast(t.desc.shape.rank)) });
    hashU64(h, qm.seed);
    for (t.desc.shape.dims[0..t.desc.shape.rank]) |dim| {
        hashU64(h, dim);
    }
    hashU64(h, bytes.len);
    h.update(bytes);
}

fn computeHostQuickTag(
    cfg: *const PhotonConfig,
    precision: WeightPrecision,
    layer: *const photon.TransformerLayerWeights,
    is_gdn: bool,
) LayerDigest {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    hashLayerHeader(&h, cfg, precision, is_gdn);
    hashHostTensorSlot(&h, .{ .slot = 0, .tensor = &layer.attn_norm, .is_linear = false }, precision);
    var digest: LayerDigest = undefined;
    h.final(&digest);
    return digest;
}

fn computeHostFullDigest(
    cfg: *const PhotonConfig,
    precision: WeightPrecision,
    layer: *const photon.TransformerLayerWeights,
    is_gdn: bool,
) LayerDigest {
    var slot_buf: [MAX_LAYER_TENSORS]HostTensorSlot = undefined;
    const slots = buildHostLayerSlots(cfg, layer, is_gdn, &slot_buf);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    hashLayerHeader(&h, cfg, precision, is_gdn);
    for (slots) |slot| {
        hashHostTensorSlot(&h, slot, precision);
    }
    var digest: LayerDigest = undefined;
    h.final(&digest);
    return digest;
}

fn hostLayersExactEqual(
    cfg: *const PhotonConfig,
    a: *const photon.TransformerLayerWeights,
    b: *const photon.TransformerLayerWeights,
    is_gdn: bool,
) bool {
    var slots_a_buf: [MAX_LAYER_TENSORS]HostTensorSlot = undefined;
    var slots_b_buf: [MAX_LAYER_TENSORS]HostTensorSlot = undefined;
    const slots_a = buildHostLayerSlots(cfg, a, is_gdn, &slots_a_buf);
    const slots_b = buildHostLayerSlots(cfg, b, is_gdn, &slots_b_buf);
    if (slots_a.len != slots_b.len) return false;
    for (slots_a, slots_b) |sa, sb| {
        if (sa.slot != sb.slot or sa.is_linear != sb.is_linear) return false;
        if (sa.tensor.desc.dtype != sb.tensor.desc.dtype) return false;
        if (!sa.tensor.desc.shape.eql(sb.tensor.desc.shape)) return false;
        const ba = sa.tensor.rawBytesConst();
        const bb = sb.tensor.rawBytesConst();
        if (ba.len != bb.len or !std.mem.eql(u8, ba, bb)) return false;
    }
    return true;
}

const Dec0HostEntry = struct {
    layer: *const photon.TransformerLayerWeights,
    is_gdn: bool,
    quick_tag: LayerDigest,
    full_digest: ?LayerDigest = null,
    offsets: LayerOffsets,
    byte_cost: LayerByteCost,
};

const Dec0HostCatalog = struct {
    allocator: std.mem.Allocator,
    entries: []Dec0HostEntry,

    fn init(
        allocator: std.mem.Allocator,
        cfg: *const PhotonConfig,
        precision: WeightPrecision,
        dec0_stack: *const photon.TransformerStackWeights,
        dec0_offsets: *const StackOffsets,
        dec0_costs: []const LayerByteCost,
    ) WeightsError!Dec0HostCatalog {
        const entries = try allocator.alloc(Dec0HostEntry, dec0_offsets.layers.len);
        errdefer allocator.free(entries);

        for (dec0_stack.layers, dec0_offsets.layers, dec0_costs, 0..) |*layer, lo, cost, i| {
            const is_gdn = lo.layer_kind == .linear_attention;
            entries[i] = .{
                .layer = layer,
                .is_gdn = is_gdn,
                .quick_tag = computeHostQuickTag(cfg, precision, layer, is_gdn),
                .full_digest = null,
                .offsets = lo,
                .byte_cost = cost,
            };
        }
        return .{ .allocator = allocator, .entries = entries };
    }

    fn deinit(self: *Dec0HostCatalog) void {
        self.allocator.free(self.entries);
    }

    fn findExactMatch(
        self: *Dec0HostCatalog,
        cfg: *const PhotonConfig,
        precision: WeightPrecision,
        cand_layer: *const photon.TransformerLayerWeights,
        is_gdn: bool,
    ) ?usize {
        const cand_quick = computeHostQuickTag(cfg, precision, cand_layer, is_gdn);
        var cand_full: ?LayerDigest = null;

        for (self.entries, 0..) |*entry, idx| {
            if (entry.is_gdn != is_gdn) continue;
            if (!std.mem.eql(u8, &entry.quick_tag, &cand_quick)) continue;

            if (entry.full_digest == null) {
                entry.full_digest = computeHostFullDigest(cfg, precision, entry.layer, is_gdn);
            }
            if (cand_full == null) {
                cand_full = computeHostFullDigest(cfg, precision, cand_layer, is_gdn);
            }
            if (!std.mem.eql(u8, &entry.full_digest.?, &cand_full.?)) continue;

            if (hostLayersExactEqual(cfg, entry.layer, cand_layer, is_gdn)) {
                return idx;
            }
        }
        return null;
    }
};

fn writeHostTensorAt(dst_bytes: []u8, offset: u64, tensor: *const core.HostTensor) WeightsError!void {
    const src = tensor.rawBytesConst();
    const off: usize = @intCast(offset);
    if (off + src.len > dst_bytes.len) return error.BufferTooSmall;
    @memcpy(dst_bytes[off .. off + src.len], src);
}

fn writeHostTensorBf16LosslessAt(dst_bytes: []u8, offset: u64, tensor: *const core.HostTensor) WeightsError!void {
    if (tensor.desc.dtype != .f32) return error.TensorDTypeMismatch;
    const src = tensor.rawBytesConst();
    if (src.len % @sizeOf(f32) != 0) return error.ElementCountMismatch;
    const bf16_len = src.len / 2;
    const off: usize = @intCast(offset);
    if (off + bf16_len > dst_bytes.len) return error.BufferTooSmall;
    try packF32BytesToBf16Lossless(src, dst_bytes[off .. off + bf16_len]);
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
        if (lo.aliased_in_core) continue;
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

fn writeReaderTensorBf16LosslessAt(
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
    if (src.len % @sizeOf(f32) != 0) return error.ElementCountMismatch;
    const bf16_len = src.len / 2;
    const off: usize = @intCast(offset);
    if (off + bf16_len > dst_bytes.len) return error.BufferTooSmall;
    try packF32BytesToBf16Lossless(src, dst_bytes[off .. off + bf16_len]);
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
        if (lo.aliased_in_core) continue;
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
    /// Exact logical LM weight bytes across currently live groups (before deduplication).
    /// At load time: `logical_weight_bytes == unique_weight_bytes + aliased_bytes_saved`.
    logical_weight_bytes: u64,
    /// Exact uniquely backed LM weight bytes across currently live groups (`lower_encoder_unique_bytes + core_decode_unique_bytes`).
    unique_weight_bytes: u64,
    /// Exact tensor bytes avoided at load time via verified bit-exact layer aliasing against `dec[1]`.
    aliased_bytes_saved: u64,
    /// Count of layers in `enc[1..L]` and `dec[2..L]` aliased to `dec[1]` at load time.
    aliased_layer_count: usize,
    /// Exact uniquely backed tensor bytes currently live in `lower_encoder_group` (`0` after `releaseLowerEncoders`).
    lower_encoder_unique_bytes: u64,
    /// Exact uniquely backed tensor bytes currently live in `core_decode_group`.
    core_decode_unique_bytes: u64,
    /// Aliased tensor bytes saved from `lower_encoder_group` at load time.
    lower_encoder_aliased_bytes: u64,
    /// Aliased tensor bytes saved from `core_decode_group` (`enc[L]` + `dec[2..L]`) at load time.
    core_decode_aliased_bytes: u64,
    /// True iff `dec_embed.weight` is FP32 with all lower 16 mantissa bits zero (0-ULP lossless BF16 eligible).
    dec_embed_bf16_lossless_eligible: bool,
    /// True iff `dec_embed.weight` is stored as packed `u16` BF16 inside `core_decode_buf`.
    dec_embed_is_bf16: bool,
    /// Exact bytes saved in `core_decode_buf` by lossless `u16` BF16 `dec_embed` packing (`0` when FP32).
    bf16_embed_bytes_saved: usize,
    linear_fp32_bytes: u64,
    linear_quantized_bytes: u64,
    quantized_matrix_count: usize,
    tracked_allocated_bytes_delta: u64,
    driver_allocated_bytes_delta: u64,
    lower_encoder_bytes_released: u64,
    lower_encoder_tensor_bytes_released: u64,
    lower_encoder_logical_buf_bytes: u64 = 0,
    lower_encoder_initial_tensor_bytes: u64 = 0,
    lower_encoder_initial_fp32_reference_bytes: u64 = 0,
    lower_encoders_released: bool,

    pub const LayoutPlan = struct {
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
        lower_aliased_tensor_bytes: u64,
        core_aliased_tensor_bytes: u64,
        aliased_fp32_reference_bytes: u64,
        aliased_layer_count: usize,
        dec_embed_bf16_lossless_eligible: bool,
        dec_embed_is_bf16: bool,
        bf16_embed_bytes_saved: usize,

        pub fn initWithOptions(
            allocator: std.mem.Allocator,
            cfg: *const PhotonConfig,
            precision: WeightPrecision,
            src: ?*const PhotonWeights,
            dedup_identical_layers: bool,
        ) WeightsError!LayoutPlan {
            return initWithLayoutOptions(allocator, cfg, precision, src, .{
                .dedup_identical_layers = dedup_identical_layers,
                .pack_lossless_bf16_embed = true,
            });
        }

        pub fn initWithLayoutOptions(
            allocator: std.mem.Allocator,
            cfg: *const PhotonConfig,
            precision: WeightPrecision,
            src: ?*const PhotonWeights,
            layout_opts: LayoutOptions,
        ) WeightsError!LayoutPlan {
            const dedup_identical_layers = layout_opts.dedup_identical_layers;
            const num_levels = cfg.num_levels;
            const top_lvl = num_levels - 1;

            var lower = GroupBuilder.init(precision);
            var core_b = GroupBuilder.init(precision);

            const decoders = try allocator.alloc(StackOffsets, num_levels);
            var dec_init: usize = 0;
            errdefer {
                for (decoders[0..dec_init]) |*s| s.deinit(allocator);
                allocator.free(decoders);
            }

            // Reserve dec[1] (`decoders[0]`) first in `core_b` so all aliased layers in
            // `enc[1..L]` and `dec[2..L]` can zero-copy reference its finalized offsets in `core_decode_buf`.
            const dec0_n_layers = cfg.decLayersAt(0);
            const dec0_costs = try allocator.alloc(LayerByteCost, dec0_n_layers);
            defer allocator.free(dec0_costs);
            var dec0_metrics: LayerReserveMetrics = .{};
            decoders[0] = try core_b.reserveStackWithDedup(
                allocator,
                cfg,
                dec0_n_layers,
                cfg.dec_gdn_mask[0],
                null,
                null,
                dec0_costs,
                &dec0_metrics,
            );
            dec_init = 1;

            var dec0_catalog: ?Dec0HostCatalog = if (dedup_identical_layers and src != null)
                try Dec0HostCatalog.init(allocator, cfg, precision, &src.?.levels[0].decoder, &decoders[0], dec0_costs)
            else
                null;
            defer if (dec0_catalog) |*cat| cat.deinit();
            const cat_ptr: ?*Dec0HostCatalog = if (dec0_catalog) |*cat| cat else null;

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

            var lower_metrics: LayerReserveMetrics = .{};
            for (0..top_lvl) |lvl| {
                lower_chunkers[lvl] = try lower.reserveChunker(cfg, lvl);
                lower_encoders[lvl] = try lower.reserveStackWithDedup(
                    allocator,
                    cfg,
                    cfg.encLayersAt(lvl),
                    cfg.enc_gdn_mask[lvl],
                    if (src) |w| &w.levels[lvl].encoder else null,
                    cat_ptr,
                    null,
                    &lower_metrics,
                );
                le_init += 1;
            }

            // Remaining core decode group: top chunker/encoder, all converters, decoders[1..L-1], dec_embed, lm_head, start_latent, indexer
            var core_metrics: LayerReserveMetrics = .{};
            const top_chunker_offset = try core_b.reserveChunker(cfg, top_lvl);
            var top_encoder_offset = try core_b.reserveStackWithDedup(
                allocator,
                cfg,
                cfg.encLayersAt(top_lvl),
                cfg.enc_gdn_mask[top_lvl],
                if (src) |w| &w.levels[top_lvl].encoder else null,
                cat_ptr,
                null,
                &core_metrics,
            );
            errdefer top_encoder_offset.deinit(allocator);

            const converters = try allocator.alloc(ConverterOffsets, num_levels);
            errdefer allocator.free(converters);

            for (0..num_levels) |lvl| {
                converters[lvl] = try core_b.reserveConverter(cfg, lvl);
                if (lvl > 0) {
                    decoders[lvl] = try core_b.reserveStackWithDedup(
                        allocator,
                        cfg,
                        cfg.decLayersAt(lvl),
                        cfg.dec_gdn_mask[lvl],
                        if (src) |w| &w.levels[lvl].decoder else null,
                        cat_ptr,
                        null,
                        &core_metrics,
                    );
                    dec_init += 1;
                }
            }

            const dec_embed_bf16_eligible = if (src) |w|
                w.dec_embed.desc.dtype == .f32 and isZeroPaddedBf16Bytes(w.dec_embed.rawBytesConst())
            else
                false;
            const dec_embed_is_bf16 = layout_opts.pack_lossless_bf16_embed and dec_embed_bf16_eligible;
            const dec_embed_elems = cfg.vocab_size * cfg.d0Dec();
            const dec_embed_offset = if (dec_embed_is_bf16)
                try core_b.reserveBf16(dec_embed_elems)
            else
                try core_b.reserveF32(dec_embed_elems);
            const bf16_embed_bytes_saved: usize = if (dec_embed_is_bf16)
                @intCast(try checkedTypedBytes(dec_embed_elems, @sizeOf(u16)))
            else
                0;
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
                .lower_aliased_tensor_bytes = lower_metrics.aliased_tensor_bytes,
                .core_aliased_tensor_bytes = core_metrics.aliased_tensor_bytes,
                .aliased_fp32_reference_bytes = lower_metrics.aliased_fp32_reference_bytes + core_metrics.aliased_fp32_reference_bytes,
                .aliased_layer_count = lower_metrics.aliased_layer_count + core_metrics.aliased_layer_count,
                .dec_embed_bf16_lossless_eligible = dec_embed_bf16_eligible,
                .dec_embed_is_bf16 = dec_embed_is_bf16,
                .bf16_embed_bytes_saved = bf16_embed_bytes_saved,
            };
        }

        pub fn initForReaderWithOptions(
            allocator: std.mem.Allocator,
            cfg: *const PhotonConfig,
            precision: WeightPrecision,
            reader: *const model.CheckpointReader,
            dedup_identical_layers: bool,
        ) WeightsError!LayoutPlan {
            return initForReaderWithLayoutOptions(allocator, cfg, precision, reader, .{
                .dedup_identical_layers = dedup_identical_layers,
                .pack_lossless_bf16_embed = true,
            });
        }

        pub fn initForReaderWithLayoutOptions(
            allocator: std.mem.Allocator,
            cfg: *const PhotonConfig,
            precision: WeightPrecision,
            reader: *const model.CheckpointReader,
            layout_opts: LayoutOptions,
        ) WeightsError!LayoutPlan {
            const dedup_identical_layers = layout_opts.dedup_identical_layers;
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

            const decoders = try allocator.alloc(StackOffsets, num_levels);
            var dec_init: usize = 0;
            errdefer {
                for (decoders[0..dec_init]) |*s| s.deinit(allocator);
                allocator.free(decoders);
            }

            // Reserve dec[1] (`decoders[0]`) first in `core_b` so all aliased layers in
            // `enc[1..L]` and `dec[2..L]` can zero-copy reference its finalized offsets in `core_decode_buf`.
            const dec0_n_layers = cfg.decLayersAt(0);
            const dec0_costs = try allocator.alloc(LayerByteCost, dec0_n_layers);
            defer allocator.free(dec0_costs);
            var dec0_metrics: LayerReserveMetrics = .{};
            decoders[0] = try core_b.reserveStackForReaderWithDedup(
                allocator,
                cfg,
                dec0_n_layers,
                cfg.dec_gdn_mask[0],
                reader,
                1,
                "decoder",
                null,
                dec0_costs,
                &dec0_metrics,
            );
            dec_init = 1;

            var dec0_catalog: ?Dec0ReaderCatalog = if (dedup_identical_layers)
                try Dec0ReaderCatalog.init(allocator, reader, cfg, precision, &decoders[0], dec0_costs)
            else
                null;
            defer if (dec0_catalog) |*cat| cat.deinit();
            const cat_ptr: ?*Dec0ReaderCatalog = if (dec0_catalog) |*cat| cat else null;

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

            var lower_metrics: LayerReserveMetrics = .{};
            for (0..top_lvl) |lvl| {
                lower_chunkers[lvl] = try lower.reserveChunkerForReader(cfg, lvl, reader);
                lower_encoders[lvl] = try lower.reserveStackForReaderWithDedup(
                    allocator,
                    cfg,
                    cfg.encLayersAt(lvl),
                    cfg.enc_gdn_mask[lvl],
                    reader,
                    lvl + 1,
                    "encoder",
                    cat_ptr,
                    null,
                    &lower_metrics,
                );
                le_init += 1;
            }

            // Remaining core decode group: top chunker/encoder, all converters, decoders[1..L-1], dec_embed, lm_head, start_latent, indexer
            var core_metrics: LayerReserveMetrics = .{};
            const top_chunker_offset = try core_b.reserveChunkerForReader(cfg, top_lvl, reader);
            var top_encoder_offset = try core_b.reserveStackForReaderWithDedup(
                allocator,
                cfg,
                cfg.encLayersAt(top_lvl),
                cfg.enc_gdn_mask[top_lvl],
                reader,
                top_lvl + 1,
                "encoder",
                cat_ptr,
                null,
                &core_metrics,
            );
            errdefer top_encoder_offset.deinit(allocator);

            const converters = try allocator.alloc(ConverterOffsets, num_levels);
            errdefer allocator.free(converters);

            for (0..num_levels) |lvl| {
                converters[lvl] = try core_b.reserveConverterForReader(cfg, lvl, reader);
                if (lvl > 0) {
                    decoders[lvl] = try core_b.reserveStackForReaderWithDedup(
                        allocator,
                        cfg,
                        cfg.decLayersAt(lvl),
                        cfg.dec_gdn_mask[lvl],
                        reader,
                        lvl + 1,
                        "decoder",
                        cat_ptr,
                        null,
                        &core_metrics,
                    );
                    dec_init += 1;
                }
            }

            const dec_embed_bf16_eligible = blk: {
                const entry = reader.findEntry("dec_embed.weight") orelse break :blk false;
                if (entry.dtype != .f32) break :blk false;
                const expected_shape = core.Shape.init(&.{ cfg.vocab_size, cfg.d0Dec() }) catch break :blk false;
                if (!entry.shape.eql(expected_shape)) break :blk false;
                const bytes = reader.tensorBytes("dec_embed.weight") catch break :blk false;
                break :blk isZeroPaddedBf16Bytes(bytes);
            };
            const dec_embed_is_bf16 = layout_opts.pack_lossless_bf16_embed and dec_embed_bf16_eligible;
            const dec_embed_elems = cfg.vocab_size * cfg.d0Dec();
            const dec_embed_offset = if (dec_embed_is_bf16)
                try core_b.reserveBf16(dec_embed_elems)
            else
                try core_b.reserveF32(dec_embed_elems);
            const bf16_embed_bytes_saved: usize = if (dec_embed_is_bf16)
                @intCast(try checkedTypedBytes(dec_embed_elems, @sizeOf(u16)))
            else
                0;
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
                .lower_aliased_tensor_bytes = lower_metrics.aliased_tensor_bytes,
                .core_aliased_tensor_bytes = core_metrics.aliased_tensor_bytes,
                .aliased_fp32_reference_bytes = lower_metrics.aliased_fp32_reference_bytes + core_metrics.aliased_fp32_reference_bytes,
                .aliased_layer_count = lower_metrics.aliased_layer_count + core_metrics.aliased_layer_count,
                .dec_embed_bf16_lossless_eligible = dec_embed_bf16_eligible,
                .dec_embed_is_bf16 = dec_embed_is_bf16,
                .bf16_embed_bytes_saved = bf16_embed_bytes_saved,
            };
        }

        pub fn lowerLogicalBufferBytes(self: *const LayoutPlan) usize {
            return self.lower_builder.totalLogicalBytes();
        }

        pub fn coreLogicalBufferBytes(self: *const LayoutPlan) usize {
            return self.core_builder.totalLogicalBytes();
        }

        pub fn aliasedBytesSaved(self: *const LayoutPlan) u64 {
            return self.lower_aliased_tensor_bytes + self.core_aliased_tensor_bytes;
        }

        pub fn lowerUniqueBytes(self: *const LayoutPlan) u64 {
            return self.lower_builder.tensor_bytes;
        }

        pub fn coreUniqueBytes(self: *const LayoutPlan, cfg: *const PhotonConfig) WeightsError!u64 {
            const start_latent_omit = if (cfg.start_latent_mode == .zeros) try checkedBytes(cfg.d_model) else 0;
            return self.core_builder.tensor_bytes - start_latent_omit;
        }

        pub fn uniqueWeightBytes(self: *const LayoutPlan, cfg: *const PhotonConfig) WeightsError!u64 {
            return self.lowerUniqueBytes() + try self.coreUniqueBytes(cfg);
        }

        pub fn logicalWeightBytes(self: *const LayoutPlan, cfg: *const PhotonConfig) WeightsError!u64 {
            return (try self.uniqueWeightBytes(cfg)) + self.aliasedBytesSaved();
        }

        pub fn packFromPhotonWeights(
            self: *const LayoutPlan,
            allocator: std.mem.Allocator,
            cfg: *const PhotonConfig,
            precision: WeightPrecision,
            src: *const PhotonWeights,
            lower_bytes: []u8,
            core_bytes: []u8,
        ) WeightsError!void {
            const num_levels = cfg.num_levels;
            const top_lvl = num_levels - 1;

            @memset(lower_bytes, 0);
            try writeHostTensorAt(lower_bytes, self.enc_embed_offset, &src.enc_embed);
            for (0..top_lvl) |lvl| {
                try writeChunkerFromPhoton(allocator, lower_bytes, self.lower_chunker_offsets[lvl], &src.levels[lvl].chunker, cfg, lvl, precision);
                try writeStackFromPhoton(allocator, lower_bytes, &self.lower_encoder_offsets[lvl], &src.levels[lvl].encoder, cfg, precision);
            }

            @memset(core_bytes, 0);
            try writeChunkerFromPhoton(allocator, core_bytes, self.top_chunker_offset, &src.levels[top_lvl].chunker, cfg, top_lvl, precision);
            try writeStackFromPhoton(allocator, core_bytes, &self.top_encoder_offset, &src.levels[top_lvl].encoder, cfg, precision);
            for (0..num_levels) |lvl| {
                const expanded = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
                try writeHostLinearAt(allocator, core_bytes, self.converter_offsets[lvl].weight, precision, &src.levels[lvl].converter.weight, expanded, cfg.d_model);
                try writeHostTensorAt(core_bytes, self.converter_offsets[lvl].bias, &src.levels[lvl].converter.bias);
                try writeStackFromPhoton(allocator, core_bytes, &self.decoder_offsets[lvl], &src.levels[lvl].decoder, cfg, precision);
            }
            if (self.dec_embed_is_bf16) {
                try writeHostTensorBf16LosslessAt(core_bytes, self.dec_embed_offset, &src.dec_embed);
            } else {
                try writeHostTensorAt(core_bytes, self.dec_embed_offset, &src.dec_embed);
            }
            try writeHostLinearAt(allocator, core_bytes, self.lm_head_offset, precision, &src.lm_head, cfg.vocab_size, cfg.d0Dec());
            if (src.start_latent) |*sl| {
                try writeHostTensorAt(core_bytes, self.start_latent_offset, sl);
            }
            try writeHostTensorAt(core_bytes, self.indexer_w_q_offset, &src.indexer_w_q);
            try writeHostTensorAt(core_bytes, self.indexer_w_k_offset, &src.indexer_w_k);
            try writeHostTensorAt(core_bytes, self.indexer_w_head_offset, &src.indexer_w_head);
        }

        pub fn packLowerFromCheckpointReader(
            self: *const LayoutPlan,
            allocator: std.mem.Allocator,
            cfg: *const PhotonConfig,
            precision: WeightPrecision,
            reader: *const model.CheckpointReader,
            lower_bytes: []u8,
        ) WeightsError!void {
            const top_lvl = cfg.num_levels - 1;
            @memset(lower_bytes, 0);
            try writeReaderTensorAt(lower_bytes, self.enc_embed_offset, reader, "enc_embed.weight", .{}, &.{ cfg.vocab_size, cfg.d_0_enc });
            for (0..top_lvl) |lvl| {
                try writeChunkerFromReader(allocator, lower_bytes, self.lower_chunker_offsets[lvl], reader, cfg, lvl, precision);
                try writeStackFromReader(allocator, lower_bytes, &self.lower_encoder_offsets[lvl], reader, cfg, lvl + 1, "encoder", precision);
            }
        }

        pub fn packCoreFromCheckpointReader(
            self: *const LayoutPlan,
            allocator: std.mem.Allocator,
            cfg: *const PhotonConfig,
            precision: WeightPrecision,
            reader: *const model.CheckpointReader,
            core_bytes: []u8,
        ) WeightsError!void {
            const num_levels = cfg.num_levels;
            const top_lvl = num_levels - 1;
            const d_model = cfg.d_model;
            const d_0_dec = cfg.d0Dec();

            @memset(core_bytes, 0);
            try writeChunkerFromReader(allocator, core_bytes, self.top_chunker_offset, reader, cfg, top_lvl, precision);
            try writeStackFromReader(allocator, core_bytes, &self.top_encoder_offset, reader, cfg, top_lvl + 1, "encoder", precision);
            for (0..num_levels) |lvl| {
                const l1 = lvl + 1;
                const expanded = cfg.prefix_lens[lvl] * cfg.decoderDimAt(lvl);
                try writeReaderLinearAt(allocator, core_bytes, self.converter_offsets[lvl].weight, precision, reader, "level.{d}.converter.weight", .{l1}, expanded, d_model);
                try writeReaderTensorAt(core_bytes, self.converter_offsets[lvl].bias, reader, "level.{d}.converter.bias", .{l1}, &.{expanded});
                try writeStackFromReader(allocator, core_bytes, &self.decoder_offsets[lvl], reader, cfg, l1, "decoder", precision);
            }
            if (self.dec_embed_is_bf16) {
                try writeReaderTensorBf16LosslessAt(core_bytes, self.dec_embed_offset, reader, "dec_embed.weight", .{}, &.{ cfg.vocab_size, d_0_dec });
            } else {
                try writeReaderTensorAt(core_bytes, self.dec_embed_offset, reader, "dec_embed.weight", .{}, &.{ cfg.vocab_size, d_0_dec });
            }
            try writeReaderLinearAt(allocator, core_bytes, self.lm_head_offset, precision, reader, "lm_head.weight", .{}, cfg.vocab_size, d_0_dec);
            if (cfg.start_latent_mode == .learned) {
                try writeReaderTensorAt(core_bytes, self.start_latent_offset, reader, "start_latent", .{}, &.{d_model});
            }
            {
                const d_idx: usize = @intCast(cfg.lightning_indexer_dim);
                const h_idx: usize = @intCast(cfg.lightning_indexer_heads);
                try writeReaderTensorAt(core_bytes, self.indexer_w_q_offset, reader, "indexer.w_q", .{}, &.{ d_idx, d_model });
                try writeReaderTensorAt(core_bytes, self.indexer_w_k_offset, reader, "indexer.w_k", .{}, &.{ d_idx, d_model });
                try writeReaderTensorAt(core_bytes, self.indexer_w_head_offset, reader, "indexer.w_head", .{}, &.{h_idx});
            }
        }

        pub fn packFromCheckpointReader(
            self: *const LayoutPlan,
            allocator: std.mem.Allocator,
            cfg: *const PhotonConfig,
            precision: WeightPrecision,
            reader: *const model.CheckpointReader,
            lower_bytes: []u8,
            core_bytes: []u8,
        ) WeightsError!void {
            try self.packLowerFromCheckpointReader(allocator, cfg, precision, reader, lower_bytes);
            try self.packCoreFromCheckpointReader(allocator, cfg, precision, reader, core_bytes);
        }

        pub fn deinit(self: *LayoutPlan, allocator: std.mem.Allocator) void {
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
        const precision = options.precision;

        var plan = try LayoutPlan.initWithLayoutOptions(allocator, &cfg, precision, src, .{
            .dedup_identical_layers = options.dedup_identical_layers,
            .pack_lossless_bf16_embed = options.pack_lossless_bf16_embed,
        });
        errdefer plan.deinit(allocator);

        const tracked_before = device.accounting.totalAllocatedBytes();
        const driver_before = device.driverCurrentAllocatedBytes();

        const finalized = blk: {
            var lower_staging = try device.allocShared(plan.lowerLogicalBufferBytes());
            defer lower_staging.deinit();
            const lower_bytes = try lower_staging.asBytesMut();

            var core_staging = try device.allocShared(plan.coreLogicalBufferBytes());
            defer core_staging.deinit();
            const core_bytes = try core_staging.asBytesMut();

            try plan.packFromPhotonWeights(allocator, &cfg, precision, src, lower_bytes, core_bytes);

            var lower_buf = try finalizeGroupBuffer(device, &lower_staging, options.storage_mode);
            errdefer lower_buf.deinit();
            var core_buf = try finalizeGroupBuffer(device, &core_staging, options.storage_mode);
            errdefer core_buf.deinit();
            break :blk .{ .lower = lower_buf, .core = core_buf };
        };

        const tracked_after = device.accounting.totalAllocatedBytes();
        const driver_after = device.driverCurrentAllocatedBytes();

        const start_latent_omit = if (cfg.start_latent_mode == .zeros) try checkedBytes(cfg.d_model) else 0;
        const lower_unique = plan.lower_builder.tensor_bytes;
        const core_tensor_bytes = plan.core_builder.tensor_bytes - start_latent_omit;
        const core_fp32_bytes = plan.core_builder.fp32_reference_bytes - start_latent_omit;
        const unique_bytes = lower_unique + core_tensor_bytes;
        const aliased_saved = plan.aliasedBytesSaved();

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
            .lower_encoder_tensor_bytes = lower_unique,
            .core_decode_tensor_bytes = core_tensor_bytes,
            .lower_encoder_fp32_reference_bytes = plan.lower_builder.fp32_reference_bytes,
            .core_decode_fp32_reference_bytes = core_fp32_bytes,
            .logical_weight_bytes = unique_bytes + aliased_saved,
            .unique_weight_bytes = unique_bytes,
            .aliased_bytes_saved = aliased_saved,
            .aliased_layer_count = plan.aliased_layer_count,
            .lower_encoder_unique_bytes = lower_unique,
            .core_decode_unique_bytes = core_tensor_bytes,
            .lower_encoder_aliased_bytes = plan.lower_aliased_tensor_bytes,
            .core_decode_aliased_bytes = plan.core_aliased_tensor_bytes,
            .dec_embed_bf16_lossless_eligible = plan.dec_embed_bf16_lossless_eligible,
            .dec_embed_is_bf16 = plan.dec_embed_is_bf16,
            .bf16_embed_bytes_saved = plan.bf16_embed_bytes_saved,
            .linear_fp32_bytes = plan.lower_builder.linear_fp32_bytes + plan.core_builder.linear_fp32_bytes,
            .linear_quantized_bytes = plan.lower_builder.linear_quantized_bytes + plan.core_builder.linear_quantized_bytes,
            .quantized_matrix_count = plan.lower_builder.quantized_matrix_count + plan.core_builder.quantized_matrix_count,
            .tracked_allocated_bytes_delta = tracked_after -| tracked_before,
            .driver_allocated_bytes_delta = driver_after -| driver_before,
            .lower_encoder_bytes_released = 0,
            .lower_encoder_tensor_bytes_released = 0,
            .lower_encoder_logical_buf_bytes = @intCast(plan.lowerLogicalBufferBytes()),
            .lower_encoder_initial_tensor_bytes = lower_unique,
            .lower_encoder_initial_fp32_reference_bytes = plan.lower_builder.fp32_reference_bytes,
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
        const d_model = cfg.d_model;
        const precision = options.precision;

        var plan = try LayoutPlan.initForReaderWithLayoutOptions(allocator, &cfg, precision, reader, .{
            .dedup_identical_layers = options.dedup_identical_layers,
            .pack_lossless_bf16_embed = options.pack_lossless_bf16_embed,
        });
        errdefer plan.deinit(allocator);

        const start_latent_omit = if (cfg.start_latent_mode == .zeros) try checkedBytes(d_model) else 0;
        const lower_unique = plan.lower_builder.tensor_bytes;
        const expected_core_tensor_bytes = plan.core_builder.tensor_bytes - start_latent_omit;
        const expected_core_fp32_bytes = plan.core_builder.fp32_reference_bytes - start_latent_omit;
        const expected_lm_params = (plan.lower_builder.fp32_reference_bytes + expected_core_fp32_bytes + plan.aliased_fp32_reference_bytes) / @sizeOf(f32);
        const meta_lm_params = try meta.totalParameters();
        if (expected_lm_params != meta_lm_params) {
            return error.ParameterCountMismatch;
        }

        const tracked_before = device.accounting.totalAllocatedBytes();
        const driver_before = device.driverCurrentAllocatedBytes();

        const finalized = blk: {
            // Stream lower_encoder_group and core_decode_group sequentially so peak staging stays minimal.
            var lower_buf = lower_blk: {
                var lower_staging = try device.allocShared(plan.lowerLogicalBufferBytes());
                defer lower_staging.deinit();
                const lower_bytes = try lower_staging.asBytesMut();
                try plan.packLowerFromCheckpointReader(allocator, &cfg, precision, reader, lower_bytes);
                break :lower_blk try finalizeGroupBuffer(device, &lower_staging, options.storage_mode);
            };
            errdefer lower_buf.deinit();

            var core_buf = core_blk: {
                var core_staging = try device.allocShared(plan.coreLogicalBufferBytes());
                defer core_staging.deinit();
                const core_bytes = try core_staging.asBytesMut();
                try plan.packCoreFromCheckpointReader(allocator, &cfg, precision, reader, core_bytes);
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

        const unique_bytes = lower_unique + expected_core_tensor_bytes;
        const aliased_saved = plan.aliasedBytesSaved();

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
            .lower_encoder_tensor_bytes = lower_unique,
            .core_decode_tensor_bytes = expected_core_tensor_bytes,
            .lower_encoder_fp32_reference_bytes = plan.lower_builder.fp32_reference_bytes,
            .core_decode_fp32_reference_bytes = expected_core_fp32_bytes,
            .logical_weight_bytes = unique_bytes + aliased_saved,
            .unique_weight_bytes = unique_bytes,
            .aliased_bytes_saved = aliased_saved,
            .aliased_layer_count = plan.aliased_layer_count,
            .lower_encoder_unique_bytes = lower_unique,
            .core_decode_unique_bytes = expected_core_tensor_bytes,
            .lower_encoder_aliased_bytes = plan.lower_aliased_tensor_bytes,
            .core_decode_aliased_bytes = plan.core_aliased_tensor_bytes,
            .dec_embed_bf16_lossless_eligible = plan.dec_embed_bf16_lossless_eligible,
            .dec_embed_is_bf16 = plan.dec_embed_is_bf16,
            .bf16_embed_bytes_saved = plan.bf16_embed_bytes_saved,
            .linear_fp32_bytes = plan.lower_builder.linear_fp32_bytes + plan.core_builder.linear_fp32_bytes,
            .linear_quantized_bytes = plan.lower_builder.linear_quantized_bytes + plan.core_builder.linear_quantized_bytes,
            .quantized_matrix_count = plan.lower_builder.quantized_matrix_count + plan.core_builder.quantized_matrix_count,
            .tracked_allocated_bytes_delta = tracked_after -| tracked_before,
            .driver_allocated_bytes_delta = driver_after -| driver_before,
            .lower_encoder_bytes_released = 0,
            .lower_encoder_tensor_bytes_released = 0,
            .lower_encoder_logical_buf_bytes = @intCast(plan.lowerLogicalBufferBytes()),
            .lower_encoder_initial_tensor_bytes = lower_unique,
            .lower_encoder_initial_fp32_reference_bytes = plan.lower_builder.fp32_reference_bytes,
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
            self.lower_encoder_unique_bytes = 0;
            self.lower_encoder_fp32_reference_bytes = 0;
            self.unique_weight_bytes = self.core_decode_unique_bytes;
            self.logical_weight_bytes = self.core_decode_unique_bytes + self.core_decode_aliased_bytes;
        }

        self.lower_encoders_released = true;
        report.tracked_allocated_after = self.device.accounting.totalAllocatedBytes();
        report.driver_allocated_after = self.device.driverCurrentAllocatedBytes();
        return report;
    }

    fn configsMatchForLowerReload(a: *const PhotonConfig, b: *const PhotonConfig) bool {
        if (a.num_levels != b.num_levels or
            a.vocab_size != b.vocab_size or
            a.d_0_enc != b.d_0_enc or
            a.d_model != b.d_model or
            a.d_ff != b.d_ff or
            a.n_heads != b.n_heads or
            a.n_kv_heads != b.n_kv_heads or
            a.head_dim != b.head_dim or
            a.has_gdn_layers != b.has_gdn_layers)
        {
            return false;
        }
        for (0..a.num_levels) |lvl| {
            if (a.chunk_sizes[lvl] != b.chunk_sizes[lvl] or
                a.enc_layers[lvl] != b.enc_layers[lvl] or
                a.enc_gdn_mask[lvl] != b.enc_gdn_mask[lvl])
            {
                return false;
            }
        }
        return true;
    }

    fn commitReloadedLowerBuffer(
        self: *MetalPhotonWeights,
        lower_buf: Buffer,
        tracked_before: u64,
        driver_before: u64,
    ) MetalWeightsReloadReport {
        const log_bytes = lower_buf.logical_bytes;
        const alloc_bytes = lower_buf.allocated_bytes;
        self.lower_encoder_buf = lower_buf;
        self.lower_encoder_tensor_bytes = self.lower_encoder_initial_tensor_bytes;
        self.lower_encoder_unique_bytes = self.lower_encoder_initial_tensor_bytes;
        self.lower_encoder_fp32_reference_bytes = self.lower_encoder_initial_fp32_reference_bytes;
        self.unique_weight_bytes = self.lower_encoder_unique_bytes + self.core_decode_unique_bytes;
        self.logical_weight_bytes = self.unique_weight_bytes + self.aliased_bytes_saved;
        self.lower_encoders_released = false;
        return .{
            .already_resident = false,
            .tensor_bytes_reloaded = self.lower_encoder_tensor_bytes,
            .fp32_reference_bytes_reloaded = self.lower_encoder_fp32_reference_bytes,
            .logical_bytes_reloaded = log_bytes,
            .allocated_bytes_reloaded = alloc_bytes,
            .tracked_allocated_before = tracked_before,
            .tracked_allocated_after = self.device.accounting.totalAllocatedBytes(),
            .driver_allocated_before = driver_before,
            .driver_allocated_after = self.device.driverCurrentAllocatedBytes(),
        };
    }

    /// Reloads `lower_encoder_group` from in-memory host `PhotonWeights` after `releaseLowerEncoders()`.
    /// Idempotent when lower encoders are already resident; restores exact layout offsets and byte accounting.
    pub fn reloadLowerEncodersFromHost(
        self: *MetalPhotonWeights,
        src: *const PhotonWeights,
    ) WeightsError!MetalWeightsReloadReport {
        const tracked_before = self.device.accounting.totalAllocatedBytes();
        const driver_before = self.device.driverCurrentAllocatedBytes();
        if (!self.lowerEncodersReleased()) {
            return .{
                .already_resident = true,
                .tracked_allocated_before = tracked_before,
                .tracked_allocated_after = tracked_before,
                .driver_allocated_before = driver_before,
                .driver_allocated_after = driver_before,
            };
        }
        try src.config.validate();
        if (!configsMatchForLowerReload(&self.config, &src.config)) {
            return error.InvalidInputShape;
        }
        const buf_bytes: usize = @intCast(@max(self.lower_encoder_logical_buf_bytes, 16));
        var lower_staging = try self.device.allocShared(buf_bytes);
        defer lower_staging.deinit();
        const lower_bytes = try lower_staging.asBytesMut();
        @memset(lower_bytes, 0);

        const top_lvl = self.config.num_levels - 1;
        try writeHostTensorAt(lower_bytes, self.enc_embed_offset, &src.enc_embed);
        for (0..top_lvl) |lvl| {
            try writeChunkerFromPhoton(self.allocator, lower_bytes, self.lower_chunker_offsets[lvl], &src.levels[lvl].chunker, &self.config, lvl, self.precision);
            try writeStackFromPhoton(self.allocator, lower_bytes, &self.lower_encoder_offsets[lvl], &src.levels[lvl].encoder, &self.config, self.precision);
        }

        const lower_buf = try finalizeGroupBuffer(self.device, &lower_staging, self.storage_mode);
        return self.commitReloadedLowerBuffer(lower_buf, tracked_before, driver_before);
    }

    /// Streams `lower_encoder_group` back from a validated `RFRT` `CheckpointReader` after `releaseLowerEncoders()`.
    /// Idempotent when lower encoders are already resident; restores exact layout offsets and byte accounting.
    pub fn reloadLowerEncodersFromCheckpointReader(
        self: *MetalPhotonWeights,
        reader: *const model.CheckpointReader,
    ) WeightsError!MetalWeightsReloadReport {
        const tracked_before = self.device.accounting.totalAllocatedBytes();
        const driver_before = self.device.driverCurrentAllocatedBytes();
        if (!self.lowerEncodersReleased()) {
            return .{
                .already_resident = true,
                .tracked_allocated_before = tracked_before,
                .tracked_allocated_after = tracked_before,
                .driver_allocated_before = driver_before,
                .driver_allocated_after = driver_before,
            };
        }
        const cfg = try generation.metaToConfig(reader.meta());
        if (!configsMatchForLowerReload(&self.config, &cfg)) {
            return error.InvalidInputShape;
        }
        const buf_bytes: usize = @intCast(@max(self.lower_encoder_logical_buf_bytes, 16));
        var lower_staging = try self.device.allocShared(buf_bytes);
        defer lower_staging.deinit();
        const lower_bytes = try lower_staging.asBytesMut();
        @memset(lower_bytes, 0);

        const top_lvl = self.config.num_levels - 1;
        try writeReaderTensorAt(lower_bytes, self.enc_embed_offset, reader, "enc_embed.weight", .{}, &.{ self.config.vocab_size, self.config.d_0_enc });
        for (0..top_lvl) |lvl| {
            try writeChunkerFromReader(self.allocator, lower_bytes, self.lower_chunker_offsets[lvl], reader, &self.config, lvl, self.precision);
            try writeStackFromReader(self.allocator, lower_bytes, &self.lower_encoder_offsets[lvl], reader, &self.config, lvl + 1, "encoder", self.precision);
        }

        const lower_buf = try finalizeGroupBuffer(self.device, &lower_staging, self.storage_mode);
        return self.commitReloadedLowerBuffer(lower_buf, tracked_before, driver_before);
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
            .core_buffer = &self.core_decode_buf,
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
            .core_buffer = &self.core_decode_buf,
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
            .core_buffer = &self.core_decode_buf,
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
