const std = @import("std");
const core = @import("../core/mod.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("buffer.zig").Buffer;
const StorageMode = @import("buffer.zig").StorageMode;
const pipeline_mod = @import("pipeline.zig");
const profiler_mod = @import("profiler.zig");
const photon_kernels = @import("photon_kernels.zig");

const CoreError = core.CoreError;
const MetalError = core.MetalError;
const QuantScheme = core.quant.QuantScheme;
const QuantizedMatrixI8 = core.quant.QuantizedMatrixI8;
const Library = pipeline_mod.Library;
const Pipeline = pipeline_mod.Pipeline;
const CommandBuffer = pipeline_mod.CommandBuffer;
const ComputeEncoder = pipeline_mod.ComputeEncoder;
const BytesBinding = pipeline_mod.BytesBinding;
const Profiler = profiler_mod.Profiler;
const TimingSample = profiler_mod.TimingSample;
const BufferSlice = photon_kernels.BufferSlice;

/// Precompiled Metal library bytes for `kernels/photon_int8.metal`, built by `build.zig`.
pub const photon_int8_metallib_bytes: []const u8 = @embedFile("photon_int8_metallib");

/// Parameter ABI matching `struct LinearI8Params` in `kernels/photon_int8.metal`.
pub const LinearI8Params = extern struct {
    m: u32,
    n: u32,
    k: u32,
    group_size: u32,
    num_groups: u32,
    has_bias: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const LinearI8QkvParams = extern struct {
    m: u32,
    n_q: u32,
    n_kv: u32,
    k: u32,
    has_bias: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const LinearW8A8Params = extern struct {
    m: u32,
    n: u32,
    k: u32,
    num_blocks: u32,
    has_bias: u32 = 0,
    seed: u32 = default_hadamard_seed,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const RmsNormFwhtParams = extern struct {
    m: u32,
    k: u32,
    num_blocks: u32,
    eps: f32,
    seed: u32 = default_hadamard_seed,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const StackedHint8Params = extern struct {
    m: u32,
    k: u32,
    num_blocks: u32,
    num_slices: u32,
    slice_rows: [4]u32,
    scale_offsets: [4]u32,
    out_mode: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

/// Block size for W8A8 signed Walsh-Hadamard prefill quantization (`b = 256`, exact `|C_g| < 2^24`).
pub const w8a8_hadamard_block_size: usize = 256;
/// Default deterministic column-sign seed shared between host weight packing and GPU FWHT.
pub const default_hadamard_seed: u32 = 0x5245_4652;

comptime {
    std.debug.assert(@sizeOf(LinearI8Params) == 32);
    std.debug.assert(@sizeOf(LinearI8QkvParams) == 32);
    std.debug.assert(@sizeOf(LinearW8A8Params) == 32);
    std.debug.assert(@sizeOf(RmsNormFwhtParams) == 32);
    std.debug.assert(@sizeOf(StackedHint8Params) == 64);
}

/// Deterministic ±1 sign hash matching `hadamard_sign_f32` in `kernels/photon_int8.metal`.
pub fn hadamardSignF32(col: u32, seed: u32) f32 {
    var h: u32 = (col ^ seed) *% 0x9E37_79B1;
    h ^= h >> 16;
    h *%= 0x85EB_CA6B;
    h ^= h >> 13;
    return if ((h & 1) != 0) -1.0 else 1.0;
}

/// In-place normalized 256-point radix-2 Walsh-Hadamard transform (`H_256 / 16`).
pub fn fwht256InPlace(buf: *[w8a8_hadamard_block_size]f32) void {
    var half: usize = 1;
    while (half < w8a8_hadamard_block_size) : (half <<= 1) {
        const step = half << 1;
        var base: usize = 0;
        while (base < w8a8_hadamard_block_size) : (base += step) {
            for (0..half) |j| {
                const a = buf[base + j];
                const b = buf[base + j + half];
                buf[base + j] = a + b;
                buf[base + j + half] = a - b;
            }
        }
    }
    for (buf) |*v| {
        v.* *= 0.0625;
    }
}

fn roundToNearestEvenI8(x: f32) i8 {
    return core.quant.roundToNearestEvenI8(x);
}

/// Host-side packed W8A8 Block-Hadamard (`b = 256`) weight matrix:
/// - `data`: row-major `[rows, cols]` signed `i8` rotated weights (`[-127, 127]`)
/// - `scales`: **block-major** `[cols / 256, rows]` FP32 scales for coalesced GPU block loads.
pub const W8A8HadamardMatrix = struct {
    allocator: std.mem.Allocator,
    data: []i8,
    scales: []f32,
    rows: usize,
    cols: usize,
    num_blocks: usize,
    seed: u32,
    is_per_channel: bool = false,

    pub fn deinit(self: *W8A8HadamardMatrix) void {
        self.allocator.free(self.scales);
        self.allocator.free(self.data);
    }

    pub fn dataBytes(self: *const W8A8HadamardMatrix) usize {
        return self.data.len * @sizeOf(i8);
    }

    pub fn scaleBytes(self: *const W8A8HadamardMatrix) usize {
        return self.scales.len * @sizeOf(f32);
    }
};

/// Offline/host weight packer for W8A8 Block-Hadamard (`b = 256`) prefill GEMM.
/// Applies the exact same deterministic signed 256-point FWHT as `fwht_quantize_i8_b256_f32`
/// to each weight row and stores `int8` weights `[rows, cols]` + block-major `[cols/256, rows]` FP32 scales.
pub fn packWeightsW8A8HadamardB256(
    allocator: std.mem.Allocator,
    weights_f32: []const f32,
    rows: usize,
    cols: usize,
    seed: u32,
) (CoreError || std.mem.Allocator.Error)!W8A8HadamardMatrix {
    if (rows == 0 or cols == 0 or (cols % w8a8_hadamard_block_size) != 0) {
        return error.InvalidShape;
    }
    const expected = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    if (weights_f32.len != expected) return error.InvalidShape;

    const num_blocks = cols / w8a8_hadamard_block_size;
    const data = try allocator.alloc(i8, expected);
    errdefer allocator.free(data);
    const scales = try allocator.alloc(f32, num_blocks * rows);
    errdefer allocator.free(scales);

    var block: [w8a8_hadamard_block_size]f32 = undefined;
    for (0..rows) |r| {
        const row_base = r * cols;
        for (0..num_blocks) |g| {
            const col_base = g * w8a8_hadamard_block_size;
            for (0..w8a8_hadamard_block_size) |j| {
                const col_u32: u32 = @intCast(col_base + j);
                block[j] = weights_f32[row_base + col_base + j] * hadamardSignF32(col_u32, seed);
            }
            fwht256InPlace(&block);

            var amax: f32 = 0.0;
            for (block) |v| {
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const scale: f32 = amax / 127.0;
            const inv_scale: f32 = core.quant.safeInvScaleI8(amax);
            scales[g * rows + r] = scale;

            const dst_base = row_base + col_base;
            for (0..w8a8_hadamard_block_size) |j| {
                data[dst_base + j] = roundToNearestEvenI8(block[j] * inv_scale);
            }
        }
    }

    return .{
        .allocator = allocator,
        .data = data,
        .scales = scales,
        .rows = rows,
        .cols = cols,
        .num_blocks = num_blocks,
        .seed = seed,
        .is_per_channel = false,
    };
}

/// Offline/host weight packer for canonical `HINT8-PC` (`DType.hint8_pc`):
/// Applies deterministic signed 256-point FWHT to each block along `K` and stores
/// `int8` weights `[rows, cols]` + single per-channel `[rows]` FP32 scales.
pub fn packWeightsHint8Pc(
    allocator: std.mem.Allocator,
    weights_f32: []const f32,
    rows: usize,
    cols: usize,
    seed: u32,
) (CoreError || std.mem.Allocator.Error)!W8A8HadamardMatrix {
    if (rows == 0 or cols == 0 or (cols % w8a8_hadamard_block_size) != 0) {
        return error.InvalidShape;
    }
    const expected = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    if (weights_f32.len != expected) return error.InvalidShape;

    const num_blocks = cols / w8a8_hadamard_block_size;
    const data = try allocator.alloc(i8, expected);
    errdefer allocator.free(data);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);
    const rot_row = try allocator.alloc(f32, cols);
    defer allocator.free(rot_row);

    var block: [w8a8_hadamard_block_size]f32 = undefined;
    for (0..rows) |r| {
        const row_base = r * cols;
        var row_amax: f32 = 0.0;
        for (0..num_blocks) |g| {
            const col_base = g * w8a8_hadamard_block_size;
            for (0..w8a8_hadamard_block_size) |j| {
                const col_u32: u32 = @intCast(col_base + j);
                block[j] = weights_f32[row_base + col_base + j] * hadamardSignF32(col_u32, seed);
            }
            fwht256InPlace(&block);
            for (0..w8a8_hadamard_block_size) |j| {
                const v = block[j];
                rot_row[col_base + j] = v;
                const av = @abs(v);
                if (av > row_amax) row_amax = av;
            }
        }
        const scale: f32 = row_amax / 127.0;
        const inv_scale: f32 = core.quant.safeInvScaleI8(row_amax);
        scales[r] = scale;
        for (0..cols) |c| {
            data[row_base + c] = roundToNearestEvenI8(rot_row[c] * inv_scale);
        }
    }

    return .{
        .allocator = allocator,
        .data = data,
        .scales = scales,
        .rows = rows,
        .cols = cols,
        .num_blocks = num_blocks,
        .seed = seed,
        .is_per_channel = true,
    };
}

/// Device-resident W8A8 Block-Hadamard (`b = 256`) weight matrix (`i8` weights + block-major `f32` scales).
/// Supports non-owning byte-offset views into a single stacked HINT8 bank (`owns_buffers = false`).
pub const MetalW8A8HadamardMatrix = struct {
    weights: Buffer,
    scales: Buffer,
    rows: usize,
    cols: usize,
    num_blocks: usize,
    seed: u32,
    weights_offset: u64 = 0,
    scales_offset: u64 = 0,
    owns_buffers: bool = true,
    is_per_channel: bool = false,

    pub fn upload(
        device: *Device,
        packed_w: *const W8A8HadamardMatrix,
        mode: StorageMode,
    ) (MetalError || CoreError)!MetalW8A8HadamardMatrix {
        const w_bytes = packed_w.dataBytes();
        const s_bytes = packed_w.scaleBytes();
        if (w_bytes == 0 or s_bytes == 0) return error.BufferAllocationFailed;

        if (mode == .shared) {
            var w_buf = try device.allocShared(w_bytes);
            errdefer w_buf.deinit();
            try w_buf.writeSlice(i8, packed_w.data);

            var s_buf = try device.allocShared(s_bytes);
            errdefer s_buf.deinit();
            try s_buf.writeSlice(f32, packed_w.scales);

            return .{
                .weights = w_buf,
                .scales = s_buf,
                .rows = packed_w.rows,
                .cols = packed_w.cols,
                .num_blocks = packed_w.num_blocks,
                .seed = packed_w.seed,
                .is_per_channel = packed_w.is_per_channel,
            };
        }

        var w_stage = try device.allocShared(w_bytes);
        defer w_stage.deinit();
        try w_stage.writeSlice(i8, packed_w.data);

        var s_stage = try device.allocShared(s_bytes);
        defer s_stage.deinit();
        try s_stage.writeSlice(f32, packed_w.scales);

        var w_priv = try device.allocPrivate(w_bytes);
        errdefer w_priv.deinit();
        var s_priv = try device.allocPrivate(s_bytes);
        errdefer s_priv.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(&w_stage, 0, &w_priv, 0, @intCast(w_bytes));
        try cmd.encodeBlitCopy(&s_stage, 0, &s_priv, 0, @intCast(s_bytes));
        _ = try cmd.commitAndWait(null, "upload_w8a8_hadamard_weights");

        return .{
            .weights = w_priv,
            .scales = s_priv,
            .rows = packed_w.rows,
            .cols = packed_w.cols,
            .num_blocks = packed_w.num_blocks,
            .seed = packed_w.seed,
            .is_per_channel = packed_w.is_per_channel,
        };
    }

    pub fn deinit(self: *MetalW8A8HadamardMatrix) void {
        if (!self.owns_buffers) return;
        self.scales.deinit();
        self.weights.deinit();
    }

    pub fn byteLen(self: *const MetalW8A8HadamardMatrix) usize {
        if (!self.owns_buffers) return 0;
        return @intCast(self.weights.logical_bytes + self.scales.logical_bytes);
    }

    pub fn weightsSlice(self: *const MetalW8A8HadamardMatrix) BufferSlice {
        return BufferSlice.at(&self.weights, self.weights_offset);
    }

    pub fn scalesSlice(self: *const MetalW8A8HadamardMatrix) BufferSlice {
        return BufferSlice.at(&self.scales, self.scales_offset);
    }

    /// Returns a non-owning view suitable for aliasing a single HINT8 weight store.
    pub fn borrowView(self: *const MetalW8A8HadamardMatrix) MetalW8A8HadamardMatrix {
        return .{
            .weights = self.weights,
            .scales = self.scales,
            .rows = self.rows,
            .cols = self.cols,
            .num_blocks = self.num_blocks,
            .seed = self.seed,
            .weights_offset = self.weights_offset,
            .scales_offset = self.scales_offset,
            .owns_buffers = false,
            .is_per_channel = self.is_per_channel,
        };
    }

    /// Returns a non-owning `MetalQuantizedMatrixI8` view tagged as HINT8 (`is_hint8 = true`).
    pub fn asHint8QuantizedView(self: *const MetalW8A8HadamardMatrix) MetalQuantizedMatrixI8 {
        return .{
            .weights = self.weights,
            .scales = self.scales,
            .rows = self.rows,
            .cols = self.cols,
            .scheme = if (self.is_per_channel) .per_row else .per_group,
            .group_size = if (self.is_per_channel) 0 else w8a8_hadamard_block_size,
            .num_groups_per_row = if (self.is_per_channel) 1 else self.num_blocks,
            .weights_offset = self.weights_offset,
            .scales_offset = self.scales_offset,
            .owns_buffers = false,
            .is_hint8 = true,
            .hint8_seed = self.seed,
        };
    }
};

fn checkedU32(val: usize) MetalError!u32 {
    return std.math.cast(u32, val) orelse error.InvalidThreadgroupSize;
}

fn divCeilU64(num: u64, den: u64) u64 {
    return (num + den - 1) / den;
}

/// Device-resident quantized INT8 weight matrix (`i8` weights + `f32` scales).
/// Also supports unified HINT8 (`I8-H256-B256F`) storage (`is_hint8 = true`) and non-owning
/// byte-offset views into stacked HINT8 banks (`owns_buffers = false`).
pub const MetalQuantizedMatrixI8 = struct {
    weights: Buffer,
    scales: Buffer,
    rows: usize,
    cols: usize,
    scheme: QuantScheme,
    group_size: usize,
    num_groups_per_row: usize,
    weights_offset: u64 = 0,
    scales_offset: u64 = 0,
    owns_buffers: bool = true,
    is_hint8: bool = false,
    hint8_seed: u32 = default_hadamard_seed,

    pub fn upload(
        device: *Device,
        q: *const QuantizedMatrixI8,
        mode: StorageMode,
    ) (MetalError || CoreError)!MetalQuantizedMatrixI8 {
        const w_bytes = q.dataBytes();
        const s_bytes = q.scaleBytes();
        if (w_bytes == 0 or s_bytes == 0) return error.BufferAllocationFailed;

        if (mode == .shared) {
            var w_buf = try device.allocShared(w_bytes);
            errdefer w_buf.deinit();
            try w_buf.writeSlice(i8, q.data);

            var s_buf = try device.allocShared(s_bytes);
            errdefer s_buf.deinit();
            try s_buf.writeSlice(f32, q.scales);

            return .{
                .weights = w_buf,
                .scales = s_buf,
                .rows = q.rows,
                .cols = q.cols,
                .scheme = q.scheme,
                .group_size = q.group_size,
                .num_groups_per_row = q.num_groups_per_row,
            };
        }

        // Private GPU storage: stage via temporary shared buffers + single blit command buffer.
        var w_stage = try device.allocShared(w_bytes);
        defer w_stage.deinit();
        try w_stage.writeSlice(i8, q.data);

        var s_stage = try device.allocShared(s_bytes);
        defer s_stage.deinit();
        try s_stage.writeSlice(f32, q.scales);

        var w_priv = try device.allocPrivate(w_bytes);
        errdefer w_priv.deinit();
        var s_priv = try device.allocPrivate(s_bytes);
        errdefer s_priv.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(&w_stage, 0, &w_priv, 0, @intCast(w_bytes));
        try cmd.encodeBlitCopy(&s_stage, 0, &s_priv, 0, @intCast(s_bytes));
        _ = try cmd.commitAndWait(null, "upload_i8_weights");

        return .{
            .weights = w_priv,
            .scales = s_priv,
            .rows = q.rows,
            .cols = q.cols,
            .scheme = q.scheme,
            .group_size = q.group_size,
            .num_groups_per_row = q.num_groups_per_row,
        };
    }

    pub fn deinit(self: *MetalQuantizedMatrixI8) void {
        if (!self.owns_buffers) return;
        self.scales.deinit();
        self.weights.deinit();
    }

    pub fn byteLen(self: *const MetalQuantizedMatrixI8) usize {
        if (!self.owns_buffers) return 0;
        return @intCast(self.weights.logical_bytes + self.scales.logical_bytes);
    }

    pub fn weightsSlice(self: *const MetalQuantizedMatrixI8) BufferSlice {
        return BufferSlice.at(&self.weights, self.weights_offset);
    }

    pub fn scalesSlice(self: *const MetalQuantizedMatrixI8) BufferSlice {
        return BufferSlice.at(&self.scales, self.scales_offset);
    }

    pub fn isHint8Pc(self: *const MetalQuantizedMatrixI8) bool {
        return self.is_hint8 and self.scheme == .per_row;
    }

    pub fn isHint8B256(self: *const MetalQuantizedMatrixI8) bool {
        return self.is_hint8 and self.scheme == .per_group;
    }
};

/// Cached Metal compute pipeline library for INT8 quantized linear projections.
///
/// Always loads baseline Apple Silicon (`Apple7..Apple10`) kernels (`matvec_i8_*`,
/// `matmul_i8_*`), and automatically enables Apple M5+ NAX (`MTLGPUFamilyApple10` +
/// Metal 4 `MetalPerformancePrimitives` `mpp::tensor_ops::matmul2d`) pipelines when
/// live `DeviceInfo` reports both `supports_apple10` and `supports_metal4`.
pub const Int8KernelLib = struct {
    /// Minimum batch/sequence width `M` for auto-routing per-row INT8 linear ops to M5+ NAX (W8A32 64x64).
    pub const nax_min_m: usize = 8;
    /// Minimum batch/sequence width `M` for auto-routing W8A16 NAX (`16x64` / `32x64` / `64x64`),
    /// tuned empirically on Apple M5 Max (`M = 2..3` -> `small_m`, `M >= 4` -> NAX W8A16).
    pub const nax_f16_min_m: usize = 4;
    /// Maximum batch/sequence width `M` routed to register-tiled pre-rotated HINT8 small-M GEMV
    /// (`M = 1` -> 1-token GEMV, `M = 2..8` -> register-tiled small-M GEMV, `M > 8` -> W8A8 NAX).
    /// Maximum `M` supported by the register-tiled pre-rotated HINT8 small-M GEMV kernels.
    pub const hint8_small_m_max: usize = 8;
    /// Empirically optimal `M` cutoff on Apple10 NAX (`M = 1..2` -> register-tiled pre-rotated HINT8;
    /// `M >= 3` -> static-slice fused Narrow W8A8 NAX, saving ~0.4-1.0 ms/step on Qwen4 M=3..4 verify).
    /// Non-NAX hardware uses `hint8_small_m_max`.
    pub const hint8_small_m_route_max: usize = 2;
    /// Maximum batch width `M` supported by Dual-FP16 (`hi + lo`) NAX kernels (`2 * M <= TILE_M = 16`).
    pub const dual_fp16_max_m: usize = 8;

    /// Recommended scratch size in bytes for a Dual-FP16 activation buffer (`[16, k]` of `f16`).
    /// Allocating all 16 rows enables the static-slice NAX fast path for `M = 1..8`.
    pub fn dualFp16ScratchBytes(k: usize) usize {
        return 16 * k * @sizeOf(f16);
    }

    library: Library,
    matvec_i8_per_row_f32: Pipeline,
    matvec_i8_add_residual_f32: Pipeline,
    matvec_i8_qkv_f32: Pipeline,
    matvec_i8_swiglu_f32: Pipeline,
    matvec_i8_per_row_small_m_f32: Pipeline,
    matvec_i8_group_f32: Pipeline,
    matmul_i8_per_row_f32: Pipeline,
    matmul_i8_group_f32: Pipeline,
    matmul_i8_nax_f32: ?Pipeline,
    matmul_i8_nax_f16_f32: ?Pipeline,
    matmul_i8_nax_f16_m16_f32: ?Pipeline,
    matmul_i8_nax_f16_m32_f32: ?Pipeline,
    cast_f32_to_f16: ?Pipeline,
    rotate_hint8_b256_f32: ?Pipeline,
    rmsnorm_rotate_hint8_b256_f32: ?Pipeline,
    residual_add_rmsnorm_rotate_hint8_b256_f32: ?Pipeline,
    fwht_quantize_i8_b256_f32: ?Pipeline,
    fwht_quantize_i8_pc_f32: ?Pipeline,
    fwht_quantize_i8_pc_f16: ?Pipeline,
    silu_mul_fwht_i8_b256_f32: ?Pipeline,
    silu_mul_fwht_i8_pc_f32: ?Pipeline,
    silu_mul_fwht_i8_pc_single3_f32: ?Pipeline,
    silu_mul_fwht_rot_amax_f32: ?Pipeline,
    quantize_f32_pc_from_part_amax: ?Pipeline,
    sigmoid_gate_fwht_quantize_i8_pc_f32: ?Pipeline,
    sigmoid_gate_rotate_hint8_b256_f32: ?Pipeline,
    rmsnorm_fwht_quantize_i8_b256_f32: ?Pipeline,
    rmsnorm_fwht_quantize_i8_pc_f32: ?Pipeline,
    residual_add_rmsnorm_fwht_i8_b256_f32: ?Pipeline,
    residual_add_rmsnorm_fwht_i8_pc_f32: ?Pipeline,
    gemv_hint8_prerotated_f32: ?Pipeline,
    gemv_hint8_prerotated_add_residual_f32: ?Pipeline,
    gemv_hint8_prerotated_swiglu_f32: ?Pipeline,
    gemv_hint8_prerotated_stacked_f32: ?Pipeline,
    gemv_hint8_prerotated_small_m_f32: ?Pipeline,
    gemv_hint8_prerotated_add_residual_small_m_f32: ?Pipeline,
    gemv_hint8_prerotated_swiglu_small_m_f32: ?Pipeline,
    gemv_hint8_prerotated_stacked_small_m_f32: ?Pipeline,
    gemv_hint8_pc_prerotated_f32: ?Pipeline,
    gemv_hint8_pc_prerotated_small_m_f32: ?Pipeline,
    gemv_hint8_pc_prerotated_add_residual_f32: ?Pipeline,
    gemv_hint8_pc_prerotated_add_residual_small_m_f32: ?Pipeline,
    gemv_hint8_pc_prerotated_swiglu_f32: ?Pipeline,
    gemv_hint8_pc_prerotated_swiglu_small_m_f32: ?Pipeline,
    gemv_hint8_pc_prerotated_stacked_f32: ?Pipeline,
    gemv_hint8_pc_prerotated_stacked_small_m_f32: ?Pipeline,
    gemv_hint8_inline_f32: ?Pipeline,
    gemv_hint8_pc_inline_f32: ?Pipeline,
    gemv_hint8_inline_f16in_f32: ?Pipeline,
    gemv_hint8_inline_add_residual_f32: ?Pipeline,
    gemv_hint8_inline_swiglu_f32: ?Pipeline,
    matmul_i8_w8a8_nax_b256_layouts_f32: ?Pipeline,
    matmul_i8_w8a8_nax_pc_layouts_f32: ?Pipeline,
    matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_16x32_f32: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_16x32_sg4_f32: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_nosram_f32: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_add_residual_f32: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_add_residual_sg4_f32: ?Pipeline,
    matmul_i8_w8a8_nax_b256_narrow_f32: ?Pipeline,
    matmul_i8_w8a8_nax_b256_narrow_16x32_f32: ?Pipeline,
    matmul_i8_w8a8_nax_b256_narrow_add_residual_f32: ?Pipeline,
    matmul_i8_w8a8_nax_b256_layouts_stacked4_f32: ?Pipeline,
    matmul_i8_w8a8_nax_pc_layouts_stacked4_f32: ?Pipeline,
    matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_stacked4_f32: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_stacked4_sg4_f32: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_stacked4_nosram_f32: ?Pipeline,
    matmul_i8_w8a8_nax_b256_narrow_stacked4_f32: ?Pipeline,
    matmul_i8_hint8_inline_f32: ?Pipeline,
    matmul_i8_hint8_inline_f16in_f32: ?Pipeline,
    matmul_i8_hint8_pc_inline_f32: ?Pipeline,
    matmul_i8_hint8_pc_inline_f16in_f32: ?Pipeline,
    pack_dualfp16_f32: ?Pipeline,
    rotate_hint8_dualfp16_f32: ?Pipeline,
    rmsnorm_rotate_hint8_dualfp16_f32: ?Pipeline,
    residual_add_rmsnorm_rotate_hint8_dualfp16_f32: ?Pipeline,
    silu_mul_rotate_hint8_dualfp16_f32: ?Pipeline,
    sigmoid_gate_rotate_hint8_dualfp16_f32: ?Pipeline,
    matmul_i8_f16in_nax_pc_16x32_sg8_f32: ?Pipeline,
    matmul_i8_f16in_nax_pc_16x32_add_residual_sg8_f32: ?Pipeline,
    matmul_i8_f16in_nax_pc_stacked4_16x32_sg8_f32: ?Pipeline,
    matmul_i8_dualfp16_nax_pc_16x32_sg8_f32: ?Pipeline,
    matmul_i8_dualfp16_nax_pc_16x32_sg4_f32: ?Pipeline,
    matmul_i8_dualfp16_nax_pc_16x128_f32: ?Pipeline,
    matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg8_f32: ?Pipeline,
    matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg4_f32: ?Pipeline,
    matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_f32: ?Pipeline,
    matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_f32: ?Pipeline,
    device_supports_nax: bool,

    pub fn init(device: *Device) MetalError!Int8KernelLib {
        return initFromData(device, photon_int8_metallib_bytes);
    }

    pub fn initFromData(device: *Device, metallib_bytes: []const u8) MetalError!Int8KernelLib {
        var self: Int8KernelLib = undefined;
        self.library = try device.loadLibraryFromData(metallib_bytes);
        errdefer self.library.deinit();

        const hw_nax = device.info.supports_apple10 and device.info.supports_metal4;
        self.device_supports_nax = hw_nax;

        const jobs = [_]Pipeline.ParallelJob{
            .{ .fn_name = "matvec_i8_per_row_f32", .dst_req = &self.matvec_i8_per_row_f32 },
            .{ .fn_name = "matvec_i8_add_residual_f32", .dst_req = &self.matvec_i8_add_residual_f32 },
            .{ .fn_name = "matvec_i8_qkv_f32", .dst_req = &self.matvec_i8_qkv_f32 },
            .{ .fn_name = "matvec_i8_swiglu_f32", .dst_req = &self.matvec_i8_swiglu_f32 },
            .{ .fn_name = "matvec_i8_per_row_small_m_f32", .dst_req = &self.matvec_i8_per_row_small_m_f32 },
            .{ .fn_name = "matvec_i8_group_f32", .dst_req = &self.matvec_i8_group_f32 },
            .{ .fn_name = "matmul_i8_per_row_f32", .dst_req = &self.matmul_i8_per_row_f32 },
            .{ .fn_name = "matmul_i8_group_f32", .dst_req = &self.matmul_i8_group_f32 },
            .{ .fn_name = "rotate_hint8_b256_f32", .dst_opt = &self.rotate_hint8_b256_f32 },
            .{ .fn_name = "rmsnorm_rotate_hint8_b256_f32", .dst_opt = &self.rmsnorm_rotate_hint8_b256_f32 },
            .{ .fn_name = "residual_add_rmsnorm_rotate_hint8_b256_f32", .dst_opt = &self.residual_add_rmsnorm_rotate_hint8_b256_f32 },
            .{ .fn_name = "fwht_quantize_i8_b256_f32", .dst_opt = &self.fwht_quantize_i8_b256_f32 },
            .{ .fn_name = "fwht_quantize_i8_pc_f32", .dst_opt = &self.fwht_quantize_i8_pc_f32 },
            .{ .fn_name = "fwht_quantize_i8_pc_f16", .dst_opt = &self.fwht_quantize_i8_pc_f16 },
            .{ .fn_name = "silu_mul_fwht_i8_b256_f32", .dst_opt = &self.silu_mul_fwht_i8_b256_f32 },
            .{ .fn_name = "silu_mul_fwht_i8_pc_f32", .dst_opt = &self.silu_mul_fwht_i8_pc_f32 },
            .{ .fn_name = "silu_mul_fwht_i8_pc_single3_f32", .dst_opt = &self.silu_mul_fwht_i8_pc_single3_f32 },
            .{ .fn_name = "silu_mul_fwht_rot_amax_f32", .dst_opt = &self.silu_mul_fwht_rot_amax_f32 },
            .{ .fn_name = "quantize_f32_pc_from_part_amax", .dst_opt = &self.quantize_f32_pc_from_part_amax },
            .{ .fn_name = "sigmoid_gate_fwht_quantize_i8_pc_f32", .dst_opt = &self.sigmoid_gate_fwht_quantize_i8_pc_f32 },
            .{ .fn_name = "sigmoid_gate_rotate_hint8_b256_f32", .dst_opt = &self.sigmoid_gate_rotate_hint8_b256_f32 },
            .{ .fn_name = "rmsnorm_fwht_quantize_i8_b256_f32", .dst_opt = &self.rmsnorm_fwht_quantize_i8_b256_f32 },
            .{ .fn_name = "rmsnorm_fwht_quantize_i8_pc_f32", .dst_opt = &self.rmsnorm_fwht_quantize_i8_pc_f32 },
            .{ .fn_name = "residual_add_rmsnorm_fwht_i8_b256_f32", .dst_opt = &self.residual_add_rmsnorm_fwht_i8_b256_f32 },
            .{ .fn_name = "residual_add_rmsnorm_fwht_i8_pc_f32", .dst_opt = &self.residual_add_rmsnorm_fwht_i8_pc_f32 },
            .{ .fn_name = "gemv_hint8_prerotated_f32", .dst_opt = &self.gemv_hint8_prerotated_f32 },
            .{ .fn_name = "gemv_hint8_prerotated_add_residual_f32", .dst_opt = &self.gemv_hint8_prerotated_add_residual_f32 },
            .{ .fn_name = "gemv_hint8_prerotated_swiglu_f32", .dst_opt = &self.gemv_hint8_prerotated_swiglu_f32 },
            .{ .fn_name = "gemv_hint8_prerotated_stacked_f32", .dst_opt = &self.gemv_hint8_prerotated_stacked_f32 },
            .{ .fn_name = "gemv_hint8_prerotated_small_m_f32", .dst_opt = &self.gemv_hint8_prerotated_small_m_f32 },
            .{ .fn_name = "gemv_hint8_prerotated_add_residual_small_m_f32", .dst_opt = &self.gemv_hint8_prerotated_add_residual_small_m_f32 },
            .{ .fn_name = "gemv_hint8_prerotated_swiglu_small_m_f32", .dst_opt = &self.gemv_hint8_prerotated_swiglu_small_m_f32 },
            .{ .fn_name = "gemv_hint8_prerotated_stacked_small_m_f32", .dst_opt = &self.gemv_hint8_prerotated_stacked_small_m_f32 },
            .{ .fn_name = "gemv_hint8_pc_prerotated_f32", .dst_opt = &self.gemv_hint8_pc_prerotated_f32 },
            .{ .fn_name = "gemv_hint8_pc_prerotated_small_m_f32", .dst_opt = &self.gemv_hint8_pc_prerotated_small_m_f32 },
            .{ .fn_name = "gemv_hint8_pc_prerotated_add_residual_f32", .dst_opt = &self.gemv_hint8_pc_prerotated_add_residual_f32 },
            .{ .fn_name = "gemv_hint8_pc_prerotated_add_residual_small_m_f32", .dst_opt = &self.gemv_hint8_pc_prerotated_add_residual_small_m_f32 },
            .{ .fn_name = "gemv_hint8_pc_prerotated_swiglu_f32", .dst_opt = &self.gemv_hint8_pc_prerotated_swiglu_f32 },
            .{ .fn_name = "gemv_hint8_pc_prerotated_swiglu_small_m_f32", .dst_opt = &self.gemv_hint8_pc_prerotated_swiglu_small_m_f32 },
            .{ .fn_name = "gemv_hint8_pc_prerotated_stacked_f32", .dst_opt = &self.gemv_hint8_pc_prerotated_stacked_f32 },
            .{ .fn_name = "gemv_hint8_pc_prerotated_stacked_small_m_f32", .dst_opt = &self.gemv_hint8_pc_prerotated_stacked_small_m_f32 },
            .{ .fn_name = "gemv_hint8_inline_f32", .dst_opt = &self.gemv_hint8_inline_f32 },
            .{ .fn_name = "gemv_hint8_pc_inline_f32", .dst_opt = &self.gemv_hint8_pc_inline_f32 },
            .{ .fn_name = "gemv_hint8_inline_f16in_f32", .dst_opt = &self.gemv_hint8_inline_f16in_f32 },
            .{ .fn_name = "gemv_hint8_inline_add_residual_f32", .dst_opt = &self.gemv_hint8_inline_add_residual_f32 },
            .{ .fn_name = "gemv_hint8_inline_swiglu_f32", .dst_opt = &self.gemv_hint8_inline_swiglu_f32 },
            .{ .fn_name = "matmul_i8_nax_f32", .dst_opt = &self.matmul_i8_nax_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_nax_f16_f32", .dst_opt = &self.matmul_i8_nax_f16_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_nax_f16_m16_f32", .dst_opt = &self.matmul_i8_nax_f16_m16_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_nax_f16_m32_f32", .dst_opt = &self.matmul_i8_nax_f16_m32_f32, .enabled = hw_nax },
            .{ .fn_name = "cast_f32_to_f16", .dst_opt = &self.cast_f32_to_f16, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_b256_layouts_f32", .dst_opt = &self.matmul_i8_w8a8_nax_b256_layouts_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_layouts_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_layouts_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_narrow_16x32_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_narrow_16x32_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_narrow_16x32_sg4_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_narrow_16x32_sg4_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_narrow_nosram_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_narrow_nosram_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_narrow_add_residual_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_narrow_add_residual_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_narrow_add_residual_sg4_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_narrow_add_residual_sg4_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_b256_narrow_f32", .dst_opt = &self.matmul_i8_w8a8_nax_b256_narrow_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_b256_narrow_16x32_f32", .dst_opt = &self.matmul_i8_w8a8_nax_b256_narrow_16x32_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_b256_narrow_add_residual_f32", .dst_opt = &self.matmul_i8_w8a8_nax_b256_narrow_add_residual_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_b256_layouts_stacked4_f32", .dst_opt = &self.matmul_i8_w8a8_nax_b256_layouts_stacked4_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_layouts_stacked4_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_layouts_stacked4_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_narrow_stacked4_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_narrow_stacked4_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_narrow_stacked4_sg4_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_narrow_stacked4_sg4_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_pc_narrow_stacked4_nosram_f32", .dst_opt = &self.matmul_i8_w8a8_nax_pc_narrow_stacked4_nosram_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_w8a8_nax_b256_narrow_stacked4_f32", .dst_opt = &self.matmul_i8_w8a8_nax_b256_narrow_stacked4_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_hint8_inline_f32", .dst_opt = &self.matmul_i8_hint8_inline_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_hint8_inline_f16in_f32", .dst_opt = &self.matmul_i8_hint8_inline_f16in_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_hint8_pc_inline_f32", .dst_opt = &self.matmul_i8_hint8_pc_inline_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_hint8_pc_inline_f16in_f32", .dst_opt = &self.matmul_i8_hint8_pc_inline_f16in_f32, .enabled = hw_nax },
            .{ .fn_name = "pack_dualfp16_f32", .dst_opt = &self.pack_dualfp16_f32 },
            .{ .fn_name = "rotate_hint8_dualfp16_f32", .dst_opt = &self.rotate_hint8_dualfp16_f32 },
            .{ .fn_name = "rmsnorm_rotate_hint8_dualfp16_f32", .dst_opt = &self.rmsnorm_rotate_hint8_dualfp16_f32 },
            .{ .fn_name = "residual_add_rmsnorm_rotate_hint8_dualfp16_f32", .dst_opt = &self.residual_add_rmsnorm_rotate_hint8_dualfp16_f32 },
            .{ .fn_name = "silu_mul_rotate_hint8_dualfp16_f32", .dst_opt = &self.silu_mul_rotate_hint8_dualfp16_f32 },
            .{ .fn_name = "sigmoid_gate_rotate_hint8_dualfp16_f32", .dst_opt = &self.sigmoid_gate_rotate_hint8_dualfp16_f32 },
            .{ .fn_name = "matmul_i8_f16in_nax_pc_16x32_sg8_f32", .dst_opt = &self.matmul_i8_f16in_nax_pc_16x32_sg8_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_f16in_nax_pc_16x32_add_residual_sg8_f32", .dst_opt = &self.matmul_i8_f16in_nax_pc_16x32_add_residual_sg8_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_f16in_nax_pc_stacked4_16x32_sg8_f32", .dst_opt = &self.matmul_i8_f16in_nax_pc_stacked4_16x32_sg8_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_16x32_sg8_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_16x32_sg8_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_16x32_sg4_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_16x32_sg4_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_16x128_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_16x128_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg8_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg8_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg4_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg4_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_f32, .enabled = hw_nax },
            .{ .fn_name = "matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_f32", .dst_opt = &self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_f32, .enabled = hw_nax },
        };
        try Pipeline.initManyParallel(device, &self.library, &jobs);
        return self;
    }

    pub fn deinit(self: *Int8KernelLib) void {
        if (self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_16x128_f32) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_16x32_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_f16in_nax_pc_16x32_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_f16in_nax_pc_16x32_add_residual_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_f16in_nax_pc_stacked4_16x32_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_dualfp16_nax_pc_16x32_sg8_f32) |*p| p.deinit();
        if (self.sigmoid_gate_rotate_hint8_dualfp16_f32) |*p| p.deinit();
        if (self.silu_mul_rotate_hint8_dualfp16_f32) |*p| p.deinit();
        if (self.residual_add_rmsnorm_rotate_hint8_dualfp16_f32) |*p| p.deinit();
        if (self.rmsnorm_rotate_hint8_dualfp16_f32) |*p| p.deinit();
        if (self.rotate_hint8_dualfp16_f32) |*p| p.deinit();
        if (self.pack_dualfp16_f32) |*p| p.deinit();
        if (self.matmul_i8_hint8_pc_inline_f16in_f32) |*p| p.deinit();
        if (self.matmul_i8_hint8_pc_inline_f32) |*p| p.deinit();
        if (self.matmul_i8_hint8_inline_f16in_f32) |*p| p.deinit();
        if (self.matmul_i8_hint8_inline_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_b256_narrow_stacked4_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_stacked4_nosram_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_stacked4_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_stacked4_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_layouts_stacked4_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_b256_layouts_stacked4_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_b256_narrow_add_residual_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_b256_narrow_16x32_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_b256_narrow_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_add_residual_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_add_residual_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_nosram_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_16x32_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_16x32_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_layouts_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_b256_layouts_f32) |*p| p.deinit();
        if (self.gemv_hint8_inline_swiglu_f32) |*p| p.deinit();
        if (self.gemv_hint8_inline_add_residual_f32) |*p| p.deinit();
        if (self.gemv_hint8_inline_f16in_f32) |*p| p.deinit();
        if (self.gemv_hint8_pc_inline_f32) |*p| p.deinit();
        if (self.gemv_hint8_inline_f32) |*p| p.deinit();
        if (self.gemv_hint8_pc_prerotated_stacked_small_m_f32) |*p| p.deinit();
        if (self.gemv_hint8_pc_prerotated_stacked_f32) |*p| p.deinit();
        if (self.gemv_hint8_pc_prerotated_swiglu_small_m_f32) |*p| p.deinit();
        if (self.gemv_hint8_pc_prerotated_swiglu_f32) |*p| p.deinit();
        if (self.gemv_hint8_pc_prerotated_add_residual_small_m_f32) |*p| p.deinit();
        if (self.gemv_hint8_pc_prerotated_add_residual_f32) |*p| p.deinit();
        if (self.gemv_hint8_pc_prerotated_small_m_f32) |*p| p.deinit();
        if (self.gemv_hint8_pc_prerotated_f32) |*p| p.deinit();
        if (self.gemv_hint8_prerotated_stacked_small_m_f32) |*p| p.deinit();
        if (self.gemv_hint8_prerotated_swiglu_small_m_f32) |*p| p.deinit();
        if (self.gemv_hint8_prerotated_add_residual_small_m_f32) |*p| p.deinit();
        if (self.gemv_hint8_prerotated_small_m_f32) |*p| p.deinit();
        if (self.gemv_hint8_prerotated_stacked_f32) |*p| p.deinit();
        if (self.gemv_hint8_prerotated_swiglu_f32) |*p| p.deinit();
        if (self.gemv_hint8_prerotated_add_residual_f32) |*p| p.deinit();
        if (self.gemv_hint8_prerotated_f32) |*p| p.deinit();
        if (self.residual_add_rmsnorm_fwht_i8_pc_f32) |*p| p.deinit();
        if (self.residual_add_rmsnorm_fwht_i8_b256_f32) |*p| p.deinit();
        if (self.rmsnorm_fwht_quantize_i8_pc_f32) |*p| p.deinit();
        if (self.rmsnorm_fwht_quantize_i8_b256_f32) |*p| p.deinit();
        if (self.sigmoid_gate_rotate_hint8_b256_f32) |*p| p.deinit();
        if (self.sigmoid_gate_fwht_quantize_i8_pc_f32) |*p| p.deinit();
        if (self.quantize_f32_pc_from_part_amax) |*p| p.deinit();
        if (self.silu_mul_fwht_rot_amax_f32) |*p| p.deinit();
        if (self.silu_mul_fwht_i8_pc_single3_f32) |*p| p.deinit();
        if (self.silu_mul_fwht_i8_pc_f32) |*p| p.deinit();
        if (self.silu_mul_fwht_i8_b256_f32) |*p| p.deinit();
        if (self.fwht_quantize_i8_pc_f16) |*p| p.deinit();
        if (self.fwht_quantize_i8_pc_f32) |*p| p.deinit();
        if (self.fwht_quantize_i8_b256_f32) |*p| p.deinit();
        if (self.residual_add_rmsnorm_rotate_hint8_b256_f32) |*p| p.deinit();
        if (self.rmsnorm_rotate_hint8_b256_f32) |*p| p.deinit();
        if (self.rotate_hint8_b256_f32) |*p| p.deinit();
        if (self.cast_f32_to_f16) |*p| p.deinit();
        if (self.matmul_i8_nax_f16_m32_f32) |*p| p.deinit();
        if (self.matmul_i8_nax_f16_m16_f32) |*p| p.deinit();
        if (self.matmul_i8_nax_f16_f32) |*p| p.deinit();
        if (self.matmul_i8_nax_f32) |*p| p.deinit();
        self.matmul_i8_group_f32.deinit();
        self.matmul_i8_per_row_f32.deinit();
        self.matvec_i8_group_f32.deinit();
        self.matvec_i8_per_row_small_m_f32.deinit();
        self.matvec_i8_swiglu_f32.deinit();
        self.matvec_i8_qkv_f32.deinit();
        self.matvec_i8_add_residual_f32.deinit();
        self.matvec_i8_per_row_f32.deinit();
        self.library.deinit();
    }

    /// Returns true if the active device supports Apple10 + Metal 4 NAX and the NAX pipeline loaded.
    pub fn hasNax(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and self.matmul_i8_nax_f32 != null;
    }

    /// Returns true if the W8A16 (`half` x `int8_t` -> `float`) NAX pipeline is available.
    pub fn hasNaxF16(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and self.matmul_i8_nax_f16_f32 != null and self.cast_f32_to_f16 != null;
    }

    /// Returns true if the native W8A8 (`int8_t` x `int8_t` -> `int32_t`) Block-Hadamard NAX pipeline is available.
    pub fn hasW8A8Nax(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and
            self.fwht_quantize_i8_b256_f32 != null and
            self.matmul_i8_w8a8_nax_b256_layouts_f32 != null;
    }

    /// Returns true if the Layout-S (barrier-free per-SG) W8A8 NAX GEMM pipeline is available.
    pub fn hasW8A8LayoutS(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and self.matmul_i8_w8a8_nax_b256_layouts_f32 != null;
    }

    /// Returns true if the Narrow Split-K (`M=2..63`) W8A8 NAX GEMM pipeline is available.
    pub fn hasW8A8Narrow(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and self.matmul_i8_w8a8_nax_b256_narrow_f32 != null;
    }

    /// Returns true if stacked multi-output W8A8 NAX GEMM pipelines (`layouts_stacked4` + `narrow_stacked4`) are available.
    pub fn hasW8A8Stacked(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and
            self.matmul_i8_w8a8_nax_b256_layouts_stacked4_f32 != null and
            self.matmul_i8_w8a8_nax_b256_narrow_stacked4_f32 != null;
    }

    /// Returns true if fused Narrow (`M < 64`) W8A8 NAX AddResidual pipeline is available.
    pub fn hasW8A8NarrowAddResidual(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and self.matmul_i8_w8a8_nax_b256_narrow_add_residual_f32 != null;
    }

    /// Returns true if pre-rotated HINT8 decode GEMV + rotation pipelines are available.
    pub fn hasHint8Decode(self: *const Int8KernelLib) bool {
        return self.rotate_hint8_b256_f32 != null and
            self.gemv_hint8_prerotated_f32 != null and
            self.gemv_hint8_prerotated_stacked_f32 != null;
    }

    /// Returns true if register-tiled small-M (`M = 2..8`) pre-rotated HINT8 GEMV pipelines are available.
    pub fn hasHint8SmallM(self: *const Int8KernelLib) bool {
        return self.hasHint8Decode() and
            self.gemv_hint8_prerotated_small_m_f32 != null and
            self.gemv_hint8_prerotated_add_residual_small_m_f32 != null and
            self.gemv_hint8_prerotated_swiglu_small_m_f32 != null and
            self.gemv_hint8_prerotated_stacked_small_m_f32 != null;
    }

    /// Returns true if inline-FWHT HINT8 NAX GEMM pipelines (zero scratch) are available.
    pub fn hasHint8InlineNax(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and
            self.matmul_i8_hint8_inline_f32 != null and
            self.matmul_i8_hint8_inline_f16in_f32 != null;
    }

    /// Returns true if zero-scratch inline-FWHT HINT8-PC GEMV (`[N]` per-channel scales) is available.
    pub fn hasHint8PcInline(self: *const Int8KernelLib) bool {
        return self.gemv_hint8_pc_inline_f32 != null;
    }

    /// Returns true if zero-scratch inline-FWHT HINT8-PC NAX W8A8 GEMM (`[N]` per-channel scales) is available.
    pub fn hasHint8PcInlineNax(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and
            self.matmul_i8_hint8_pc_inline_f32 != null;
    }

    /// Returns true if scratch-backed native W8A8 HINT8-PC NAX pipelines (`fwht_quantize_i8_pc` + `matmul_i8_w8a8_nax_pc`) are available.
    pub fn hasW8A8PcNax(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and
            self.fwht_quantize_i8_pc_f32 != null and
            self.matmul_i8_w8a8_nax_pc_layouts_f32 != null and
            self.matmul_i8_w8a8_nax_pc_narrow_16x32_f32 != null;
    }

    pub fn hasW8A8PcStacked(self: *const Int8KernelLib) bool {
        return self.hasW8A8PcNax() and
            self.matmul_i8_w8a8_nax_pc_narrow_stacked4_f32 != null and
            self.matmul_i8_w8a8_nax_pc_layouts_stacked4_f32 != null;
    }

    pub fn hasFwhtQuantizeI8PcF16(self: *const Int8KernelLib) bool {
        return self.fwht_quantize_i8_pc_f16 != null;
    }

    /// Returns true if Dual-FP16 (`hi + lo`) exact small-M (`M = 1..8`) NAX pipelines are available.
    pub fn hasDualFp16Nax(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and
            self.pack_dualfp16_f32 != null and
            self.rotate_hint8_dualfp16_f32 != null and
            self.matmul_i8_dualfp16_nax_pc_16x32_sg8_f32 != null and
            self.matmul_i8_dualfp16_nax_pc_16x32_sg4_f32 != null and
            self.matmul_i8_dualfp16_nax_pc_16x128_f32 != null;
    }

    /// Returns true if Dual-FP16 fused residual-add NAX pipelines are available.
    pub fn hasDualFp16NaxAddResidual(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and
            self.matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg8_f32 != null and
            self.matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg4_f32 != null;
    }

    /// Returns true if Dual-FP16 stacked-4 (`[q;k;v]`, `[gate;up]`, `[qkv;z;a;b]`) NAX pipelines are available.
    pub fn hasDualFp16NaxStacked4(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and
            self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_f32 != null and
            self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_f32 != null;
    }

    /// Commits a batched `CommandBuffer`, waits for completion, and records timing in `profiler`.
    pub fn submitAndProfile(
        cmd: *CommandBuffer,
        profiler: ?*Profiler,
        label: []const u8,
    ) MetalError!TimingSample {
        return cmd.commitAndWait(profiler, label);
    }

    /// Encodes baseline per-row INT8 matvec:
    /// `Y[m, n] = (X[m, k] @ W_i8[n, k]^T) * scales[n] + optional bias[n]`.
    pub fn encodeMatvecPerRow(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;
        const simd_w: u64 = self.matvec_i8_per_row_f32.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const params = LinearI8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .group_size = try checkedU32(k),
            .num_groups = 1,
            .has_bias = if (bias != null) 1 else 0,
        };

        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), rows_per_tg);
        const bias_slice = bias orelse x;

        try enc.dispatchThreadgroups(
            &self.matvec_i8_per_row_f32,
            .{ tg_grid_x, @intCast(m), 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x.binding(0), w_i8.binding(1), scales.binding(2), bias_slice.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(LinearI8Params, &params, 5)},
        );
    }

    /// Encodes fused per-row INT8 matvec + residual add:
    /// `out[m, n] = residual[m, n] + (X[m, k] @ W_i8[n, k]^T) * scales[n] + optional bias[n]`.
    pub fn encodeMatvecPerRowAddResidual(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        bias: ?BufferSlice,
        residual: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;
        const simd_w: u64 = self.matvec_i8_add_residual_f32.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const params = LinearI8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .group_size = try checkedU32(k),
            .num_groups = 1,
            .has_bias = if (bias != null) 1 else 0,
        };

        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), rows_per_tg);
        const bias_slice = bias orelse x;

        try enc.dispatchThreadgroups(
            &self.matvec_i8_add_residual_f32,
            .{ tg_grid_x, @intCast(m), 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x.binding(0), w_i8.binding(1), scales.binding(2), bias_slice.binding(3), residual.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(LinearI8Params, &params, 6)},
        );
    }

    /// Encodes fused Q, K, V per-row INT8 matvec reading `x` once in ONE dispatch (with optional biases).
    pub fn encodeMatvecQkv(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_q: BufferSlice,
        s_q: BufferSlice,
        w_k: BufferSlice,
        s_k: BufferSlice,
        w_v: BufferSlice,
        s_v: BufferSlice,
        out_q: BufferSlice,
        out_k: BufferSlice,
        out_v: BufferSlice,
        m: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) MetalError!void {
        return self.encodeMatvecQkvWithBias(
            enc,
            x,
            w_q,
            s_q,
            w_k,
            s_k,
            w_v,
            s_v,
            null,
            null,
            null,
            out_q,
            out_k,
            out_v,
            m,
            n_q,
            n_kv,
            k,
        );
    }

    pub fn encodeMatvecQkvWithBias(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_q: BufferSlice,
        s_q: BufferSlice,
        w_k: BufferSlice,
        s_k: BufferSlice,
        w_v: BufferSlice,
        s_v: BufferSlice,
        b_q: ?BufferSlice,
        b_k: ?BufferSlice,
        b_v: ?BufferSlice,
        out_q: BufferSlice,
        out_k: BufferSlice,
        out_v: BufferSlice,
        m: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) MetalError!void {
        const total_n = n_q + 2 * n_kv;
        if (m == 0 or total_n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;
        const simd_w: u64 = self.matvec_i8_qkv_f32.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const has_bias = (b_q != null and b_k != null and b_v != null);
        const params = LinearI8QkvParams{
            .m = try checkedU32(m),
            .n_q = try checkedU32(n_q),
            .n_kv = try checkedU32(n_kv),
            .k = try checkedU32(k),
            .has_bias = if (has_bias) 1 else 0,
        };

        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(total_n), rows_per_tg);
        const bq_slice = b_q orelse x;
        const bk_slice = b_k orelse x;
        const bv_slice = b_v orelse x;

        try enc.dispatchThreadgroups(
            &self.matvec_i8_qkv_f32,
            .{ tg_grid_x, @intCast(m), 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{
                x.binding(0),
                w_q.binding(1),
                s_q.binding(2),
                w_k.binding(3),
                s_k.binding(4),
                w_v.binding(5),
                s_v.binding(6),
                bq_slice.binding(7),
                bk_slice.binding(8),
                bv_slice.binding(9),
                out_q.binding(10),
                out_k.binding(11),
                out_v.binding(12),
            },
            &.{BytesBinding.fromValue(LinearI8QkvParams, &params, 13)},
        );
    }

    /// Encodes fused SwiGLU per-row INT8 matvec: `out = silu(x @ W_gate^T) * (x @ W_up^T)`.
    pub fn encodeMatvecSwiGlu(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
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
        if (k == 0) return error.InvalidThreadgroupSize;
        const simd_w: u64 = self.matvec_i8_swiglu_f32.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const params = LinearI8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .group_size = try checkedU32(k),
            .num_groups = 1,
            .has_bias = 0,
        };

        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), rows_per_tg);

        try enc.dispatchThreadgroups(
            &self.matvec_i8_swiglu_f32,
            .{ tg_grid_x, @intCast(m), 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{
                x.binding(0),
                w_gate.binding(1),
                s_gate.binding(2),
                w_up.binding(3),
                s_up.binding(4),
                out.binding(5),
            },
            &.{BytesBinding.fromValue(LinearI8Params, &params, 6)},
        );
    }

    /// Encodes bandwidth-optimal small-M (`2 <= m <= 4`) per-row INT8 matvec (ADR-0005).
    /// Reads each `W_i8` row once across all `m` rows in exact `matvec_i8_per_row_f32` K-order.
    pub fn encodeMatvecPerRowSmallM(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or m > 4) return error.InvalidThreadgroupSize;
        const simd_w: u64 = self.matvec_i8_per_row_small_m_f32.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const params = LinearI8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .group_size = try checkedU32(k),
            .num_groups = 1,
            .has_bias = if (bias != null) 1 else 0,
        };

        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), rows_per_tg);
        const bias_slice = bias orelse x;

        try enc.dispatchThreadgroups(
            &self.matvec_i8_per_row_small_m_f32,
            .{ tg_grid_x, 1, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x.binding(0), w_i8.binding(1), scales.binding(2), bias_slice.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(LinearI8Params, &params, 5)},
        );
    }

    /// Encodes baseline group-wise INT8 matvec:
    /// `Y[m, n] = sum_g scales[n, g] * (X[m, g] . W_i8[n, g]) + optional bias[n]`.
    pub fn encodeMatvecGroup(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or group_size == 0) return error.InvalidThreadgroupSize;
        const simd_w: u64 = self.matvec_i8_group_f32.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_groups = (k + group_size - 1) / group_size;
        const params = LinearI8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .group_size = try checkedU32(group_size),
            .num_groups = try checkedU32(num_groups),
            .has_bias = if (bias != null) 1 else 0,
        };

        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), rows_per_tg);
        const bias_slice = bias orelse x;

        try enc.dispatchThreadgroups(
            &self.matvec_i8_group_f32,
            .{ tg_grid_x, @intCast(m), 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x.binding(0), w_i8.binding(1), scales.binding(2), bias_slice.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(LinearI8Params, &params, 5)},
        );
    }

    /// Encodes baseline tiled `simdgroup_float8x8` per-row INT8 GEMM (`Apple7..Apple10`).
    pub fn encodeMatmulPerRow(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;
        if (self.matmul_i8_per_row_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;

        const params = LinearI8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .group_size = try checkedU32(k),
            .num_groups = 1,
            .has_bias = if (bias != null) 1 else 0,
        };

        const tg_grid_x: u64 = divCeilU64(@intCast(n), 32);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 32);
        const bias_slice = bias orelse x;

        try enc.dispatchThreadgroups(
            &self.matmul_i8_per_row_f32,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), w_i8.binding(1), scales.binding(2), bias_slice.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(LinearI8Params, &params, 5)},
        );
    }

    /// Encodes baseline tiled `simdgroup_float8x8` group-wise INT8 GEMM (`Apple7..Apple10`).
    pub fn encodeMatmulGroup(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or group_size == 0) return error.InvalidThreadgroupSize;
        if (self.matmul_i8_group_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;

        const num_groups = (k + group_size - 1) / group_size;
        const params = LinearI8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .group_size = try checkedU32(group_size),
            .num_groups = try checkedU32(num_groups),
            .has_bias = if (bias != null) 1 else 0,
        };

        const tg_grid_x: u64 = divCeilU64(@intCast(n), 32);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 32);
        const bias_slice = bias orelse x;

        try enc.dispatchThreadgroups(
            &self.matmul_i8_group_f32,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), w_i8.binding(1), scales.binding(2), bias_slice.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(LinearI8Params, &params, 5)},
        );
    }

    /// Encodes Apple M5+ NAX per-row INT8 GEMM (`float` x `int8_t` -> `float` via
    /// `mpp::tensor_ops::matmul2d` with 64x64 tile and 4 SIMD-groups).
    /// Returns `error.Metal4Unavailable` on pre-Apple10 GPUs.
    pub fn encodeMatmulNaxPerRow(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_nax_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w == 0) return error.InvalidThreadgroupSize;

        const params = LinearI8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .group_size = try checkedU32(k),
            .num_groups = 1,
            .has_bias = if (bias != null) 1 else 0,
        };

        const tg_grid_x: u64 = divCeilU64(@intCast(n), 64);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 64);
        const bias_slice = bias orelse x;

        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * 4, 1, 1 },
            &.{ x.binding(0), w_i8.binding(1), scales.binding(2), bias_slice.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(LinearI8Params, &params, 5)},
        );
    }

    /// Encodes FP32 -> FP16 elementwise conversion for W8A16 NAX inputs.
    pub fn encodeCastF32ToF16(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        src_f32: BufferSlice,
        dst_f16: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.cast_f32_to_f16 orelse return error.Metal4Unavailable);
        const count_u32 = try checkedU32(count);
        const tg_x: u64 = @min(@as(u64, @intCast(count)), @min(@as(u64, 256), pipe.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            pipe,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ src_f32.binding(0), dst_f16.binding(1) },
            &.{BytesBinding.fromValue(u32, &count_u32, 2)},
        );
    }

    /// Encodes Apple M5+ NAX W8A16 per-row INT8 GEMM (`half` x `int8_t` -> `float` via
    /// `mpp::tensor_ops::matmul2d`), auto-selecting per-SIMD-group split-K `16x64` (`m <= 16`),
    /// `32x64` (`m <= 32`), or swizzled `64x128` (`m > 32`) output tiles for peak M5 Max NAX occupancy.
    pub fn encodeMatmulNaxPerRowF16(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;

        if (m <= 16) {
            if (self.matmul_i8_nax_f16_m16_f32) |*p| {
                return encodeMatmulNaxPerRowF16WithTile(p, 16, 64, enc, x_f16, w_i8, scales, bias, out, m, n, k);
            }
        } else if (m <= 32) {
            if (self.matmul_i8_nax_f16_m32_f32) |*p| {
                return encodeMatmulNaxPerRowF16WithTile(p, 32, 64, enc, x_f16, w_i8, scales, bias, out, m, n, k);
            }
        }
        const pipe = &(self.matmul_i8_nax_f16_f32 orelse return error.Metal4Unavailable);
        return encodeMatmulNaxPerRowF16WithTile(pipe, 64, 128, enc, x_f16, w_i8, scales, bias, out, m, n, k);
    }

    pub fn encodeMatmulNaxPerRowF16Tile64(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_nax_f16_f32 orelse return error.Metal4Unavailable);
        return encodeMatmulNaxPerRowF16WithTile(pipe, 64, 128, enc, x_f16, w_i8, scales, bias, out, m, n, k);
    }

    fn encodeMatmulNaxPerRowF16WithTile(
        pipe: *const Pipeline,
        tile_m: u64,
        tile_n: u64,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w == 0) return error.InvalidThreadgroupSize;

        const pad_align: usize = @intCast(tile_m);
        const padded_m = std.mem.alignForward(usize, m, pad_align);
        const x_avail = if (x_f16.buffer.logical_bytes > x_f16.offset) x_f16.buffer.logical_bytes - x_f16.offset else 0;
        const x_padded_flag: u32 = if ((tile_m == 16 or tile_m == 32) and padded_m > m and x_avail >= padded_m * k * @sizeOf(u16)) 2 else 0;

        const params = LinearI8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .group_size = try checkedU32(k),
            .num_groups = 1,
            .has_bias = (if (bias != null) @as(u32, 1) else 0) | x_padded_flag,
        };

        const tg_grid_x: u64 = divCeilU64(@intCast(n), tile_n);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), tile_m);
        const bias_slice = bias orelse x_f16;

        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * 4, 1, 1 },
            &.{ x_f16.binding(0), w_i8.binding(1), scales.binding(2), bias_slice.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(LinearI8Params, &params, 5)},
        );
    }

    /// Auto-dispatches per-row INT8 linear projection based on live hardware capabilities and `M`:
    /// - `m == 1` -> bandwidth-optimized `matvec_i8_per_row_f32`
    /// - `m >= nax_min_m` on Apple10 + Metal 4 -> M5+ NAX `matmul_i8_nax_f32`
    /// - otherwise -> baseline `matmul_i8_per_row_f32`
    pub fn encodeLinearPerRow(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (m == 1) {
            return self.encodeMatvecPerRow(enc, x, w_i8, scales, bias, out, m, n, k);
        }
        if (m <= 4) {
            return self.encodeMatvecPerRowSmallM(enc, x, w_i8, scales, bias, out, m, n, k);
        }
        if (m >= nax_min_m and self.hasNax()) {
            return self.encodeMatmulNaxPerRow(enc, x, w_i8, scales, bias, out, m, n, k);
        }
        return self.encodeMatmulPerRow(enc, x, w_i8, scales, bias, out, m, n, k);
    }

    /// Auto-dispatches group-wise INT8 linear projection:
    /// - `m == 1` -> `matvec_i8_group_f32`
    /// - `m > 1` -> `matmul_i8_group_f32`
    pub fn encodeLinearGroup(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (m == 1) {
            return self.encodeMatvecGroup(enc, x, w_i8, scales, bias, out, m, n, k, group_size);
        }
        return self.encodeMatmulGroup(enc, x, w_i8, scales, bias, out, m, n, k, group_size);
    }

    /// Auto-dispatches using a `MetalQuantizedMatrixI8` descriptor (including unified HINT8 weights).
    pub fn encodeLinear(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: *const MetalQuantizedMatrixI8,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
    ) MetalError!void {
        if (w.is_hint8) {
            if (w.isHint8Pc()) {
                return self.encodeLinearHint8Pc(enc, x, w.weightsSlice(), w.scalesSlice(), bias, out, m, w.rows, w.cols, w.hint8_seed);
            }
            if (m == 1) {
                return self.encodeGemvHint8Inline(enc, x, w.weightsSlice(), w.scalesSlice(), bias, out, 1, w.rows, w.cols, w.hint8_seed);
            }
            if (self.hasHint8InlineNax()) {
                return self.encodeMatmulI8Hint8Inline(enc, x, w.weightsSlice(), w.scalesSlice(), bias, out, m, w.rows, w.cols, w.hint8_seed);
            }
            return self.encodeGemvHint8Inline(enc, x, w.weightsSlice(), w.scalesSlice(), bias, out, m, w.rows, w.cols, w.hint8_seed);
        }
        return switch (w.scheme) {
            .per_row => self.encodeLinearPerRow(enc, x, w.weightsSlice(), w.scalesSlice(), bias, out, m, w.rows, w.cols),
            .per_group => self.encodeLinearGroup(enc, x, w.weightsSlice(), w.scalesSlice(), bias, out, m, w.rows, w.cols, w.group_size),
        };
    }

    /// Unified linear dispatcher for both standard per-row/per-group `.i8` and unified HINT8 weights:
    /// - `M == 1` on HINT8 -> `rotate_hint8` + `gemv_hint8_prerotated` (or inline fallback)
    /// - `M in 2..63` on HINT8 -> Narrow Split-K W8A8 NAX
    /// - `M >= 64` on HINT8 -> Layout-S W8A8 NAX
    pub fn encodeLinearAny(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        x_rot_scratch: ?BufferSlice,
        x_i8_scratch: ?BufferSlice,
        x_scales_scratch: ?BufferSlice,
        w: *const MetalQuantizedMatrixI8,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
    ) MetalError!void {
        if (m == 0 or w.rows == 0) return;
        if (w.is_hint8) {
            const view = MetalW8A8HadamardMatrix{
                .weights = w.weights,
                .scales = w.scales,
                .rows = w.rows,
                .cols = w.cols,
                .num_blocks = w.cols / w8a8_hadamard_block_size,
                .seed = w.hint8_seed,
                .weights_offset = w.weights_offset,
                .scales_offset = w.scales_offset,
                .owns_buffers = false,
                .is_per_channel = (w.scheme == .per_row),
            };
            return self.encodeMatmulAny(enc, x_f32, x_rot_scratch, x_i8_scratch, x_scales_scratch, &view, bias, out, m);
        }
        return self.encodeLinear(enc, x_f32, w, bias, out, m);
    }

    /// Encodes in-register 256-point signed block Walsh-Hadamard rotation (`FP32 -> FP32`).
    pub fn encodeRotateHint8B256(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        out_rot: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.rotate_hint8_b256_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = 0,
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = 0,
            .seed = seed,
        };
        const simd_groups: u64 = if (m == 1) 1 else 4;
        const tg_grid_x: u64 = @intCast(num_blocks);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), simd_groups);
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f32.binding(0), out_rot.binding(1) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 2)},
        );
    }

    /// Encodes fused `RMSNorm(x, w, eps)` + signed 256-pt FWHT rotation (`FP32 -> FP32`) in ONE dispatch.
    pub fn encodeRmsNormRotateHint8B256(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        norm_w: BufferSlice,
        out_rot: BufferSlice,
        m: usize,
        k: usize,
        eps: f32,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.rmsnorm_rotate_hint8_b256_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = RmsNormFwhtParams{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .eps = eps,
            .seed = seed,
        };
        const tg_threads: u64 = @min(@as(u64, 256), pipe.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(m), 1, 1 },
            .{ tg_threads, 1, 1 },
            &.{ x_f32.binding(0), norm_w.binding(1), out_rot.binding(2) },
            &.{BytesBinding.fromValue(RmsNormFwhtParams, &params, 3)},
        );
    }

    /// Encodes fused `residual_out = a + b` + `RMSNorm` + signed 256-pt FWHT rotation (`FP32 -> FP32`).
    pub fn encodeResidualAddRmsNormRotateHint8B256(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        a_f32: BufferSlice,
        b_f32: BufferSlice,
        norm_w: BufferSlice,
        residual_out: BufferSlice,
        out_rot: BufferSlice,
        m: usize,
        k: usize,
        eps: f32,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.residual_add_rmsnorm_rotate_hint8_b256_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = RmsNormFwhtParams{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .eps = eps,
            .seed = seed,
        };
        const tg_threads: u64 = @min(@as(u64, 256), pipe.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(m), 1, 1 },
            .{ tg_threads, 1, 1 },
            &.{ a_f32.binding(0), b_f32.binding(1), norm_w.binding(2), residual_out.binding(3), out_rot.binding(4) },
            &.{BytesBinding.fromValue(RmsNormFwhtParams, &params, 5)},
        );
    }

    /// Encodes in-register 256-point signed block Walsh-Hadamard transform + hardened symmetric INT8 quantization.
    /// Outputs `out_i8 [m, k]` and block-major `out_scales [k / 256, m]`.
    pub fn encodeFwhtQuantizeI8B256(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.fwht_quantize_i8_b256_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = 0,
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = 0,
            .seed = seed,
        };

        const simd_groups: u64 = 4;
        const tg_grid_x: u64 = @intCast(num_blocks);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), simd_groups);

        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f32.binding(0), out_i8.binding(1), out_scales.binding(2) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 3)},
        );
    }

    /// Encodes hardened fused `SiLU(gate) * up` + signed 256-pt FWHT + symmetric INT8 quantization.
    pub fn encodeSiluMulFwhtI8B256(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        gate: BufferSlice,
        up: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.silu_mul_fwht_i8_b256_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = 0,
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = 0,
            .seed = seed,
        };
        const simd_groups: u64 = 4;
        const tg_grid_x: u64 = @intCast(num_blocks);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), simd_groups);
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ gate.binding(0), up.binding(1), out_i8.binding(2), out_scales.binding(3) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 4)},
        );
    }

    pub fn encodeFwhtQuantizeI8Pc(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.fwht_quantize_i8_pc_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = 0,
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = 0,
            .seed = seed,
        };
        const max_sgs: u64 = @min(@as(u64, 32), pipe.max_total_threads_per_threadgroup / simd_w);
        const min_single_pass_sgs: u64 = divCeilU64(@intCast(num_blocks), 3);
        const simd_groups: u64 = if (m >= 32)
            @max(@as(u64, 1), @min(max_sgs, min_single_pass_sgs))
        else
            @max(@as(u64, 1), @min(max_sgs, @as(u64, @intCast(num_blocks))));
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(m), 1, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f32.binding(0), out_i8.binding(1), out_scales.binding(2) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 3)},
        );
    }

    pub fn encodeFwhtQuantizeI8PcF16(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.fwht_quantize_i8_pc_f16 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = 0,
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = 0,
            .seed = seed,
        };
        const max_sgs: u64 = @min(@as(u64, 32), pipe.max_total_threads_per_threadgroup / simd_w);
        const min_single_pass_sgs: u64 = divCeilU64(@intCast(num_blocks), 3);
        const simd_groups: u64 = if (m >= 32)
            @max(@as(u64, 1), @min(max_sgs, min_single_pass_sgs))
        else
            @max(@as(u64, 1), @min(max_sgs, @as(u64, @intCast(num_blocks))));
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(m), 1, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f16.binding(0), out_i8.binding(1), out_scales.binding(2) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 3)},
        );
    }

    pub fn encodeSiluMulFwhtI8Pc(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        gate: BufferSlice,
        up: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = 0,
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = 0,
            .seed = seed,
        };
        if (self.silu_mul_fwht_i8_pc_single3_f32) |*p3| {
            const simd_w: u64 = p3.thread_execution_width;
            if (simd_w == 32) {
                const max_sgs: u64 = @min(@as(u64, 32), p3.max_total_threads_per_threadgroup / simd_w);
                const min_single_pass_sgs: u64 = divCeilU64(@intCast(num_blocks), 3);
                if (min_single_pass_sgs <= max_sgs) {
                    const simd_groups: u64 = if (m >= 32)
                        @max(@as(u64, 1), min_single_pass_sgs)
                    else
                        @max(@as(u64, 1), @min(max_sgs, @as(u64, @intCast(num_blocks))));
                    try enc.dispatchThreadgroups(
                        p3,
                        .{ @intCast(m), 1, 1 },
                        .{ simd_w * simd_groups, 1, 1 },
                        &.{ gate.binding(0), up.binding(1), out_i8.binding(2), out_scales.binding(3) },
                        &.{BytesBinding.fromValue(LinearW8A8Params, &params, 4)},
                    );
                    return;
                }
            }
        }
        const pipe = &(self.silu_mul_fwht_i8_pc_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const max_sgs: u64 = @min(@as(u64, 32), pipe.max_total_threads_per_threadgroup / simd_w);
        const simd_groups: u64 = @max(@as(u64, 1), @min(max_sgs, @as(u64, @intCast(num_blocks))));
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(m), 1, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ gate.binding(0), up.binding(1), out_i8.binding(2), out_scales.binding(3) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 4)},
        );
    }

    /// Multi-TG 2-stage HINT8-PC `SiLU(gate) * up + FWHT256 -> INT8` for large `K` (e.g. `FF=17408`)
    /// at small `M` (`M <= 16`). Writes rotated FP32 to `rot_scratch` (may alias `gate` in-place)
    /// and partial amax to `part_amax` (`[M, divCeil(num_blocks, 4)]` floats), saturating all 40 cores.
    pub fn encodeSiluMulFwhtI8PcSplit(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        gate: BufferSlice,
        up: BufferSlice,
        rot_scratch: BufferSlice,
        part_amax: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const p1 = &(self.silu_mul_fwht_rot_amax_f32 orelse return self.encodeSiluMulFwhtI8Pc(enc, gate, up, out_i8, out_scales, m, k, seed));
        const p2 = &(self.quantize_f32_pc_from_part_amax orelse return self.encodeSiluMulFwhtI8Pc(enc, gate, up, out_i8, out_scales, m, k, seed));
        const simd_w: u64 = p1.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const num_blocks = k / w8a8_hadamard_block_size;
        const sgs_per_tg: usize = 4;
        const num_tgs = (num_blocks + sgs_per_tg - 1) / sgs_per_tg;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(num_tgs),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = 0,
            .seed = seed,
        };
        try enc.dispatchThreadgroups(
            p1,
            .{ @intCast(num_tgs), @intCast(m), 1 },
            .{ simd_w * sgs_per_tg, 1, 1 },
            &.{ gate.binding(0), up.binding(1), rot_scratch.binding(2), part_amax.binding(3) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 4)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            p2,
            .{ @intCast(num_tgs), @intCast(m), 1 },
            .{ simd_w * sgs_per_tg, 1, 1 },
            &.{ rot_scratch.binding(0), part_amax.binding(1), out_i8.binding(2), out_scales.binding(3) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 4)},
        );
    }

    pub fn hasSigmoidGateFwhtPc(self: *const Int8KernelLib) bool {
        return self.sigmoid_gate_fwht_quantize_i8_pc_f32 != null;
    }

    pub fn encodeSigmoidGateFwhtQuantizeI8Pc(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        gate_f32: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.sigmoid_gate_fwht_quantize_i8_pc_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = 0,
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = 0,
            .seed = seed,
        };
        const max_sgs: u64 = @min(@as(u64, 32), pipe.max_total_threads_per_threadgroup / simd_w);
        const min_single_pass_sgs: u64 = divCeilU64(@intCast(num_blocks), 3);
        const simd_groups: u64 = if (m >= 32)
            @max(@as(u64, 1), @min(max_sgs, min_single_pass_sgs))
        else
            @max(@as(u64, 1), @min(max_sgs, @as(u64, @intCast(num_blocks))));
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(m), 1, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f32.binding(0), gate_f32.binding(1), out_i8.binding(2), out_scales.binding(3) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 4)},
        );
    }

    pub fn hasSigmoidGateRotateHint8(self: *const Int8KernelLib) bool {
        return self.sigmoid_gate_rotate_hint8_b256_f32 != null;
    }

    pub fn encodeSigmoidGateRotateHint8B256(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        gate_f32: BufferSlice,
        x_rot: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.sigmoid_gate_rotate_hint8_b256_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = 0,
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = 0,
            .seed = seed,
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_blocks), @intCast(m), 1 },
            .{ simd_w, 1, 1 },
            &.{ x_f32.binding(0), gate_f32.binding(1), x_rot.binding(2) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 3)},
        );
    }

    /// Encodes single-dispatch fused `RMSNorm(x, w, eps)` -> signed 256-pt FWHT -> symmetric INT8 + `[K/256, M]` scales.
    pub fn encodeRmsNormFwhtQuantizeI8B256(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        norm_w: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        m: usize,
        k: usize,
        eps: f32,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.rmsnorm_fwht_quantize_i8_b256_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = RmsNormFwhtParams{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .eps = eps,
            .seed = seed,
        };
        const max_sgs: u64 = @min(@as(u64, 32), pipe.max_total_threads_per_threadgroup / simd_w);
        const min_single_pass_sgs: u64 = divCeilU64(@intCast(num_blocks), 3);
        const simd_groups: u64 = if (m >= 32)
            @max(@as(u64, 1), @min(max_sgs, min_single_pass_sgs))
        else
            @max(@as(u64, 1), @min(max_sgs, @as(u64, @intCast(num_blocks))));
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(m), 1, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f32.binding(0), norm_w.binding(1), out_i8.binding(2), out_scales.binding(3) },
            &.{BytesBinding.fromValue(RmsNormFwhtParams, &params, 4)},
        );
    }

    pub fn encodeRmsNormFwhtQuantizeI8Pc(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        norm_w: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        m: usize,
        k: usize,
        eps: f32,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.rmsnorm_fwht_quantize_i8_pc_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = RmsNormFwhtParams{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .eps = eps,
            .seed = seed,
        };
        const max_sgs: u64 = @min(@as(u64, 32), pipe.max_total_threads_per_threadgroup / simd_w);
        const min_single_pass_sgs: u64 = divCeilU64(@intCast(num_blocks), 3);
        const simd_groups: u64 = if (m >= 32)
            @max(@as(u64, 1), @min(max_sgs, min_single_pass_sgs))
        else
            @max(@as(u64, 1), @min(max_sgs, @as(u64, @intCast(num_blocks))));
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(m), 1, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f32.binding(0), norm_w.binding(1), out_i8.binding(2), out_scales.binding(3) },
            &.{BytesBinding.fromValue(RmsNormFwhtParams, &params, 4)},
        );
    }

    /// Encodes single-dispatch fused `residual_out = a + b` -> `RMSNorm` -> signed 256-pt FWHT -> symmetric INT8.
    pub fn encodeResidualAddRmsNormFwhtI8B256(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        a_f32: BufferSlice,
        b_f32: BufferSlice,
        norm_w: BufferSlice,
        residual_out: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        m: usize,
        k: usize,
        eps: f32,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.residual_add_rmsnorm_fwht_i8_b256_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = RmsNormFwhtParams{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .eps = eps,
            .seed = seed,
        };
        const max_sgs: u64 = @min(@as(u64, 32), pipe.max_total_threads_per_threadgroup / simd_w);
        const min_single_pass_sgs: u64 = divCeilU64(@intCast(num_blocks), 3);
        const simd_groups: u64 = if (m >= 32)
            @max(@as(u64, 1), @min(max_sgs, min_single_pass_sgs))
        else
            @max(@as(u64, 1), @min(max_sgs, @as(u64, @intCast(num_blocks))));
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(m), 1, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ a_f32.binding(0), b_f32.binding(1), norm_w.binding(2), residual_out.binding(3), out_i8.binding(4), out_scales.binding(5) },
            &.{BytesBinding.fromValue(RmsNormFwhtParams, &params, 6)},
        );
    }

    pub fn encodeResidualAddRmsNormFwhtI8Pc(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        a_f32: BufferSlice,
        b_f32: BufferSlice,
        norm_w: BufferSlice,
        residual_out: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        m: usize,
        k: usize,
        eps: f32,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.residual_add_rmsnorm_fwht_i8_pc_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = RmsNormFwhtParams{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .eps = eps,
            .seed = seed,
        };
        const max_sgs: u64 = @min(@as(u64, 32), pipe.max_total_threads_per_threadgroup / simd_w);
        const min_single_pass_sgs: u64 = divCeilU64(@intCast(num_blocks), 3);
        const simd_groups: u64 = if (m >= 32)
            @max(@as(u64, 1), @min(max_sgs, min_single_pass_sgs))
        else
            @max(@as(u64, 1), @min(max_sgs, @as(u64, @intCast(num_blocks))));
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(m), 1, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ a_f32.binding(0), b_f32.binding(1), norm_w.binding(2), residual_out.binding(3), out_i8.binding(4), out_scales.binding(5) },
            &.{BytesBinding.fromValue(RmsNormFwhtParams, &params, 6)},
        );
    }

    /// Encodes bandwidth-optimal pre-rotated HINT8 GEMV (`uint4` coalesced loads, block-major scales, zero barriers).
    /// Auto-routes `M in 2..hint8_small_m_max` to register-tiled small-M GEMV reading each weight row ONCE across M.
    pub fn encodeGemvHint8PreRotated(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const use_small_m = (m >= 2 and m <= hint8_small_m_max and self.gemv_hint8_prerotated_small_m_f32 != null);
        const pipe = if (use_small_m)
            &self.gemv_hint8_prerotated_small_m_f32.?
        else
            &(self.gemv_hint8_prerotated_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = if (bias != null) 1 else 0,
            .seed = default_hadamard_seed,
        };
        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), rows_per_tg);
        const tg_grid_y: u64 = if (use_small_m) 1 else @intCast(m);
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_rot.binding(0), w_i8.binding(1), w_scales.binding(2), bias_slice.binding(3), out_f32.binding(4) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 5)},
        );
    }

    /// Encodes HINT8-PC (single per-channel scale per row) pre-rotated GEMV.
    pub fn encodeGemvHint8PcPreRotated(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const use_small_m = (m >= 2 and self.gemv_hint8_pc_prerotated_small_m_f32 != null);
        const pipe = if (use_small_m)
            &self.gemv_hint8_pc_prerotated_small_m_f32.?
        else
            &(self.gemv_hint8_pc_prerotated_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = if (bias != null) 1 else 0,
            .seed = default_hadamard_seed,
        };
        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = if (use_small_m) simd_groups else simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), rows_per_tg);
        const tg_grid_y: u64 = if (use_small_m) divCeilU64(@intCast(m), 8) else @intCast(m);
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_rot.binding(0), w_i8.binding(1), w_scales.binding(2), bias_slice.binding(3), out_f32.binding(4) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 5)},
        );
    }

    pub fn encodeGemvHint8PcPreRotatedAddResidual(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        residual: BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const use_small_m = (m >= 2 and self.gemv_hint8_pc_prerotated_add_residual_small_m_f32 != null);
        const pipe = if (use_small_m)
            &self.gemv_hint8_pc_prerotated_add_residual_small_m_f32.?
        else
            &(self.gemv_hint8_pc_prerotated_add_residual_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .has_bias = if (bias != null) 1 else 0,
            .seed = default_hadamard_seed,
        };
        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = if (use_small_m) simd_groups else simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), rows_per_tg);
        const tg_grid_y: u64 = if (use_small_m) divCeilU64(@intCast(m), 8) else @intCast(m);
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_rot.binding(0), w_i8.binding(1), w_scales.binding(2), bias_slice.binding(3), residual.binding(4), out_f32.binding(5) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 6)},
        );
    }

    pub fn encodeGemvHint8PcPreRotatedSwiGlu(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        w_gate: BufferSlice,
        s_gate: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const use_small_m = (m >= 2 and self.gemv_hint8_pc_prerotated_swiglu_small_m_f32 != null);
        const pipe = if (use_small_m)
            &self.gemv_hint8_pc_prerotated_swiglu_small_m_f32.?
        else
            &(self.gemv_hint8_pc_prerotated_swiglu_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .has_bias = 0,
            .seed = default_hadamard_seed,
        };
        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = if (use_small_m) simd_groups else simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), rows_per_tg);
        const tg_grid_y: u64 = if (use_small_m) divCeilU64(@intCast(m), 8) else @intCast(m);
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_rot.binding(0), w_gate.binding(1), s_gate.binding(2), w_up.binding(3), s_up.binding(4), out_f32.binding(5) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 6)},
        );
    }

    pub fn encodeGemvHint8PcPreRotatedStacked(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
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
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const use_small_m = (m >= 2 and self.gemv_hint8_pc_prerotated_stacked_small_m_f32 != null);
        const pipe = if (use_small_m)
            &self.gemv_hint8_pc_prerotated_stacked_small_m_f32.?
        else
            &(self.gemv_hint8_pc_prerotated_stacked_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        var total_n: usize = 0;
        var sr_u32: [4]u32 = .{ 0, 0, 0, 0 };
        var so_u32: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..num_slices) |i| {
            total_n += slice_rows[i];
            sr_u32[i] = try checkedU32(slice_rows[i]);
            so_u32[i] = try checkedU32(scale_elem_offsets[i]);
        }
        if (total_n == 0) return;
        const params = StackedHint8Params{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .num_slices = try checkedU32(num_slices),
            .slice_rows = sr_u32,
            .scale_offsets = so_u32,
            .out_mode = if (contiguous_out) 1 else 0,
        };
        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = if (use_small_m) simd_groups else simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(total_n), rows_per_tg);
        const tg_grid_y: u64 = if (use_small_m) divCeilU64(@intCast(m), 8) else @intCast(m);
        const o1 = out1 orelse out0;
        const o2 = out2 orelse out0;
        const o3 = out3 orelse out0;
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_rot.binding(0), w_stacked.binding(1), s_stacked.binding(2), out0.binding(3), o1.binding(4), o2.binding(5), o3.binding(6) },
            &.{BytesBinding.fromValue(StackedHint8Params, &params, 7)},
        );
    }

    /// Encodes pre-rotated HINT8 GEMV + fused residual add (`out = residual + x_rot @ W_hint8^T`).
    pub fn encodeGemvHint8PreRotatedAddResidual(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        residual: BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const use_small_m = (m >= 2 and m <= hint8_small_m_max and self.gemv_hint8_prerotated_add_residual_small_m_f32 != null);
        const pipe = if (use_small_m)
            &self.gemv_hint8_prerotated_add_residual_small_m_f32.?
        else
            &(self.gemv_hint8_prerotated_add_residual_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = if (bias != null) 1 else 0,
            .seed = default_hadamard_seed,
        };
        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), rows_per_tg);
        const tg_grid_y: u64 = if (use_small_m) 1 else @intCast(m);
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_rot.binding(0), w_i8.binding(1), w_scales.binding(2), bias_slice.binding(3), residual.binding(4), out_f32.binding(5) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 6)},
        );
    }

    /// Encodes fused SwiGLU pre-rotated HINT8 GEMV reading `x_rot` ONCE across `gate` and `up`.
    pub fn encodeGemvHint8PreRotatedSwiGlu(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        w_gate: BufferSlice,
        s_gate: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const use_small_m = (m >= 2 and m <= hint8_small_m_max and self.gemv_hint8_prerotated_swiglu_small_m_f32 != null);
        const pipe = if (use_small_m)
            &self.gemv_hint8_prerotated_swiglu_small_m_f32.?
        else
            &(self.gemv_hint8_prerotated_swiglu_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = 0,
            .seed = default_hadamard_seed,
        };
        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = if (use_small_m) simd_groups else simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), rows_per_tg);
        const tg_grid_y: u64 = if (use_small_m) 1 else @intCast(m);
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_rot.binding(0), w_gate.binding(1), s_gate.binding(2), w_up.binding(3), s_up.binding(4), out_f32.binding(5) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 6)},
        );
    }

    /// Encodes single-dispatch Stacked HINT8 pre-rotated GEMV across 2, 3, or 4 stacked matrices
    /// (`[gate; up]`, `[q; k; v]`, or `[qkv; z; a; b]`) from one contiguous stacked bank.
    pub fn encodeGemvHint8PreRotatedStacked(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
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
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const use_small_m = (m >= 2 and m <= hint8_small_m_max and self.gemv_hint8_prerotated_stacked_small_m_f32 != null);
        const pipe = if (use_small_m)
            &self.gemv_hint8_prerotated_stacked_small_m_f32.?
        else
            &(self.gemv_hint8_prerotated_stacked_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        var total_n: usize = 0;
        var rows_u32: [4]u32 = .{ 0, 0, 0, 0 };
        var sc_u32: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..num_slices) |i| {
            rows_u32[i] = try checkedU32(slice_rows[i]);
            sc_u32[i] = try checkedU32(scale_elem_offsets[i]);
            total_n += slice_rows[i];
        }
        if (total_n == 0) return;

        const params = StackedHint8Params{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .num_slices = try checkedU32(num_slices),
            .slice_rows = rows_u32,
            .scale_offsets = sc_u32,
            .out_mode = if (contiguous_out) 1 else 0,
        };
        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = simd_groups * 2;
        const tg_grid_x: u64 = divCeilU64(@intCast(total_n), rows_per_tg);
        const tg_grid_y: u64 = if (use_small_m) 1 else @intCast(m);
        const o1 = out1 orelse out0;
        const o2 = out2 orelse out0;
        const o3 = out3 orelse out0;
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{
                x_rot.binding(0),
                w_stacked.binding(1),
                s_stacked.binding(2),
                out0.binding(3),
                o1.binding(4),
                o2.binding(5),
                o3.binding(6),
            },
            &.{BytesBinding.fromValue(StackedHint8Params, &params, 7)},
        );
    }

    /// Encodes inline-FWHT HINT8 GEMV (zero external scratch; accepts unrotated FP32 `x`).
    pub fn encodeGemvHint8Inline(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.gemv_hint8_inline_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .has_bias = if (bias != null) 1 else 0,
            .seed = seed,
        };
        const simd_groups: u64 = 4;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), simd_groups * 2);
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, @intCast(m), 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f32.binding(0), w_i8.binding(1), w_scales.binding(2), bias_slice.binding(3), out_f32.binding(4) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 5)},
        );
    }

    /// Encodes inline-FWHT HINT8-PC GEMV (zero external scratch; accepts unrotated FP32 `x`
    /// and per-channel `[n]` FP32 scales `scales_pc`). Works for `m == 1` or small `m` on all Apple Silicon GPUs.
    pub fn encodeGemvHint8PcInline(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        w_i8: BufferSlice,
        scales_pc: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.gemv_hint8_pc_inline_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .has_bias = if (bias != null) 1 else 0,
            .seed = seed,
        };
        const simd_groups: u64 = 4;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), simd_groups * 2);
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, @intCast(m), 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f32.binding(0), w_i8.binding(1), scales_pc.binding(2), bias_slice.binding(3), out_f32.binding(4) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 5)},
        );
    }

    /// Encodes inline-FWHT HINT8 GEMV accepting unrotated FP16 `x_f16` (zero external scratch).
    pub fn encodeGemvHint8InlineF16In(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.gemv_hint8_inline_f16in_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .has_bias = if (bias != null) 1 else 0,
            .seed = seed,
        };
        const simd_groups: u64 = 4;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), simd_groups * 2);
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, @intCast(m), 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f16.binding(0), w_i8.binding(1), w_scales.binding(2), bias_slice.binding(3), out_f32.binding(4) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 5)},
        );
    }

    /// Encodes inline-FWHT HINT8 GEMV + fused residual add (zero external scratch).
    pub fn encodeGemvHint8InlineAddResidual(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        residual: BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.gemv_hint8_inline_add_residual_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .has_bias = if (bias != null) 1 else 0,
            .seed = seed,
        };
        const simd_groups: u64 = 4;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), simd_groups * 2);
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, @intCast(m), 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f32.binding(0), w_i8.binding(1), w_scales.binding(2), bias_slice.binding(3), residual.binding(4), out_f32.binding(5) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 6)},
        );
    }

    /// Encodes inline-FWHT HINT8 fused SwiGLU GEMV (zero external scratch).
    pub fn encodeGemvHint8InlineSwiGlu(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        w_gate: BufferSlice,
        s_gate: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.gemv_hint8_inline_swiglu_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .has_bias = 0,
            .seed = seed,
        };
        const simd_groups: u64 = 4;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), simd_groups * 2);
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, @intCast(m), 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f32.binding(0), w_gate.binding(1), s_gate.binding(2), w_up.binding(3), s_up.binding(4), out_f32.binding(5) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 6)},
        );
    }

    /// Encodes Layout-S (4 independent per-SG `32x64` tiles covering `64x128`, zero TG memory/barriers,
    /// `8x8` L2 swizzle) native `int8_t x int8_t -> int32_t` W8A8 Block-256 NAX GEMM.
    pub fn encodeMatmulI8W8A8HadamardB256LayoutS(
        self: *const Int8KernelLib,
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
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_w8a8_nax_b256_layouts_f32 orelse return error.Metal4Unavailable);
        return encodeW8A8NaxGrid(pipe, 64, 128, 4, enc, x_i8, x_scales, w_i8, w_scales, bias, out_f32, m, n, k);
    }

    pub fn encodeMatmulI8W8A8Pc(
        self: *const Int8KernelLib,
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
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        if (m < 48) {
            if (n >= 8192) {
                if (self.matmul_i8_w8a8_nax_pc_narrow_nosram_f32) |*pipe_nosram| {
                    return encodeW8A8NaxGrid(pipe_nosram, 16, 128, 4, enc, x_i8, x_scales, w_i8, w_scales, bias, out_f32, m, n, k);
                }
            }
            const num_blocks = k / w8a8_hadamard_block_size;
            if (num_blocks < 8 or ((num_blocks % 4) == 0 and (num_blocks % 8) != 0)) {
                if (self.matmul_i8_w8a8_nax_pc_narrow_16x32_sg4_f32) |*pipe_sg4| {
                    return encodeW8A8NaxGrid(pipe_sg4, 16, 32, 4, enc, x_i8, x_scales, w_i8, w_scales, bias, out_f32, m, n, k);
                }
            }
            const pipe = &(self.matmul_i8_w8a8_nax_pc_narrow_16x32_f32 orelse return error.Metal4Unavailable);
            return encodeW8A8NaxGrid(pipe, 16, 32, 8, enc, x_i8, x_scales, w_i8, w_scales, bias, out_f32, m, n, k);
        }
        const pipe = &(self.matmul_i8_w8a8_nax_pc_layouts_f32 orelse return error.Metal4Unavailable);
        return encodeW8A8NaxGrid(pipe, 64, 128, 4, enc, x_i8, x_scales, w_i8, w_scales, bias, out_f32, m, n, k);
    }

    pub fn hasW8A8PcPrefill128x128Sg8(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and
            self.matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32 != null and
            self.matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32 != null;
    }

    pub fn encodeMatmulI8W8A8PcPrefill128x128Sg8(
        self: *const Int8KernelLib,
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
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32 orelse return error.Metal4Unavailable);
        return encodeW8A8NaxGrid(pipe, 128, 128, 8, enc, x_i8, x_scales, w_i8, w_scales, bias, out_f32, m, n, k);
    }

    pub fn encodeMatmulI8W8A8PcPrefillStacked4128x128Sg8(
        self: *const Int8KernelLib,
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
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32 orelse return error.Metal4Unavailable);
        return encodeW8A8NaxStacked4Grid(
            pipe,
            128,
            128,
            8,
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

    pub fn encodeMatmulI8W8A8PcStacked4(
        self: *const Int8KernelLib,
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
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        if (m < 48) {
            var total_n: usize = 0;
            for (0..num_slices) |si| total_n += slice_rows[si];
            if (total_n >= 24576) {
                if (self.matmul_i8_w8a8_nax_pc_narrow_stacked4_nosram_f32) |*pipe_nosram| {
                    return encodeW8A8NaxStacked4Grid(
                        pipe_nosram,
                        16,
                        128,
                        4,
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
            }
            const num_blocks = k / w8a8_hadamard_block_size;
            const use_sg4 = ((num_blocks < 8 or ((num_blocks % 4) == 0 and (num_blocks % 8) != 0)) and
                self.matmul_i8_w8a8_nax_pc_narrow_stacked4_sg4_f32 != null);
            const pipe = if (use_sg4)
                &self.matmul_i8_w8a8_nax_pc_narrow_stacked4_sg4_f32.?
            else
                &(self.matmul_i8_w8a8_nax_pc_narrow_stacked4_f32 orelse return error.Metal4Unavailable);
            return encodeW8A8NaxStacked4Grid(
                pipe,
                16,
                32,
                if (use_sg4) 4 else 8,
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
        const pipe = &(self.matmul_i8_w8a8_nax_pc_layouts_stacked4_f32 orelse return error.Metal4Unavailable);
        return encodeW8A8NaxStacked4Grid(
            pipe,
            64,
            128,
            4,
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

    /// Encodes Narrow Split-K (`M = 2..63`) W8A8 Block-256 NAX GEMM.
    /// Uses 8-SG Split-K `16x32` when `k >= 2048` (2x TG occupancy on 27B projections),
    /// otherwise 4-SG Split-K `16x64`. Automatically enables static-slice `M_padded` when `x_i8` has headroom.
    pub fn encodeMatmulI8W8A8HadamardB256Narrow(
        self: *const Int8KernelLib,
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
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        if (k >= 2048) {
            if (self.matmul_i8_w8a8_nax_b256_narrow_16x32_f32) |*pipe16x32| {
                return encodeW8A8NaxGrid(pipe16x32, 16, 32, 8, enc, x_i8, x_scales, w_i8, w_scales, bias, out_f32, m, n, k);
            }
        }
        const pipe = &(self.matmul_i8_w8a8_nax_b256_narrow_f32 orelse return error.Metal4Unavailable);
        return encodeW8A8NaxGrid(pipe, 16, 64, 4, enc, x_i8, x_scales, w_i8, w_scales, bias, out_f32, m, n, k);
    }

    /// Encodes Narrow Split-K (`M < 64`, `16x32` 8-SG) W8A8 NAX GEMM + fused residual add
    /// (`out = residual + x_i8 @ W_i8^T`), eliminating a separate residual-add dispatch and barrier.
    pub fn encodeMatmulI8W8A8HadamardB256NarrowAddResidual(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        residual: BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_w8a8_nax_b256_narrow_add_residual_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w == 0) return error.InvalidThreadgroupSize;

        const padded_m = std.mem.alignForward(usize, m, 16);
        const x_avail = if (x_i8.buffer.logical_bytes > x_i8.offset) x_i8.buffer.logical_bytes - x_i8.offset else 0;
        const x_padded_flag: u32 = if (padded_m > m and x_avail >= padded_m * k) 2 else 0;

        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .has_bias = (if (bias != null) @as(u32, 1) else 0) | x_padded_flag,
            .seed = default_hadamard_seed,
        };
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ divCeilU64(@intCast(n), 32), divCeilU64(@intCast(m), 16), 1 },
            .{ simd_w * 8, 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                w_i8.binding(2),
                w_scales.binding(3),
                bias_slice.binding(4),
                residual.binding(5),
                out_f32.binding(6),
            },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 7)},
        );
    }

    pub fn hasW8A8PcNarrowAddResidual(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and self.matmul_i8_w8a8_nax_pc_narrow_add_residual_f32 != null;
    }

    pub fn encodeMatmulI8W8A8PcNarrowAddResidual(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        residual: BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const num_blocks = k / w8a8_hadamard_block_size;
        const use_sg4 = ((num_blocks < 8 or ((num_blocks % 4) == 0 and (num_blocks % 8) != 0)) and
            self.matmul_i8_w8a8_nax_pc_narrow_add_residual_sg4_f32 != null);
        const pipe = if (use_sg4)
            &self.matmul_i8_w8a8_nax_pc_narrow_add_residual_sg4_f32.?
        else
            &(self.matmul_i8_w8a8_nax_pc_narrow_add_residual_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w == 0) return error.InvalidThreadgroupSize;

        const padded_m = std.mem.alignForward(usize, m, 16);
        const x_avail = if (x_i8.buffer.logical_bytes > x_i8.offset) x_i8.buffer.logical_bytes - x_i8.offset else 0;
        const x_padded_flag: u32 = if (padded_m > m and x_avail >= padded_m * k) 2 else 0;

        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = (if (bias != null) @as(u32, 1) else 0) | x_padded_flag,
            .seed = default_hadamard_seed,
        };
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ divCeilU64(@intCast(n), 32), divCeilU64(@intCast(m), 16), 1 },
            .{ simd_w * (if (use_sg4) @as(u64, 4) else 8), 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                w_i8.binding(2),
                w_scales.binding(3),
                bias_slice.binding(4),
                residual.binding(5),
                out_f32.binding(6),
            },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 7)},
        );
    }

    fn encodeW8A8NaxGrid(
        pipe: *const Pipeline,
        tile_m: u64,
        tile_n: u64,
        num_sgs: u64,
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
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w == 0) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const padded_m = std.mem.alignForward(usize, m, 16);
        const x_avail = if (x_i8.buffer.logical_bytes > x_i8.offset) x_i8.buffer.logical_bytes - x_i8.offset else 0;
        const x_padded_flag: u32 = if (tile_m == 16 and padded_m > m and x_avail >= padded_m * k) 2 else 0;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = (if (bias != null) @as(u32, 1) else 0) | x_padded_flag,
            .seed = default_hadamard_seed,
        };

        const tg_grid_x: u64 = divCeilU64(@intCast(n), tile_n);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), tile_m);
        const bias_slice = bias orelse out_f32;

        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * num_sgs, 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                w_i8.binding(2),
                w_scales.binding(3),
                bias_slice.binding(4),
                out_f32.binding(5),
            },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 6)},
        );
    }

    /// Auto-routing native W8A8 Block-256 NAX GEMM:
    /// - `M < 64` -> Narrow Split-K (`16x64`, 4-SG Split-K)
    /// - `M >= 64` -> Layout-S (`64x128`, 4 independent per-SG `32x64` tiles, zero per-block barriers)
    pub fn encodeMatmulI8W8A8HadamardB256(
        self: *const Int8KernelLib,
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
        if (m < 64 and self.matmul_i8_w8a8_nax_b256_narrow_f32 != null) {
            return self.encodeMatmulI8W8A8HadamardB256Narrow(enc, x_i8, x_scales, w_i8, w_scales, bias, out_f32, m, n, k);
        }
        return self.encodeMatmulI8W8A8HadamardB256LayoutS(enc, x_i8, x_scales, w_i8, w_scales, bias, out_f32, m, n, k);
    }

    /// Encodes Layout-S stacked multi-output W8A8 NAX GEMM directly over a `StackedHint8Bank`
    /// (`[qkv; z; a; b]`, `[q; k; v]`, or `[gate; up]`), sharing `x_i8` reads with zero extra VRAM.
    pub fn encodeMatmulI8W8A8HadamardB256LayoutSStacked4(
        self: *const Int8KernelLib,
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
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_w8a8_nax_b256_layouts_stacked4_f32 orelse return error.Metal4Unavailable);
        return encodeW8A8NaxStacked4Grid(
            pipe,
            64,
            128,
            4,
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

    /// Encodes Narrow Split-K (`M = 2..63`) stacked multi-output W8A8 NAX GEMM directly over a `StackedHint8Bank`.
    pub fn encodeMatmulI8W8A8HadamardB256NarrowStacked4(
        self: *const Int8KernelLib,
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
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_w8a8_nax_b256_narrow_stacked4_f32 orelse return error.Metal4Unavailable);
        return encodeW8A8NaxStacked4Grid(
            pipe,
            16,
            32,
            8,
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

    /// Auto-routing stacked multi-output W8A8 Block-256 NAX GEMM:
    /// - `M < 64` -> `matmul_i8_w8a8_nax_b256_narrow_stacked4_f32` (`16x32` 8-SG Split-K)
    /// - `M >= 64` -> `matmul_i8_w8a8_nax_b256_layouts_stacked4_f32` (`64x128` Layout-S)
    pub fn encodeMatmulI8W8A8HadamardB256Stacked4(
        self: *const Int8KernelLib,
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
        if (m < 64 and self.matmul_i8_w8a8_nax_b256_narrow_stacked4_f32 != null) {
            return self.encodeMatmulI8W8A8HadamardB256NarrowStacked4(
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
        return self.encodeMatmulI8W8A8HadamardB256LayoutSStacked4(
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

    fn encodeW8A8NaxStacked4Grid(
        pipe: *const Pipeline,
        tile_m: u64,
        tile_n: u64,
        num_sgs: u64,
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
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w == 0) return error.InvalidThreadgroupSize;

        var total_n: usize = 0;
        var rows_u32: [4]u32 = .{ 0, 0, 0, 0 };
        var sc_u32: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..num_slices) |i| {
            rows_u32[i] = try checkedU32(slice_rows[i]);
            sc_u32[i] = try checkedU32(scale_elem_offsets[i]);
            total_n += slice_rows[i];
        }
        if (total_n == 0) return;

        const padded_m = std.mem.alignForward(usize, m, 16);
        const x_avail = if (x_i8.buffer.logical_bytes > x_i8.offset) x_i8.buffer.logical_bytes - x_i8.offset else 0;
        const x_padded_flag: u32 = if (tile_m == 16 and padded_m > m and x_avail >= padded_m * k) 2 else 0;

        const params = StackedHint8Params{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .num_slices = try checkedU32(num_slices),
            .slice_rows = rows_u32,
            .scale_offsets = sc_u32,
            .out_mode = (if (contiguous_out) @as(u32, 1) else 0) | x_padded_flag,
        };

        const tg_grid_x: u64 = divCeilU64(@intCast(total_n), tile_n);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), tile_m);
        const o1 = out1 orelse out0;
        const o2 = out2 orelse out0;
        const o3 = out3 orelse out0;

        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * num_sgs, 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                w_stacked.binding(2),
                s_stacked.binding(3),
                out0.binding(4),
                o1.binding(5),
                o2.binding(6),
                o3.binding(7),
            },
            &.{BytesBinding.fromValue(StackedHint8Params, &params, 8)},
        );
    }

    /// Encodes zero-scratch inline-FWHT W8A8 NAX GEMM (`FP32` input -> in-TG FWHT+i8 -> NAX `int8xint8->int32`).
    pub fn encodeMatmulI8Hint8Inline(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_hint8_inline_f32 orelse return error.Metal4Unavailable);
        return encodeHint8InlineNax(pipe, enc, x_f32, w_i8, w_scales, bias, out_f32, m, n, k, seed);
    }

    /// Encodes zero-scratch inline-FWHT W8A8 NAX GEMM (`FP16` input -> in-TG FWHT+i8 -> NAX `int8xint8->int32`).
    pub fn encodeMatmulI8Hint8InlineF16In(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_hint8_inline_f16in_f32 orelse return error.Metal4Unavailable);
        return encodeHint8InlineNax(pipe, enc, x_f16, w_i8, w_scales, bias, out_f32, m, n, k, seed);
    }

    /// Encodes zero-scratch inline-FWHT HINT8-PC W8A8 NAX GEMM (`FP32` input -> in-TG FWHT+i8 -> NAX `int8xint8->int32`
    /// with `[n]` per-channel FP32 `scales_pc`). Returns `error.Metal4Unavailable` on pre-Apple10 GPUs.
    pub fn encodeMatmulHint8PcInline(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        w_i8: BufferSlice,
        scales_pc: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_hint8_pc_inline_f32 orelse return error.Metal4Unavailable);
        return encodeHint8InlineNax(pipe, enc, x_f32, w_i8, scales_pc, bias, out_f32, m, n, k, seed);
    }

    /// Encodes zero-scratch inline-FWHT HINT8-PC W8A8 NAX GEMM (`FP16` input, `[n]` per-channel `scales_pc`).
    pub fn encodeMatmulHint8PcInlineF16In(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_i8: BufferSlice,
        scales_pc: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_hint8_pc_inline_f16in_f32 orelse return error.Metal4Unavailable);
        return encodeHint8InlineNax(pipe, enc, x_f16, w_i8, scales_pc, bias, out_f32, m, n, k, seed);
    }

    /// Auto-routing zero-scratch canonical `HINT8-PC` linear projection:
    /// - `m == 1` -> `encodeGemvHint8PcInline`
    /// - `m >= 2` on Apple10 + Metal 4 NAX -> `encodeMatmulHint8PcInline`
    /// - otherwise -> `encodeGemvHint8PcInline`
    pub fn encodeLinearHint8Pc(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        w_i8: BufferSlice,
        scales_pc: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (m == 1) {
            return self.encodeGemvHint8PcInline(enc, x_f32, w_i8, scales_pc, bias, out_f32, 1, n, k, seed);
        }
        if (self.hasHint8PcInlineNax()) {
            return self.encodeMatmulHint8PcInline(enc, x_f32, w_i8, scales_pc, bias, out_f32, m, n, k, seed);
        }
        return self.encodeGemvHint8PcInline(enc, x_f32, w_i8, scales_pc, bias, out_f32, m, n, k, seed);
    }

    /// Scratch-accelerated canonical `HINT8-PC` linear projection reusing `rotate_hint8_b256` +
    /// `gemv_hint8_pc_prerotated*` (`M == 1` / small `M`) and `fwht_quantize_i8_pc` +
    /// `matmul_i8_w8a8_nax_pc` (`M >= 2` on NAX), falling back cleanly to zero-scratch inline kernels
    /// whenever optional scratch slices are null.
    pub fn encodeLinearHint8PcWithScratch(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        x_rot_scratch: ?BufferSlice,
        x_i8_scratch: ?BufferSlice,
        x_scales_scratch: ?BufferSlice,
        w_i8: BufferSlice,
        scales_pc: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (m == 1) {
            if (x_rot_scratch) |xrot| {
                if (xrot.buffer.logical_bytes -| xrot.offset < k * @sizeOf(f32))
                    return self.encodeGemvHint8PcInline(enc, x_f32, w_i8, scales_pc, bias, out_f32, 1, n, k, seed);
                try self.encodeRotateHint8B256(enc, x_f32, xrot, 1, k, seed);
                enc.memoryBarrier();
                return self.encodeGemvHint8PcPreRotated(enc, xrot, w_i8, scales_pc, bias, out_f32, 1, n, k);
            }
            return self.encodeGemvHint8PcInline(enc, x_f32, w_i8, scales_pc, bias, out_f32, 1, n, k, seed);
        }
        if (x_i8_scratch != null and x_scales_scratch != null and self.hasW8A8PcNax() and
            x_i8_scratch.?.buffer.logical_bytes -| x_i8_scratch.?.offset >= m * k and
            x_scales_scratch.?.buffer.logical_bytes -| x_scales_scratch.?.offset >= m * @sizeOf(f32))
        {
            try self.encodeFwhtQuantizeI8Pc(enc, x_f32, x_i8_scratch.?, x_scales_scratch.?, m, k, seed);
            enc.memoryBarrier();
            return self.encodeMatmulI8W8A8Pc(enc, x_i8_scratch.?, x_scales_scratch.?, w_i8, scales_pc, bias, out_f32, m, n, k);
        }
        if (x_rot_scratch) |xrot| {
            if (m <= hint8_small_m_max and self.gemv_hint8_pc_prerotated_small_m_f32 != null and
                xrot.buffer.logical_bytes -| xrot.offset >= m * k * @sizeOf(f32))
            {
                try self.encodeRotateHint8B256(enc, x_f32, xrot, m, k, seed);
                enc.memoryBarrier();
                return self.encodeGemvHint8PcPreRotated(enc, xrot, w_i8, scales_pc, bias, out_f32, m, n, k);
            }
        }
        return self.encodeLinearHint8Pc(enc, x_f32, w_i8, scales_pc, bias, out_f32, m, n, k, seed);
    }

    fn encodeHint8InlineNax(
        pipe: *const Pipeline,
        enc: *ComputeEncoder,
        x_in: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .has_bias = if (bias != null) 1 else 0,
            .seed = seed,
        };
        const tg_grid_x: u64 = divCeilU64(@intCast(n), 64);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 16);
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * 4, 1, 1 },
            &.{ x_in.binding(0), w_i8.binding(1), w_scales.binding(2), bias_slice.binding(3), out_f32.binding(4) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 5)},
        );
    }

    /// Unified HINT8 matmul dispatcher (`M == 1` -> rotate + pre-rotated GEMV; `M in 2..63` -> Narrow
    /// W8A8 NAX; `M >= 64` -> Layout-S W8A8 NAX). Falls back cleanly to zero-scratch inline kernels
    /// when optional scratch slices are null.
    pub fn encodeMatmulAny(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        x_rot_scratch: ?BufferSlice,
        x_i8_scratch: ?BufferSlice,
        x_scales_scratch: ?BufferSlice,
        w: *const MetalW8A8HadamardMatrix,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
    ) MetalError!void {
        if (m == 0 or w.rows == 0) return;
        if (w.is_per_channel) {
            return self.encodeLinearHint8PcWithScratch(
                enc,
                x_f32,
                x_rot_scratch,
                x_i8_scratch,
                x_scales_scratch,
                w.weightsSlice(),
                w.scalesSlice(),
                bias,
                out_f32,
                m,
                w.rows,
                w.cols,
                w.seed,
            );
        }
        if (m == 1) {
            if (x_rot_scratch) |xrot| {
                try self.encodeRotateHint8B256(enc, x_f32, xrot, 1, w.cols, w.seed);
                enc.memoryBarrier();
                return self.encodeGemvHint8PreRotated(enc, xrot, w.weightsSlice(), w.scalesSlice(), bias, out_f32, 1, w.rows, w.cols);
            }
            return self.encodeGemvHint8Inline(enc, x_f32, w.weightsSlice(), w.scalesSlice(), bias, out_f32, 1, w.rows, w.cols, w.seed);
        }
        if (x_i8_scratch != null and x_scales_scratch != null and self.hasW8A8Nax()) {
            try self.encodeFwhtQuantizeI8B256(enc, x_f32, x_i8_scratch.?, x_scales_scratch.?, m, w.cols, w.seed);
            enc.memoryBarrier();
            try self.encodeMatmulI8W8A8HadamardB256(
                enc,
                x_i8_scratch.?,
                x_scales_scratch.?,
                w.weightsSlice(),
                w.scalesSlice(),
                bias,
                out_f32,
                m,
                w.rows,
                w.cols,
            );
            return;
        }
        if (self.hasHint8InlineNax()) {
            try self.encodeMatmulI8Hint8Inline(enc, x_f32, w.weightsSlice(), w.scalesSlice(), bias, out_f32, m, w.rows, w.cols, w.seed);
            return;
        }
        try self.encodeGemvHint8Inline(enc, x_f32, w.weightsSlice(), w.scalesSlice(), bias, out_f32, m, w.rows, w.cols, w.seed);
    }

    /// End-to-end W8A8 Block-Hadamard prefill linear dispatch:
    /// rotates & quantizes `x_f32 [m, w.cols]` into `x_i8_scratch` / `x_scales_scratch`, inserts a
    /// buffer barrier, and executes native `int8_t x int8_t -> int32_t` NAX GEMM against `w`
    /// (auto-routing `M < 64` -> Narrow Split-K, `M >= 64` -> Layout-S).
    pub fn dispatchMatmulI8W8A8Hadamard(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        x_i8_scratch: BufferSlice,
        x_scales_scratch: BufferSlice,
        w: *const MetalW8A8HadamardMatrix,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
    ) MetalError!void {
        if (m == 0 or w.rows == 0) return;
        if (w.is_per_channel) {
            try self.encodeFwhtQuantizeI8Pc(enc, x_f32, x_i8_scratch, x_scales_scratch, m, w.cols, w.seed);
            enc.memoryBarrier();
            try self.encodeMatmulI8W8A8Pc(
                enc,
                x_i8_scratch,
                x_scales_scratch,
                w.weightsSlice(),
                w.scalesSlice(),
                bias,
                out_f32,
                m,
                w.rows,
                w.cols,
            );
            return;
        }
        try self.encodeFwhtQuantizeI8B256(enc, x_f32, x_i8_scratch, x_scales_scratch, m, w.cols, w.seed);
        enc.memoryBarrier();
        try self.encodeMatmulI8W8A8HadamardB256(
            enc,
            x_i8_scratch,
            x_scales_scratch,
            w.weightsSlice(),
            w.scalesSlice(),
            bias,
            out_f32,
            m,
            w.rows,
            w.cols,
        );
    }

    // -----------------------------------------------------------------------
    // Dual-FP16 (hi + lo) Exact Small-M (M = 1..8) NAX Prep & Matmul Encoders
    // -----------------------------------------------------------------------

    /// Packs FP32 activations `[m, k]` (pre-rotated or plain) into Dual-FP16 `[2*m, k]`
    /// (recommended buffer capacity `dualFp16ScratchBytes(k)` = `16 * k * 2` bytes).
    pub fn encodePackDualFp16(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        out_dual_f16: BufferSlice,
        m: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or k == 0) return;
        if (m > dual_fp16_max_m) return error.InvalidThreadgroupSize;
        const pipe = &(self.pack_dualfp16_f32 orelse return error.Metal4Unavailable);
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = 0,
            .k = try checkedU32(k),
            .num_blocks = 0,
            .has_bias = 0,
            .seed = 0,
        };
        const vec4_count = divCeilU64(@intCast(k), 4);
        const tg_x: u64 = @min(@as(u64, 256), pipe.max_total_threads_per_threadgroup);
        try enc.dispatchThreads(
            pipe,
            .{ vec4_count, @intCast(m), 1 },
            .{ @min(vec4_count, tg_x), 1, 1 },
            &.{ x_f32.binding(0), out_dual_f16.binding(1) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 2)},
        );
    }

    /// Fused signed 256-pt FWHT rotation + Dual-FP16 packing (`FP32 -> [2*m, k] half`) in ONE dispatch.
    pub fn encodeRotateHint8DualFp16(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        out_dual_f16: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (m > dual_fp16_max_m or k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.rotate_hint8_dualfp16_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = 0,
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = 0,
            .seed = seed,
        };
        const simd_groups: u64 = @min(@as(u64, @intCast(m)), 4);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_blocks), divCeilU64(@intCast(m), simd_groups), 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f32.binding(0), out_dual_f16.binding(1) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 2)},
        );
    }

    /// Fused `RMSNorm(x, norm_w, eps)` + signed 256-pt FWHT + Dual-FP16 packing in ONE dispatch.
    pub fn encodeRmsNormRotateHint8DualFp16(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        norm_w: BufferSlice,
        out_dual_f16: BufferSlice,
        m: usize,
        k: usize,
        eps: f32,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (m > dual_fp16_max_m or k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.rmsnorm_rotate_hint8_dualfp16_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = RmsNormFwhtParams{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .eps = eps,
            .seed = seed,
        };
        const tg_threads: u64 = @min(@as(u64, 256), pipe.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(m), 1, 1 },
            .{ tg_threads, 1, 1 },
            &.{ x_f32.binding(0), norm_w.binding(1), out_dual_f16.binding(2) },
            &.{BytesBinding.fromValue(RmsNormFwhtParams, &params, 3)},
        );
    }

    /// Fused `residual_out = a + b` + `RMSNorm` + signed 256-pt FWHT + Dual-FP16 packing in ONE dispatch.
    pub fn encodeResidualAddRmsNormRotateHint8DualFp16(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        a_f32: BufferSlice,
        b_f32: BufferSlice,
        norm_w: BufferSlice,
        residual_out: BufferSlice,
        out_dual_f16: BufferSlice,
        m: usize,
        k: usize,
        eps: f32,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (m > dual_fp16_max_m or k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.residual_add_rmsnorm_rotate_hint8_dualfp16_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = RmsNormFwhtParams{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .eps = eps,
            .seed = seed,
        };
        const tg_threads: u64 = @min(@as(u64, 256), pipe.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(m), 1, 1 },
            .{ tg_threads, 1, 1 },
            &.{ a_f32.binding(0), b_f32.binding(1), norm_w.binding(2), residual_out.binding(3), out_dual_f16.binding(4) },
            &.{BytesBinding.fromValue(RmsNormFwhtParams, &params, 5)},
        );
    }

    /// Fused `SiLU(gate) * up` + signed 256-pt FWHT + Dual-FP16 packing in ONE dispatch.
    pub fn encodeSiluMulRotateHint8DualFp16(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        gate_f32: BufferSlice,
        up_f32: BufferSlice,
        out_dual_f16: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m > dual_fp16_max_m) return error.InvalidThreadgroupSize;
        return self.encodeSiluMulRotateHint8Half(enc, gate_f32, up_f32, out_dual_f16, m, k, seed, .dual);
    }

    pub fn encodeSiluMulRotateHint8Half(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        gate_f32: BufferSlice,
        up_f32: BufferSlice,
        out_dual_f16: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
        packing: enum { single, dual },
    ) MetalError!void {
        if (m == 0) return;
        if (m > (if (packing == .dual) dual_fp16_max_m else @as(usize, 16)) or k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.silu_mul_rotate_hint8_dualfp16_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = 0,
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = @intFromBool(packing == .single),
            .seed = seed,
        };
        const simd_groups: u64 = @min(@as(u64, @intCast(m)), 4);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_blocks), divCeilU64(@intCast(m), simd_groups), 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ gate_f32.binding(0), up_f32.binding(1), out_dual_f16.binding(2) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 3)},
        );
    }

    /// Fused `x * sigmoid(gate)` + signed 256-pt FWHT + Dual-FP16 packing in ONE dispatch.
    pub fn encodeSigmoidGateRotateHint8DualFp16(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        gate_f32: BufferSlice,
        out_dual_f16: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0) return;
        if (m > dual_fp16_max_m or k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.sigmoid_gate_rotate_hint8_dualfp16_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = 0,
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = 0,
            .seed = seed,
        };
        const simd_groups: u64 = @min(@as(u64, @intCast(m)), 4);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_blocks), divCeilU64(@intCast(m), simd_groups), 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x_f32.binding(0), gate_f32.binding(1), out_dual_f16.binding(2) },
            &.{BytesBinding.fromValue(LinearW8A8Params, &params, 3)},
        );
    }

    fn encodeDualFp16NaxGrid(
        pipe: *const Pipeline,
        tile_n: u64,
        num_sgs: u64,
        enc: *ComputeEncoder,
        x_dual_f16: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        residual: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (m > 16 or k == 0) return error.InvalidThreadgroupSize;
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        const x_avail = if (x_dual_f16.buffer.logical_bytes > x_dual_f16.offset) x_dual_f16.buffer.logical_bytes - x_dual_f16.offset else 0;
        const x_padded_flag: u32 = if (x_avail >= dualFp16ScratchBytes(k)) 2 else 0;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .has_bias = (if (bias != null) @as(u32, 1) else 0) | x_padded_flag,
            .seed = default_hadamard_seed,
        };
        const bias_slice = bias orelse out_f32;
        if (residual) |res| {
            try enc.dispatchThreadgroups(
                pipe,
                .{ divCeilU64(@intCast(n), tile_n), 1, 1 },
                .{ simd_w * num_sgs, 1, 1 },
                &.{
                    x_dual_f16.binding(0),
                    w_i8.binding(1),
                    w_scales.binding(2),
                    bias_slice.binding(3),
                    res.binding(4),
                    out_f32.binding(5),
                },
                &.{BytesBinding.fromValue(LinearW8A8Params, &params, 6)},
            );
        } else {
            try enc.dispatchThreadgroups(
                pipe,
                .{ divCeilU64(@intCast(n), tile_n), 1, 1 },
                .{ simd_w * num_sgs, 1, 1 },
                &.{
                    x_dual_f16.binding(0),
                    w_i8.binding(1),
                    w_scales.binding(2),
                    bias_slice.binding(3),
                    out_f32.binding(4),
                },
                &.{BytesBinding.fromValue(LinearW8A8Params, &params, 5)},
            );
        }
    }

    fn encodeDualFp16NaxStacked4Grid(
        pipe: *const Pipeline,
        tile_n: u64,
        num_sgs: u64,
        enc: *ComputeEncoder,
        x_dual_f16: BufferSlice,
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
        if (m > 16 or k == 0 or (k % 64) != 0) return error.InvalidThreadgroupSize;
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;

        var total_n: usize = 0;
        var sr_u32: [4]u32 = .{ 0, 0, 0, 0 };
        var so_u32: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..num_slices) |si| {
            total_n += slice_rows[si];
            sr_u32[si] = try checkedU32(slice_rows[si]);
            so_u32[si] = try checkedU32(scale_elem_offsets[si]);
        }
        if (total_n == 0) return;

        const x_avail = if (x_dual_f16.buffer.logical_bytes > x_dual_f16.offset) x_dual_f16.buffer.logical_bytes - x_dual_f16.offset else 0;
        const x_padded_flag: u32 = if (x_avail >= dualFp16ScratchBytes(k)) 2 else 0;
        const params = StackedHint8Params{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(k / w8a8_hadamard_block_size),
            .num_slices = try checkedU32(num_slices),
            .slice_rows = sr_u32,
            .scale_offsets = so_u32,
            .out_mode = (if (contiguous_out) @as(u32, 1) else 0) | x_padded_flag,
        };
        const o1 = out1 orelse out0;
        const o2 = out2 orelse out0;
        const o3 = out3 orelse out0;
        try enc.dispatchThreadgroups(
            pipe,
            .{ divCeilU64(@intCast(total_n), tile_n), 1, 1 },
            .{ simd_w * num_sgs, 1, 1 },
            &.{
                x_dual_f16.binding(0),
                w_stacked.binding(1),
                s_stacked.binding(2),
                out0.binding(3),
                o1.binding(4),
                o2.binding(5),
                o3.binding(6),
            },
            &.{BytesBinding.fromValue(StackedHint8Params, &params, 7)},
        );
    }

    pub fn hasFp16PcNax(self: *const Int8KernelLib) bool {
        return self.device_supports_nax and self.matmul_i8_f16in_nax_pc_16x32_sg8_f32 != null and
            self.matmul_i8_f16in_nax_pc_stacked4_16x32_sg8_f32 != null;
    }

    pub fn encodeMatmulI8Fp16Pc(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        const pipe = &(self.matmul_i8_f16in_nax_pc_16x32_sg8_f32 orelse return error.Metal4Unavailable);
        return encodeDualFp16NaxGrid(pipe, 32, 8, enc, x, w, scales, null, null, out, m, n, k);
    }

    pub fn encodeMatmulI8Fp16PcAddResidual(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        residual: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        const pipe = &(self.matmul_i8_f16in_nax_pc_16x32_add_residual_sg8_f32 orelse return error.Metal4Unavailable);
        return encodeDualFp16NaxGrid(pipe, 32, 8, enc, x, w, scales, null, residual, out, m, n, k);
    }

    pub fn encodeMatmulI8Fp16PcStacked4(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        out0: BufferSlice,
        out1: ?BufferSlice,
        out2: ?BufferSlice,
        out3: ?BufferSlice,
        m: usize,
        k: usize,
        num_slices: usize,
        slice_rows: [4]usize,
        scale_offsets: [4]usize,
    ) MetalError!void {
        const pipe = &(self.matmul_i8_f16in_nax_pc_stacked4_16x32_sg8_f32 orelse return error.Metal4Unavailable);
        return encodeDualFp16NaxStacked4Grid(pipe, 32, 8, enc, x, w, scales, out0, out1, out2, out3, m, k, num_slices, slice_rows, scale_offsets, false);
    }

    /// Explicit Dual-FP16 `16x32` 8-SG Split-K (`BLOCK_K=64`) NAX matmul (`1 <= m <= 8`).
    pub fn encodeMatmulI8DualFp16PcSplitKSg8(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_dual_f16: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m > dual_fp16_max_m) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_dualfp16_nax_pc_16x32_sg8_f32 orelse return error.Metal4Unavailable);
        return encodeDualFp16NaxGrid(pipe, 32, 8, enc, x_dual_f16, w_i8, w_scales, bias, null, out_f32, m, n, k);
    }

    /// Explicit Dual-FP16 `16x32` 4-SG Split-K (`BLOCK_K=64`) NAX matmul (`1 <= m <= 8`).
    pub fn encodeMatmulI8DualFp16PcSplitKSg4(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_dual_f16: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m > dual_fp16_max_m) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_dualfp16_nax_pc_16x32_sg4_f32 orelse return error.Metal4Unavailable);
        return encodeDualFp16NaxGrid(pipe, 32, 4, enc, x_dual_f16, w_i8, w_scales, bias, null, out_f32, m, n, k);
    }

    /// Explicit Dual-FP16 `16x128` (4 SGs x `16x32` `dynamic_extent`, zero cross-SG barriers) NAX matmul (`1 <= m <= 8`).
    pub fn encodeMatmulI8DualFp16PcNoSram(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_dual_f16: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m > dual_fp16_max_m) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_dualfp16_nax_pc_16x128_f32 orelse return error.Metal4Unavailable);
        return encodeDualFp16NaxGrid(pipe, 128, 4, enc, x_dual_f16, w_i8, w_scales, bias, null, out_f32, m, n, k);
    }

    /// Auto-routing Dual-FP16 (`hi + lo`) exact `HINT8-PC` / per-row INT8 NAX matmul (`1 <= m <= 8`):
    /// consumes packed `x_dual_f16` (`[2*m, k]` half, padded to `[16, k]`) and existing row-major
    /// `int8` weights `[n, k]` + per-channel `w_scales [n]`, producing FP32-grade outputs `out_f32 [m, n]`.
    /// Selects `16x32` 4-SG Split-K (`BLOCK_K=64`) when `K / 64` balances cleanly across 4 SGs but
    /// not 8 (e.g. `K < 512` or `K = 768`), and `16x32` 8-SG Split-K (`BLOCK_K=64`) otherwise
    /// (achieves 450-547 GB/s across Muse `K=4096/6656/19968` & Qwen shapes on M5 Max).
    pub fn encodeMatmulI8DualFp16Pc(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_dual_f16: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (m > dual_fp16_max_m or k == 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const num_k64 = k / 64;
        const use_sg4 = (num_k64 < 8) or ((num_k64 % 4) == 0 and (num_k64 % 8) != 0);
        if (use_sg4) {
            if (self.matmul_i8_dualfp16_nax_pc_16x32_sg4_f32) |*pipe_sg4| {
                return encodeDualFp16NaxGrid(pipe_sg4, 32, 4, enc, x_dual_f16, w_i8, w_scales, bias, null, out_f32, m, n, k);
            }
        }
        const pipe = &(self.matmul_i8_dualfp16_nax_pc_16x32_sg8_f32 orelse return error.Metal4Unavailable);
        return encodeDualFp16NaxGrid(pipe, 32, 8, enc, x_dual_f16, w_i8, w_scales, bias, null, out_f32, m, n, k);
    }

    /// Auto-routing Dual-FP16 (`hi + lo`) exact NAX matmul + fused residual add (`1 <= m <= 8`):
    /// `out = residual + (X @ W^T) * w_scale (+ bias)`.
    pub fn encodeMatmulI8DualFp16PcAddResidual(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_dual_f16: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        residual: BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (m > dual_fp16_max_m or k == 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const num_k64 = k / 64;
        const use_sg4 = (num_k64 < 8) or ((num_k64 % 4) == 0 and (num_k64 % 8) != 0);
        if (use_sg4) {
            if (self.matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg4_f32) |*pipe_sg4| {
                return encodeDualFp16NaxGrid(pipe_sg4, 32, 4, enc, x_dual_f16, w_i8, w_scales, bias, residual, out_f32, m, n, k);
            }
        }
        const pipe = &(self.matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg8_f32 orelse return error.Metal4Unavailable);
        return encodeDualFp16NaxGrid(pipe, 32, 8, enc, x_dual_f16, w_i8, w_scales, bias, residual, out_f32, m, n, k);
    }

    /// Auto-routing Dual-FP16 (`hi + lo`) exact NAX stacked-4 matmul (`1 <= m <= 8`) over a
    /// `StackedHint8Bank` (`[q;k;v]`, `[gate;up]`, `[qkv;z;a;b]`), sharing `x_dual_f16` reads.
    pub fn encodeMatmulI8DualFp16PcStacked4(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_dual_f16: BufferSlice,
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
        if (m > dual_fp16_max_m or k == 0 or (k % 64) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const num_k64 = k / 64;
        const use_sg4 = (num_k64 < 8) or ((num_k64 % 4) == 0 and (num_k64 % 8) != 0);
        if (use_sg4) {
            if (self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_f32) |*pipe_sg4| {
                return encodeDualFp16NaxStacked4Grid(pipe_sg4, 32, 4, enc, x_dual_f16, w_stacked, s_stacked, out0, out1, out2, out3, m, k, num_slices, slice_rows, scale_elem_offsets, contiguous_out);
            }
        }
        const pipe = &(self.matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_f32 orelse return error.Metal4Unavailable);
        return encodeDualFp16NaxStacked4Grid(pipe, 32, 8, enc, x_dual_f16, w_stacked, s_stacked, out0, out1, out2, out3, m, k, num_slices, slice_rows, scale_elem_offsets, contiguous_out);
    }

    /// End-to-end Dual-FP16 `HINT8-PC` linear dispatch (`1 <= m <= 8`):
    /// fused FWHT-256 -> Dual-FP16 pack -> memory barrier -> Dual-FP16 NAX matmul.
    pub fn dispatchMatmulHint8PcDualFp16(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        x_dual_f16_scratch: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        try self.encodeRotateHint8DualFp16(enc, x_f32, x_dual_f16_scratch, m, k, seed);
        enc.memoryBarrier();
        return self.encodeMatmulI8DualFp16Pc(enc, x_dual_f16_scratch, w_i8, w_scales, bias, out_f32, m, n, k);
    }
};
