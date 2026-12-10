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

/// Block size for W8A8 signed Walsh-Hadamard prefill quantization (`b = 256`, exact `|C_g| < 2^24`).
pub const w8a8_hadamard_block_size: usize = 256;
/// Default deterministic column-sign seed shared between host weight packing and GPU FWHT.
pub const default_hadamard_seed: u32 = 0x5245_4652;

comptime {
    std.debug.assert(@sizeOf(LinearI8Params) == 32);
    std.debug.assert(@sizeOf(LinearI8QkvParams) == 32);
    std.debug.assert(@sizeOf(LinearW8A8Params) == 32);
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
    const clamped = std.math.clamp(x, -127.0, 127.0);
    // Match IEEE-754 / MSL `rint` round-to-nearest-even semantics.
    const floor_v = @floor(clamped);
    const frac = clamped - floor_v;
    const rounded: f32 = if (frac > 0.5)
        floor_v + 1.0
    else if (frac < 0.5)
        floor_v
    else blk: {
        const fi: i32 = @intFromFloat(floor_v);
        break :blk if ((@abs(fi) & 1) != 0) floor_v + 1.0 else floor_v;
    };
    return @intFromFloat(std.math.clamp(rounded, -127.0, 127.0));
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
            const inv_scale: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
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
    };
}

/// Device-resident W8A8 Block-Hadamard (`b = 256`) weight matrix (`i8` weights + block-major `f32` scales).
pub const MetalW8A8HadamardMatrix = struct {
    weights: Buffer,
    scales: Buffer,
    rows: usize,
    cols: usize,
    num_blocks: usize,
    seed: u32,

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
        };
    }

    pub fn deinit(self: *MetalW8A8HadamardMatrix) void {
        self.scales.deinit();
        self.weights.deinit();
    }

    pub fn weightsSlice(self: *const MetalW8A8HadamardMatrix) BufferSlice {
        return BufferSlice.whole(&self.weights);
    }

    pub fn scalesSlice(self: *const MetalW8A8HadamardMatrix) BufferSlice {
        return BufferSlice.whole(&self.scales);
    }
};

fn checkedU32(val: usize) MetalError!u32 {
    return std.math.cast(u32, val) orelse error.InvalidThreadgroupSize;
}

fn divCeilU64(num: u64, den: u64) u64 {
    return (num + den - 1) / den;
}

/// Device-resident quantized INT8 weight matrix (`i8` weights + `f32` scales).
pub const MetalQuantizedMatrixI8 = struct {
    weights: Buffer,
    scales: Buffer,
    rows: usize,
    cols: usize,
    scheme: QuantScheme,
    group_size: usize,
    num_groups_per_row: usize,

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
        self.scales.deinit();
        self.weights.deinit();
    }

    pub fn weightsSlice(self: *const MetalQuantizedMatrixI8) BufferSlice {
        return BufferSlice.whole(&self.weights);
    }

    pub fn scalesSlice(self: *const MetalQuantizedMatrixI8) BufferSlice {
        return BufferSlice.whole(&self.scales);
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
    fwht_quantize_i8_b256_f32: ?Pipeline,
    matmul_i8_w8a8_nax_b256_f32: ?Pipeline,
    device_supports_nax: bool,

    pub fn init(device: *Device) MetalError!Int8KernelLib {
        return initFromData(device, photon_int8_metallib_bytes);
    }

    pub fn initFromData(device: *Device, metallib_bytes: []const u8) MetalError!Int8KernelLib {
        var library = try device.loadLibraryFromData(metallib_bytes);
        errdefer library.deinit();

        var matvec_i8_per_row_f32 = try library.createPipeline("matvec_i8_per_row_f32");
        errdefer matvec_i8_per_row_f32.deinit();

        var matvec_i8_add_residual_f32 = try library.createPipeline("matvec_i8_add_residual_f32");
        errdefer matvec_i8_add_residual_f32.deinit();

        var matvec_i8_qkv_f32 = try library.createPipeline("matvec_i8_qkv_f32");
        errdefer matvec_i8_qkv_f32.deinit();

        var matvec_i8_swiglu_f32 = try library.createPipeline("matvec_i8_swiglu_f32");
        errdefer matvec_i8_swiglu_f32.deinit();

        var matvec_i8_per_row_small_m_f32 = try library.createPipeline("matvec_i8_per_row_small_m_f32");
        errdefer matvec_i8_per_row_small_m_f32.deinit();

        var matvec_i8_group_f32 = try library.createPipeline("matvec_i8_group_f32");
        errdefer matvec_i8_group_f32.deinit();

        var matmul_i8_per_row_f32 = try library.createPipeline("matmul_i8_per_row_f32");
        errdefer matmul_i8_per_row_f32.deinit();

        var matmul_i8_group_f32 = try library.createPipeline("matmul_i8_group_f32");
        errdefer matmul_i8_group_f32.deinit();

        const hw_nax = device.info.supports_apple10 and device.info.supports_metal4;
        var matmul_i8_nax_f32: ?Pipeline = null;
        errdefer if (matmul_i8_nax_f32) |*p| p.deinit();

        var matmul_i8_nax_f16_f32: ?Pipeline = null;
        errdefer if (matmul_i8_nax_f16_f32) |*p| p.deinit();

        var matmul_i8_nax_f16_m16_f32: ?Pipeline = null;
        errdefer if (matmul_i8_nax_f16_m16_f32) |*p| p.deinit();

        var matmul_i8_nax_f16_m32_f32: ?Pipeline = null;
        errdefer if (matmul_i8_nax_f16_m32_f32) |*p| p.deinit();

        var cast_f32_to_f16: ?Pipeline = null;
        errdefer if (cast_f32_to_f16) |*p| p.deinit();

        var fwht_quantize_i8_b256_f32: ?Pipeline = null;
        errdefer if (fwht_quantize_i8_b256_f32) |*p| p.deinit();

        var matmul_i8_w8a8_nax_b256_f32: ?Pipeline = null;
        errdefer if (matmul_i8_w8a8_nax_b256_f32) |*p| p.deinit();

        if (hw_nax) {
            matmul_i8_nax_f32 = library.createPipeline("matmul_i8_nax_f32") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
            matmul_i8_nax_f16_f32 = library.createPipeline("matmul_i8_nax_f16_f32") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
            matmul_i8_nax_f16_m16_f32 = library.createPipeline("matmul_i8_nax_f16_m16_f32") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
            matmul_i8_nax_f16_m32_f32 = library.createPipeline("matmul_i8_nax_f16_m32_f32") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
            cast_f32_to_f16 = library.createPipeline("cast_f32_to_f16") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
            fwht_quantize_i8_b256_f32 = library.createPipeline("fwht_quantize_i8_b256_f32") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
            matmul_i8_w8a8_nax_b256_f32 = library.createPipeline("matmul_i8_w8a8_nax_b256_f32") catch |err| switch (err) {
                error.FunctionNotFound => null,
                else => return err,
            };
        }

        return .{
            .library = library,
            .matvec_i8_per_row_f32 = matvec_i8_per_row_f32,
            .matvec_i8_add_residual_f32 = matvec_i8_add_residual_f32,
            .matvec_i8_qkv_f32 = matvec_i8_qkv_f32,
            .matvec_i8_swiglu_f32 = matvec_i8_swiglu_f32,
            .matvec_i8_per_row_small_m_f32 = matvec_i8_per_row_small_m_f32,
            .matvec_i8_group_f32 = matvec_i8_group_f32,
            .matmul_i8_per_row_f32 = matmul_i8_per_row_f32,
            .matmul_i8_group_f32 = matmul_i8_group_f32,
            .matmul_i8_nax_f32 = matmul_i8_nax_f32,
            .matmul_i8_nax_f16_f32 = matmul_i8_nax_f16_f32,
            .matmul_i8_nax_f16_m16_f32 = matmul_i8_nax_f16_m16_f32,
            .matmul_i8_nax_f16_m32_f32 = matmul_i8_nax_f16_m32_f32,
            .cast_f32_to_f16 = cast_f32_to_f16,
            .fwht_quantize_i8_b256_f32 = fwht_quantize_i8_b256_f32,
            .matmul_i8_w8a8_nax_b256_f32 = matmul_i8_w8a8_nax_b256_f32,
            .device_supports_nax = hw_nax,
        };
    }

    pub fn deinit(self: *Int8KernelLib) void {
        if (self.matmul_i8_w8a8_nax_b256_f32) |*p| p.deinit();
        if (self.fwht_quantize_i8_b256_f32) |*p| p.deinit();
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
            self.matmul_i8_w8a8_nax_b256_f32 != null;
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

        const params = LinearI8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .group_size = try checkedU32(k),
            .num_groups = 1,
            .has_bias = if (bias != null) 1 else 0,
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

    /// Auto-dispatches using a `MetalQuantizedMatrixI8` descriptor.
    pub fn encodeLinear(
        self: *const Int8KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: *const MetalQuantizedMatrixI8,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
    ) MetalError!void {
        return switch (w.scheme) {
            .per_row => self.encodeLinearPerRow(enc, x, w.weightsSlice(), w.scalesSlice(), bias, out, m, w.rows, w.cols),
            .per_group => self.encodeLinearGroup(enc, x, w.weightsSlice(), w.scalesSlice(), bias, out, m, w.rows, w.cols, w.group_size),
        };
    }

    /// Encodes in-register 256-point signed block Walsh-Hadamard transform + symmetric INT8 quantization.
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
        if (!self.device_supports_nax) return error.Metal4Unavailable;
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

    /// Encodes native Apple M5+ `int8_t x int8_t -> int32_t` (W8A8) Block-256 NAX GEMM (`64x128`, 8 SIMD-groups, 8x8 swizzle).
    /// Expects `x_i8 [m, k]`, block-major `x_scales [k/256, m]`, `w_i8 [n, k]`, block-major `w_scales [k/256, n]`.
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
        if (k == 0 or (k % w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        if (!self.device_supports_nax) return error.Metal4Unavailable;
        const pipe = &(self.matmul_i8_w8a8_nax_b256_f32 orelse return error.Metal4Unavailable);
        const simd_w: u64 = pipe.thread_execution_width;
        if (simd_w == 0) return error.InvalidThreadgroupSize;

        const num_blocks = k / w8a8_hadamard_block_size;
        const params = LinearW8A8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .has_bias = if (bias != null) 1 else 0,
            .seed = default_hadamard_seed,
        };

        const tg_grid_x: u64 = divCeilU64(@intCast(n), 128);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 64);
        const bias_slice = bias orelse out_f32;

        try enc.dispatchThreadgroups(
            pipe,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ simd_w * 8, 1, 1 },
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

    /// End-to-end W8A8 Block-Hadamard prefill linear dispatch:
    /// rotates & quantizes `x_f32 [m, w.cols]` into `x_i8_scratch` / `x_scales_scratch`, inserts a
    /// buffer barrier, and executes native `int8_t x int8_t -> int32_t` NAX GEMM against `w`.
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
};
