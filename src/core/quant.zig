const std = @import("std");
const errors = @import("errors.zig");

const CoreError = errors.CoreError;

/// Symmetric INT8 quantization granularity.
pub const QuantScheme = enum(u8) {
    per_row = 0,
    per_group = 1,
};

/// Compression and reconstruction error telemetry relative to FP32 weights.
pub const QuantStats = struct {
    fp32_bytes: usize,
    quantized_bytes: usize,
    compression_ratio: f64,
    max_abs_err: f64,
    rms_err: f64,
    rel_rms_err: f64,
    zero_scale_groups: usize,
};

/// Symmetric INT8 weight matrix `[rows, cols]` (`W[N, K]`) with FP32 scales.
///
/// Storage layout:
/// - `data`: row-major `[rows, cols]` of signed `i8` in `[-127, 127]`.
/// - `scales`: row-major `[rows, num_groups_per_row]` of `f32`:
///   * `.per_row`: `num_groups_per_row == 1`, `group_size == cols`, `scales[r] = max(|w[r, :]|) / 127.0`.
///   * `.per_group`: `num_groups_per_row == divCeil(cols, group_size)`, `scales[r * num_groups_per_row + g]`
///     scales columns `[g * group_size, min(cols, (g + 1) * group_size))`.
pub const QuantizedMatrixI8 = struct {
    allocator: std.mem.Allocator,
    rows: usize,
    cols: usize,
    scheme: QuantScheme,
    group_size: usize,
    num_groups_per_row: usize,
    data: []i8,
    scales: []f32,

    pub fn deinit(self: *QuantizedMatrixI8) void {
        self.allocator.free(self.data);
        self.allocator.free(self.scales);
        self.* = undefined;
    }

    pub fn dataBytes(self: *const QuantizedMatrixI8) usize {
        return self.data.len * @sizeOf(i8);
    }

    pub fn scaleBytes(self: *const QuantizedMatrixI8) usize {
        return self.scales.len * @sizeOf(f32);
    }

    pub fn totalBytes(self: *const QuantizedMatrixI8) usize {
        return self.dataBytes() + self.scaleBytes();
    }

    pub fn fp32ReferenceBytes(self: *const QuantizedMatrixI8) usize {
        return self.data.len * @sizeOf(f32);
    }

    pub fn compressionRatio(self: *const QuantizedMatrixI8) f64 {
        const q_bytes = self.totalBytes();
        if (q_bytes == 0) return 1.0;
        return @as(f64, @floatFromInt(self.fp32ReferenceBytes())) / @as(f64, @floatFromInt(q_bytes));
    }

    /// Computes reconstruction error and compression telemetry against original FP32 weights.
    pub fn reconstructionStats(self: *const QuantizedMatrixI8, fp32_weights: []const f32) CoreError!QuantStats {
        const total = std.math.mul(usize, self.rows, self.cols) catch return error.ShapeOverflow;
        if (fp32_weights.len != total or self.data.len != total) {
            return error.ElementCountMismatch;
        }
        const expected_scales = std.math.mul(usize, self.rows, self.num_groups_per_row) catch return error.ShapeOverflow;
        if (self.scales.len != expected_scales) {
            return error.ElementCountMismatch;
        }

        var max_abs_err: f64 = 0.0;
        var sum_sq_err: f64 = 0.0;
        var sum_sq_ref: f64 = 0.0;

        for (0..self.rows) |r| {
            const row_off = r * self.cols;
            const scale_row_off = r * self.num_groups_per_row;
            for (0..self.cols) |c| {
                const scale: f64 = switch (self.scheme) {
                    .per_row => @as(f64, self.scales[r]),
                    .per_group => @as(f64, self.scales[scale_row_off + (c / self.group_size)]),
                };
                const deq: f64 = @as(f64, @floatFromInt(self.data[row_off + c])) * scale;
                const ref: f64 = @as(f64, fp32_weights[row_off + c]);
                const diff = @abs(deq - ref);
                if (diff > max_abs_err) max_abs_err = diff;
                sum_sq_err += diff * diff;
                sum_sq_ref += ref * ref;
            }
        }

        var zero_scale_groups: usize = 0;
        for (self.scales) |s| {
            if (s == 0.0) zero_scale_groups += 1;
        }

        const n_f64: f64 = if (total == 0) 1.0 else @floatFromInt(total);
        const rms_err = @sqrt(sum_sq_err / n_f64);
        const rms_ref = @sqrt(sum_sq_ref / n_f64);
        const rel_rms_err = if (rms_ref > 0.0) rms_err / rms_ref else 0.0;

        return .{
            .fp32_bytes = self.fp32ReferenceBytes(),
            .quantized_bytes = self.totalBytes(),
            .compression_ratio = self.compressionRatio(),
            .max_abs_err = max_abs_err,
            .rms_err = rms_err,
            .rel_rms_err = rel_rms_err,
            .zero_scale_groups = zero_scale_groups,
        };
    }
};

fn quantizeScalarI8(val: f32, inv_scale: f32) i8 {
    return roundToNearestEvenI8(val * inv_scale);
}

pub fn safeInvScaleI8(amax: f32) f32 {
    if (amax > 0.0 and std.math.isFinite(amax)) {
        return 127.0 / @max(amax, HINT8_SCALE_FLOOR);
    }
    return 0.0;
}

fn quantizeSliceI8(src: []const f32, dst: []i8) f32 {
    var max_abs: f32 = 0.0;
    for (src) |w| {
        const a = @abs(w);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0.0 or !std.math.isFinite(max_abs)) {
        @memset(dst, 0);
        return 0.0;
    }
    const scale: f32 = max_abs / 127.0;
    const inv_scale: f32 = safeInvScaleI8(max_abs);
    for (src, dst) |w, *q| {
        q.* = quantizeScalarI8(w, inv_scale);
    }
    return scale;
}

/// Symmetric per-row (`per_channel`) INT8 weight quantization.
/// Uses exact `scale = max(|w_row|) / 127.0`, clamping to `[-127, 127]`, and is zero-row safe.
pub fn quantizeRowWiseI8(
    allocator: std.mem.Allocator,
    f32_weights: []const f32,
    rows: usize,
    cols: usize,
) (CoreError || std.mem.Allocator.Error)!QuantizedMatrixI8 {
    const total = std.math.mul(usize, rows, cols) catch return error.ShapeOverflow;
    if (f32_weights.len != total) return error.ElementCountMismatch;

    const data = try allocator.alloc(i8, total);
    errdefer allocator.free(data);

    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);

    for (0..rows) |r| {
        const row_off = r * cols;
        scales[r] = quantizeSliceI8(f32_weights[row_off .. row_off + cols], data[row_off .. row_off + cols]);
    }

    return .{
        .allocator = allocator,
        .rows = rows,
        .cols = cols,
        .scheme = .per_row,
        .group_size = cols,
        .num_groups_per_row = 1,
        .data = data,
        .scales = scales,
    };
}

/// Symmetric per-group INT8 weight quantization (`group_size` e.g. 32, 64, 128).
/// Handles arbitrary `cols` (final partial group is quantized over its valid columns) and is zero-group safe.
pub fn quantizeGroupWiseI8(
    allocator: std.mem.Allocator,
    f32_weights: []const f32,
    rows: usize,
    cols: usize,
    group_size: usize,
) (CoreError || std.mem.Allocator.Error)!QuantizedMatrixI8 {
    if (group_size == 0) return error.InvalidShape;
    const total = std.math.mul(usize, rows, cols) catch return error.ShapeOverflow;
    if (f32_weights.len != total) return error.ElementCountMismatch;

    const num_groups: usize = if (cols == 0) 0 else (cols + group_size - 1) / group_size;
    const total_scales = std.math.mul(usize, rows, num_groups) catch return error.ShapeOverflow;

    const data = try allocator.alloc(i8, total);
    errdefer allocator.free(data);

    const scales = try allocator.alloc(f32, total_scales);
    errdefer allocator.free(scales);

    for (0..rows) |r| {
        const row_off = r * cols;
        const scale_row_off = r * num_groups;
        for (0..num_groups) |g| {
            const c_start = g * group_size;
            const c_end = @min(cols, c_start + group_size);
            scales[scale_row_off + g] = quantizeSliceI8(
                f32_weights[row_off + c_start .. row_off + c_end],
                data[row_off + c_start .. row_off + c_end],
            );
        }
    }

    return .{
        .allocator = allocator,
        .rows = rows,
        .cols = cols,
        .scheme = .per_group,
        .group_size = group_size,
        .num_groups_per_row = num_groups,
        .data = data,
        .scales = scales,
    };
}

/// Pure-Zig CPU reference dequantization `QuantizedMatrixI8 -> f32[rows * cols]`.
pub fn dequantizeI8(q: *const QuantizedMatrixI8, out: []f32) CoreError!void {
    const total = std.math.mul(usize, q.rows, q.cols) catch return error.ShapeOverflow;
    if (out.len != total or q.data.len != total) return error.ElementCountMismatch;
    const expected_scales = std.math.mul(usize, q.rows, q.num_groups_per_row) catch return error.ShapeOverflow;
    if (q.scales.len != expected_scales) return error.ElementCountMismatch;
    if (q.scheme == .per_group and q.group_size == 0) return error.InvalidShape;

    for (0..q.rows) |r| {
        const row_off = r * q.cols;
        switch (q.scheme) {
            .per_row => {
                const s = q.scales[r];
                for (0..q.cols) |c| {
                    out[row_off + c] = @as(f32, @floatFromInt(q.data[row_off + c])) * s;
                }
            },
            .per_group => {
                const scale_row_off = r * q.num_groups_per_row;
                for (0..q.cols) |c| {
                    const s = q.scales[scale_row_off + (c / q.group_size)];
                    out[row_off + c] = @as(f32, @floatFromInt(q.data[row_off + c])) * s;
                }
            },
        }
    }
}

/// Pure-Zig CPU reference matvec (`f64` accumulation): `out[n] = sum_k x[k] * dequant(W[n, k]) + bias[n]`.
pub fn matvecI8Ref(
    x: []const f32,
    q: *const QuantizedMatrixI8,
    bias: ?[]const f32,
    out: []f32,
) CoreError!void {
    return matmulI8Ref(x, q, bias, out, 1);
}

/// Pure-Zig CPU reference matmul (`f64` accumulation):
/// `out[m, n] = sum_k x[m, k] * dequant(W[n, k]) + bias[n]`.
pub fn matmulI8Ref(
    x: []const f32,
    q: *const QuantizedMatrixI8,
    bias: ?[]const f32,
    out: []f32,
    m: usize,
) CoreError!void {
    const n = q.rows;
    const k = q.cols;
    const expected_x = std.math.mul(usize, m, k) catch return error.ShapeOverflow;
    const expected_out = std.math.mul(usize, m, n) catch return error.ShapeOverflow;
    const expected_w = std.math.mul(usize, n, k) catch return error.ShapeOverflow;
    const expected_scales = std.math.mul(usize, n, q.num_groups_per_row) catch return error.ShapeOverflow;

    if (x.len != expected_x or out.len != expected_out or q.data.len != expected_w or q.scales.len != expected_scales) {
        return error.ElementCountMismatch;
    }
    if (bias) |b| {
        if (b.len != n) return error.ElementCountMismatch;
    }
    if (q.scheme == .per_group and q.group_size == 0) return error.InvalidShape;

    for (0..m) |mi| {
        const x_row = x[mi * k .. (mi + 1) * k];
        const out_row = out[mi * n .. (mi + 1) * n];
        for (0..n) |ni| {
            const w_row = q.data[ni * k .. (ni + 1) * k];
            var acc: f64 = 0.0;
            switch (q.scheme) {
                .per_row => {
                    const s: f64 = @as(f64, q.scales[ni]);
                    var raw_dot: f64 = 0.0;
                    for (0..k) |ki| {
                        raw_dot += @as(f64, x_row[ki]) * @as(f64, @floatFromInt(w_row[ki]));
                    }
                    acc = raw_dot * s;
                },
                .per_group => {
                    const scale_row_off = ni * q.num_groups_per_row;
                    for (0..q.num_groups_per_row) |g| {
                        const c_start = g * q.group_size;
                        const c_end = @min(k, c_start + q.group_size);
                        const s: f64 = @as(f64, q.scales[scale_row_off + g]);
                        var g_dot: f64 = 0.0;
                        for (c_start..c_end) |ki| {
                            g_dot += @as(f64, x_row[ki]) * @as(f64, @floatFromInt(w_row[ki]));
                        }
                        acc += g_dot * s;
                    }
                },
            }
            if (bias) |b| {
                acc += @as(f64, b[ni]);
            }
            out_row[ni] = @floatCast(acc);
        }
    }
}

// ============================================================================
// Canonical Refract HINT8 (`I8-H256-B256F`) Block-Hadamard Quantization
// ============================================================================

/// Canonical HINT8 Walsh-Hadamard block size (`b = 256`, exact `|C_g| < 2^24`).
pub const HINT8_BLOCK_SIZE: usize = 256;
/// Canonical deterministic column-sign seed shared across CPU packing, `.rfrt` storage,
/// `metal.int8_kernels.default_hadamard_seed`, and `kernels/photon_int8.metal`.
pub const HINT8_DEFAULT_SEED: u32 = 0x5245_4652;
/// Scale floor matching `quantize_store_i8_b256` in `kernels/photon_int8.metal` (`1e-20f`).
pub const HINT8_SCALE_FLOOR: f32 = 1e-20;

fn validateHint8Dims(rows: usize, cols: usize) CoreError!void {
    if (rows == 0 or cols == 0 or (cols % HINT8_BLOCK_SIZE) != 0) {
        return error.InvalidShape;
    }
}

/// Exact weight byte length (`rows * cols` bytes of `i8`) for a canonical `hint8_b256` matrix `[rows, cols]`.
pub fn hint8WeightBytes(rows: usize, cols: usize) CoreError!usize {
    try validateHint8Dims(rows, cols);
    return std.math.mul(usize, rows, cols) catch return error.ByteSizeOverflow;
}

/// Exact scale byte length (`(cols / 256) * rows * 4` bytes of `f32`) for a canonical `hint8_b256` matrix `[rows, cols]`.
pub fn hint8ScaleBytes(rows: usize, cols: usize) CoreError!usize {
    try validateHint8Dims(rows, cols);
    const num_blocks = cols / HINT8_BLOCK_SIZE;
    const scale_elems = std.math.mul(usize, num_blocks, rows) catch return error.ByteSizeOverflow;
    return std.math.mul(usize, scale_elems, @sizeOf(f32)) catch return error.ByteSizeOverflow;
}

/// Exact total serialized payload byte length (`hint8WeightBytes + hint8ScaleBytes`) for `hint8_b256`.
pub fn hint8TotalBytes(rows: usize, cols: usize) CoreError!usize {
    const w_bytes = try hint8WeightBytes(rows, cols);
    const s_bytes = try hint8ScaleBytes(rows, cols);
    return std.math.add(usize, w_bytes, s_bytes) catch return error.ByteSizeOverflow;
}

/// Exact scale byte length (`rows * 4` bytes of `f32`) for a canonical `hint8_pc` matrix `[rows, cols]`.
pub fn hint8PcScaleBytes(rows: usize, cols: usize) CoreError!usize {
    try validateHint8Dims(rows, cols);
    return std.math.mul(usize, rows, @sizeOf(f32)) catch return error.ByteSizeOverflow;
}

/// Exact total serialized payload byte length (`rows * cols + rows * 4`) for `hint8_pc`.
pub fn hint8PcTotalBytes(rows: usize, cols: usize) CoreError!usize {
    const w_bytes = try hint8WeightBytes(rows, cols);
    const s_bytes = try hint8PcScaleBytes(rows, cols);
    return std.math.add(usize, w_bytes, s_bytes) catch return error.ByteSizeOverflow;
}

/// Deterministic ±1 column sign hash matching `hadamard_sign_f32` in `kernels/photon_int8.metal`
/// and `hadamardSignF32` in `src/metal/int8_kernels.zig`.
pub fn hint8HadamardSign(col: u32, seed: u32) f32 {
    var h: u32 = (col ^ seed) *% 0x9E37_79B1;
    h ^= h >> 16;
    h *%= 0x85EB_CA6B;
    h ^= h >> 13;
    return if ((h & 1) != 0) -1.0 else 1.0;
}

/// In-place normalized 256-point radix-2 Walsh-Hadamard transform (`H_256 / 16`).
/// Self-inverse orthogonal: `fwht256InPlace(fwht256InPlace(x)) == x`.
pub fn fwht256InPlace(buf: *[HINT8_BLOCK_SIZE]f32) void {
    var half: usize = 1;
    while (half < HINT8_BLOCK_SIZE) : (half <<= 1) {
        const step = half << 1;
        var base: usize = 0;
        while (base < HINT8_BLOCK_SIZE) : (base += step) {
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

/// Applies the forward signed 256-pt FWHT `R_g x = (H_256 / 16) (D_g x)` to a 256-element block.
pub fn rotateHint8BlockForward(
    src: *const [HINT8_BLOCK_SIZE]f32,
    dst: *[HINT8_BLOCK_SIZE]f32,
    col_base: usize,
    seed: u32,
) void {
    for (0..HINT8_BLOCK_SIZE) |j| {
        const col_u32: u32 = @intCast(col_base + j);
        dst[j] = src[j] * hint8HadamardSign(col_u32, seed);
    }
    fwht256InPlace(dst);
}

pub fn roundToNearestEvenI8(x: f32) i8 {
    if (!std.math.isFinite(x)) return 0;
    const clamped = std.math.clamp(x, -127.0, 127.0);
    // Exact IEEE-754 / MSL `rint` round-to-nearest-even semantics.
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

fn writeScaleLe(scale_bytes: []u8, scale_idx: usize, scale: f32) void {
    const off = scale_idx * @sizeOf(f32);
    std.mem.writeInt(u32, scale_bytes[off..][0..4], @bitCast(scale), .little);
}

fn readScaleLe(scale_bytes: []const u8, scale_idx: usize) f32 {
    const off = scale_idx * @sizeOf(f32);
    return @bitCast(std.mem.readInt(u32, scale_bytes[off..][0..4], .little));
}

const HINT8_RTN_MAX_THREADS: usize = 32;
const HINT8_RTN_PAR_ROW_THRESHOLD: usize = 32;
const HINT8_RTN_PAR_ELEM_THRESHOLD: usize = 65_536;

fn blockAmaxSimd(block: *const [HINT8_BLOCK_SIZE]f32) f32 {
    const V = 8;
    const VF = @Vector(V, f32);
    var vmax: VF = @splat(0.0);
    var j: usize = 0;
    while (j < HINT8_BLOCK_SIZE) : (j += V) {
        const av = @abs(@as(VF, block[j..][0..V].*));
        vmax = @select(f32, av > vmax, av, vmax);
    }
    var amax: f32 = 0.0;
    const lanes: [V]f32 = vmax;
    for (lanes) |v| {
        if (v > amax) amax = v;
    }
    return amax;
}

fn packHint8B256RowsRange(
    weights_f32: []const f32,
    dst_i8: []u8,
    dst_scales: []u8,
    rows: usize,
    cols: usize,
    seed: u32,
    row_start: usize,
    row_end: usize,
) void {
    const num_blocks = cols / HINT8_BLOCK_SIZE;
    var block: [HINT8_BLOCK_SIZE]f32 = undefined;
    for (row_start..row_end) |r| {
        const row_base = r * cols;
        for (0..num_blocks) |g| {
            const col_base = g * HINT8_BLOCK_SIZE;
            const src_ptr: *const [HINT8_BLOCK_SIZE]f32 = weights_f32[row_base + col_base ..][0..HINT8_BLOCK_SIZE];
            rotateHint8BlockForward(src_ptr, &block, col_base, seed);

            const amax = blockAmaxSimd(&block);
            const positive = amax > 0.0 and std.math.isFinite(amax);
            const safe_max: f32 = @max(amax, HINT8_SCALE_FLOOR);
            const scale: f32 = if (positive) amax / 127.0 else 0.0;
            const inv_scale: f32 = if (positive) 127.0 / safe_max else 0.0;
            writeScaleLe(dst_scales, g * rows + r, scale);

            const dst_base = row_base + col_base;
            for (0..HINT8_BLOCK_SIZE) |j| {
                const q = roundToNearestEvenI8(block[j] * inv_scale);
                dst_i8[dst_base + j] = @bitCast(q);
            }
        }
    }
}

fn packHint8PcRowsRange(
    weights_f32: []const f32,
    dst_i8: []u8,
    dst_scales: []u8,
    rot_row: []f32,
    cols: usize,
    seed: u32,
    row_start: usize,
    row_end: usize,
) void {
    const num_blocks = cols / HINT8_BLOCK_SIZE;
    for (row_start..row_end) |r| {
        const row_base = r * cols;
        var amax: f32 = 0.0;
        for (0..num_blocks) |g| {
            const col_base = g * HINT8_BLOCK_SIZE;
            const src_ptr: *const [HINT8_BLOCK_SIZE]f32 = weights_f32[row_base + col_base ..][0..HINT8_BLOCK_SIZE];
            const dst_ptr: *[HINT8_BLOCK_SIZE]f32 = rot_row[col_base..][0..HINT8_BLOCK_SIZE];
            rotateHint8BlockForward(src_ptr, dst_ptr, col_base, seed);
            const bmax = blockAmaxSimd(dst_ptr);
            if (bmax > amax) amax = bmax;
        }
        const positive = amax > 0.0 and std.math.isFinite(amax);
        const safe_max: f32 = @max(amax, HINT8_SCALE_FLOOR);
        const scale: f32 = if (positive) amax / 127.0 else 0.0;
        const inv_scale: f32 = if (positive) 127.0 / safe_max else 0.0;
        writeScaleLe(dst_scales, r, scale);

        for (0..cols) |c| {
            const q = roundToNearestEvenI8(rot_row[c] * inv_scale);
            dst_i8[row_base + c] = @bitCast(q);
        }
    }
}

/// Packs an FP32 weight matrix `[rows, cols]` (`cols % 256 == 0`) into canonical `hint8_b256` bytes:
/// `[rows * cols] i8` row-major rotated weights immediately followed by `[(cols / 256) * rows] f32`
/// block-major little-endian scales. Bit-identical to `metal.int8_kernels.packWeightsW8A8HadamardB256`
/// and `fwht_quantize_i8_b256_f32` in `kernels/photon_int8.metal`.
pub fn packHint8B256Cpu(
    allocator: std.mem.Allocator,
    weights_f32: []const f32,
    rows: usize,
    cols: usize,
    seed: u32,
) (CoreError || std.mem.Allocator.Error)![]u8 {
    const w_bytes = try hint8WeightBytes(rows, cols);
    const s_bytes = try hint8ScaleBytes(rows, cols);
    const total_bytes = std.math.add(usize, w_bytes, s_bytes) catch return error.ByteSizeOverflow;
    if (weights_f32.len != w_bytes) return error.ElementCountMismatch;

    const out = try allocator.alloc(u8, total_bytes);
    errdefer allocator.free(out);

    const dst_i8 = out[0..w_bytes];
    const dst_scales = out[w_bytes..total_bytes];

    const cpu_count: usize = std.Thread.getCpuCount() catch 1;
    const num_threads: usize = if (rows >= HINT8_RTN_PAR_ROW_THRESHOLD and w_bytes >= HINT8_RTN_PAR_ELEM_THRESHOLD and cpu_count > 1)
        @min(cpu_count, @min(HINT8_RTN_MAX_THREADS, (rows + 15) / 16))
    else
        1;

    if (num_threads <= 1) {
        packHint8B256RowsRange(weights_f32, dst_i8, dst_scales, rows, cols, seed, 0, rows);
        return out;
    }

    const Worker = struct {
        weights_f32: []const f32,
        dst_i8: []u8,
        dst_scales: []u8,
        rows: usize,
        cols: usize,
        seed: u32,
        row_start: usize,
        row_end: usize,

        fn run(ctx: @This()) void {
            packHint8B256RowsRange(
                ctx.weights_f32,
                ctx.dst_i8,
                ctx.dst_scales,
                ctx.rows,
                ctx.cols,
                ctx.seed,
                ctx.row_start,
                ctx.row_end,
            );
        }
    };

    var handles: [HINT8_RTN_MAX_THREADS]?std.Thread = @splat(null);
    const chunk = (rows + num_threads - 1) / num_threads;
    for (1..num_threads) |t| {
        const rs = t * chunk;
        if (rs >= rows) break;
        const re = @min(rows, rs + chunk);
        const ctx = Worker{
            .weights_f32 = weights_f32,
            .dst_i8 = dst_i8,
            .dst_scales = dst_scales,
            .rows = rows,
            .cols = cols,
            .seed = seed,
            .row_start = rs,
            .row_end = re,
        };
        handles[t] = std.Thread.spawn(.{}, Worker.run, .{ctx}) catch blk: {
            Worker.run(ctx);
            break :blk null;
        };
    }
    packHint8B256RowsRange(weights_f32, dst_i8, dst_scales, rows, cols, seed, 0, @min(rows, chunk));
    for (handles[1..num_threads]) |h| {
        if (h) |th| th.join();
    }

    return out;
}

/// Packs an FP32 weight matrix `[rows, cols]` (`cols % 256 == 0`) into canonical `hint8_pc` bytes:
/// `[rows * cols] i8` row-major rotated weights immediately followed by `[rows] f32` per-channel
/// little-endian scales. Bit-identical to `fwht_quantize_i8_pc_f32` in `kernels/photon_int8.metal`.
pub fn packHint8PcCpu(
    allocator: std.mem.Allocator,
    weights_f32: []const f32,
    rows: usize,
    cols: usize,
    seed: u32,
) (CoreError || std.mem.Allocator.Error)![]u8 {
    const w_bytes = try hint8WeightBytes(rows, cols);
    const s_bytes = try hint8PcScaleBytes(rows, cols);
    const total_bytes = std.math.add(usize, w_bytes, s_bytes) catch return error.ByteSizeOverflow;
    if (weights_f32.len != w_bytes) return error.ElementCountMismatch;

    const out = try allocator.alloc(u8, total_bytes);
    errdefer allocator.free(out);

    const dst_i8 = out[0..w_bytes];
    const dst_scales = out[w_bytes..total_bytes];

    const cpu_count: usize = std.Thread.getCpuCount() catch 1;
    const num_threads: usize = if (rows >= HINT8_RTN_PAR_ROW_THRESHOLD and w_bytes >= HINT8_RTN_PAR_ELEM_THRESHOLD and cpu_count > 1)
        @min(cpu_count, @min(HINT8_RTN_MAX_THREADS, (rows + 15) / 16))
    else
        1;

    const rot_buf = try allocator.alloc(f32, num_threads * cols);
    defer allocator.free(rot_buf);

    if (num_threads <= 1) {
        packHint8PcRowsRange(weights_f32, dst_i8, dst_scales, rot_buf[0..cols], cols, seed, 0, rows);
        return out;
    }

    const Worker = struct {
        weights_f32: []const f32,
        dst_i8: []u8,
        dst_scales: []u8,
        rot_row: []f32,
        cols: usize,
        seed: u32,
        row_start: usize,
        row_end: usize,

        fn run(ctx: @This()) void {
            packHint8PcRowsRange(
                ctx.weights_f32,
                ctx.dst_i8,
                ctx.dst_scales,
                ctx.rot_row,
                ctx.cols,
                ctx.seed,
                ctx.row_start,
                ctx.row_end,
            );
        }
    };

    var handles: [HINT8_RTN_MAX_THREADS]?std.Thread = @splat(null);
    const chunk = (rows + num_threads - 1) / num_threads;
    for (1..num_threads) |t| {
        const rs = t * chunk;
        if (rs >= rows) break;
        const re = @min(rows, rs + chunk);
        const ctx = Worker{
            .weights_f32 = weights_f32,
            .dst_i8 = dst_i8,
            .dst_scales = dst_scales,
            .rot_row = rot_buf[t * cols .. (t + 1) * cols],
            .cols = cols,
            .seed = seed,
            .row_start = rs,
            .row_end = re,
        };
        handles[t] = std.Thread.spawn(.{}, Worker.run, .{ctx}) catch blk: {
            Worker.run(ctx);
            break :blk null;
        };
    }
    packHint8PcRowsRange(weights_f32, dst_i8, dst_scales, rot_buf[0..cols], cols, seed, 0, @min(rows, chunk));
    for (handles[1..num_threads]) |h| {
        if (h) |th| th.join();
    }

    return out;
}

/// Computes normalized upper-triangular GPTQ error-propagation coefficients `coeff[j, k] = U[j, k] / U[j, j]`
/// for `k > j`, where `H_damped = V V^T` (reverse upper-triangular Cholesky) and `U = V^{-1}`.
/// Returns `false` if the block Hessian is zero/non-finite/non-SPD (caller falls back cleanly to RTN).
fn computeGptqUpdateCoeffs(
    h_in: []const f64,
    h_sym: []f64,
    v_mat: []f64,
    v_t: []f64,
    coeff: []f64,
    damp_ratio: f64,
) bool {
    const B = HINT8_BLOCK_SIZE;
    var trace: f64 = 0.0;
    for (0..B) |i| {
        for (i..B) |j| {
            const a = h_in[i * B + j];
            const b = h_in[j * B + i];
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) return false;
            const avg = 0.5 * (a + b);
            h_sym[i * B + j] = avg;
            h_sym[j * B + i] = avg;
        }
        const d = h_sym[i * B + i];
        if (d > 0.0) trace += d;
    }

    const mean_diag = trace / @as(f64, @floatFromInt(B));
    if (!std.math.isFinite(mean_diag) or mean_diag <= 1e-30) return false;

    const base_ratio: f64 = if (std.math.isFinite(damp_ratio) and damp_ratio > 0.0) damp_ratio else 0.01;
    const damp_multipliers = [_]f64{ 1.0, 10.0, 100.0 };

    var cholesky_ok = false;
    for (damp_multipliers) |mult| {
        const damp = base_ratio * mult * mean_diag;
        @memset(v_mat, 0.0);
        var ok = true;

        // Reverse upper-triangular Cholesky: H_damped = V * V^T
        var j_rev: usize = B;
        while (j_rev > 0) {
            j_rev -= 1;
            const j = j_rev;
            var diag = h_sym[j * B + j] + damp;
            for (j + 1..B) |k| {
                const vjk = v_mat[j * B + k];
                diag -= vjk * vjk;
            }
            if (!std.math.isFinite(diag) or diag <= 1e-30) {
                ok = false;
                break;
            }
            const vjj = @sqrt(diag);
            v_mat[j * B + j] = vjj;
            const inv_vjj = 1.0 / vjj;
            for (0..j) |i| {
                var sum = h_sym[i * B + j];
                for (j + 1..B) |k| {
                    sum -= v_mat[i * B + k] * v_mat[j * B + k];
                }
                v_mat[i * B + j] = sum * inv_vjj;
            }
        }
        if (ok) {
            cholesky_ok = true;
            break;
        }
    }
    if (!cholesky_ok) return false;

    // Transpose V -> v_t[k * B + m] = V[m, k] for contiguous inner dot products.
    for (0..B) |m| {
        for (m..B) |k| {
            v_t[k * B + m] = v_mat[m * B + k];
        }
    }

    // Solve normalized row j of U = V^{-1}: u_tilde[j] = 1, u_tilde[k] = -(1/V[k,k]) * sum_{m=j..k-1} u_tilde[m] * V[m,k].
    @memset(coeff, 0.0);
    for (0..B) |j| {
        const crow = coeff[j * B ..][0..B];
        crow[j] = 1.0;
        for (j + 1..B) |k| {
            const vt_col = v_t[k * B ..][0..B];
            var dot: f64 = 0.0;
            for (j..k) |m| {
                dot += crow[m] * vt_col[m];
            }
            const vkk = v_mat[k * B + k];
            const val = -dot / vkk;
            if (!std.math.isFinite(val)) return false;
            crow[k] = val;
        }
        // Zero diagonal after solving row `j` so aligned SIMD updates starting at `(j + 1) & ~3`
        // leave already-quantized entries `k <= j` untouched with zero scalar prologue.
        crow[j] = 0.0;
    }

    return true;
}

/// Precomputed per-256-block GPTQ update plan reusable across sibling linear projections that share
/// the same input activations (e.g. `qkv`/`z`/`a`/`b`, `q`/`k`/`v`/`idx_qk`, `gate`/`up`).
pub const Hint8GptqPlan = struct {
    cols: usize,
    num_blocks: usize,
    use_gptq: []bool,
    coeffs: []f64, // [num_blocks * 256 * 256], strictly upper-triangular (coeff[j, 0..j+1] == 0)

    pub fn init(
        allocator: std.mem.Allocator,
        hessian_blocks_f64: []const f64,
        cols: usize,
        damp_ratio: f64,
    ) (CoreError || std.mem.Allocator.Error)!Hint8GptqPlan {
        if (cols == 0 or (cols % HINT8_BLOCK_SIZE) != 0) return error.InvalidShape;
        const B = HINT8_BLOCK_SIZE;
        const num_blocks = cols / B;
        const block_h_elems = B * B;
        const expected_h_elems = std.math.mul(usize, num_blocks, block_h_elems) catch return error.ShapeOverflow;
        if (hessian_blocks_f64.len != expected_h_elems) return error.ElementCountMismatch;

        const use_gptq = try allocator.alloc(bool, num_blocks);
        errdefer allocator.free(use_gptq);
        const coeffs = try allocator.alloc(f64, expected_h_elems);
        errdefer allocator.free(coeffs);

        const max_threads: usize = 16;
        const cpu_count: usize = std.Thread.getCpuCount() catch 4;
        const n_threads: usize = if (num_blocks >= 4)
            @min(max_threads, @min(cpu_count, num_blocks))
        else
            1;

        const scratch_per_thread = 3 * block_h_elems;
        const scratch = try allocator.alloc(f64, n_threads * scratch_per_thread);
        defer allocator.free(scratch);

        const Worker = struct {
            hessians: []const f64,
            use_gptq: []bool,
            coeffs: []f64,
            scratch: []f64,
            damp_ratio: f64,
            g_start: usize,
            g_end: usize,

            fn run(ctx: @This()) void {
                const blk_elems = HINT8_BLOCK_SIZE * HINT8_BLOCK_SIZE;
                const h_sym = ctx.scratch[0..blk_elems];
                const v_mat = ctx.scratch[blk_elems .. 2 * blk_elems];
                const v_t = ctx.scratch[2 * blk_elems .. 3 * blk_elems];
                for (ctx.g_start..ctx.g_end) |g| {
                    const h_blk = ctx.hessians[g * blk_elems .. (g + 1) * blk_elems];
                    const c_blk = ctx.coeffs[g * blk_elems .. (g + 1) * blk_elems];
                    ctx.use_gptq[g] = computeGptqUpdateCoeffs(h_blk, h_sym, v_mat, v_t, c_blk, ctx.damp_ratio);
                }
            }
        };

        if (n_threads <= 1) {
            Worker.run(.{
                .hessians = hessian_blocks_f64,
                .use_gptq = use_gptq,
                .coeffs = coeffs,
                .scratch = scratch[0..scratch_per_thread],
                .damp_ratio = damp_ratio,
                .g_start = 0,
                .g_end = num_blocks,
            });
        } else {
            var handles: [max_threads]?std.Thread = @splat(null);
            const per = (num_blocks + n_threads - 1) / n_threads;
            for (0..n_threads) |t| {
                const g0 = t * per;
                if (g0 >= num_blocks) break;
                const g1 = @min(num_blocks, g0 + per);
                const ctx = Worker{
                    .hessians = hessian_blocks_f64,
                    .use_gptq = use_gptq,
                    .coeffs = coeffs,
                    .scratch = scratch[t * scratch_per_thread .. (t + 1) * scratch_per_thread],
                    .damp_ratio = damp_ratio,
                    .g_start = g0,
                    .g_end = g1,
                };
                if (t + 1 == n_threads or g1 == num_blocks) {
                    Worker.run(ctx);
                } else {
                    handles[t] = std.Thread.spawn(.{}, Worker.run, .{ctx}) catch blk: {
                        Worker.run(ctx);
                        break :blk null;
                    };
                }
            }
            for (handles) |h_opt| {
                if (h_opt) |h| h.join();
            }
        }

        return .{
            .cols = cols,
            .num_blocks = num_blocks,
            .use_gptq = use_gptq,
            .coeffs = coeffs,
        };
    }

    pub fn deinit(self: *Hint8GptqPlan, allocator: std.mem.Allocator) void {
        allocator.free(self.coeffs);
        allocator.free(self.use_gptq);
        self.* = undefined;
    }
};

/// Accumulates `[cols / 256, 256, 256]` f64 block Hessians `H_g = (X_rot_g)^T X_rot_g / n_samples`
/// directly in the rotated `H_256` basis. Parallelizes across 256-blocks with SIMD inner loops.
pub fn accumulateRotatedHessiansCpu(
    allocator: std.mem.Allocator,
    x_host: []const f32,
    n_samples: usize,
    cols: usize,
    seed: u32,
    hessians_out: []f64,
) (CoreError || std.mem.Allocator.Error)!void {
    if (cols == 0 or (cols % HINT8_BLOCK_SIZE) != 0) return error.InvalidShape;
    const B = HINT8_BLOCK_SIZE;
    const num_blocks = cols / B;
    const block_h_elems = B * B;
    const expected_x = std.math.mul(usize, n_samples, cols) catch return error.ShapeOverflow;
    const expected_h = std.math.mul(usize, num_blocks, block_h_elems) catch return error.ShapeOverflow;
    if (x_host.len != expected_x or hessians_out.len != expected_h) return error.ElementCountMismatch;

    @memset(hessians_out, 0.0);
    if (n_samples == 0) return;

    const max_threads: usize = 16;
    const cpu_count: usize = std.Thread.getCpuCount() catch 4;
    const n_threads: usize = if (num_blocks >= 4 and n_samples >= 32)
        @min(max_threads, @min(cpu_count, num_blocks))
    else
        1;

    const scratch_per_thread = n_samples * B;
    const x_rot_scratch = try allocator.alloc(f64, n_threads * scratch_per_thread);
    defer allocator.free(x_rot_scratch);

    const Worker = struct {
        x_host: []const f32,
        n_samples: usize,
        cols: usize,
        seed: u32,
        hessians_out: []f64,
        x_rot_buf: []f64,
        g_start: usize,
        g_end: usize,

        fn run(ctx: @This()) void {
            const blk_size = HINT8_BLOCK_SIZE;
            const blk_elems = blk_size * blk_size;
            const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(ctx.n_samples));
            const V = 8;
            const VecF64 = @Vector(V, f64);
            var rot_f32: [blk_size]f32 = undefined;

            for (ctx.g_start..ctx.g_end) |g| {
                const col_base = g * blk_size;
                for (0..ctx.n_samples) |s| {
                    const src_ptr: *const [blk_size]f32 = ctx.x_host[s * ctx.cols + col_base ..][0..blk_size];
                    rotateHint8BlockForward(src_ptr, &rot_f32, col_base, ctx.seed);
                    const dst_row = ctx.x_rot_buf[s * blk_size ..][0..blk_size];
                    for (0..blk_size) |j| dst_row[j] = @as(f64, rot_f32[j]);
                }

                const h_blk = ctx.hessians_out[g * blk_elems .. (g + 1) * blk_elems];
                for (0..ctx.n_samples) |s| {
                    const xr = ctx.x_rot_buf[s * blk_size ..][0..blk_size];
                    for (0..blk_size) |i| {
                        const xi_scaled = xr[i] * inv_n;
                        const h_row = h_blk[i * blk_size ..][0..blk_size];
                        const vxi: VecF64 = @splat(xi_scaled);
                        var j: usize = i;
                        while (j < blk_size and (j & (V - 1)) != 0) : (j += 1) {
                            h_row[j] += xi_scaled * xr[j];
                        }
                        while (j + V <= blk_size) : (j += V) {
                            const vxj: VecF64 = xr[j..][0..V].*;
                            const vh: VecF64 = h_row[j..][0..V].*;
                            h_row[j..][0..V].* = vh + vxi * vxj;
                        }
                        while (j < blk_size) : (j += 1) {
                            h_row[j] += xi_scaled * xr[j];
                        }
                    }
                }
                for (0..blk_size) |i| {
                    for (i + 1..blk_size) |j| {
                        h_blk[j * blk_size + i] = h_blk[i * blk_size + j];
                    }
                }
            }
        }
    };

    if (n_threads <= 1) {
        Worker.run(.{
            .x_host = x_host,
            .n_samples = n_samples,
            .cols = cols,
            .seed = seed,
            .hessians_out = hessians_out,
            .x_rot_buf = x_rot_scratch[0..scratch_per_thread],
            .g_start = 0,
            .g_end = num_blocks,
        });
    } else {
        var handles: [max_threads]?std.Thread = @splat(null);
        const per = (num_blocks + n_threads - 1) / n_threads;
        for (0..n_threads) |t| {
            const g0 = t * per;
            if (g0 >= num_blocks) break;
            const g1 = @min(num_blocks, g0 + per);
            const ctx = Worker{
                .x_host = x_host,
                .n_samples = n_samples,
                .cols = cols,
                .seed = seed,
                .hessians_out = hessians_out,
                .x_rot_buf = x_rot_scratch[t * scratch_per_thread .. (t + 1) * scratch_per_thread],
                .g_start = g0,
                .g_end = g1,
            };
            if (t + 1 == n_threads or g1 == num_blocks) {
                Worker.run(ctx);
            } else {
                handles[t] = std.Thread.spawn(.{}, Worker.run, .{ctx}) catch blk: {
                    Worker.run(ctx);
                    break :blk null;
                };
            }
        }
        for (handles) |h_opt| {
            if (h_opt) |h| h.join();
        }
    }
}

/// Accumulates `[cols / 256, 256, 256]` rotated block Hessians over a subset of rows `row_indices`
/// from `x_host [total_rows, cols]` (used for routed MoE expert calibration without copying `x_host`).
pub fn accumulateRotatedHessiansSelectedCpu(
    allocator: std.mem.Allocator,
    x_host: []const f32,
    row_indices: []const u32,
    cols: usize,
    seed: u32,
    hessians_out: []f64,
) (CoreError || std.mem.Allocator.Error)!void {
    if (cols == 0 or (cols % HINT8_BLOCK_SIZE) != 0) return error.InvalidShape;
    const B = HINT8_BLOCK_SIZE;
    const num_blocks = cols / B;
    const block_h_elems = B * B;
    const expected_h = std.math.mul(usize, num_blocks, block_h_elems) catch return error.ShapeOverflow;
    if (hessians_out.len != expected_h) return error.ElementCountMismatch;

    @memset(hessians_out, 0.0);
    if (row_indices.len == 0) return;

    const n_sel = row_indices.len;
    const x_rot_buf = try allocator.alloc(f64, n_sel * B);
    defer allocator.free(x_rot_buf);

    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(n_sel));
    const V = 8;
    const VecF64 = @Vector(V, f64);
    var rot_f32: [B]f32 = undefined;

    for (0..num_blocks) |g| {
        const col_base = g * B;
        for (row_indices, 0..) |row_idx, s| {
            const off = @as(usize, row_idx) * cols + col_base;
            if (off + B > x_host.len) return error.ElementCountMismatch;
            const src_ptr: *const [B]f32 = x_host[off..][0..B];
            rotateHint8BlockForward(src_ptr, &rot_f32, col_base, seed);
            const dst_row = x_rot_buf[s * B ..][0..B];
            for (0..B) |j| dst_row[j] = @as(f64, rot_f32[j]);
        }

        const h_blk = hessians_out[g * block_h_elems .. (g + 1) * block_h_elems];
        for (0..n_sel) |s| {
            const xr = x_rot_buf[s * B ..][0..B];
            for (0..B) |i| {
                const xi_scaled = xr[i] * inv_n;
                const h_row = h_blk[i * B ..][0..B];
                const vxi: VecF64 = @splat(xi_scaled);
                var j: usize = i;
                while (j < B and (j & (V - 1)) != 0) : (j += 1) {
                    h_row[j] += xi_scaled * xr[j];
                }
                while (j + V <= B) : (j += V) {
                    const vxj: VecF64 = xr[j..][0..V].*;
                    const vh: VecF64 = h_row[j..][0..V].*;
                    h_row[j..][0..V].* = vh + vxi * vxj;
                }
                while (j < B) : (j += 1) {
                    h_row[j] += xi_scaled * xr[j];
                }
            }
        }
        for (0..B) |i| {
            for (i + 1..B) |j| {
                h_blk[j * B + i] = h_blk[i * B + j];
            }
        }
    }
}

/// Blends an expert-local Hessian toward a layer-global manifold Hessian (`dst = (1 - alpha) * dst + alpha * prior`)
/// to prevent overfitting on sparsely routed MoE experts.
pub fn blendHessiansInPlace(dst: []f64, prior: []const f64, alpha: f64) void {
    std.debug.assert(dst.len == prior.len);
    const a = std.math.clamp(alpha, 0.0, 1.0);
    const one_minus_a = 1.0 - a;
    for (dst, prior) |*d, p| {
        d.* = one_minus_a * d.* + a * p;
    }
}

/// Packs an FP32 weight matrix `[rows, cols]` (`cols % 256 == 0`) into canonical `hint8_b256` bytes
/// using per-256-block Hessian-guided GPTQ rounding directly in the rotated `H_256` basis.
///
/// `hessian_blocks_f64` supplies `[cols / 256, 256, 256]` block Hessians `H_g = (X_rot_g)^T X_rot_g / N_calib`
/// in the rotated `H_256` basis. Degenerate or zero block Hessians fall back cleanly to RTN without NaN.
pub fn packHint8B256GptqCpu(
    allocator: std.mem.Allocator,
    weights_f32: []const f32,
    hessian_blocks_f64: []const f64,
    rows: usize,
    cols: usize,
    seed: u32,
    damp_ratio: f64,
) (CoreError || std.mem.Allocator.Error)![]u8 {
    const w_bytes = try hint8WeightBytes(rows, cols);
    const s_bytes = try hint8ScaleBytes(rows, cols);
    const total_bytes = std.math.add(usize, w_bytes, s_bytes) catch return error.ByteSizeOverflow;
    if (weights_f32.len != w_bytes) return error.ElementCountMismatch;

    const B = HINT8_BLOCK_SIZE;
    const num_blocks = cols / B;
    const block_h_elems = B * B;
    const expected_h_elems = std.math.mul(usize, num_blocks, block_h_elems) catch return error.ShapeOverflow;
    if (hessian_blocks_f64.len != expected_h_elems) return error.ElementCountMismatch;

    const out = try allocator.alloc(u8, total_bytes);
    errdefer allocator.free(out);

    const h_sym = try allocator.alloc(f64, block_h_elems);
    defer allocator.free(h_sym);
    const v_mat = try allocator.alloc(f64, block_h_elems);
    defer allocator.free(v_mat);
    const v_t = try allocator.alloc(f64, block_h_elems);
    defer allocator.free(v_t);
    const coeff = try allocator.alloc(f64, block_h_elems);
    defer allocator.free(coeff);

    const dst_i8 = out[0..w_bytes];
    const dst_scales = out[w_bytes..total_bytes];

    var block_f32: [B]f32 = undefined;
    var w_buf: [B]f64 = undefined;

    // Iterate block-outer so each 256x256 Cholesky factor is computed once and reused across all N rows.
    for (0..num_blocks) |g| {
        const col_base = g * B;
        const h_block = hessian_blocks_f64[g * block_h_elems .. (g + 1) * block_h_elems];
        const use_gptq = computeGptqUpdateCoeffs(h_block, h_sym, v_mat, v_t, coeff, damp_ratio);

        for (0..rows) |r| {
            const row_base = r * cols;
            const src_ptr: *const [B]f32 = weights_f32[row_base + col_base ..][0..B];
            rotateHint8BlockForward(src_ptr, &block_f32, col_base, seed);

            var amax: f32 = 0.0;
            for (block_f32) |v| {
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const positive = amax > 0.0 and std.math.isFinite(amax);
            const safe_max: f32 = @max(amax, HINT8_SCALE_FLOOR);
            const scale: f32 = if (positive) amax / 127.0 else 0.0;
            const inv_scale: f32 = if (positive) 127.0 / safe_max else 0.0;
            writeScaleLe(dst_scales, g * rows + r, scale);

            const dst_base = row_base + col_base;
            if (!positive) {
                @memset(dst_i8[dst_base .. dst_base + B], 0);
                continue;
            }

            if (!use_gptq) {
                for (0..B) |j| {
                    const q = roundToNearestEvenI8(block_f32[j] * inv_scale);
                    dst_i8[dst_base + j] = @bitCast(q);
                }
                continue;
            }

            for (0..B) |j| {
                w_buf[j] = @as(f64, block_f32[j]);
            }
            const scale_f64: f64 = @as(f64, scale);
            const inv_scale_f64: f64 = @as(f64, inv_scale);

            for (0..B) |j| {
                const wj = w_buf[j];
                const q = roundToNearestEvenI8(@floatCast(wj * inv_scale_f64));
                dst_i8[dst_base + j] = @bitCast(q);
                const deq = @as(f64, @floatFromInt(q)) * scale_f64;
                const err = wj - deq;
                const crow = coeff[j * B ..][0..B];
                for (j + 1..B) |k| {
                    w_buf[k] -= err * crow[k];
                }
            }
        }
    }

    return out;
}

/// Packs an FP32 weight matrix `[rows, cols]` (`cols % 256 == 0`) into split canonical `hint8_pc`
/// buffers (`dst_i8 [rows * cols]` + per-channel `dst_scales [rows]`) using a precomputed
/// `Hint8GptqPlan`. Performs single-pass row rotation, aligned SIMD f64 error propagation, and
/// zero-allocation row-parallel multithreading.
pub fn packHint8PcGptqWithPlanSplitCpu(
    allocator: std.mem.Allocator,
    plan: *const Hint8GptqPlan,
    weights_f32: []const f32,
    rows: usize,
    cols: usize,
    seed: u32,
    dst_i8: []i8,
    dst_scales: []f32,
) (CoreError || std.mem.Allocator.Error)!void {
    const w_elems = try hint8WeightBytes(rows, cols);
    if (plan.cols != cols) return error.InvalidShape;
    if (weights_f32.len != w_elems or dst_i8.len != w_elems or dst_scales.len != rows) {
        return error.ElementCountMismatch;
    }

    const max_threads: usize = 16;
    const cpu_count: usize = std.Thread.getCpuCount() catch 4;
    const n_threads: usize = if (rows >= 32 and w_elems >= 65536)
        @min(max_threads, @min(cpu_count, rows / 16))
    else
        1;

    const rot_scratch = try allocator.alloc(f32, n_threads * cols);
    defer allocator.free(rot_scratch);

    const Worker = struct {
        plan: *const Hint8GptqPlan,
        weights_f32: []const f32,
        dst_i8: []i8,
        dst_scales: []f32,
        rot_row: []f32,
        cols: usize,
        seed: u32,
        r_start: usize,
        r_end: usize,

        fn run(ctx: @This()) void {
            const B = HINT8_BLOCK_SIZE;
            const block_h_elems = B * B;
            const num_blocks = ctx.plan.num_blocks;
            const Vec4 = @Vector(4, f64);
            var w_buf: [B]f64 align(32) = undefined;

            for (ctx.r_start..ctx.r_end) |r| {
                const row_base = r * ctx.cols;
                var amax: f32 = 0.0;
                for (0..num_blocks) |g| {
                    const col_base = g * B;
                    const src_ptr: *const [B]f32 = ctx.weights_f32[row_base + col_base ..][0..B];
                    const dst_rot: *[B]f32 = ctx.rot_row[col_base..][0..B];
                    rotateHint8BlockForward(src_ptr, dst_rot, col_base, ctx.seed);
                    for (dst_rot) |v| {
                        const av = @abs(v);
                        if (av > amax) amax = av;
                    }
                }

                const positive = amax > 0.0 and std.math.isFinite(amax);
                const safe_max: f32 = @max(amax, HINT8_SCALE_FLOOR);
                const scale: f32 = if (positive) amax / 127.0 else 0.0;
                const inv_scale: f32 = if (positive) 127.0 / safe_max else 0.0;
                ctx.dst_scales[r] = scale;

                if (!positive) {
                    @memset(ctx.dst_i8[row_base .. row_base + ctx.cols], 0);
                    continue;
                }

                const scale_f64: f64 = @as(f64, scale);
                const inv_scale_f64: f64 = @as(f64, inv_scale);

                for (0..num_blocks) |g| {
                    const col_base = g * B;
                    const dst_base = row_base + col_base;
                    const rot_blk = ctx.rot_row[col_base..][0..B];

                    if (!ctx.plan.use_gptq[g]) {
                        for (0..B) |j| {
                            ctx.dst_i8[dst_base + j] = roundToNearestEvenI8(rot_blk[j] * inv_scale);
                        }
                        continue;
                    }

                    for (0..B) |j| w_buf[j] = @as(f64, rot_blk[j]);
                    const blk_coeff = ctx.plan.coeffs[g * block_h_elems .. (g + 1) * block_h_elems];

                    for (0..B) |j| {
                        const wj = w_buf[j];
                        const q = roundToNearestEvenI8(@floatCast(wj * inv_scale_f64));
                        ctx.dst_i8[dst_base + j] = q;
                        const deq = @as(f64, @floatFromInt(q)) * scale_f64;
                        const err = wj - deq;
                        if (err == 0.0) continue;
                        const crow = blk_coeff[j * B ..][0..B];
                        const verr: Vec4 = @splat(err);
                        var k: usize = (j + 1) & ~@as(usize, 3);
                        while (k < B) : (k += 4) {
                            const wv: Vec4 = w_buf[k..][0..4].*;
                            const cv: Vec4 = crow[k..][0..4].*;
                            w_buf[k..][0..4].* = wv - verr * cv;
                        }
                    }
                }
            }
        }
    };

    if (n_threads <= 1) {
        Worker.run(.{
            .plan = plan,
            .weights_f32 = weights_f32,
            .dst_i8 = dst_i8,
            .dst_scales = dst_scales,
            .rot_row = rot_scratch[0..cols],
            .cols = cols,
            .seed = seed,
            .r_start = 0,
            .r_end = rows,
        });
    } else {
        var handles: [max_threads]?std.Thread = @splat(null);
        const per = (rows + n_threads - 1) / n_threads;
        for (0..n_threads) |t| {
            const r0 = t * per;
            if (r0 >= rows) break;
            const r1 = @min(rows, r0 + per);
            const ctx = Worker{
                .plan = plan,
                .weights_f32 = weights_f32,
                .dst_i8 = dst_i8,
                .dst_scales = dst_scales,
                .rot_row = rot_scratch[t * cols .. (t + 1) * cols],
                .cols = cols,
                .seed = seed,
                .r_start = r0,
                .r_end = r1,
            };
            if (t + 1 == n_threads or r1 == rows) {
                Worker.run(ctx);
            } else {
                handles[t] = std.Thread.spawn(.{}, Worker.run, .{ctx}) catch blk: {
                    Worker.run(ctx);
                    break :blk null;
                };
            }
        }
        for (handles) |h_opt| {
            if (h_opt) |h| h.join();
        }
    }
}

/// Packs an FP32 weight matrix `[rows, cols]` (`cols % 256 == 0`) into canonical `hint8_pc` bytes
/// using a precomputed `Hint8GptqPlan`.
pub fn packHint8PcGptqWithPlanCpu(
    allocator: std.mem.Allocator,
    plan: *const Hint8GptqPlan,
    weights_f32: []const f32,
    rows: usize,
    cols: usize,
    seed: u32,
) (CoreError || std.mem.Allocator.Error)![]u8 {
    const w_bytes = try hint8WeightBytes(rows, cols);
    const s_bytes = try hint8PcScaleBytes(rows, cols);
    const total_bytes = std.math.add(usize, w_bytes, s_bytes) catch return error.ByteSizeOverflow;
    if (weights_f32.len != w_bytes) return error.ElementCountMismatch;

    const out = try allocator.alloc(u8, total_bytes);
    errdefer allocator.free(out);

    const dst_i8: []i8 = @ptrCast(out[0..w_bytes]);
    const scales_tmp = try allocator.alloc(f32, rows);
    defer allocator.free(scales_tmp);

    try packHint8PcGptqWithPlanSplitCpu(allocator, plan, weights_f32, rows, cols, seed, dst_i8, scales_tmp);
    const dst_scales = out[w_bytes..total_bytes];
    for (scales_tmp, 0..) |s, r| {
        writeScaleLe(dst_scales, r, s);
    }
    return out;
}

/// Packs an FP32 weight matrix `[rows, cols]` (`cols % 256 == 0`) into canonical `hint8_pc` bytes
/// using per-256-block Hessian-guided GPTQ rounding with a single per-row scale in the `H_256` basis.
pub fn packHint8PcGptqCpu(
    allocator: std.mem.Allocator,
    weights_f32: []const f32,
    hessian_blocks_f64: []const f64,
    rows: usize,
    cols: usize,
    seed: u32,
    damp_ratio: f64,
) (CoreError || std.mem.Allocator.Error)![]u8 {
    var plan = try Hint8GptqPlan.init(allocator, hessian_blocks_f64, cols, damp_ratio);
    defer plan.deinit(allocator);
    return packHint8PcGptqWithPlanCpu(allocator, &plan, weights_f32, rows, cols, seed);
}

/// Unpacks canonical `hint8_b256` payload bytes back into an FP32 `[rows, cols]` matrix
/// by scaling each rotated block and applying the exact inverse signed 256-pt FWHT `R_g^T = D_g (H_256 / 16)`.
pub fn dequantHint8B256Cpu(
    allocator: std.mem.Allocator,
    packed_bytes: []const u8,
    rows: usize,
    cols: usize,
    seed: u32,
) (CoreError || std.mem.Allocator.Error)![]f32 {
    const w_bytes = try hint8WeightBytes(rows, cols);
    const s_bytes = try hint8ScaleBytes(rows, cols);
    const total_bytes = std.math.add(usize, w_bytes, s_bytes) catch return error.ByteSizeOverflow;
    if (packed_bytes.len != total_bytes) return error.ElementCountMismatch;

    const out = try allocator.alloc(f32, w_bytes);
    errdefer allocator.free(out);

    const src_i8 = packed_bytes[0..w_bytes];
    const src_scales = packed_bytes[w_bytes..total_bytes];
    const num_blocks = cols / HINT8_BLOCK_SIZE;

    var block: [HINT8_BLOCK_SIZE]f32 = undefined;
    for (0..rows) |r| {
        const row_base = r * cols;
        for (0..num_blocks) |g| {
            const col_base = g * HINT8_BLOCK_SIZE;
            const scale = readScaleLe(src_scales, g * rows + r);
            const src_base = row_base + col_base;
            for (0..HINT8_BLOCK_SIZE) |j| {
                const q: i8 = @bitCast(src_i8[src_base + j]);
                block[j] = @as(f32, @floatFromInt(q)) * scale;
            }
            // Inverse of R_g = H_256 * D_g is R_g^T = D_g * H_256 (FWHT first, then column sign).
            fwht256InPlace(&block);
            for (0..HINT8_BLOCK_SIZE) |j| {
                const col_u32: u32 = @intCast(col_base + j);
                out[src_base + j] = block[j] * hint8HadamardSign(col_u32, seed);
            }
        }
    }

    return out;
}

/// Unpacks canonical `hint8_pc` payload bytes back into an FP32 `[rows, cols]` matrix.
pub fn dequantHint8PcCpu(
    allocator: std.mem.Allocator,
    packed_bytes: []const u8,
    rows: usize,
    cols: usize,
    seed: u32,
) (CoreError || std.mem.Allocator.Error)![]f32 {
    const w_bytes = try hint8WeightBytes(rows, cols);
    const s_bytes = try hint8PcScaleBytes(rows, cols);
    const total_bytes = std.math.add(usize, w_bytes, s_bytes) catch return error.ByteSizeOverflow;
    if (packed_bytes.len != total_bytes) return error.ElementCountMismatch;

    const out = try allocator.alloc(f32, w_bytes);
    errdefer allocator.free(out);

    const src_i8 = packed_bytes[0..w_bytes];
    const src_scales = packed_bytes[w_bytes..total_bytes];
    const num_blocks = cols / HINT8_BLOCK_SIZE;

    var block: [HINT8_BLOCK_SIZE]f32 = undefined;
    for (0..rows) |r| {
        const row_base = r * cols;
        const scale = readScaleLe(src_scales, r);
        for (0..num_blocks) |g| {
            const col_base = g * HINT8_BLOCK_SIZE;
            const src_base = row_base + col_base;
            for (0..HINT8_BLOCK_SIZE) |j| {
                const q: i8 = @bitCast(src_i8[src_base + j]);
                block[j] = @as(f32, @floatFromInt(q)) * scale;
            }
            fwht256InPlace(&block);
            for (0..HINT8_BLOCK_SIZE) |j| {
                const col_u32: u32 = @intCast(col_base + j);
                out[src_base + j] = block[j] * hint8HadamardSign(col_u32, seed);
            }
        }
    }

    return out;
}

/// Unpacks split canonical `hint8_pc` buffers (`w_i8 [rows * cols]` + `scales [rows]`) into FP32.
pub fn dequantHint8PcSplitCpu(
    allocator: std.mem.Allocator,
    w_i8: []const i8,
    scales: []const f32,
    rows: usize,
    cols: usize,
    seed: u32,
) (CoreError || std.mem.Allocator.Error)![]f32 {
    const w_elems = try hint8WeightBytes(rows, cols);
    if (w_i8.len != w_elems or scales.len != rows) return error.ElementCountMismatch;

    const out = try allocator.alloc(f32, w_elems);
    errdefer allocator.free(out);

    const num_blocks = cols / HINT8_BLOCK_SIZE;
    var block: [HINT8_BLOCK_SIZE]f32 = undefined;
    for (0..rows) |r| {
        const row_base = r * cols;
        const scale = scales[r];
        for (0..num_blocks) |g| {
            const col_base = g * HINT8_BLOCK_SIZE;
            const src_base = row_base + col_base;
            for (0..HINT8_BLOCK_SIZE) |j| {
                block[j] = @as(f32, @floatFromInt(w_i8[src_base + j])) * scale;
            }
            fwht256InPlace(&block);
            for (0..HINT8_BLOCK_SIZE) |j| {
                const col_u32: u32 = @intCast(col_base + j);
                out[src_base + j] = block[j] * hint8HadamardSign(col_u32, seed);
            }
        }
    }

    return out;
}

test "quantizeRowWiseI8 and quantizeGroupWiseI8 handle subnormal inputs without overflow or NaN" {
    const alloc = std.testing.allocator;
    const true_min = std.math.floatTrueMin(f32);
    const weights = [_]f32{
        1e-40, -1e-40, 0.0, true_min,
        -true_min, 0.0, 0.0, 0.0,
    };

    var q_row = try quantizeRowWiseI8(alloc, &weights, 2, 4);
    defer q_row.deinit();
    for (q_row.scales) |s| {
        try std.testing.expect(std.math.isFinite(s));
        try std.testing.expect(s >= 0.0);
    }
    for (q_row.data) |v| {
        try std.testing.expectEqual(@as(i8, 0), v);
    }
    const deq_row = try alloc.alloc(f32, weights.len);
    defer alloc.free(deq_row);
    try dequantizeI8(&q_row, deq_row);
    for (deq_row) |v| {
        try std.testing.expect(std.math.isFinite(v));
    }

    var q_grp = try quantizeGroupWiseI8(alloc, &weights, 2, 4, 2);
    defer q_grp.deinit();
    for (q_grp.scales) |s| {
        try std.testing.expect(std.math.isFinite(s));
        try std.testing.expect(s >= 0.0);
    }
    for (q_grp.data) |v| {
        try std.testing.expectEqual(@as(i8, 0), v);
    }
    const deq_grp = try alloc.alloc(f32, weights.len);
    defer alloc.free(deq_grp);
    try dequantizeI8(&q_grp, deq_grp);
    for (deq_grp) |v| {
        try std.testing.expect(std.math.isFinite(v));
    }
}

test "quantizeRowWiseI8 and quantizeGroupWiseI8 use round-to-nearest-even matching MSL rint" {
    const alloc = std.testing.allocator;
    // max_abs = 127.0 => inv_scale = 1.0 exactly.
    const weights = [_]f32{ 127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127.0 };
    const expected = [_]i8{ 127, 0, 2, 2, 0, -2, -2, -127 };

    var q_row = try quantizeRowWiseI8(alloc, &weights, 1, weights.len);
    defer q_row.deinit();
    try std.testing.expectEqualSlices(i8, &expected, q_row.data);

    // Group size 8 covers the same slice with exact inv_scale = 1.0.
    var q_grp = try quantizeGroupWiseI8(alloc, &weights, 1, weights.len, 8);
    defer q_grp.deinit();
    try std.testing.expectEqualSlices(i8, &expected, q_grp.data);
}

test "safeInvScaleI8 stays finite for subnormal and tiny normal amax" {
    try std.testing.expectEqual(@as(f32, 0.0), safeInvScaleI8(0.0));
    try std.testing.expectEqual(@as(f32, 0.0), safeInvScaleI8(-1.0));
    try std.testing.expectEqual(@as(f32, 0.0), safeInvScaleI8(std.math.nan(f32)));
    try std.testing.expectEqual(@as(f32, 0.0), safeInvScaleI8(std.math.inf(f32)));
    const inv_sub = safeInvScaleI8(std.math.floatTrueMin(f32));
    const inv_tiny = safeInvScaleI8(1e-37);
    try std.testing.expect(std.math.isFinite(inv_sub));
    try std.testing.expect(std.math.isFinite(inv_tiny));
    try std.testing.expectEqual(@as(f32, 127.0 / HINT8_SCALE_FLOOR), inv_tiny);
}
