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
    const scaled = @round(val * inv_scale);
    const clamped = std.math.clamp(scaled, -127.0, 127.0);
    return @intFromFloat(clamped);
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
    const inv_scale: f32 = 127.0 / max_abs;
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

fn roundToNearestEvenI8(x: f32) i8 {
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
    const num_blocks = cols / HINT8_BLOCK_SIZE;

    var block: [HINT8_BLOCK_SIZE]f32 = undefined;
    for (0..rows) |r| {
        const row_base = r * cols;
        for (0..num_blocks) |g| {
            const col_base = g * HINT8_BLOCK_SIZE;
            const src_ptr: *const [HINT8_BLOCK_SIZE]f32 = weights_f32[row_base + col_base ..][0..HINT8_BLOCK_SIZE];
            rotateHint8BlockForward(src_ptr, &block, col_base, seed);

            var amax: f32 = 0.0;
            for (block) |v| {
                const av = @abs(v);
                if (av > amax) amax = av;
            }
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
    const num_blocks = cols / HINT8_BLOCK_SIZE;

    const rot_row = try allocator.alloc(f32, cols);
    defer allocator.free(rot_row);

    for (0..rows) |r| {
        const row_base = r * cols;
        var amax: f32 = 0.0;
        for (0..num_blocks) |g| {
            const col_base = g * HINT8_BLOCK_SIZE;
            const src_ptr: *const [HINT8_BLOCK_SIZE]f32 = weights_f32[row_base + col_base ..][0..HINT8_BLOCK_SIZE];
            const dst_ptr: *[HINT8_BLOCK_SIZE]f32 = rot_row[col_base..][0..HINT8_BLOCK_SIZE];
            rotateHint8BlockForward(src_ptr, dst_ptr, col_base, seed);
            for (dst_ptr) |v| {
                const av = @abs(v);
                if (av > amax) amax = av;
            }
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
    }

    return true;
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
    const w_bytes = try hint8WeightBytes(rows, cols);
    const s_bytes = try hint8PcScaleBytes(rows, cols);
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
    const row_scales = try allocator.alloc(f32, rows);
    defer allocator.free(row_scales);
    const row_inv_scales = try allocator.alloc(f32, rows);
    defer allocator.free(row_inv_scales);

    const dst_i8 = out[0..w_bytes];
    const dst_scales = out[w_bytes..total_bytes];

    var block_f32: [B]f32 = undefined;
    var w_buf: [B]f64 = undefined;

    for (0..rows) |r| {
        const row_base = r * cols;
        var amax: f32 = 0.0;
        for (0..num_blocks) |g| {
            const col_base = g * B;
            const src_ptr: *const [B]f32 = weights_f32[row_base + col_base ..][0..B];
            rotateHint8BlockForward(src_ptr, &block_f32, col_base, seed);
            for (block_f32) |v| {
                const av = @abs(v);
                if (av > amax) amax = av;
            }
        }
        const positive = amax > 0.0 and std.math.isFinite(amax);
        const safe_max: f32 = @max(amax, HINT8_SCALE_FLOOR);
        row_scales[r] = if (positive) amax / 127.0 else 0.0;
        row_inv_scales[r] = if (positive) 127.0 / safe_max else 0.0;
        writeScaleLe(dst_scales, r, row_scales[r]);
    }

    for (0..num_blocks) |g| {
        const col_base = g * B;
        const h_block = hessian_blocks_f64[g * block_h_elems .. (g + 1) * block_h_elems];
        const use_gptq = computeGptqUpdateCoeffs(h_block, h_sym, v_mat, v_t, coeff, damp_ratio);

        for (0..rows) |r| {
            const row_base = r * cols;
            const dst_base = row_base + col_base;
            const scale = row_scales[r];
            const inv_scale = row_inv_scales[r];
            if (scale == 0.0) {
                @memset(dst_i8[dst_base .. dst_base + B], 0);
                continue;
            }
            const src_ptr: *const [B]f32 = weights_f32[row_base + col_base ..][0..B];
            rotateHint8BlockForward(src_ptr, &block_f32, col_base, seed);

            if (!use_gptq) {
                for (0..B) |j| {
                    const q = roundToNearestEvenI8(block_f32[j] * inv_scale);
                    dst_i8[dst_base + j] = @bitCast(q);
                }
                continue;
            }

            for (0..B) |j| w_buf[j] = @as(f64, block_f32[j]);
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
