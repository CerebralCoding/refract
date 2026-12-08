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
