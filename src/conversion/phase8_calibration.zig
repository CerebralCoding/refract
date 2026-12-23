const std = @import("std");
const trace = @import("phase8_trace.zig");
const orthogonal = @import("phase5_surrogate.zig").initRandomOrthonormalMatrix;
const Allocator = std.mem.Allocator;
const Meta = trace.Meta;
const Pair = trace.Pair;
const Digest = trace.Digest;

extern "c" fn cblas_sgemm(order: c_int, ta: c_int, tb: c_int, m: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, b: [*]const f32, ldb: c_int, beta: f32, out: [*]f32, ldc: c_int) void;
extern "c" fn cblas_dgemm(order: c_int, ta: c_int, tb: c_int, m: c_int, n: c_int, k: c_int, alpha: f64, a: [*]const f64, lda: c_int, b: [*]const f64, ldb: c_int, beta: f64, out: [*]f64, ldc: c_int) void;
extern "c" fn dpotrf_(uplo: *const u8, n: *const c_int, a: [*]f64, lda: *const c_int, info: *c_int) void;
extern "c" fn dpotrs_(uplo: *const u8, n: *const c_int, nrhs: *const c_int, a: [*]const f64, lda: *const c_int, b: [*]f64, ldb: *const c_int, info: *c_int) void;
extern "c" fn dpocon_(uplo: *const u8, n: *const c_int, a: [*]const f64, lda: *const c_int, norm: *const f64, rcond: *f64, work: [*]f64, iwork: [*]c_int, info: *c_int) void;
extern "c" fn dgels_(trans: *const u8, m: *const c_int, n: *const c_int, nrhs: *const c_int, a: [*]f64, lda: *const c_int, b: [*]f64, ldb: *const c_int, work: [*]f64, lwork: *const c_int, info: *c_int) void;
const row_major = 101;
const normal = 111;
const transposed = 112;
const max_rank = 128;
const max_c = 8;
const max_features = 3 * max_rank + max_c;
const tile = 128;
pub const ranks = [_]usize{ 32, 64, 128 };
pub const etas = [_]f64{ 1e-4, 1e-2, 1.0 };

pub const Options = struct {
    kind: enum { zero, interpolation, ridge } = .ridge,
    rank: usize = 32,
    history_only: bool = false,
    eta: f64 = 0.01,
    seed: u64 = 8,
    shuffle: bool = false,

    pub fn width(o: Options, c: usize) usize {
        if (o.kind != .ridge) return 0;
        return (if (o.history_only) o.rank * 2 else o.rank * 3) + c;
    }

    fn validate(o: Options, m: Meta) !void {
        if (o.kind != .ridge) {
            if (o.shuffle or o.history_only) return error.InvalidOptions;
            return;
        }
        if (o.rank == 0 or o.rank > m.d or
            (m.d >= 32 and std.mem.indexOfScalar(usize, &ranks, o.rank) == null) or
            std.mem.indexOfScalar(f64, &etas, o.eta) == null) return error.InvalidOptions;
    }
};

pub const Stats = struct {
    samples: usize = 0,
    groups: usize = 0,
    width: usize = 0,
    normal_bytes: usize = 0,
    basis_bytes: usize = 0,
    parameter_bytes: usize = 0,
    lambda: f64 = 0,
    reciprocal_condition: f64 = 0,
    qr: bool = false,
};

const Header = struct {
    meta: Meta,
    options: Options,
    stats: Stats,
    fit: Digest,
    validation: Digest,
    layout: enum { alpha_basis_mean_inv_sd_bias_weights } = .alpha_basis_mean_inv_sd_bias_weights,
    projection: enum { splitmix64_gaussian_qr } = .splitmix64_gaussian_qr,
    position: enum { original_absolute } = .original_absolute,
};
const Sidecar = trace.Archive(Header, 6, "RF8RIDGE");

pub const Metric = struct { relative: f64, cosine: f64, max_abs: f64 };
pub const Diagnostic = struct { samples: usize, k: Metric, v: Metric };
pub const ErrorAccumulator = struct {
    truth: f64 = 0,
    estimate: f64 = 0,
    err: f64 = 0,
    dot: f64 = 0,
    max_abs: f64 = 0,
    pub fn add(a: *ErrorAccumulator, base: f64, x: f64) void {
        a.truth += base * base;
        a.estimate += x * x;
        a.dot += base * x;
        const d = x - base;
        a.err += d * d;
        a.max_abs = @max(a.max_abs, @abs(d));
    }
    pub fn metric(a: ErrorAccumulator) Metric {
        return .{ .relative = a.err / (a.truth + 1e-12), .cosine = a.dot / @max(@sqrt(a.truth * a.estimate), 1e-30), .max_abs = a.max_abs };
    }
};

pub const Model = struct {
    allocator: Allocator,
    meta: Meta,
    options: Options,
    stats: Stats,
    fit_hash: Digest,
    storage: []f32,
    alpha: []f32,
    basis: []f32,
    mean: []f32,
    inv_sd: []f32,
    bias: []f32,
    weights: []f32,

    fn allocate(a: Allocator, m: Meta, o: Options) !Model {
        try m.validate();
        try o.validate(m);
        const f = o.width(m.c);
        const p = 2 * m.k;
        const n_alpha = 2 * m.c;
        const n_basis = if (f > 0) m.d * o.rank else 0;
        const n_bias = if (f > 0) p else 0;
        const count = n_alpha + n_basis + 2 * f + n_bias + f * p;
        const storage = try a.alloc(f32, count);
        const data = storage[n_alpha + n_basis ..];
        return .{ .allocator = a, .meta = m, .options = o, .storage = storage, .fit_hash = undefined, .alpha = storage[0..n_alpha], .basis = storage[n_alpha..][0..n_basis], .mean = data[0..f], .inv_sd = data[f..][0..f], .bias = data[2 * f ..][0..n_bias], .weights = data[2 * f + n_bias ..], .stats = .{ .width = f, .normal_bytes = 8 * f * (f + p), .basis_bytes = 4 * n_basis, .parameter_bytes = count * 4 } };
    }

    pub fn deinit(model: *Model) void {
        model.allocator.free(model.storage);
        model.* = undefined;
    }

    pub fn fit(a: Allocator, pairs: []const Pair, o: Options) !Model {
        if (pairs.len == 0) return error.EmptyFit;
        const m = pairs[0].meta;
        var model = try allocate(a, m, o);
        errdefer model.deinit();
        var digest = std.crypto.hash.sha2.Sha256.init(.{});
        for (pairs, 0..) |pair, i| {
            const mi = pair.meta;
            if (mi.split != .calibration_fit or mi.trajectory != .own) return error.FitForbidden;
            if (!mi.compatible(m) or !std.mem.eql(u8, &m.binary, &mi.binary)) return error.IncompatibleTrajectory;
            for (pairs[0..i]) |earlier| {
                const prev = earlier.meta;
                if (overlaps(mi, prev)) return error.RepeatedDocument;
            }
            try pair.validate();
            try appendDigest(pair, &digest);
            model.stats.samples = try std.math.add(usize, model.stats.samples, mi.middle);
            model.stats.groups += 1;
        }
        model.fit_hash = std.fmt.bytesToHex(digest.finalResult(), .lower);
        @memset(model.alpha, 1);
        if (o.kind != .zero) model.interpolate(pairs);
        if (o.kind == .ridge) {
            const q = try orthogonal(a, m.d, o.rank, o.seed);
            defer a.free(q);
            for (q, model.basis) |x, *b| b.* = @floatCast(x);
            try solve(&model, pairs);
        }
        try trace.finite(model.storage);
        return model;
    }

    fn interpolate(model: Model, pairs: []const Pair) void {
        for (0..2) |field| {
            for (0..model.meta.c) |r| {
                var numerator: f64 = 0;
                var denominator: f64 = 0;
                for (pairs) |pair| {
                    const m = pair.meta;
                    const rows = m.middle / m.c;
                    if (rows < 2) continue;
                    const coarse = if (field == 0) pair.fk else pair.fv;
                    const teacher = if (field == 0) pair.tk else pair.tv;
                    const w = 1.0 / @as(f64, @floatFromInt(rows - 1));
                    for (1..rows) |g| {
                        for (0..m.k) |j| {
                            const prev: f64 = coarse[(g - 1) * m.k + j];
                            const d: f64 = coarse[g * m.k + j] - prev;
                            const y: f64 = teacher[(g * m.c + r) * m.k + j] - prev;
                            numerator += w * d * y;
                            denominator += w * d * d;
                        }
                    }
                }
                if (denominator > 1e-12) model.alpha[field * model.meta.c + r] = @floatCast(std.math.clamp(numerator / denominator, 0, 1));
            }
        }
    }

    fn features(model: Model, x: []const f32, prev: []const f32, out: []f32) void {
        const c = model.meta.c;
        const d = model.meta.d;
        const f = model.stats.width;
        const r = model.options.rank;
        var proj: [(max_c + 1) * max_rank]f32 = undefined;
        const rr: c_int = @intCast(r);
        const dd: c_int = @intCast(d);
        cblas_sgemm(row_major, normal, normal, @intCast(c), rr, dd, 1, x.ptr, dd, model.basis.ptr, rr, 0, proj[r..].ptr, rr);
        if (prev.len > 0) cblas_sgemm(row_major, normal, normal, 1, rr, dd, 1, prev.ptr, dd, model.basis.ptr, rr, 0, &proj, rr) else @memcpy(proj[0..r], proj[r..][0..r]);
        @memset(out, 0);
        for (0..r) |j| {
            var mean: f32 = 0;
            for (1..c + 1) |i| mean += proj[i * r + j];
            mean /= @floatFromInt(c);
            for (0..c) |i| {
                const current = proj[(i + 1) * r + j];
                out[i * f + j] = current;
                out[i * f + r + j] = current - proj[i * r + j];
                if (!model.options.history_only) out[i * f + 2 * r + j] = current - mean;
            }
        }
        for (0..c) |i| out[i * f + f - c + i] = 1;
    }

    pub fn predict(model: Model, x_group: []const f32, x_prev: []const f32, prev_k: []const f32, prev_v: []const f32, k: []const f32, v: []const f32, out_k: []f32, out_v: []f32) !void {
        const m = model.meta;
        const first = prev_k.len == 0;
        if (k.len != m.k or v.len != m.k or out_k.len != m.c * m.k or out_v.len != out_k.len or
            (if (first) prev_v.len != 0 else prev_k.len != m.k or prev_v.len != m.k)) return error.InvalidDimensions;
        const f = model.stats.width;
        if (f != 0) {
            if (x_group.len != m.c * m.d or x_prev.len != (if (first) @as(usize, 0) else m.d)) return error.InvalidDimensions;
            var z: [max_c * max_features]f32 = undefined;
            model.features(x_group, x_prev, z[0 .. m.c * f]);
            for (0..m.c) |i| {
                for (0..f) |j| z[i * f + j] = (z[i * f + j] - model.mean[j]) * model.inv_sd[j];
            }
            const n: c_int = @intCast(m.k);
            const df: c_int = @intCast(f);
            cblas_sgemm(row_major, normal, transposed, @intCast(m.c), n, df, 1, &z, df, model.weights.ptr, df, 0, out_k.ptr, n);
            cblas_sgemm(row_major, normal, transposed, @intCast(m.c), n, df, 1, &z, df, model.weights[m.k * f ..].ptr, df, 0, out_v.ptr, n);
        } else {
            @memset(out_k, 0);
            @memset(out_v, 0);
        }
        for (0..m.c) |i| {
            for (0..m.k) |j| {
                const ak = model.alpha[i];
                const av = model.alpha[m.c + i];
                const bk = if (first) k[j] else (1 - ak) * prev_k[j] + ak * k[j];
                const bv = if (first) v[j] else (1 - av) * prev_v[j] + av * v[j];
                out_k[i * m.k + j] += bk + (if (f > 0) model.bias[j] else 0);
                out_v[i * m.k + j] += bv + (if (f > 0) model.bias[m.k + j] else 0);
            }
        }
        try trace.finite(out_k);
        try trace.finite(out_v);
    }

    pub fn diagnose(model: Model, pair: Pair) !Diagnostic {
        try pair.validate();
        const m = pair.meta;
        if (!model.meta.compatible(m)) return error.IncompatibleTrajectory;
        const buf = try model.allocator.alloc(f32, m.c * m.k * 2);
        defer model.allocator.free(buf);
        const k = buf[0 .. m.c * m.k];
        const v = buf[k.len..];
        var ek: ErrorAccumulator = .{};
        var ev: ErrorAccumulator = .{};
        for (0..m.middle / m.c) |g| {
            const x = g * m.c * m.d;
            const y = g * m.k;
            const u = y * m.c;
            try model.predict(pair.x[x..][0 .. m.c * m.d], pair.x[x -| m.d..x], pair.fk[y -| m.k..y], pair.fv[y -| m.k..y], pair.fk[y..][0..m.k], pair.fv[y..][0..m.k], k, v);
            for (0..k.len) |j| {
                ek.add(pair.tk[u + j], k[j]);
                ev.add(pair.tv[u + j], v[j]);
            }
        }
        return .{ .samples = m.middle, .k = ek.metric(), .v = ev.metric() };
    }

    fn validateSidecar(model: Model) !void {
        try trace.validateHash(model.fit_hash);
        try trace.finite(model.storage);
        for (model.alpha) |a| if (a < 0 or a > 1 or (model.options.kind == .zero and a != 1)) return error.InvalidSidecar;
        for (model.inv_sd) |v| if (v <= 0) return error.InvalidSidecar;
        if (model.options.shuffle or model.meta.trajectory != .own or model.meta.split != .calibration_fit or
            model.stats.groups == 0 or model.stats.samples < model.stats.groups or
            !std.math.isFinite(model.stats.lambda) or !std.math.isFinite(model.stats.reciprocal_condition)) return error.InvalidSidecar;
    }

    pub fn save(model: Model, io: std.Io, path: []const u8, validation: Digest) !Digest {
        try model.validateSidecar();
        try trace.validateHash(validation);
        if (std.mem.eql(u8, &validation, &model.fit_hash)) return error.InvalidSidecar;
        return Sidecar.write(model.allocator, io, path, .{ .meta = model.meta, .options = model.options, .stats = model.stats, .fit = model.fit_hash, .validation = validation }, .{ model.alpha, model.basis, model.mean, model.inv_sd, model.bias, model.weights });
    }

    pub fn load(a: Allocator, io: std.Io, path: []const u8, expected: Meta) !Model {
        try expected.validate();
        if (expected.trajectory != .own) return error.OracleForbidden;
        const sidecar = try Sidecar.open(a, io, path);
        defer sidecar.file.close(io);
        const h = sidecar.header.meta;
        try trace.validateHash(h.validation);
        if (!expected.compatible(h.meta) or std.mem.eql(u8, &h.fit, &h.validation)) return error.IncompatibleTrajectory;
        var model = try allocate(a, h.meta, h.options);
        errdefer model.deinit();
        if (h.stats.width != model.stats.width or h.stats.normal_bytes != model.stats.normal_bytes or
            h.stats.basis_bytes != model.stats.basis_bytes or h.stats.parameter_bytes != model.stats.parameter_bytes) return error.InvalidSidecar;
        model.stats = h.stats;
        model.fit_hash = h.fit;
        try sidecar.read(io, .{ model.alpha, model.basis, model.mean, model.inv_sd, model.bias, model.weights });
        try model.validateSidecar();
        return model;
    }
};

fn fillTile(model: Model, pair: Pair, start: usize, rows: usize, x: []f64, y: []f64) !void {
    const m = pair.meta;
    const f = model.stats.width;
    const p = 2 * m.k;
    var z: [max_c * max_features]f32 = undefined;
    for (0..rows / m.c) |g| {
        const offset = (start + g * m.c) * m.d;
        model.features(pair.x[offset..][0 .. m.c * m.d], pair.x[offset -| m.d..offset], z[0 .. m.c * f]);
        for (0..m.c * f) |i| x[g * m.c * f + i] = z[i];
    }
    try trace.finite(x[0 .. rows * f]);
    for (0..rows) |i| {
        const row = if (model.options.shuffle) (start + i + m.middle / 2) % m.middle else start + i;
        const g = row / m.c;
        for (0..2) |field| {
            const alpha: f64 = model.alpha[field * m.c + row % m.c];
            const teacher = if (field == 0) pair.tk else pair.tv;
            const coarse = if (field == 0) pair.fk else pair.fv;
            for (0..m.k) |j| {
                const current: f64 = coarse[g * m.k + j];
                const previous: f64 = coarse[(g -| 1) * m.k + j];
                const target: f64 = teacher[row * m.k + j];
                y[i * p + field * m.k + j] = target - ((1 - alpha) * previous + alpha * current);
            }
        }
    }
}

fn weight(groups: usize, rows: usize) f64 {
    return 1.0 / (@as(f64, @floatFromInt(groups)) * @as(f64, @floatFromInt(rows)));
}

fn solve(model: *Model, pairs: []const Pair) !void {
    const a = model.allocator;
    const f = model.stats.width;
    const p = 2 * model.meta.k;
    const df: c_int = @intCast(f);
    const outputs: c_int = @intCast(p);
    const tile_x = try a.alloc(f64, tile * f);
    defer a.free(tile_x);
    const tile_y = try a.alloc(f64, tile * p);
    defer a.free(tile_y);
    const gram = try a.alloc(f64, f * f);
    defer a.free(gram);
    const cross = try a.alloc(f64, p * f);
    defer a.free(cross);
    const mx = try a.alloc(f64, f);
    defer a.free(mx);
    const my = try a.alloc(f64, p);
    defer a.free(my);
    @memset(gram, 0);
    @memset(cross, 0);
    @memset(mx, 0);
    @memset(my, 0);
    for (pairs) |pair| {
        const w = weight(pairs.len, pair.meta.middle);
        var start: usize = 0;
        while (start < pair.meta.middle) : (start += tile) {
            const rows = @min(tile, pair.meta.middle - start);
            try fillTile(model.*, pair, start, rows, tile_x, tile_y);
            for (0..rows) |i| {
                for (mx, 0..) |*val, j| val.* += w * tile_x[i * f + j];
                for (my, 0..) |*val, j| val.* += w * tile_y[i * p + j];
            }
            cblas_dgemm(row_major, transposed, normal, df, df, @intCast(rows), w, tile_x.ptr, df, tile_x.ptr, df, 1, gram.ptr, df);
            cblas_dgemm(row_major, transposed, normal, outputs, df, @intCast(rows), w, tile_y.ptr, outputs, tile_x.ptr, df, 1, cross.ptr, df);
        }
    }
    var scale: [max_features]f64 = undefined;
    for (0..f) |i| {
        const second = gram[i * f + i];
        const variance = second - mx[i] * mx[i];
        if (!(variance > 1e-12 * second)) return error.ConstantFeature;
        scale[i] = 1 / @sqrt(variance);
        model.mean[i] = @floatCast(mx[i]);
        model.inv_sd[i] = @floatCast(scale[i]);
    }
    var diag: f64 = 0;
    for (0..f) |i| {
        for (0..f) |j| gram[i * f + j] = (gram[i * f + j] - mx[i] * mx[j]) * scale[i] * scale[j];
        diag += gram[i * f + i];
    }
    for (0..p) |i| {
        for (0..f) |j| cross[i * f + j] = (cross[i * f + j] - my[i] * mx[j]) * scale[j];
        model.bias[i] = @floatCast(my[i]);
    }
    model.stats.lambda = model.options.eta * diag / @as(f64, @floatFromInt(f));
    var norm: f64 = 0;
    for (0..f) |i| {
        gram[i * f + i] += model.stats.lambda;
        var sum: f64 = 0;
        for (gram[i * f ..][0..f]) |v| sum += @abs(v);
        norm = @max(norm, sum);
    }
    var info: c_int = 0;
    const lower: u8 = 'L';
    dpotrf_(&lower, &df, gram.ptr, &df, &info);
    if (info == 0) {
        var work: [max_features * 3]f64 = undefined;
        var iwork: [max_features]c_int = undefined;
        dpocon_(&lower, &df, gram.ptr, &df, &norm, &model.stats.reciprocal_condition, &work, &iwork, &info);
    }
    if (info == 0 and model.stats.reciprocal_condition > 1e-10) {
        dpotrs_(&lower, &df, &outputs, gram.ptr, &df, cross.ptr, &df, &info);
        if (info != 0) return error.SolveFailed;
    } else {
        try solveQr(model.*, pairs, mx, my, scale[0..f], tile_x, tile_y, cross);
        model.stats.qr = true;
    }
    try trace.finite(cross);
    for (model.weights, cross) |*w, v| w.* = @floatCast(v);
}

// Regenerate the weighted design only if the normal equations failed. Append
// sqrt(lambda) I so LAPACK solves the ridge problem without normal equations.
fn solveQr(model: Model, pairs: []const Pair, mx: []const f64, my: []const f64, scale: []const f64, tile_x: []f64, tile_y: []f64, out: []f64) !void {
    const a = model.allocator;
    const f = mx.len;
    const p = my.len;
    const n = try std.math.add(usize, model.stats.samples, f);
    if (n > (1 << 28) / (f + p)) return error.QrScratchBudget;
    const x = try a.alloc(f64, n * f);
    defer a.free(x);
    const y = try a.alloc(f64, n * p);
    defer a.free(y);
    @memset(x, 0);
    @memset(y, 0);
    var offset: usize = 0;
    for (pairs) |pair| {
        const sw = @sqrt(weight(pairs.len, pair.meta.middle));
        var start: usize = 0;
        while (start < pair.meta.middle) : (start += tile) {
            const rows = @min(tile, pair.meta.middle - start);
            try fillTile(model, pair, start, rows, tile_x, tile_y);
            for (0..rows) |i| {
                for (0..f) |j| x[j * n + offset + i] = sw * (tile_x[i * f + j] - mx[j]) * scale[j];
                for (0..p) |j| y[j * n + offset + i] = sw * (tile_y[i * p + j] - my[j]);
            }
            offset += rows;
        }
    }
    for (0..f) |j| x[j * n + offset + j] = @sqrt(model.stats.lambda);
    const rows: c_int = @intCast(n);
    const cols: c_int = @intCast(f);
    const rhs: c_int = @intCast(p);
    const flag: u8 = 'N';
    var info: c_int = 0;
    const lwork: c_int = @intCast(64 * (f + @max(f, p)));
    const work = try a.alloc(f64, @intCast(lwork));
    defer a.free(work);
    dgels_(&flag, &rows, &cols, &rhs, x.ptr, &rows, y.ptr, &rows, work.ptr, &lwork, &info);
    if (info != 0) return error.QrFailed;
    for (0..p) |i| @memcpy(out[i * f ..][0..f], y[i * n ..][0..f]);
}

pub const exponent_grid = [_]f32{ 0.55, 0.75, 1.0 };
pub const GateReport = struct { states: [3]Metric };

pub fn calibrateGate(incoming: []const f32, teacher: []const f32, key: []const f32, value: []const f32, log_decay: f32, beta: f32, c: usize) !GateReport {
    if (key.len == 0 or value.len == 0 or incoming.len != key.len *| value.len or teacher.len != incoming.len or
        log_decay > 0 or beta < 0 or beta > 1 or (c != 2 and c != 4 and c != 8)) return error.InvalidGate;
    try trace.finite(&[_]f32{ log_decay, beta });
    for ([_][]const f32{ incoming, teacher, key, value }) |xs| try trace.finite(xs);
    const count: f64 = @floatFromInt(c);
    const rho = @exp(count * log_decay);
    var report: GateReport = undefined;
    for (exponent_grid, &report.states) |factor, *metric| {
        const b = -std.math.expm1(count * factor * @log(@max(1.0 - @as(f64, beta), 1e-6)));
        var err: ErrorAccumulator = .{};
        for (value, 0..) |v, j| {
            var dot: f64 = 0;
            for (key, 0..) |k, i| dot += rho * k * incoming[i * value.len + j];
            for (key, 0..) |k, i| {
                const pos = i * value.len + j;
                err.add(teacher[pos], rho * incoming[pos] + b * k * (v - dot));
            }
        }
        metric.* = err.metric();
    }
    return report;
}

pub const Report = struct {
    options: Options,
    stats: Stats,
    train: Diagnostic,
    validation: Diagnostic,
    fit_hash: Digest,
    validation_hash: Digest,
    sidecar_hash: ?Digest,
    trace_bytes: usize,
};

fn overlaps(a: Meta, b: Meta) bool {
    return std.mem.eql(u8, &a.group, &b.group) or std.mem.eql(u8, &a.tokens, &b.tokens) or std.mem.eql(u8, &a.source, &b.source);
}

fn appendDigest(pair: Pair, digest: *std.crypto.hash.sha2.Sha256) !void {
    const metadata = try std.json.Stringify.valueAlloc(pair.allocator, pair.meta, .{});
    defer pair.allocator.free(metadata);
    digest.update(&trace.sha(metadata));
    digest.update(&trace.sha(std.mem.sliceAsBytes(pair.storage)));
}

fn addDocument(out: *Metric, m: Metric, n: usize) void {
    out.max_abs = @max(out.max_abs, m.max_abs);
    const w = 1.0 / @as(f64, @floatFromInt(n));
    out.relative += w * m.relative;
    out.cosine += w * m.cosine;
}

pub fn fitAndEvaluate(a: Allocator, io: std.Io, inputs: []const []const u8, validation: []const u8, options: Options, sidecar: []const u8) !Report {
    if (inputs.len == 0) return error.EmptyFit;
    if (options.shuffle and sidecar.len != 0) return error.InvalidSidecar;
    const val = try Pair.inspect(a, io, validation);
    if (val.split != .calibration_val or val.trajectory != .own) return error.ValidationForbidden;
    try options.validate(val);
    var bytes = try val.payloadBytes();
    const meta = try a.alloc(Meta, inputs.len);
    defer a.free(meta);
    for (inputs, meta, 0..) |path, *m, i| {
        m.* = try Pair.inspect(a, io, path);
        if (m.split != .calibration_fit or m.trajectory != .own) return error.FitForbidden;
        if (!val.compatible(m.*) or !std.mem.eql(u8, &m.binary, &val.binary)) return error.IncompatibleTrajectory;
        if (overlaps(m.*, val)) return error.ValidationOverlap;
        for (meta[0..i]) |earlier| if (overlaps(earlier, m.*)) return error.RepeatedDocument;
        bytes = try std.math.add(usize, bytes, try m.payloadBytes());
    }
    if (bytes > 1 << 31) return error.TraceBudgetExceeded;

    const pairs = try a.alloc(Pair, inputs.len);
    defer a.free(pairs);
    var n: usize = 0;
    defer for (pairs[0..n]) |*pair| pair.deinit();
    for (pairs, inputs, meta) |*pair, path, m| {
        pair.* = try Pair.load(a, io, path, m);
        n += 1;
    }
    var model = try Model.fit(a, pairs, options);
    defer model.deinit();
    var train = std.mem.zeroes(Diagnostic);
    for (pairs) |pair| {
        const d = try model.diagnose(pair);
        train.samples += d.samples;
        addDocument(&train.k, d.k, n);
        addDocument(&train.v, d.v, n);
    }
    var unseen = try Pair.load(a, io, validation, val);
    defer unseen.deinit();
    const diag = try model.diagnose(unseen);
    var digest = std.crypto.hash.sha2.Sha256.init(.{});
    try appendDigest(unseen, &digest);
    const validation_hash = std.fmt.bytesToHex(digest.finalResult(), .lower);
    var sidecar_hash: ?Digest = null;
    if (sidecar.len != 0) {
        sidecar_hash = try model.save(io, sidecar, validation_hash);
        var reloaded = try Model.load(a, io, sidecar, val);
        defer reloaded.deinit();
        if (!std.mem.eql(f32, model.storage, reloaded.storage)) return error.InvalidSidecar;
    }
    return .{ .options = options, .stats = model.stats, .train = train, .validation = diag, .fit_hash = model.fit_hash, .validation_hash = validation_hash, .sidecar_hash = sidecar_hash, .trace_bytes = bytes };
}

test "P8-C fit job enforces independent fit and validation identities before tensor loading" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [4][128]u8 = undefined;
    const train_path = try std.fmt.bufPrint(&buf[0], ".zig-cache/tmp/{s}/train", .{tmp.sub_path});
    const val_path = try std.fmt.bufPrint(&buf[1], ".zig-cache/tmp/{s}/val", .{tmp.sub_path});
    const overlap_path = try std.fmt.bufPrint(&buf[2], ".zig-cache/tmp/{s}/overlap", .{tmp.sub_path});
    const sidecar = try std.fmt.bufPrint(&buf[3], ".zig-cache/tmp/{s}/out", .{tmp.sub_path});
    var train = try fixture('3');
    defer train.deinit();
    var val = try fixture('a');
    defer val.deinit();
    val.meta.split = .calibration_val;
    _ = try train.save(t.io, train_path);
    _ = try val.save(t.io, val_path);
    val.meta.group = train.meta.group;
    _ = try val.save(t.io, overlap_path);
    const options: Options = .{ .rank = 3 };
    try t.expectError(error.ValidationForbidden, fitAndEvaluate(t.allocator, t.io, &.{train_path}, train_path, options, sidecar));
    try t.expectError(error.FitForbidden, fitAndEvaluate(t.allocator, t.io, &.{val_path}, val_path, options, sidecar));
    try t.expectError(error.ValidationOverlap, fitAndEvaluate(t.allocator, t.io, &.{train_path}, overlap_path, options, sidecar));
    const report = try fitAndEvaluate(t.allocator, t.io, &.{train_path}, val_path, options, sidecar);
    try t.expect(report.train.samples == 64 and report.validation.samples == 64 and report.sidecar_hash != null);
}

fn fixture(seed: u8) !Pair {
    var m = trace.testMeta();
    m.middle = 64;
    m.source = @splat(seed);
    m.group = @splat(seed);
    m.tokens = @splat(seed);
    const pair = try Pair.init(std.testing.allocator, m);
    @memset(pair.storage, 0);
    for (0..m.middle) |i| {
        const a: f32 = @floatFromInt(i + seed);
        const row = pair.x[i * m.d ..][0..m.d];
        row[0] = @sin(0.7 * a);
        row[1] = @cos(0.35 * a);
        row[2] = @sin(0.11 * a);
        pair.tk[2 * i] = 1.25 * row[0] + 0.5 * row[1];
        pair.tk[2 * i + 1] = 1.0 - row[2];
        pair.tv[2 * i] = row[0] - row[1];
        pair.tv[2 * i + 1] = row[2] + @as(f32, @floatFromInt(i % 2));
    }
    return pair;
}

test "P8-C0 zero, exact phase interpolation, fit partition and oracle checks" {
    const t = std.testing;
    var pair = try fixture('3');
    defer pair.deinit();
    for (pair.fk, pair.fv, 0..) |*k, *v, j| {
        k.* = @floatFromInt(j);
        v.* = -k.*;
    }
    for (pair.tk, pair.tv, 0..) |*k, *v, j| {
        const g = j / 4;
        const now = g * 2 + j % 2;
        const prev = (g -| 1) * 2 + j % 2;
        const r: f32 = if (j % 4 < 2) 0.25 else 0.75;
        k.* = pair.fk[prev] * (1 - r) + pair.fk[now] * r;
        v.* = pair.fv[prev] * r + pair.fv[now] * (1 - r);
    }
    var zero = try Model.fit(t.allocator, &.{pair}, .{ .kind = .zero });
    defer zero.deinit();
    try t.expect((try zero.diagnose(pair)).k.relative > 0);
    var interp = try Model.fit(t.allocator, &.{pair}, .{ .kind = .interpolation });
    defer interp.deinit();
    try t.expectEqualSlices(f32, &.{ 0.25, 0.75, 0.75, 0.25 }, interp.alpha);
    const diag = try interp.diagnose(pair);
    try t.expect(diag.k.max_abs == 0 and diag.v.max_abs == 0);
    try t.expectError(error.RepeatedDocument, Model.fit(t.allocator, &.{ pair, pair }, .{ .kind = .zero }));
    pair.meta.split = .calibration_val;
    try t.expectError(error.FitForbidden, Model.fit(t.allocator, &.{pair}, .{ .kind = .zero }));
    pair.meta.split = .dev;
    pair.meta.trajectory = .teacher_kv;
    try t.expectError(error.FitForbidden, Model.fit(t.allocator, &.{pair}, .{ .kind = .zero }));
}

test "P8-C1 centered FP64 solve agrees with augmented QR and beats shuffled targets" {
    const t = std.testing;
    var train = try fixture('8');
    defer train.deinit();
    var val = try fixture('b');
    defer val.deinit();
    val.meta.split = .calibration_val;
    const o: Options = .{ .rank = 3, .eta = 1e-4 };
    var model = try Model.fit(t.allocator, &.{train}, o);
    defer model.deinit();
    var shuffled = try Model.fit(t.allocator, &.{train}, .{ .rank = 3, .eta = 1e-4, .shuffle = true });
    defer shuffled.deinit();
    const fit_diag = try model.diagnose(val);
    const shuffle_diag = try shuffled.diagnose(val);
    try t.expect(fit_diag.k.relative < 1e-5 and fit_diag.v.relative < 1e-5);
    try t.expect(shuffle_diag.k.relative > 0.1 and shuffle_diag.v.relative > 0.1);
    try t.expect(model.stats.reciprocal_condition > 1e-10 and !model.stats.qr);
    const f = 11;
    const p = 4;
    var mx: [f]f64 = undefined;
    var scale: [f]f64 = undefined;
    var my: [p]f64 = undefined;
    var x: [f * tile]f64 = undefined;
    var y: [p * tile]f64 = undefined;
    var qr: [f * p]f64 = undefined;
    for (0..f) |i| {
        mx[i] = model.mean[i];
        scale[i] = model.inv_sd[i];
    }
    for (0..p) |i| my[i] = model.bias[i];
    try solveQr(model, &.{train}, &mx, &my, &scale, &x, &y, &qr);
    for (model.weights, qr) |actual, reference| try t.expectApproxEqAbs(reference, @as(f64, actual), 1e-6);
    @memset(train.x, 1);
    try t.expectError(error.ConstantFeature, Model.fit(t.allocator, &.{train}, o));
}

test "P8-C1 sidecar round trip and incompatible position, oracle, mutation rejection" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [128]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}/test.ridge", .{tmp.sub_path});
    var train = try fixture('a');
    defer train.deinit();
    var val = try fixture('b');
    defer val.deinit();
    val.meta.split = .dev;
    var model = try Model.fit(t.allocator, &.{train}, .{ .rank = 3, .history_only = true });
    defer model.deinit();
    _ = try model.save(t.io, path, @splat('9'));
    var loaded = try Model.load(t.allocator, t.io, path, val.meta);
    defer loaded.deinit();
    try t.expectEqualSlices(f32, model.storage, loaded.storage);
    try t.expectEqual(try model.diagnose(val), try loaded.diagnose(val));
    val.meta.position = .center;
    try t.expectError(error.IncompatibleTrajectory, Model.load(t.allocator, t.io, path, val.meta));
    val.meta.trajectory = .teacher_kv;
    try t.expectError(error.OracleForbidden, Model.load(t.allocator, t.io, path, val.meta));
    val.meta.position = .compact;
    val.meta.trajectory = .own;
    const raw = try std.Io.Dir.cwd().readFileAlloc(t.io, path, t.allocator, .unlimited);
    defer t.allocator.free(raw);
    raw[raw.len - 1] ^= 1;
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = path, .data = raw });
    try t.expectError(error.PayloadMismatch, Model.load(t.allocator, t.io, path, val.meta));
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = path, .data = raw[0 .. raw.len - 1] });
    try t.expectError(error.InvalidLayout, Model.load(t.allocator, t.io, path, val.meta));
}

test "P8-C2 shared exponent grid recovers repeated writes when decay vanishes" {
    const t = std.testing;
    const grid = try calibrateGate(&.{ 0, 1, 1, 0 }, &.{ 0.9375, 0.0625, 1, 0 }, &.{ 1, 0 }, &.{ 1, 0 }, 0, 0.5, 4);
    try t.expect(grid.states[0].relative > grid.states[1].relative and grid.states[1].relative > grid.states[2].relative);
    try t.expect(grid.states[2].max_abs < 1e-12);
}
