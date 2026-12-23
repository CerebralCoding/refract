const std = @import("std");
const MetalError = @import("../core/mod.zig").MetalError;
const metal = @import("../metal/mod.zig");
const Slice = metal.BufferSlice;
const plan = @import("phase8_plan.zig");

const PoolParams = extern struct { width: u32, c: u32, mode: u32, eps: f32 };
const GateParams = extern struct { heads: u32, count: u32, decay: f32, writes: f32 };
pub const Stats = extern struct { ratio: f32, gain: f32, zero: u32, clipped: u32 };
pub const metallib = @embedFile("phase8_pool_metallib");

fn fits(slice: Slice, n: usize) bool {
    return slice.offset % 4 == 0 and n <= (slice.buffer.logical_bytes -| slice.offset) / 4;
}

fn overlap(a: Slice, na: usize, b: Slice, nb: usize) bool {
    return a.buffer.handle == b.buffer.handle and a.offset < b.offset + nb * 4 and b.offset < a.offset + na * 4;
}

pub const Kernel = struct {
    const max_groups = 4096;
    pipeline: metal.Pipeline,
    gates: metal.Pipeline,
    storage: metal.Buffer,
    stats: []const Stats = &.{},

    pub fn init(device: *metal.Device) MetalError!Kernel {
        var library = try device.loadLibraryFromData(metallib);
        defer library.deinit();
        var pipeline = try library.createPipeline("phase8_pool");
        errdefer pipeline.deinit();
        if (pipeline.thread_execution_width != 32) return error.InvalidThreadgroupSize;
        var gates = try library.createPipeline("phase8_gates");
        errdefer gates.deinit();
        return .{ .pipeline = pipeline, .gates = gates, .storage = try device.allocShared(max_groups * @sizeOf(Stats)) };
    }

    pub fn deinit(self: *Kernel) void {
        self.stats = &.{};
        self.storage.deinit();
        self.gates.deinit();
        self.pipeline.deinit();
    }

    pub fn encode(self: *Kernel, enc: *metal.ComputeEncoder, src: Slice, dst: Slice, groups: usize, width: usize, c: usize, eps: f32, mode: plan.Pool) MetalError!void {
        if (groups == 0 or groups > max_groups or width == 0 or width > std.math.maxInt(u32) / 8 or !std.math.isFinite(eps) or eps < 0 or
            (c != 1 and c != 2 and c != 4 and c != 8)) return error.InvalidBufferBinding;
        const n = groups * width;
        if (!fits(src, n * c) or !fits(dst, n) or overlap(src, n * c, dst, n)) return error.InvalidBufferBinding;
        const params = PoolParams{ .width = @intCast(width), .c = @intCast(c), .mode = @backingInt(mode), .eps = eps };
        const stats = self.storage.asSliceConst(Stats) catch return error.PrivateBufferNotCpuAccessible;
        try enc.dispatchThreadgroups(&self.pipeline, .{ groups, 1, 1 }, .{ 128, 1, 1 }, &.{ src.binding(0), dst.binding(1), Slice.whole(&self.storage).binding(2) }, &.{metal.BytesBinding.fromValue(PoolParams, &params, 3)});
        enc.memoryBarrier();
        self.stats = stats[0..groups];
    }

    /// Change preactivations for one coarse dispatch so sequential and WY see the same gates.
    pub fn encodeGates(self: *const Kernel, enc: *metal.ComputeEncoder, a: Slice, b: Slice, dt: Slice, rows: usize, heads: usize, decay: f32, writes: f32) MetalError!void {
        if (heads == 0 or rows == 0 or rows > std.math.maxInt(u32) / heads or
            decay <= 0 or writes <= 0 or !std.math.isFinite(decay) or !std.math.isFinite(writes)) return error.InvalidBufferBinding;
        const n = rows * heads;
        if (!fits(a, n) or !fits(b, n) or !fits(dt, heads) or overlap(a, n, b, n) or overlap(a, n, dt, heads) or overlap(b, n, dt, heads)) return error.InvalidBufferBinding;
        if (decay == 1 and writes == 1) return;
        const params = GateParams{ .heads = @intCast(heads), .count = @intCast(n), .decay = decay, .writes = writes };
        try enc.dispatchThreads(&self.gates, .{ n, 1, 1 }, .{ 128, 1, 1 }, &.{ a.binding(0), b.binding(1), dt.binding(2) }, &.{metal.BytesBinding.fromValue(GateParams, &params, 3)});
        enc.memoryBarrier();
    }
};

fn compare(expected: f64, actual: f64, worst: *f64) !void {
    try std.testing.expectApproxEqAbs(expected, actual, 1e-5 + 1e-4 * @abs(expected));
    worst.* = @max(worst.*, @abs(expected - actual));
}

test "P8-A Metal complete groups vs FP64 including 2047, 2048 and 2049" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernel = try Kernel.init(&device);
    defer kernel.deinit();
    const d = 131;
    var src = try device.allocShared(2049 * d * 4);
    defer src.deinit();
    var dst = try device.allocShared(2049 * d * 4);
    defer dst.deinit();
    const xs = try src.asSliceMut(f32);
    const ys = try dst.asSliceMut(f32);
    var worst: f64 = 0;
    var stat_worst: f64 = 0;
    var stat_relative: f64 = 0;
    for ([_]usize{ 1, 2, 4, 8 }) |compression| {
        for ([_]usize{ 2047, 2048, 2049 }) |n| {
            const p = try plan.Plan.init(n, compression, 512);
            const groups = if (p.groups > 0) p.groups else n;
            const c = if (p.groups > 0) compression else 1;
            const start = if (p.groups > 0) p.head * d else 0;
            for (xs[start..], 0..) |*x, i| {
                const g = i / (c * d);
                const r = (i / d) % c;
                x.* = switch (g % 5) {
                    0 => 0,
                    1 => if (r % 2 == 0) -1 else 1,
                    2 => if (r == 0) 17 else 0,
                    3 => @floatFromInt(i % d),
                    else => @as(f32, @floatFromInt((i * 37 + 19) % 493)) / 123 - 2,
                };
            }
            for ([_]plan.Pool{ .rms, .mean, .last, .energy, .low_norm_last }) |mode| {
                if (c == 1 and mode != .rms) continue;
                @memset(ys, -10000);
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try kernel.encode(&enc, Slice.at(&src, start * 4), Slice.whole(&dst), groups, d, c, 1e-6, mode);
                enc.end();
                _ = try cmd.commitAndWait(null, "P8-pool");
                if (groups < 2049) try std.testing.expectEqual(-10000.0, ys[groups * d]);
                for (kernel.stats, 0..) |s, i| {
                    var in: [8 * d]f64 = undefined;
                    var out: [d]f64 = undefined;
                    const base = start + i * c * d;
                    for (in[0 .. c * d], xs[base..][0 .. c * d]) |*v, x| v.* = x;
                    const stat = try plan.pool(in[0 .. c * d], &out, 1e-6, mode);
                    try compare(stat.ratio, s.ratio, &stat_worst);
                    try compare(stat.gain, s.gain, &stat_worst);
                    if (stat.ratio > 0) stat_relative = @max(stat_relative, @abs(stat.ratio - s.ratio) / stat.ratio);
                    if (stat.gain > 0) stat_relative = @max(stat_relative, @abs(stat.gain - s.gain) / stat.gain);
                    try std.testing.expectEqual(stat.zero, s.zero == 1);
                    try std.testing.expectEqual(stat.clipped, s.clipped == 1);
                    for (out, ys[i * d ..][0..d]) |v, y| try compare(v, y, &worst);
                }
            }
        }
    }
    std.debug.print("P8 pool worst_abs={e} stats_worst_abs={e} stats_worst_rel={e}\n", .{ worst, stat_worst, stat_relative });
}

test "P8-A Metal gate preactivations vs scalar after 20 allocation, discard, restore, drain cycles" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernel = try Kernel.init(&device);
    defer kernel.deinit();
    const live = device.accounting.live_buffer_count;
    const before = device.driverCurrentAllocatedBytes();
    var peak = before;
    var worst: f64 = 0;
    for (0..20) |cycle| {
        {
            const heads = 7;
            const n = 65 * heads;
            var a = try device.allocShared(n * 4);
            defer a.deinit();
            var b = try device.allocShared(n * 4);
            defer b.deinit();
            var dt = try device.allocShared(heads * 4);
            defer dt.deinit();
            var copy = try device.allocPrivate(n * 4);
            defer copy.deinit();
            const bias = try dt.asSliceMut(f32);
            const xs = try a.asSliceMut(f32);
            const ys = try b.asSliceMut(f32);
            for (bias, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.25 - 1;
            for (xs, ys, 0..) |*x, *y, i| {
                x.* = @as(f32, @floatFromInt(i % 65)) - 32;
                y.* = -x.*;
            }
            const d = ([_]f32{ 1, 2, 4, 8, 8 })[cycle % 5];
            const c = ([_]f32{ 1, 2, 4, 8, 4.4 })[cycle % 5];
            for ([_]bool{ true, false }) |discard| {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                try cmd.encodeBlitCopy(&a, 0, &copy, 0, n * 4);
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try kernel.encodeGates(&enc, Slice.whole(&a), Slice.whole(&b), Slice.whole(&dt), 65, heads, d, c);
                enc.end();
                if (!discard) _ = try cmd.commitAndWait(null, "P8-gates");
            }
            for (xs, ys, 0..) |x, y, i| {
                const orig = @as(f64, @floatFromInt(i % 65)) - 32;
                const offset: f64 = bias[i % heads];
                try compare(d * std.math.log1p(@exp(orig + offset)), std.math.log1p(@exp(@as(f64, x) + offset)), &worst);
                const beta = 1 / (1 + @exp(orig));
                const jumped = if (c == 1) beta else -std.math.expm1(c * @log(@max(1 - beta, 1e-6)));
                try compare(jumped, 1 / (1 + @exp(-@as(f64, y))), &worst);
            }
            var restore = try device.beginCommandBuffer();
            defer restore.deinit();
            try restore.encodeBlitCopy(&copy, 0, &a, 0, n * 4);
            _ = try restore.commitAndWait(null, "P8-restore");
            for (xs, 0..) |x, i| try std.testing.expectEqual(@as(f32, @floatFromInt(i % 65)) - 32, x);
        }
        device.drainDeferredReleases();
        try std.testing.expectEqual(live, device.accounting.live_buffer_count);
        peak = @max(peak, device.driverCurrentAllocatedBytes());
    }
    std.debug.print("P8 gate worst_abs={e} buffers={d} driver_before={d} post_drain_max={d} final={d}\n", .{ worst, live, before, peak, device.driverCurrentAllocatedBytes() });
}

test "P8-A INT8 dense prefill and decode log mass with disjoint fine replacements" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var lib = try @import("gdn_fast_dispatch.zig").Qwen38FastKernelLib.init(&device);
    defer lib.deinit();
    const d = 256;
    const heads = 6;
    const kv_len = 96;
    const m = 32;
    const splits = 2;
    var q = try device.allocShared(m * heads * d * 4);
    defer q.deinit();
    var kv = try device.allocShared(kv_len * d);
    defer kv.deinit();
    var scale = try device.allocShared(kv_len * 4);
    defer scale.deinit();
    var out = try device.allocShared(m * heads * d * 4);
    defer out.deinit();
    var part = try device.allocPrivate(m * heads * d * splits * 4);
    defer part.deinit();
    var ml = try device.allocPrivate(m * heads * 2 * splits * 4);
    defer ml.deinit();
    @memset(try q.asSliceMut(f32), 0);
    @memset(try scale.asSliceMut(f32), 1);
    const vs = try kv.asSliceMut(i8);
    for (0..kv_len) |i| @memset(vs[i * d ..][0..d], if (i >= 7 and i < 69) 1 else 0);
    const qs = Slice.whole(&q);
    const ks = Slice.whole(&kv);
    const ss = Slice.whole(&scale);
    const os = Slice.whole(&out);
    const ps = Slice.whole(&part);
    const ls = Slice.whole(&ml);
    try std.testing.expectEqual(0.0, lib.phase8_mass.bias);
    var worst: f64 = 0;
    for ([_]bool{ false, true, false }) |enabled| {
        lib.phase8_mass = if (enabled) .{ .lo = 7, .hi = 69, .bias = @log(4.0), .fine_lo = .{ 32, 63, 0, 0 }, .fine_hi = .{ 40, 65, 0, 0 } } else .{};
        for ([_]usize{ 1, 8, 16, 32 }) |rows| {
            for ([_]usize{ 1, splits }) |parts| {
                const ys = try out.asSliceMut(f32);
                @memset(ys, std.math.nan(f32));
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                const offset = kv_len - rows;
                if (rows == 1) {
                    try lib.encodeDenseSdpaDecodeSplitKI8(&enc, qs, ks, ks, ss, ss, ps, ls, os, rows, kv_len, heads, 1, d, offset, 32, kv_len, parts);
                } else if (parts == 1) {
                    try lib.encodeDenseSdpaPrefillFastI8(&enc, qs, ks, ks, ss, ss, os, rows, kv_len, heads, 1, d, offset, 32, kv_len);
                } else {
                    try lib.encodeDenseSdpaPrefillFastSplitKI8(&enc, qs, ks, ks, ss, ss, ps, ls, os, rows, kv_len, heads, 1, d, offset, 32, kv_len, parts);
                }
                enc.end();
                _ = try cmd.commitAndWait(null, "P8-mass");
                for (0..rows) |r| {
                    var den: f64 = 0;
                    var num: f64 = 0;
                    for (0..offset + r + 1) |i| {
                        const coarse = enabled and i >= 7 and i < 69 and !(i >= 32 and i < 40) and !(i >= 63 and i < 65);
                        const mass: f64 = if (coarse) 4 else 1;
                        den += mass;
                        num += mass * @as(f64, @floatFromInt(vs[i * d]));
                    }
                    for (ys[r * heads * d ..][0 .. heads * d]) |y| try compare(num / den, y, &worst);
                }
            }
        }
    }
    std.debug.print("P8 INT8 SDPA equal logits worst_abs={e}\n", .{worst});
}

test "P8-A coarse jump reaches sequential and mixed-precision WY-64 state" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernel = try Kernel.init(&device);
    defer kernel.deinit();
    var seq = try @import("gdn_metal.zig").Qwen38KernelLib.init(&device);
    defer seq.deinit();
    var wy = try @import("gdn_fast_dispatch.zig").Qwen38FastKernelLib.init(&device);
    defer wy.deinit();
    const d = 128;
    const m = 129;
    var qkv = try device.allocShared(3 * d * m * 4);
    defer qkv.deinit();
    var ones = try device.allocShared(d * m * 4);
    defer ones.deinit();
    var a = try device.allocShared(m * 4);
    defer a.deinit();
    var b = try device.allocShared(m * 4);
    defer b.deinit();
    var zeros = try device.allocShared(4);
    defer zeros.deinit();
    var state = try device.allocShared(d * d * 4);
    defer state.deinit();
    var out = try device.allocShared(d * m * 4);
    defer out.deinit();
    @memset(try ones.asSliceMut(f32), 1);
    @memset(try zeros.asSliceMut(f32), 0);
    const packed_qkv = try qkv.asSliceMut(f32);
    @memset(packed_qkv, 0);
    var steps: [m]plan.Step = undefined;
    for (0..m) |i| {
        const base = i * 3 * d;
        packed_qkv[base + i % 2] = 1;
        packed_qkv[base + d + i % 2] = 1;
        packed_qkv[base + 2 * d] = 0.25;
        packed_qkv[base + 2 * d + 1] = -0.5;
        var key: plan.Vec = .{ 0, 0 };
        key[i % 2] = 1.0 / @sqrt(1.0 + 1e-6);
        const fine = plan.Step{ .key = key, .value = .{ 0.25, -0.5 }, .rho = 1.0 / (1.0 + @exp(-4.0)), .beta = 1.0 / (1.0 + @exp(2.0)) };
        steps[i] = fine.jump(4, false);
    }
    const qs = Slice.whole(&qkv);
    const zs = Slice.whole(&ones);
    const aa = Slice.whole(&a);
    const bb = Slice.whole(&b);
    const zz = Slice.whole(&zeros);
    const ss = Slice.whole(&state);
    const os = Slice.whole(&out);
    var seq_max: f64 = 0;
    var wy_max: f64 = 0;
    for ([_]usize{ 1, 16, 17, 63, 64, 65, 127, 128, 129 }) |rows| {
        const expected = plan.oracle(@splat(@splat(0)), steps[0..rows]);
        for ([_]bool{ false, true }) |use_wy| {
            @memset(try a.asSliceMut(f32), -4);
            @memset(try b.asSliceMut(f32), -2);
            const s = try state.asSliceMut(f32);
            @memset(s, 0);
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            defer enc.end();
            try kernel.encodeGates(&enc, aa, bb, zz, rows, 1, 4, 4);
            if (use_wy) {
                try wy.encodeGdnPrefillWy64Hd128F32(&enc, qs, zs, aa, bb, zz, zz, zs, ss, os, rows, 1, 1, 1e-6);
            } else {
                try seq.encodeGdnStepOrPrefill(&enc, qs, zs, aa, bb, zz, zz, zs, ss, os, rows, 1, 1, d, d, 1e-6, false);
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "P8-GDN");
            for (s, 0..) |v, index| {
                const i = index / d;
                const j = index % d;
                const ref: f64 = if (i < 2 and j < 2) expected[i][j] else 0;
                if (use_wy) {
                    try std.testing.expectApproxEqAbs(ref, @as(f64, v), 5e-3);
                    wy_max = @max(wy_max, @abs(ref - v));
                } else {
                    try compare(ref, v, &seq_max);
                }
            }
        }
    }
    std.debug.print("P8 GDN state sequential_abs={e} wy64_abs={e}\n", .{ seq_max, wy_max });
}
