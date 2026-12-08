const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("mod.zig");

const ProbeVecParams = extern struct {
    count: u32,
};

pub const SelfTestResult = struct {
    vec_add_count: usize,
    vec_add_max_abs_err: f64,
    vec_add_timing: metal.TimingSample,

    dot_count: usize,
    dot_cpu_f64: f64,
    dot_gpu_f32: f32,
    dot_abs_err: f64,
    dot_rel_err: f64,
    dot_timing: metal.TimingSample,

    private_blit_bytes: usize,
    private_blit_verified: bool,
    private_blit_timing: metal.TimingSample,

    vec_add_pipeline_max_tg: u64,
    vec_add_pipeline_simd_width: u64,
    peak_allocated_bytes: u64,
    driver_allocated_before: u64,
    driver_allocated_peak: u64,
    driver_allocated_after: u64,
};

pub fn cpuVecAdd(a: []const f32, b: []const f32, out: []f32) void {
    std.debug.assert(a.len == b.len and a.len == out.len);
    for (a, b, out) |av, bv, *ov| {
        ov.* = av + bv;
    }
}

pub fn cpuDotF64(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var acc: f64 = 0.0;
    for (a, b) |av, bv| {
        acc += @as(f64, av) * @as(f64, bv);
    }
    return acc;
}

/// Deterministic synthetic input generator (explicitly synthetic test fixture).
pub fn fillSyntheticInputs(a: []f32, b: []f32) void {
    std.debug.assert(a.len == b.len);
    for (a, b, 0..) |*av, *bv, i| {
        const idx_i: i64 = @intCast(i % 97);
        const idx_j: i64 = @intCast((i * 13 + 7) % 89);
        av.* = @as(f32, @floatFromInt(idx_i - 48)) * 0.03125;
        bv.* = @as(f32, @floatFromInt(idx_j - 44)) * 0.03125;
    }
}

pub fn runVecAddParity(
    device: *metal.Device,
    lib: *const metal.Library,
    profiler: ?*metal.Profiler,
    a: []const f32,
    b: []const f32,
    gpu_out: []f32,
) !struct { max_abs_err: f64, timing: metal.TimingSample, max_tg: u64, simd_width: u64, driver_allocated_live: u64 } {
    const count = a.len;
    if (count == 0 or b.len != count or gpu_out.len != count) return error.ElementCountMismatch;

    const desc = try core.TensorDesc.initContiguous(.f32, &.{count});
    const byte_len = try desc.requiredBackingBytes();

    var buf_a = try device.allocShared(byte_len);
    defer buf_a.deinit();
    var buf_b = try device.allocShared(byte_len);
    defer buf_b.deinit();
    var buf_out = try device.allocShared(byte_len);
    defer buf_out.deinit();
    const driver_live = device.driverCurrentAllocatedBytes();

    try buf_a.validateTensor(&desc);
    try buf_b.validateTensor(&desc);
    try buf_out.validateTensor(&desc);

    try buf_a.writeSlice(f32, a);
    try buf_b.writeSlice(f32, b);

    var pipe = try lib.createPipeline("probe_vec_add_f32");
    defer pipe.deinit();

    const tg_x: u64 = @min(@as(u64, 256), @min(@as(u64, count), pipe.max_total_threads_per_threadgroup));
    const params = ProbeVecParams{ .count = @intCast(count) };

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    {
        var enc = try cmd.beginComputeEncoder();
        defer enc.end();
        try enc.dispatchThreads(
            &pipe,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                .{ .buffer = &buf_a, .index = 0 },
                .{ .buffer = &buf_b, .index = 1 },
                .{ .buffer = &buf_out, .index = 2 },
            },
            &.{
                metal.BytesBinding.fromValue(ProbeVecParams, &params, 3),
            },
        );
    }

    const timing = try cmd.commitAndWait(profiler, "probe_vec_add_f32");
    try buf_out.readSlice(f32, gpu_out);

    var max_err: f64 = 0.0;
    for (a, b, gpu_out) |av, bv, gv| {
        const expected = av + bv;
        const diff = @abs(@as(f64, gv) - @as(f64, expected));
        if (diff > max_err) max_err = diff;
    }

    return .{
        .max_abs_err = max_err,
        .timing = timing,
        .max_tg = pipe.max_total_threads_per_threadgroup,
        .simd_width = pipe.thread_execution_width,
        .driver_allocated_live = driver_live,
    };
}

pub fn runDotParity(
    device: *metal.Device,
    lib: *const metal.Library,
    profiler: ?*metal.Profiler,
    a: []const f32,
    b: []const f32,
) !struct { cpu_f64: f64, gpu_f32: f32, abs_err: f64, rel_err: f64, timing: metal.TimingSample } {
    const count = a.len;
    if (count == 0 or b.len != count) return error.ElementCountMismatch;

    var pipe_partial = try lib.createPipeline("probe_dot_partial_f32");
    defer pipe_partial.deinit();
    var pipe_reduce = try lib.createPipeline("probe_reduce_sum_f32");
    defer pipe_reduce.deinit();

    const tg_x: u64 = @min(@as(u64, 256), @min(pipe_partial.max_total_threads_per_threadgroup, pipe_reduce.max_total_threads_per_threadgroup));
    const num_tgs: u64 = (@as(u64, count) + tg_x - 1) / tg_x;

    const input_bytes = count * @sizeOf(f32);
    const partial_bytes: usize = @intCast(num_tgs * @sizeOf(f32));

    var buf_a = try device.allocShared(input_bytes);
    defer buf_a.deinit();
    var buf_b = try device.allocShared(input_bytes);
    defer buf_b.deinit();
    var buf_partials = try device.allocPrivate(partial_bytes);
    defer buf_partials.deinit();
    var buf_out = try device.allocShared(@sizeOf(f32));
    defer buf_out.deinit();

    try buf_a.writeSlice(f32, a);
    try buf_b.writeSlice(f32, b);

    const p1 = ProbeVecParams{ .count = @intCast(count) };
    const p2 = ProbeVecParams{ .count = @intCast(num_tgs) };

    // Batched two-stage reduction in a single compute encoder and command buffer.
    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    {
        var enc = try cmd.beginComputeEncoder();
        defer enc.end();

        try enc.dispatchThreadgroups(
            &pipe_partial,
            .{ num_tgs, 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                .{ .buffer = &buf_a, .index = 0 },
                .{ .buffer = &buf_b, .index = 1 },
                .{ .buffer = &buf_partials, .index = 2 },
            },
            &.{
                metal.BytesBinding.fromValue(ProbeVecParams, &p1, 3),
            },
        );

        try enc.dispatchThreadgroups(
            &pipe_reduce,
            .{ 1, 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                .{ .buffer = &buf_partials, .index = 0 },
                .{ .buffer = &buf_out, .index = 1 },
            },
            &.{
                metal.BytesBinding.fromValue(ProbeVecParams, &p2, 2),
            },
        );
    }

    const timing = try cmd.commitAndWait(profiler, "probe_dot_2stage_f32");

    var gpu_scalar: [1]f32 = .{0.0};
    try buf_out.readSlice(f32, &gpu_scalar);

    const cpu_ref = cpuDotF64(a, b);
    const abs_err = @abs(@as(f64, gpu_scalar[0]) - cpu_ref);
    const denom = @max(@abs(cpu_ref), 1.0);
    const rel_err = abs_err / denom;

    return .{
        .cpu_f64 = cpu_ref,
        .gpu_f32 = gpu_scalar[0],
        .abs_err = abs_err,
        .rel_err = rel_err,
        .timing = timing,
    };
}

pub fn runPrivateBlitRoundTrip(
    device: *metal.Device,
    profiler: ?*metal.Profiler,
    byte_count: usize,
) !struct { verified: bool, timing: metal.TimingSample } {
    var src = try device.allocShared(byte_count);
    defer src.deinit();
    var priv = try device.allocPrivate(byte_count);
    defer priv.deinit();
    var dst = try device.allocShared(byte_count);
    defer dst.deinit();

    const src_bytes = try src.asBytesMut();
    const dst_bytes = try dst.asBytesMut();
    for (src_bytes, 0..) |*b, i| {
        b.* = @truncate((i *% 37) +% 11);
    }
    @memset(dst_bytes, 0);

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    try cmd.encodeBlitCopy(&src, 0, &priv, 0, byte_count);
    try cmd.encodeBlitCopy(&priv, 0, &dst, 0, byte_count);
    const timing = try cmd.commitAndWait(profiler, "probe_private_blit_roundtrip");

    const ok = std.mem.eql(u8, src_bytes, dst_bytes);
    return .{ .verified = ok, .timing = timing };
}

pub fn runFullSelfTest(allocator: std.mem.Allocator, device: *metal.Device, profiler: ?*metal.Profiler) !SelfTestResult {
    const count: usize = 65537;
    const driver_before = device.driverCurrentAllocatedBytes();

    var lib = try device.loadLibraryFromData(metal.probe_metallib_bytes);
    defer lib.deinit();

    const a = try allocator.alloc(f32, count);
    defer allocator.free(a);
    const b = try allocator.alloc(f32, count);
    defer allocator.free(b);
    const gpu_add = try allocator.alloc(f32, count);
    defer allocator.free(gpu_add);
    fillSyntheticInputs(a, b);

    const add_res = try runVecAddParity(device, &lib, profiler, a, b, gpu_add);
    const dot_res = try runDotParity(device, &lib, profiler, a, b);
    const driver_peak = @max(add_res.driver_allocated_live, device.driverCurrentAllocatedBytes());
    const blit_res = try runPrivateBlitRoundTrip(device, profiler, 64 * 1024);
    const driver_after = device.driverCurrentAllocatedBytes();

    return .{
        .vec_add_count = count,
        .vec_add_max_abs_err = add_res.max_abs_err,
        .vec_add_timing = add_res.timing,
        .dot_count = count,
        .dot_cpu_f64 = dot_res.cpu_f64,
        .dot_gpu_f32 = dot_res.gpu_f32,
        .dot_abs_err = dot_res.abs_err,
        .dot_rel_err = dot_res.rel_err,
        .dot_timing = dot_res.timing,
        .private_blit_bytes = 64 * 1024,
        .private_blit_verified = blit_res.verified,
        .private_blit_timing = blit_res.timing,
        .vec_add_pipeline_max_tg = add_res.max_tg,
        .vec_add_pipeline_simd_width = add_res.simd_width,
        .peak_allocated_bytes = device.accounting.peak_allocated_bytes,
        .driver_allocated_before = driver_before,
        .driver_allocated_peak = driver_peak,
        .driver_allocated_after = driver_after,
    };
}
