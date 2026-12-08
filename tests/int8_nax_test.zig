const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const quant = core.quant;
const metal = refract.metal;
const int8 = metal.int8_kernels;

fn fillDeterministicF32(dst: []f32, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (dst) |*v| {
        const u = rng.float(f32) * 2.0 - 1.0;
        v.* = u * scale;
    }
}

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var max_err: f64 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(@as(f64, x) - @as(f64, y));
        if (d > max_err) max_err = d;
    }
    return max_err;
}

fn expectNearSlice(ref: []const f32, got: []const f32, abs_tol: f64) !void {
    try testing.expectEqual(ref.len, got.len);
    var max_err: f64 = 0.0;
    var worst_idx: usize = 0;
    for (ref, got, 0..) |r, g, i| {
        try testing.expect(std.math.isFinite(g));
        const err = @abs(@as(f64, r) - @as(f64, g));
        if (err > max_err) {
            max_err = err;
            worst_idx = i;
        }
    }
    if (max_err > abs_tol) {
        std.debug.print(
            "parity mismatch at idx {d}: ref={d:.6} got={d:.6} abs_err={e:.3} > tol={e:.3}\n",
            .{ worst_idx, ref[worst_idx], got[worst_idx], max_err, abs_tol },
        );
        return error.TestExpectedEqual;
    }
}

test "core dtype i8 and symmetric per-row / per-group quantization" {
    try testing.expectEqual(@as(usize, 1), core.DType.i8.byteSize());
    try testing.expectEqual(@as(usize, 1), core.DType.i8.alignment());
    try testing.expectEqual(@as(u16, 8), core.DType.i8.bitWidth());
    try testing.expect(core.DType.i8.isSignedInteger());
    try testing.expect(!core.DType.i8.isUnsignedInteger());
    try testing.expect(!core.DType.i8.isFloatingPoint());
    try testing.expectEqual(core.DType.i8, try core.DType.fromTag(6));
    try testing.expectEqual(core.DType.i8, try core.DType.fromName("i8"));
    try testing.expectEqualStrings("i8", core.DType.i8.name());
    try testing.expectEqual(core.DType.i8, try core.DType.fromZigType(i8));
    try testing.expectEqual(i8, core.DType.i8.ZigType());

    const allocator = testing.allocator;
    const rows: usize = 16;
    const cols: usize = 131; // non-power-of-two, non-multiple of group sizes
    const w = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w);
    fillDeterministicF32(w, 0x1234_5678, 0.75);
    // Zero out row 3 to verify zero-row safety.
    @memset(w[3 * cols .. 4 * cols], 0.0);

    // Per-row quantization
    var q_row = try quant.quantizeRowWiseI8(allocator, w, rows, cols);
    defer q_row.deinit();

    try testing.expectEqual(@as(usize, 1), q_row.num_groups_per_row);
    try testing.expectEqual(@as(f32, 0.0), q_row.scales[3]);
    for (q_row.data[3 * cols .. 4 * cols]) |v| {
        try testing.expectEqual(@as(i8, 0), v);
    }
    for (q_row.data) |v| {
        try testing.expect(v >= -127 and v <= 127);
    }

    const row_stats = try q_row.reconstructionStats(w);
    try testing.expectEqual(@as(usize, 1), row_stats.zero_scale_groups);
    try testing.expect(row_stats.compression_ratio > 3.8);
    // Max possible quantization error for symmetric INT8 is 0.5 * max_scale (~0.75 / 254 ~= 0.003).
    try testing.expect(row_stats.max_abs_err <= 0.004);
    try testing.expect(row_stats.rel_rms_err < 0.01);

    const deq_row = try allocator.alloc(f32, rows * cols);
    defer allocator.free(deq_row);
    try quant.dequantizeI8(&q_row, deq_row);
    try testing.expect(maxAbsDiff(w, deq_row) <= row_stats.max_abs_err + 1e-6);

    // Per-group quantization (group_size = 32, 64, 128)
    for ([_]usize{ 32, 64, 128 }) |gs| {
        var q_grp = try quant.quantizeGroupWiseI8(allocator, w, rows, cols, gs);
        defer q_grp.deinit();
        const expected_groups = (cols + gs - 1) / gs;
        try testing.expectEqual(expected_groups, q_grp.num_groups_per_row);
        const grp_stats = try q_grp.reconstructionStats(w);
        try testing.expect(grp_stats.zero_scale_groups >= expected_groups);
        try testing.expect(grp_stats.compression_ratio > 3.4);
        try testing.expect(grp_stats.max_abs_err <= row_stats.max_abs_err + 1e-6);
    }
}

fn verifyPerRowShape(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    lib: *const int8.Int8KernelLib,
    m: usize,
    n: usize,
    k: usize,
    with_bias: bool,
    seed: u64,
    run_nax: bool,
) !void {
    const x_host = try allocator.alloc(f32, m * k);
    defer allocator.free(x_host);
    const w_host = try allocator.alloc(f32, n * k);
    defer allocator.free(w_host);
    const bias_host = try allocator.alloc(f32, n);
    defer allocator.free(bias_host);
    const ref_out = try allocator.alloc(f32, m * n);
    defer allocator.free(ref_out);
    const gpu_out = try allocator.alloc(f32, m * n);
    defer allocator.free(gpu_out);

    fillDeterministicF32(x_host, seed, 0.5);
    fillDeterministicF32(w_host, seed +% 1, 0.5);
    if (n > 2) {
        // Inject a zero weight row to verify zero-scale handling on GPU.
        @memset(w_host[2 * k .. 3 * k], 0.0);
    }
    fillDeterministicF32(bias_host, seed +% 2, 0.25);

    var q = try quant.quantizeRowWiseI8(allocator, w_host, n, k);
    defer q.deinit();

    const bias_opt: ?[]const f32 = if (with_bias) bias_host else null;
    if (m == 1) {
        try quant.matvecI8Ref(x_host, &q, bias_opt, ref_out);
    } else {
        try quant.matmulI8Ref(x_host, &q, bias_opt, ref_out, m);
    }

    var x_buf = try device.allocShared(x_host.len * @sizeOf(f32));
    defer x_buf.deinit();
    try x_buf.writeSlice(f32, x_host);

    var w_dev = try int8.MetalQuantizedMatrixI8.upload(device, &q, .shared);
    defer w_dev.deinit();

    var bias_buf = try device.allocShared(bias_host.len * @sizeOf(f32));
    defer bias_buf.deinit();
    try bias_buf.writeSlice(f32, bias_host);

    var out_buf = try device.allocShared(gpu_out.len * @sizeOf(f32));
    defer out_buf.deinit();

    const bias_slice: ?metal.BufferSlice = if (with_bias) metal.BufferSlice.whole(&bias_buf) else null;

    // 1. Baseline matvec_i8_per_row_f32 (verified for M=1 and small M)
    if (m <= 16) {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeMatvecPerRow(
            &enc,
            metal.BufferSlice.whole(&x_buf),
            w_dev.weightsSlice(),
            w_dev.scalesSlice(),
            bias_slice,
            metal.BufferSlice.whole(&out_buf),
            m,
            n,
            k,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "matvec_i8_per_row_f32");
        try out_buf.readSlice(f32, gpu_out);
        try expectNearSlice(ref_out, gpu_out, 1e-4);
    }

    // 2. Baseline matmul_i8_per_row_f32 (verified for all M >= 1)
    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeMatmulPerRow(
            &enc,
            metal.BufferSlice.whole(&x_buf),
            w_dev.weightsSlice(),
            w_dev.scalesSlice(),
            bias_slice,
            metal.BufferSlice.whole(&out_buf),
            m,
            n,
            k,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "matmul_i8_per_row_f32");
        try out_buf.readSlice(f32, gpu_out);
        try expectNearSlice(ref_out, gpu_out, 1e-4);
    }

    // 3. Apple M5+ NAX matmul_i8_nax_f32 (`float` x `int8_t` -> `float`)
    if (run_nax and lib.hasNax()) {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeMatmulNaxPerRow(
            &enc,
            metal.BufferSlice.whole(&x_buf),
            w_dev.weightsSlice(),
            w_dev.scalesSlice(),
            bias_slice,
            metal.BufferSlice.whole(&out_buf),
            m,
            n,
            k,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "matmul_i8_nax_f32");
        try out_buf.readSlice(f32, gpu_out);
        try expectNearSlice(ref_out, gpu_out, 1e-4);
    }
}

fn verifyGroupShape(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    lib: *const int8.Int8KernelLib,
    m: usize,
    n: usize,
    k: usize,
    group_size: usize,
    with_bias: bool,
    seed: u64,
) !void {
    const x_host = try allocator.alloc(f32, m * k);
    defer allocator.free(x_host);
    const w_host = try allocator.alloc(f32, n * k);
    defer allocator.free(w_host);
    const bias_host = try allocator.alloc(f32, n);
    defer allocator.free(bias_host);
    const ref_out = try allocator.alloc(f32, m * n);
    defer allocator.free(ref_out);
    const gpu_out = try allocator.alloc(f32, m * n);
    defer allocator.free(gpu_out);

    fillDeterministicF32(x_host, seed, 0.5);
    fillDeterministicF32(w_host, seed +% 1, 0.5);
    fillDeterministicF32(bias_host, seed +% 2, 0.25);

    var q = try quant.quantizeGroupWiseI8(allocator, w_host, n, k, group_size);
    defer q.deinit();

    const bias_opt: ?[]const f32 = if (with_bias) bias_host else null;
    try quant.matmulI8Ref(x_host, &q, bias_opt, ref_out, m);

    var x_buf = try device.allocShared(x_host.len * @sizeOf(f32));
    defer x_buf.deinit();
    try x_buf.writeSlice(f32, x_host);

    var w_dev = try int8.MetalQuantizedMatrixI8.upload(device, &q, .private);
    defer w_dev.deinit();

    var bias_buf = try device.allocShared(bias_host.len * @sizeOf(f32));
    defer bias_buf.deinit();
    try bias_buf.writeSlice(f32, bias_host);

    var out_buf = try device.allocShared(gpu_out.len * @sizeOf(f32));
    defer out_buf.deinit();

    const bias_slice: ?metal.BufferSlice = if (with_bias) metal.BufferSlice.whole(&bias_buf) else null;

    if (m <= 16) {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeMatvecGroup(
            &enc,
            metal.BufferSlice.whole(&x_buf),
            w_dev.weightsSlice(),
            w_dev.scalesSlice(),
            bias_slice,
            metal.BufferSlice.whole(&out_buf),
            m,
            n,
            k,
            group_size,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "matvec_i8_group_f32");
        try out_buf.readSlice(f32, gpu_out);
        try expectNearSlice(ref_out, gpu_out, 1e-4);
    }

    {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeMatmulGroup(
            &enc,
            metal.BufferSlice.whole(&x_buf),
            w_dev.weightsSlice(),
            w_dev.scalesSlice(),
            bias_slice,
            metal.BufferSlice.whole(&out_buf),
            m,
            n,
            k,
            group_size,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "matmul_i8_group_f32");
        try out_buf.readSlice(f32, gpu_out);
        try expectNearSlice(ref_out, gpu_out, 1e-4);
    }
}

test "Metal INT8 per-row matvec, matmul, and Apple M5+ NAX CPU-vs-GPU parity" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();

    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    if (device.info.supports_apple10 and device.info.supports_metal4) {
        try testing.expect(lib.hasNax());
        try testing.expect(lib.hasNaxF16());
    }

    const ShapeCase = struct { m: usize, n: usize, k: usize, bias: bool };
    const cases = [_]ShapeCase{
        // Small & odd / non-divisible edge cases
        .{ .m = 1, .n = 13, .k = 16, .bias = false },
        .{ .m = 1, .n = 13, .k = 17, .bias = true },
        .{ .m = 1, .n = 64, .k = 64, .bias = true },
        .{ .m = 7, .n = 13, .k = 16, .bias = true },
        .{ .m = 7, .n = 13, .k = 17, .bias = false },
        .{ .m = 7, .n = 64, .k = 64, .bias = true },
        .{ .m = 16, .n = 13, .k = 17, .bias = true },
        .{ .m = 16, .n = 64, .k = 64, .bias = false },
        .{ .m = 64, .n = 77, .k = 131, .bias = true },
        // Realistic PHOTON shapes (D=576, D=1664, D=1920, d_ff=5120)
        .{ .m = 1, .n = 576, .k = 576, .bias = true },
        .{ .m = 1, .n = 1664, .k = 1664, .bias = false },
        .{ .m = 1, .n = 5120, .k = 1920, .bias = true },
        .{ .m = 16, .n = 576, .k = 576, .bias = true },
        .{ .m = 16, .n = 1664, .k = 1664, .bias = false },
        .{ .m = 64, .n = 1664, .k = 1664, .bias = true },
        .{ .m = 16, .n = 5120, .k = 1920, .bias = false },
    };

    for (cases, 0..) |tc, idx| {
        try verifyPerRowShape(
            allocator,
            &device,
            &lib,
            tc.m,
            tc.n,
            tc.k,
            tc.bias,
            0xA000_0000 +% @as(u64, idx) * 17,
            true,
        );
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "Metal INT8 group-wise matvec and matmul CPU-vs-GPU parity (private weights)" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();

    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    const GroupCase = struct { m: usize, n: usize, k: usize, gs: usize, bias: bool };
    const cases = [_]GroupCase{
        .{ .m = 1, .n = 13, .k = 16, .gs = 32, .bias = false },
        .{ .m = 1, .n = 19, .k = 37, .gs = 13, .bias = true },
        .{ .m = 1, .n = 64, .k = 77, .gs = 32, .bias = true },
        .{ .m = 7, .n = 13, .k = 64, .gs = 32, .bias = true },
        .{ .m = 16, .n = 64, .k = 131, .gs = 64, .bias = false },
        .{ .m = 1, .n = 576, .k = 576, .gs = 64, .bias = true },
        .{ .m = 16, .n = 576, .k = 576, .gs = 128, .bias = true },
        .{ .m = 64, .n = 1664, .k = 1664, .gs = 64, .bias = false },
        .{ .m = 1, .n = 1664, .k = 1664, .gs = 128, .bias = true },
    };

    for (cases, 0..) |tc, idx| {
        try verifyGroupShape(
            allocator,
            &device,
            &lib,
            tc.m,
            tc.n,
            tc.k,
            tc.gs,
            tc.bias,
            0xB000_0000 +% @as(u64, idx) * 31,
        );
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "Metal INT8 NAX W8A16 (half x int8 -> float) parity, auto-routing, and batched profiler" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();

    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    const m: usize = 37;
    const n: usize = 576;
    const k: usize = 576;

    const x_host = try allocator.alloc(f32, m * k);
    defer allocator.free(x_host);
    const x_f16_ref = try allocator.alloc(f32, m * k);
    defer allocator.free(x_f16_ref);
    const w_host = try allocator.alloc(f32, n * k);
    defer allocator.free(w_host);
    const bias_host = try allocator.alloc(f32, n);
    defer allocator.free(bias_host);
    const ref_f32 = try allocator.alloc(f32, m * n);
    defer allocator.free(ref_f32);
    const ref_f16_in = try allocator.alloc(f32, m * n);
    defer allocator.free(ref_f16_in);
    const gpu_out_auto = try allocator.alloc(f32, m * n);
    defer allocator.free(gpu_out_auto);
    const gpu_out_f16 = try allocator.alloc(f32, m * n);
    defer allocator.free(gpu_out_f16);

    fillDeterministicF32(x_host, 0xC001, 0.5);
    for (x_host, x_f16_ref) |v, *dst| {
        dst.* = @floatCast(@as(f16, @floatCast(v)));
    }
    fillDeterministicF32(w_host, 0xC002, 0.5);
    fillDeterministicF32(bias_host, 0xC003, 0.25);

    var q = try quant.quantizeRowWiseI8(allocator, w_host, n, k);
    defer q.deinit();

    try quant.matmulI8Ref(x_host, &q, bias_host, ref_f32, m);
    try quant.matmulI8Ref(x_f16_ref, &q, bias_host, ref_f16_in, m);

    {
        var x_buf = try device.allocShared(x_host.len * @sizeOf(f32));
        defer x_buf.deinit();
        try x_buf.writeSlice(f32, x_host);

        var w_dev = try int8.MetalQuantizedMatrixI8.upload(&device, &q, .shared);
        defer w_dev.deinit();

        var bias_buf = try device.allocShared(bias_host.len * @sizeOf(f32));
        defer bias_buf.deinit();
        try bias_buf.writeSlice(f32, bias_host);

        var out_auto_buf = try device.allocShared(gpu_out_auto.len * @sizeOf(f32));
        defer out_auto_buf.deinit();

        var profiler = metal.Profiler.init(true);

        // Batched multi-op encoding into one CommandBuffer / ComputeEncoder
        if (lib.hasNaxF16()) {
            var x_f16_buf = try device.allocShared(x_host.len * @sizeOf(f16));
            defer x_f16_buf.deinit();
            var out_f16_buf = try device.allocShared(gpu_out_f16.len * @sizeOf(f32));
            defer out_f16_buf.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            // 1. Auto-routed per-row linear (routes m=37 >= 8 to NAX `matmul_i8_nax_f32`)
            try lib.encodeLinear(
                &enc,
                metal.BufferSlice.whole(&x_buf),
                &w_dev,
                metal.BufferSlice.whole(&bias_buf),
                metal.BufferSlice.whole(&out_auto_buf),
                m,
            );
            // 2. Cast X to f16 + W8A16 NAX GEMM in the same encoder
            try lib.encodeCastF32ToF16(
                &enc,
                metal.BufferSlice.whole(&x_buf),
                metal.BufferSlice.whole(&x_f16_buf),
                m * k,
            );
            try lib.encodeMatmulNaxPerRowF16(
                &enc,
                metal.BufferSlice.whole(&x_f16_buf),
                w_dev.weightsSlice(),
                w_dev.scalesSlice(),
                metal.BufferSlice.whole(&bias_buf),
                metal.BufferSlice.whole(&out_f16_buf),
                m,
                n,
                k,
            );
            enc.end();

            const sample = try int8.Int8KernelLib.submitAndProfile(&cmd, &profiler, "int8_batched_nax");
            try testing.expectEqual(@as(u32, 3), sample.dispatch_count);
            try testing.expectEqual(@as(usize, 1), profiler.summary().sample_count);

            try out_auto_buf.readSlice(f32, gpu_out_auto);
            try out_f16_buf.readSlice(f32, gpu_out_f16);

            // W8A32 NAX matches FP64 reference strictly (<= 1e-4)
            try expectNearSlice(ref_f32, gpu_out_auto, 1e-4);
            // W8A16 NAX matches FP16-rounded-input FP64 reference strictly (<= 1e-4),
            // and stays within FP16 activation quantization noise floor (~2e-3) of FP32 input.
            try expectNearSlice(ref_f16_in, gpu_out_f16, 1e-4);
            try expectNearSlice(ref_f32, gpu_out_f16, 5e-3);
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

fn envFlagEnabled(name: [:0]const u8) bool {
    const val_ptr = std.c.getenv(name.ptr) orelse return false;
    const val = std.mem.span(val_ptr);
    return std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true");
}

const BenchResult = struct {
    median_gpu_us: f64,
    bw_gb_s: f64,
    tflops: f64,
};

fn computeMedian(values: []f64) f64 {
    std.mem.sort(f64, values, {}, std.sort.asc(f64));
    const mid = values.len / 2;
    if (values.len % 2 == 1) return values[mid];
    return 0.5 * (values[mid - 1] + values[mid]);
}

fn benchDispatch(
    device: *metal.Device,
    comptime encodeFn: anytype,
    ctx: anytype,
    bytes_moved: u64,
    flops: u64,
    warmup: usize,
    iters: usize,
) !BenchResult {
    // Batch multiple back-to-back dispatches inside a single command buffer so the GPU
    // stays in steady active clock state instead of downclocking between tiny submissions.
    const batch_dispatches: usize = 8;

    for (0..warmup) |_| {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        for (0..batch_dispatches) |_| {
            try encodeFn(&enc, ctx);
        }
        enc.end();
        _ = try cmd.commitAndWait(null, "warmup");
    }

    var gpu_ns_samples: [64]f64 = undefined;
    const n_samples = @min(iters, gpu_ns_samples.len);
    for (0..n_samples) |i| {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        for (0..batch_dispatches) |_| {
            try encodeFn(&enc, ctx);
        }
        enc.end();
        const s = try cmd.commitAndWait(null, "bench");
        const ns: u64 = if (s.gpu_timestamps_valid and s.gpu_duration_ns > 0)
            s.gpu_duration_ns
        else
            s.host_submit_to_complete_ns;
        gpu_ns_samples[i] = @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(batch_dispatches));
    }

    const med_ns = computeMedian(gpu_ns_samples[0..n_samples]);
    const med_s = med_ns / 1_000_000_000.0;
    const bw_gb_s = if (med_s > 0.0) (@as(f64, @floatFromInt(bytes_moved)) / med_s) / 1e9 else 0.0;
    const tflops = if (med_s > 0.0) (@as(f64, @floatFromInt(flops)) / med_s) / 1e12 else 0.0;
    return .{
        .median_gpu_us = med_ns / 1_000.0,
        .bw_gb_s = bw_gb_s,
        .tflops = tflops,
    };
}

test "Apple M5 Max INT8 & NAX live GPU throughput micro-benchmark (REFRACT_INT8_BENCH=1)" {
    if (!envFlagEnabled("REFRACT_INT8_BENCH")) return;

    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();

    var fp32_lib = try metal.PhotonKernelLib.init(&device);
    defer fp32_lib.deinit();

    var int8_lib = try int8.Int8KernelLib.init(&device);
    defer int8_lib.deinit();

    std.debug.print(
        "\n=== Refract INT8 & Apple Silicon NAX Live GPU Benchmark ===\n" ++
            "device={s} highest_apple_family=Apple{d} metal4={} has_nax={} has_nax_f16={}\n",
        .{
            device.info.name(),
            device.info.highest_apple_family,
            device.info.supports_metal4,
            int8_lib.hasNax(),
            int8_lib.hasNaxF16(),
        },
    );

    const warmup: usize = 5;
    const iters: usize = 25;

    // 1. Decode M=1 bandwidth benchmark
    const DecodeShape = struct { n: usize, k: usize };
    const decode_shapes = [_]DecodeShape{
        .{ .n = 1664, .k = 1664 },
        .{ .n = 4096, .k = 1664 },
        .{ .n = 5120, .k = 1920 },
    };

    std.debug.print("\n--- Decode (M=1) Bandwidth: FP32 vs INT8 Per-Row vs INT8 Group-64 ---\n", .{});
    for (decode_shapes) |sh| {
        const x_host = try allocator.alloc(f32, sh.k);
        defer allocator.free(x_host);
        const w_host = try allocator.alloc(f32, sh.n * sh.k);
        defer allocator.free(w_host);
        fillDeterministicF32(x_host, 0xD001, 0.5);
        fillDeterministicF32(w_host, 0xD002, 0.5);

        var q_row = try quant.quantizeRowWiseI8(allocator, w_host, sh.n, sh.k);
        defer q_row.deinit();
        var q_grp = try quant.quantizeGroupWiseI8(allocator, w_host, sh.n, sh.k, 64);
        defer q_grp.deinit();

        var x_buf = try device.allocShared(sh.k * @sizeOf(f32));
        defer x_buf.deinit();
        try x_buf.writeSlice(f32, x_host);

        var w_f32_buf = try device.allocShared(sh.n * sh.k * @sizeOf(f32));
        defer w_f32_buf.deinit();
        try w_f32_buf.writeSlice(f32, w_host);

        var w_row_dev = try int8.MetalQuantizedMatrixI8.upload(&device, &q_row, .private);
        defer w_row_dev.deinit();
        var w_grp_dev = try int8.MetalQuantizedMatrixI8.upload(&device, &q_grp, .private);
        defer w_grp_dev.deinit();

        var out_buf = try device.allocShared(sh.n * @sizeOf(f32));
        defer out_buf.deinit();

        const flops: u64 = 2 * @as(u64, sh.n) * @as(u64, sh.k);
        const bytes_fp32: u64 = (@as(u64, sh.n) * sh.k + sh.k + sh.n) * @sizeOf(f32);
        const bytes_row: u64 = @as(u64, q_row.totalBytes()) + (sh.k + sh.n) * @sizeOf(f32);
        const bytes_grp: u64 = @as(u64, q_grp.totalBytes()) + (sh.k + sh.n) * @sizeOf(f32);

        const fp32_res = try benchDispatch(&device, struct {
            fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                try c.lib.encodeMatvec(enc, c.x, c.w, null, c.out, 1, c.n, c.k);
            }
        }.f, .{
            .lib = &fp32_lib,
            .x = metal.BufferSlice.whole(&x_buf),
            .w = metal.BufferSlice.whole(&w_f32_buf),
            .out = metal.BufferSlice.whole(&out_buf),
            .n = sh.n,
            .k = sh.k,
        }, bytes_fp32, flops, warmup, iters);

        const row_res = try benchDispatch(&device, struct {
            fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                try c.lib.encodeMatvecPerRow(enc, c.x, c.w, c.s, null, c.out, 1, c.n, c.k);
            }
        }.f, .{
            .lib = &int8_lib,
            .x = metal.BufferSlice.whole(&x_buf),
            .w = w_row_dev.weightsSlice(),
            .s = w_row_dev.scalesSlice(),
            .out = metal.BufferSlice.whole(&out_buf),
            .n = sh.n,
            .k = sh.k,
        }, bytes_row, flops, warmup, iters);

        const grp_res = try benchDispatch(&device, struct {
            fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                try c.lib.encodeMatvecGroup(enc, c.x, c.w, c.s, null, c.out, 1, c.n, c.k, 64);
            }
        }.f, .{
            .lib = &int8_lib,
            .x = metal.BufferSlice.whole(&x_buf),
            .w = w_grp_dev.weightsSlice(),
            .s = w_grp_dev.scalesSlice(),
            .out = metal.BufferSlice.whole(&out_buf),
            .n = sh.n,
            .k = sh.k,
        }, bytes_grp, flops, warmup, iters);

        std.debug.print(
            "M=1 N={d:4} K={d:4} (comp={d:.2}x): " ++
                "FP32={d:6.1}us ({d:5.1} GB/s) | " ++
                "I8-Row={d:5.1}us ({d:5.1} GB/s, {d:.2}x speedup) | " ++
                "I8-G64={d:5.1}us ({d:5.1} GB/s, {d:.2}x speedup)\n",
            .{
                sh.n,
                sh.k,
                q_row.compressionRatio(),
                fp32_res.median_gpu_us,
                fp32_res.bw_gb_s,
                row_res.median_gpu_us,
                row_res.bw_gb_s,
                fp32_res.median_gpu_us / row_res.median_gpu_us,
                grp_res.median_gpu_us,
                grp_res.bw_gb_s,
                fp32_res.median_gpu_us / grp_res.median_gpu_us,
            },
        );
    }

    // 2. Prefill / Batched Decode GEMM benchmark
    const GemmShape = struct { m: usize, n: usize, k: usize };
    const gemm_shapes = [_]GemmShape{
        .{ .m = 16, .n = 1664, .k = 1664 },
        .{ .m = 64, .n = 1664, .k = 1664 },
        .{ .m = 256, .n = 1664, .k = 1664 },
        .{ .m = 512, .n = 1664, .k = 1664 },
        .{ .m = 16, .n = 4096, .k = 1664 },
        .{ .m = 64, .n = 4096, .k = 1664 },
        .{ .m = 256, .n = 4096, .k = 1664 },
        .{ .m = 512, .n = 4096, .k = 1664 },
    };

    std.debug.print("\n--- Prefill GEMM: FP32 vs INT8 Baseline vs M5+ NAX (W8A32 f32xi8 & W8A16 f16xi8) ---\n", .{});
    for (gemm_shapes) |sh| {
        const x_host = try allocator.alloc(f32, sh.m * sh.k);
        defer allocator.free(x_host);
        const w_host = try allocator.alloc(f32, sh.n * sh.k);
        defer allocator.free(w_host);
        fillDeterministicF32(x_host, 0xE001, 0.5);
        fillDeterministicF32(w_host, 0xE002, 0.5);

        var q_row = try quant.quantizeRowWiseI8(allocator, w_host, sh.n, sh.k);
        defer q_row.deinit();

        var x_buf = try device.allocShared(sh.m * sh.k * @sizeOf(f32));
        defer x_buf.deinit();
        try x_buf.writeSlice(f32, x_host);

        var x_f16_buf = try device.allocShared(sh.m * sh.k * @sizeOf(f16));
        defer x_f16_buf.deinit();
        if (int8_lib.hasNaxF16()) {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try int8_lib.encodeCastF32ToF16(&enc, metal.BufferSlice.whole(&x_buf), metal.BufferSlice.whole(&x_f16_buf), sh.m * sh.k);
            enc.end();
            _ = try cmd.commitAndWait(null, "prep_f16");
        }

        var w_f32_buf = try device.allocShared(sh.n * sh.k * @sizeOf(f32));
        defer w_f32_buf.deinit();
        try w_f32_buf.writeSlice(f32, w_host);

        var w_row_dev = try int8.MetalQuantizedMatrixI8.upload(&device, &q_row, .private);
        defer w_row_dev.deinit();

        var out_buf = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
        defer out_buf.deinit();

        const flops: u64 = 2 * @as(u64, sh.m) * @as(u64, sh.n) * @as(u64, sh.k);
        const bytes_fp32: u64 = (@as(u64, sh.m) * sh.k + @as(u64, sh.n) * sh.k + @as(u64, sh.m) * sh.n) * @sizeOf(f32);
        const bytes_i8_f32: u64 = (@as(u64, sh.m) * sh.k + @as(u64, sh.m) * sh.n) * @sizeOf(f32) + @as(u64, q_row.totalBytes());
        const bytes_i8_f16: u64 = @as(u64, sh.m) * sh.k * @sizeOf(f16) + @as(u64, sh.m) * sh.n * @sizeOf(f32) + @as(u64, q_row.totalBytes());

        const fp32_res = try benchDispatch(&device, struct {
            fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                try c.lib.encodeMatmul(enc, c.x, c.w, null, c.out, c.m, c.n, c.k);
            }
        }.f, .{
            .lib = &fp32_lib,
            .x = metal.BufferSlice.whole(&x_buf),
            .w = metal.BufferSlice.whole(&w_f32_buf),
            .out = metal.BufferSlice.whole(&out_buf),
            .m = sh.m,
            .n = sh.n,
            .k = sh.k,
        }, bytes_fp32, flops, warmup, iters);

        const base_res = try benchDispatch(&device, struct {
            fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                try c.lib.encodeMatmulPerRow(enc, c.x, c.w, c.s, null, c.out, c.m, c.n, c.k);
            }
        }.f, .{
            .lib = &int8_lib,
            .x = metal.BufferSlice.whole(&x_buf),
            .w = w_row_dev.weightsSlice(),
            .s = w_row_dev.scalesSlice(),
            .out = metal.BufferSlice.whole(&out_buf),
            .m = sh.m,
            .n = sh.n,
            .k = sh.k,
        }, bytes_i8_f32, flops, warmup, iters);

        const nax_f32_res = if (int8_lib.hasNax())
            try benchDispatch(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeMatmulNaxPerRow(enc, c.x, c.w, c.s, null, c.out, c.m, c.n, c.k);
                }
            }.f, .{
                .lib = &int8_lib,
                .x = metal.BufferSlice.whole(&x_buf),
                .w = w_row_dev.weightsSlice(),
                .s = w_row_dev.scalesSlice(),
                .out = metal.BufferSlice.whole(&out_buf),
                .m = sh.m,
                .n = sh.n,
                .k = sh.k,
            }, bytes_i8_f32, flops, warmup, iters)
        else
            BenchResult{ .median_gpu_us = 0, .bw_gb_s = 0, .tflops = 0 };

        const nax_f16_res = if (int8_lib.hasNaxF16())
            try benchDispatch(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeMatmulNaxPerRowF16(enc, c.x, c.w, c.s, null, c.out, c.m, c.n, c.k);
                }
            }.f, .{
                .lib = &int8_lib,
                .x = metal.BufferSlice.whole(&x_f16_buf),
                .w = w_row_dev.weightsSlice(),
                .s = w_row_dev.scalesSlice(),
                .out = metal.BufferSlice.whole(&out_buf),
                .m = sh.m,
                .n = sh.n,
                .k = sh.k,
            }, bytes_i8_f16, flops, warmup, iters)
        else
            BenchResult{ .median_gpu_us = 0, .bw_gb_s = 0, .tflops = 0 };

        std.debug.print(
            "M={d:3} N={d:4} K={d:4}: " ++
                "FP32={d:6.1}us ({d:5.2} TF/s) | " ++
                "I8-Base={d:6.1}us ({d:5.2} TF/s) | " ++
                "NAX-W8A32={d:6.1}us ({d:5.2} TF/s, {d:5.1} GB/s, {d:.2}x) | " ++
                "NAX-W8A16={d:5.1}us ({d:5.2} TF/s, {d:5.1} GB/s, {d:.2}x)\n",
            .{
                sh.m,
                sh.n,
                sh.k,
                fp32_res.median_gpu_us,
                fp32_res.tflops,
                base_res.median_gpu_us,
                base_res.tflops,
                nax_f32_res.median_gpu_us,
                nax_f32_res.tflops,
                nax_f32_res.bw_gb_s,
                if (nax_f32_res.median_gpu_us > 0) fp32_res.median_gpu_us / nax_f32_res.median_gpu_us else 0.0,
                nax_f16_res.median_gpu_us,
                nax_f16_res.tflops,
                nax_f16_res.bw_gb_s,
                if (nax_f16_res.median_gpu_us > 0) fp32_res.median_gpu_us / nax_f16_res.median_gpu_us else 0.0,
            },
        );
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
