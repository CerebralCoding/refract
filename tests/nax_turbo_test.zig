const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const quant = core.quant;
const metal = refract.metal;
const int8 = metal.int8_kernels;
const train = metal.train_kernels;
const autograd = refract.training.autograd;

const BufferSlice = metal.BufferSlice;

fn fillDeterministicF32(dst: []f32, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (dst) |*v| {
        v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
    }
}

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var max_err: f64 = 0.0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return std.math.inf(f64);
        const d = @abs(@as(f64, x) - @as(f64, y));
        if (d > max_err) max_err = d;
    }
    return max_err;
}

fn relRmsError(ref: []const f32, got: []const f32) f64 {
    std.debug.assert(ref.len == got.len);
    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (ref, got) |r, g| {
        const dr = @as(f64, r);
        const dg = @as(f64, g);
        const d = dr - dg;
        err_sq += d * d;
        ref_sq += dr * dr;
    }
    if (ref_sq == 0.0) return @sqrt(err_sq);
    return @sqrt(err_sq / ref_sq);
}

fn cosineSimilarity(ref: []const f32, got: []const f32) f64 {
    std.debug.assert(ref.len == got.len);
    var dot_ab: f64 = 0.0;
    var norm_a: f64 = 0.0;
    var norm_b: f64 = 0.0;
    for (ref, got) |r, g| {
        const dr = @as(f64, r);
        const dg = @as(f64, g);
        dot_ab += dr * dg;
        norm_a += dr * dr;
        norm_b += dg * dg;
    }
    if (norm_a == 0.0 or norm_b == 0.0) return 0.0;
    return dot_ab / (@sqrt(norm_a) * @sqrt(norm_b));
}

fn f32ToBf16BitsRne(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7f80_0000) == 0x7f80_0000) {
        if ((bits & 0x007f_ffff) != 0) return @truncate((bits >> 16) | 0x0040);
        return @truncate(bits >> 16);
    }
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% (0x7fff + lsb);
    return @truncate(rounded >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn allocAndUploadF32(device: *metal.Device, data: []const f32) !metal.Buffer {
    var buf = try device.allocShared(data.len * @sizeOf(f32));
    errdefer buf.deinit();
    try buf.writeSlice(f32, data);
    return buf;
}

fn matmulF32Ref(x: []const f32, w: []const f32, bias: ?[]const f32, out: []f32, m: usize, n: usize, k: usize) void {
    for (0..m) |mi| {
        const x_row = x[mi * k .. (mi + 1) * k];
        const out_row = out[mi * n .. (mi + 1) * n];
        for (0..n) |ni| {
            const w_row = w[ni * k .. (ni + 1) * k];
            var acc: f64 = 0.0;
            for (0..k) |ki| {
                acc += @as(f64, x_row[ki]) * @as(f64, w_row[ki]);
            }
            if (bias) |b| acc += @as(f64, b[ni]);
            out_row[ni] = @floatCast(acc);
        }
    }
}

fn quantizeBlock256UnrotatedRef(
    allocator: std.mem.Allocator,
    mat: []const f32,
    rows: usize,
    cols: usize,
) !struct { data: []i8, scales: []f32 } {
    const num_blocks = cols / 256;
    const data = try allocator.alloc(i8, rows * cols);
    errdefer allocator.free(data);
    const scales = try allocator.alloc(f32, num_blocks * rows);
    errdefer allocator.free(scales);

    for (0..rows) |r| {
        for (0..num_blocks) |g| {
            const base = r * cols + g * 256;
            var amax: f32 = 0.0;
            for (0..256) |j| {
                const av = @abs(mat[base + j]);
                if (av > amax) amax = av;
            }
            const sc: f32 = amax / 127.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            scales[g * rows + r] = sc;
            for (0..256) |j| {
                const q = std.math.clamp(@round(mat[base + j] * inv), -127.0, 127.0);
                data[base + j] = @intFromFloat(q);
            }
        }
    }
    return .{ .data = data, .scales = scales };
}

test "NAX-TURBO-1: bf16-nax 64x128 swizzle and Split-K forward/grad_x/grad_w parity" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try train.TrainKernelLib.init(&device);
    defer kernels.deinit();

    if (!kernels.hasBf16Nax()) return;
    try testing.expect(kernels.hasBf16NaxSplitK());

    // Verify Split-K auto-selection heuristic matches specification.
    try testing.expectEqual(@as(u32, 1), train.TrainKernelLib.chooseBf16NaxSplitK(4096, 4096, 4096));
    try testing.expectEqual(@as(u32, 1), train.TrainKernelLib.chooseBf16NaxSplitK(64, 512, 256));
    try testing.expect(train.TrainKernelLib.chooseBf16NaxSplitK(16, 512, 1024) >= 2);
    try testing.expect(train.TrainKernelLib.chooseBf16NaxSplitK(64, 512, 1024) >= 2);
    try testing.expect(train.TrainKernelLib.chooseBf16NaxSplitK(64, 2048, 2048) >= 2);
    try testing.expect(train.TrainKernelLib.chooseBf16NaxSplitK(64, 2048, 2048) <= 4);

    const Shape = struct { m: usize, n: usize, k: usize };
    const shapes = [_]Shape{
        // Aligned & small-M auto Split-K
        .{ .m = 16, .n = 512, .k = 1024 },
        .{ .m = 64, .n = 512, .k = 1024 },
        .{ .m = 64, .n = 1024, .k = 512 },
        // Unaligned / partial edge tiles (both non-Split-K and Split-K)
        .{ .m = 13, .n = 19, .k = 17 },
        .{ .m = 65, .n = 131, .k = 517 },
        .{ .m = 77, .n = 259, .k = 520 },
        // Wide shapes exercising 64x128 + 8x8 L2 swizzle
        .{ .m = 128, .n = 2048, .k = 512 },
        .{ .m = 128, .n = 4096, .k = 512 },
    };

    for (shapes, 0..) |sh, idx| {
        const x = try allocator.alloc(f32, sh.m * sh.k);
        defer allocator.free(x);
        const w = try allocator.alloc(f32, sh.n * sh.k);
        defer allocator.free(w);
        const dy = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(dy);
        const bias = try allocator.alloc(f32, sh.n);
        defer allocator.free(bias);

        const x_q = try allocator.alloc(f32, sh.m * sh.k);
        defer allocator.free(x_q);
        const w_q = try allocator.alloc(f32, sh.n * sh.k);
        defer allocator.free(w_q);
        const dy_q = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(dy_q);

        const cpu_y_bias = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(cpu_y_bias);
        const cpu_y_nobias = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(cpu_y_nobias);
        const gpu_y_bias = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(gpu_y_bias);
        const gpu_y_nobias = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(gpu_y_nobias);

        const cpu_dx = try allocator.alloc(f32, sh.m * sh.k);
        defer allocator.free(cpu_dx);
        const gpu_dx = try allocator.alloc(f32, sh.m * sh.k);
        defer allocator.free(gpu_dx);
        const cpu_dw = try allocator.alloc(f32, sh.n * sh.k);
        defer allocator.free(cpu_dw);
        const gpu_dw = try allocator.alloc(f32, sh.n * sh.k);
        defer allocator.free(gpu_dw);

        fillDeterministicF32(x, 0x2100 + idx, 0.15);
        fillDeterministicF32(w, 0x2200 + idx, 0.15);
        fillDeterministicF32(dy, 0x2300 + idx, 0.15);
        fillDeterministicF32(bias, 0x2400 + idx, 0.25);

        for (x, x_q) |v, *q| q.* = bf16BitsToF32(f32ToBf16BitsRne(v));
        for (w, w_q) |v, *q| q.* = bf16BitsToF32(f32ToBf16BitsRne(v));
        for (dy, dy_q) |v, *q| q.* = bf16BitsToF32(f32ToBf16BitsRne(v));

        fillDeterministicF32(cpu_dx, 0x2500 + idx, 0.1);
        @memcpy(gpu_dx, cpu_dx);
        fillDeterministicF32(cpu_dw, 0x2600 + idx, 0.1);
        @memcpy(gpu_dw, cpu_dw);

        autograd.linearForward(x_q, w_q, bias, sh.m, sh.k, sh.n, cpu_y_bias);
        autograd.linearForward(x_q, w_q, null, sh.m, sh.k, sh.n, cpu_y_nobias);
        autograd.linearBackward(x_q, w_q, dy_q, sh.m, sh.k, sh.n, cpu_dx, cpu_dw, null);

        var x_f32_buf = try allocAndUploadF32(&device, x);
        defer x_f32_buf.deinit();
        var w_f32_buf = try allocAndUploadF32(&device, w);
        defer w_f32_buf.deinit();
        var dy_f32_buf = try allocAndUploadF32(&device, dy);
        defer dy_f32_buf.deinit();
        var b_buf = try allocAndUploadF32(&device, bias);
        defer b_buf.deinit();

        var x_bf16_buf = try device.allocShared(sh.m * sh.k * @sizeOf(u16));
        defer x_bf16_buf.deinit();
        var w_bf16_buf = try device.allocShared(sh.n * sh.k * @sizeOf(u16));
        defer w_bf16_buf.deinit();
        var dy_bf16_buf = try device.allocShared(sh.m * sh.n * @sizeOf(u16));
        defer dy_bf16_buf.deinit();

        var y_bias_buf = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
        defer y_bias_buf.deinit();
        var y_nobias_buf = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
        defer y_nobias_buf.deinit();
        var dx_buf = try allocAndUploadF32(&device, gpu_dx);
        defer dx_buf.deinit();
        var dw_buf = try allocAndUploadF32(&device, gpu_dw);
        defer dw_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        try kernels.encodeCastF32ToBf16(&enc, BufferSlice.whole(&x_f32_buf), BufferSlice.whole(&x_bf16_buf), x.len);
        try kernels.encodeCastF32ToBf16(&enc, BufferSlice.whole(&w_f32_buf), BufferSlice.whole(&w_bf16_buf), w.len);
        try kernels.encodeCastF32ToBf16(&enc, BufferSlice.whole(&dy_f32_buf), BufferSlice.whole(&dy_bf16_buf), dy.len);
        enc.memoryBarrier();
        try kernels.encodeMatmulBf16Nax(&enc, BufferSlice.whole(&x_bf16_buf), BufferSlice.whole(&w_bf16_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&y_bias_buf), sh.m, sh.n, sh.k);
        try kernels.encodeMatmulBf16Nax(&enc, BufferSlice.whole(&x_bf16_buf), BufferSlice.whole(&w_bf16_buf), null, BufferSlice.whole(&y_nobias_buf), sh.m, sh.n, sh.k);
        try kernels.encodeMatmulGradXBf16Nax(&enc, BufferSlice.whole(&dy_bf16_buf), BufferSlice.whole(&w_bf16_buf), BufferSlice.whole(&dx_buf), sh.m, sh.n, sh.k, true);
        try kernels.encodeMatmulGradWBf16Nax(&enc, BufferSlice.whole(&dy_bf16_buf), BufferSlice.whole(&x_bf16_buf), BufferSlice.whole(&dw_buf), sh.m, sh.n, sh.k, true);
        enc.end();
        _ = try cmd.commitAndWait(null, "nax_turbo_1_bf16");

        try y_bias_buf.readSlice(f32, gpu_y_bias);
        try y_nobias_buf.readSlice(f32, gpu_y_nobias);
        try dx_buf.readSlice(f32, gpu_dx);
        try dw_buf.readSlice(f32, gpu_dw);

        try testing.expect(maxAbsDiff(cpu_y_bias, gpu_y_bias) <= 2e-3);
        try testing.expect(maxAbsDiff(cpu_y_nobias, gpu_y_nobias) <= 2e-3);
        try testing.expect(maxAbsDiff(cpu_dx, gpu_dx) <= 2e-3);
        try testing.expect(maxAbsDiff(cpu_dw, gpu_dw) <= 2e-3);

        // Overwrite mode (`accumulate = false`) check.
        @memset(cpu_dx, 0.0);
        @memset(cpu_dw, 0.0);
        autograd.linearBackward(x_q, w_q, dy_q, sh.m, sh.k, sh.n, cpu_dx, cpu_dw, null);

        var cmd2 = try device.beginCommandBuffer();
        defer cmd2.deinit();
        var enc2 = try cmd2.beginComputeEncoderConcurrent();
        try kernels.encodeMatmulGradXBf16Nax(&enc2, BufferSlice.whole(&dy_bf16_buf), BufferSlice.whole(&w_bf16_buf), BufferSlice.whole(&dx_buf), sh.m, sh.n, sh.k, false);
        try kernels.encodeMatmulGradWBf16Nax(&enc2, BufferSlice.whole(&dy_bf16_buf), BufferSlice.whole(&x_bf16_buf), BufferSlice.whole(&dw_buf), sh.m, sh.n, sh.k, false);
        enc2.end();
        _ = try cmd2.commitAndWait(null, "nax_turbo_1_bf16_overwrite");

        try dx_buf.readSlice(f32, gpu_dx);
        try dw_buf.readSlice(f32, gpu_dw);
        try testing.expect(maxAbsDiff(cpu_dx, gpu_dx) <= 2e-3);
        try testing.expect(maxAbsDiff(cpu_dw, gpu_dw) <= 2e-3);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "NAX-TURBO-2: 128-bit uint4 decode GEMV (M=1..4, QKV, SwiGLU, residual-add) parity" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    const Case = struct { m: usize, n: usize, k: usize, n_kv: usize };
    const cases = [_]Case{
        // Aligned 16-multiple K exercising 128-bit uint4 fast path
        .{ .m = 1, .n = 128, .k = 256, .n_kv = 64 },
        .{ .m = 2, .n = 131, .k = 1024, .n_kv = 64 },
        .{ .m = 3, .n = 256, .k = 1024, .n_kv = 128 },
        .{ .m = 4, .n = 259, .k = 2048, .n_kv = 128 },
        // Non-16-multiple K exercising fallback path
        .{ .m = 1, .n = 19, .k = 36, .n_kv = 11 },
        .{ .m = 4, .n = 65, .k = 100, .n_kv = 33 },
    };

    for (cases, 0..) |tc, idx| {
        const x = try allocator.alloc(f32, tc.m * tc.k);
        defer allocator.free(x);
        const w = try allocator.alloc(f32, tc.n * tc.k);
        defer allocator.free(w);
        const w2 = try allocator.alloc(f32, tc.n * tc.k);
        defer allocator.free(w2);
        const wk = try allocator.alloc(f32, tc.n_kv * tc.k);
        defer allocator.free(wk);
        const wv = try allocator.alloc(f32, tc.n_kv * tc.k);
        defer allocator.free(wv);
        const bias = try allocator.alloc(f32, tc.n);
        defer allocator.free(bias);
        const bk = try allocator.alloc(f32, tc.n_kv);
        defer allocator.free(bk);
        const bv = try allocator.alloc(f32, tc.n_kv);
        defer allocator.free(bv);
        const residual = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(residual);

        fillDeterministicF32(x, 0x3100 + idx, 0.4);
        fillDeterministicF32(w, 0x3200 + idx, 0.4);
        fillDeterministicF32(w2, 0x3300 + idx, 0.4);
        fillDeterministicF32(wk, 0x3400 + idx, 0.4);
        fillDeterministicF32(wv, 0x3500 + idx, 0.4);
        fillDeterministicF32(bias, 0x3600 + idx, 0.2);
        fillDeterministicF32(bk, 0x3700 + idx, 0.2);
        fillDeterministicF32(bv, 0x3800 + idx, 0.2);
        fillDeterministicF32(residual, 0x3900 + idx, 0.3);

        var q_w = try quant.quantizeRowWiseI8(allocator, w, tc.n, tc.k);
        defer q_w.deinit();
        var q_w2 = try quant.quantizeRowWiseI8(allocator, w2, tc.n, tc.k);
        defer q_w2.deinit();
        var q_wk = try quant.quantizeRowWiseI8(allocator, wk, tc.n_kv, tc.k);
        defer q_wk.deinit();
        var q_wv = try quant.quantizeRowWiseI8(allocator, wv, tc.n_kv, tc.k);
        defer q_wv.deinit();

        const ref_y = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(ref_y);
        const ref_y2 = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(ref_y2);
        const ref_res = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(ref_res);
        const ref_swiglu = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(ref_swiglu);
        const ref_k = try allocator.alloc(f32, tc.m * tc.n_kv);
        defer allocator.free(ref_k);
        const ref_v = try allocator.alloc(f32, tc.m * tc.n_kv);
        defer allocator.free(ref_v);

        try quant.matmulI8Ref(x, &q_w, bias, ref_y, tc.m);
        for (ref_y, residual, ref_res) |yv, rv, *dst| dst.* = yv + rv;
        try quant.matmulI8Ref(x, &q_w, null, ref_y2, tc.m);
        const ref_up = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(ref_up);
        try quant.matmulI8Ref(x, &q_w2, null, ref_up, tc.m);
        for (ref_y2, ref_up, ref_swiglu) |gv, uv, *dst| {
            dst.* = (gv / (1.0 + @exp(-gv))) * uv;
        }
        try quant.matmulI8Ref(x, &q_wk, bk, ref_k, tc.m);
        try quant.matmulI8Ref(x, &q_wv, bv, ref_v, tc.m);

        var x_buf = try allocAndUploadF32(&device, x);
        defer x_buf.deinit();
        var b_buf = try allocAndUploadF32(&device, bias);
        defer b_buf.deinit();
        var bk_buf = try allocAndUploadF32(&device, bk);
        defer bk_buf.deinit();
        var bv_buf = try allocAndUploadF32(&device, bv);
        defer bv_buf.deinit();
        var res_buf = try allocAndUploadF32(&device, residual);
        defer res_buf.deinit();

        var mw = try int8.MetalQuantizedMatrixI8.upload(&device, &q_w, .shared);
        defer mw.deinit();
        var mw2 = try int8.MetalQuantizedMatrixI8.upload(&device, &q_w2, .shared);
        defer mw2.deinit();
        var mwk = try int8.MetalQuantizedMatrixI8.upload(&device, &q_wk, .shared);
        defer mwk.deinit();
        var mwv = try int8.MetalQuantizedMatrixI8.upload(&device, &q_wv, .shared);
        defer mwv.deinit();

        var out_mv = try device.allocShared(tc.m * tc.n * @sizeOf(f32));
        defer out_mv.deinit();
        var out_sm = try device.allocShared(tc.m * tc.n * @sizeOf(f32));
        defer out_sm.deinit();
        var out_res = try device.allocShared(tc.m * tc.n * @sizeOf(f32));
        defer out_res.deinit();
        var out_sw = try device.allocShared(tc.m * tc.n * @sizeOf(f32));
        defer out_sw.deinit();
        var out_q = try device.allocShared(tc.m * tc.n * @sizeOf(f32));
        defer out_q.deinit();
        var out_k = try device.allocShared(tc.m * tc.n_kv * @sizeOf(f32));
        defer out_k.deinit();
        var out_v = try device.allocShared(tc.m * tc.n_kv * @sizeOf(f32));
        defer out_v.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeMatvecPerRow(&enc, BufferSlice.whole(&x_buf), mw.weightsSlice(), mw.scalesSlice(), BufferSlice.whole(&b_buf), BufferSlice.whole(&out_mv), tc.m, tc.n, tc.k);
        try lib.encodeMatvecPerRowSmallM(&enc, BufferSlice.whole(&x_buf), mw.weightsSlice(), mw.scalesSlice(), BufferSlice.whole(&b_buf), BufferSlice.whole(&out_sm), tc.m, tc.n, tc.k);
        try lib.encodeMatvecPerRowAddResidual(&enc, BufferSlice.whole(&x_buf), mw.weightsSlice(), mw.scalesSlice(), BufferSlice.whole(&b_buf), BufferSlice.whole(&res_buf), BufferSlice.whole(&out_res), tc.m, tc.n, tc.k);
        try lib.encodeMatvecSwiGlu(&enc, BufferSlice.whole(&x_buf), mw.weightsSlice(), mw.scalesSlice(), mw2.weightsSlice(), mw2.scalesSlice(), BufferSlice.whole(&out_sw), tc.m, tc.n, tc.k);
        try lib.encodeMatvecQkvWithBias(&enc, BufferSlice.whole(&x_buf), mw.weightsSlice(), mw.scalesSlice(), mwk.weightsSlice(), mwk.scalesSlice(), mwv.weightsSlice(), mwv.scalesSlice(), BufferSlice.whole(&b_buf), BufferSlice.whole(&bk_buf), BufferSlice.whole(&bv_buf), BufferSlice.whole(&out_q), BufferSlice.whole(&out_k), BufferSlice.whole(&out_v), tc.m, tc.n, tc.n_kv, tc.k);
        enc.end();
        _ = try cmd.commitAndWait(null, "nax_turbo_2_decode");

        const got_mv = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(got_mv);
        const got_sm = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(got_sm);
        const got_res = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(got_res);
        const got_sw = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(got_sw);
        const got_q = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(got_q);
        const got_k = try allocator.alloc(f32, tc.m * tc.n_kv);
        defer allocator.free(got_k);
        const got_v = try allocator.alloc(f32, tc.m * tc.n_kv);
        defer allocator.free(got_v);

        try out_mv.readSlice(f32, got_mv);
        try out_sm.readSlice(f32, got_sm);
        try out_res.readSlice(f32, got_res);
        try out_sw.readSlice(f32, got_sw);
        try out_q.readSlice(f32, got_q);
        try out_k.readSlice(f32, got_k);
        try out_v.readSlice(f32, got_v);

        try testing.expect(maxAbsDiff(ref_y, got_mv) <= 1e-4);
        try testing.expect(maxAbsDiff(ref_y, got_sm) <= 1e-4);
        // Verify bit-identical K-order between matvec_i8_per_row and small_m!
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(got_mv, got_sm));
        try testing.expect(maxAbsDiff(ref_res, got_res) <= 1e-4);
        try testing.expect(maxAbsDiff(ref_swiglu, got_sw) <= 1e-4);
        try testing.expect(maxAbsDiff(ref_y, got_q) <= 1e-4);
        try testing.expect(maxAbsDiff(ref_k, got_k) <= 1e-4);
        try testing.expect(maxAbsDiff(ref_v, got_v) <= 1e-4);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "NAX-TURBO-3: per-SG split-K M=5..16 and 64x128 swizzled M>=64 i8-nax16 parity" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    if (!lib.hasNaxF16()) return;

    const Case = struct { m: usize, n: usize, k: usize, bias: bool };
    const cases = [_]Case{
        // M = 5..16 -> per-SIMD-group execution_simdgroup split-K (aligned & partial K/M/N)
        .{ .m = 5, .n = 13, .k = 17, .bias = true },
        .{ .m = 7, .n = 64, .k = 35, .bias = false },
        .{ .m = 13, .n = 77, .k = 131, .bias = true },
        .{ .m = 16, .n = 2, .k = 64, .bias = true },
        .{ .m = 16, .n = 16, .k = 64, .bias = false },
        .{ .m = 16, .n = 32, .k = 64, .bias = true },
        .{ .m = 16, .n = 256, .k = 16, .bias = false },
        .{ .m = 8, .n = 256, .k = 512, .bias = true },
        .{ .m = 13, .n = 77, .k = 517, .bias = true },
        .{ .m = 7, .n = 131, .k = 640, .bias = false },
        .{ .m = 16, .n = 512, .k = 1024, .bias = false },
        // M = 17..32 -> 32x64 swizzled
        .{ .m = 19, .n = 131, .k = 260, .bias = true },
        .{ .m = 32, .n = 2, .k = 64, .bias = false },
        .{ .m = 32, .n = 256, .k = 512, .bias = false },
        // M >= 64 -> 64x128 swizzled (aligned & partial tiles)
        .{ .m = 64, .n = 2, .k = 64, .bias = true },
        .{ .m = 64, .n = 32, .k = 64, .bias = false },
        .{ .m = 64, .n = 128, .k = 256, .bias = true },
        .{ .m = 65, .n = 131, .k = 131, .bias = true },
        .{ .m = 128, .n = 1024, .k = 512, .bias = false },
        .{ .m = 128, .n = 259, .k = 512, .bias = true },
    };

    for (cases, 0..) |tc, idx| {
        const x = try allocator.alloc(f32, tc.m * tc.k);
        defer allocator.free(x);
        const x_f16_ref = try allocator.alloc(f32, tc.m * tc.k);
        defer allocator.free(x_f16_ref);
        const w = try allocator.alloc(f32, tc.n * tc.k);
        defer allocator.free(w);
        const bias = try allocator.alloc(f32, tc.n);
        defer allocator.free(bias);
        const ref_f32 = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(ref_f32);
        const ref_f16 = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(ref_f16);
        const gpu_out = try allocator.alloc(f32, tc.m * tc.n);
        defer allocator.free(gpu_out);

        fillDeterministicF32(x, 0x4100 + idx, 0.35);
        for (x, x_f16_ref) |v, *dst| dst.* = @floatCast(@as(f16, @floatCast(v)));
        fillDeterministicF32(w, 0x4200 + idx, 0.35);
        fillDeterministicF32(bias, 0x4300 + idx, 0.2);

        var q = try quant.quantizeRowWiseI8(allocator, w, tc.n, tc.k);
        defer q.deinit();

        const b_opt: ?[]const f32 = if (tc.bias) bias else null;
        try quant.matmulI8Ref(x, &q, b_opt, ref_f32, tc.m);
        try quant.matmulI8Ref(x_f16_ref, &q, b_opt, ref_f16, tc.m);

        var x_buf = try allocAndUploadF32(&device, x);
        defer x_buf.deinit();
        var x_f16_buf = try device.allocShared(tc.m * tc.k * @sizeOf(f16));
        defer x_f16_buf.deinit();
        var w_dev = try int8.MetalQuantizedMatrixI8.upload(&device, &q, .shared);
        defer w_dev.deinit();
        var b_buf = try allocAndUploadF32(&device, bias);
        defer b_buf.deinit();
        var out_buf = try device.allocShared(tc.m * tc.n * @sizeOf(f32));
        defer out_buf.deinit();

        const b_slice: ?BufferSlice = if (tc.bias) BufferSlice.whole(&b_buf) else null;

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeCastF32ToF16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_f16_buf), tc.m * tc.k);
        try lib.encodeMatmulNaxPerRowF16(&enc, BufferSlice.whole(&x_f16_buf), w_dev.weightsSlice(), w_dev.scalesSlice(), b_slice, BufferSlice.whole(&out_buf), tc.m, tc.n, tc.k);
        enc.end();
        _ = try cmd.commitAndWait(null, "nax_turbo_3_i8_nax16");

        try out_buf.readSlice(f32, gpu_out);
        try testing.expect(maxAbsDiff(ref_f16, gpu_out) <= 2e-4);
        try testing.expect(maxAbsDiff(ref_f32, gpu_out) <= 5e-3);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "NAX-TURBO-4: W8A8 Block-Hadamard (b=256) accuracy and 50x outlier suppression proof" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    if (!lib.hasW8A8Nax()) return;

    // Part A: Verify GPU in-register FWHT+quantize matches host packWeightsW8A8HadamardB256!
    {
        const m: usize = 67;
        const k: usize = 512;
        const seed: u32 = int8.default_hadamard_seed;
        const x = try allocator.alloc(f32, m * k);
        defer allocator.free(x);
        fillDeterministicF32(x, 0x5001, 0.5);

        var cpu_packed = try int8.packWeightsW8A8HadamardB256(allocator, x, m, k, seed);
        defer cpu_packed.deinit();

        var x_buf = try allocAndUploadF32(&device, x);
        defer x_buf.deinit();
        var q_buf = try device.allocShared(m * k * @sizeOf(i8));
        defer q_buf.deinit();
        var s_buf = try device.allocShared((k / 256) * m * @sizeOf(f32));
        defer s_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeFwhtQuantizeI8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&q_buf), BufferSlice.whole(&s_buf), m, k, seed);
        enc.end();
        _ = try cmd.commitAndWait(null, "fwht_parity");

        const gpu_q = try allocator.alloc(i8, m * k);
        defer allocator.free(gpu_q);
        const gpu_s = try allocator.alloc(f32, (k / 256) * m);
        defer allocator.free(gpu_s);
        try q_buf.readSlice(i8, gpu_q);
        try s_buf.readSlice(f32, gpu_s);

        try testing.expect(maxAbsDiff(cpu_packed.scales, gpu_s) <= 1e-6);
        var max_q_diff: i32 = 0;
        for (cpu_packed.data, gpu_q) |cq, gq| {
            const d: i32 = @intCast(@abs(@as(i32, cq) - @as(i32, gq)));
            if (d > max_q_diff) max_q_diff = d;
        }
        try testing.expect(max_q_diff <= 1);
    }

    // Part B: End-to-end W8A8 Block-Hadamard GEMM parity across aligned & partial shapes (M=64..512, K=512..2048, N=256..2048)
    const Shape = struct { m: usize, n: usize, k: usize, bias: bool };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 256, .k = 512, .bias = true },
        .{ .m = 77, .n = 259, .k = 512, .bias = true },
        .{ .m = 128, .n = 512, .k = 1024, .bias = false },
        .{ .m = 256, .n = 1024, .k = 1024, .bias = true },
        .{ .m = 512, .n = 2048, .k = 2048, .bias = false },
    };

    for (shapes, 0..) |sh, idx| {
        const x = try allocator.alloc(f32, sh.m * sh.k);
        defer allocator.free(x);
        const w = try allocator.alloc(f32, sh.n * sh.k);
        defer allocator.free(w);
        const bias = try allocator.alloc(f32, sh.n);
        defer allocator.free(bias);
        const ref_out = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(ref_out);
        const gpu_out = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(gpu_out);

        fillDeterministicF32(x, 0x5100 + idx, 0.4);
        fillDeterministicF32(w, 0x5200 + idx, 0.4);
        fillDeterministicF32(bias, 0x5300 + idx, 0.25);

        const b_opt: ?[]const f32 = if (sh.bias) bias else null;
        matmulF32Ref(x, w, b_opt, ref_out, sh.m, sh.n, sh.k);

        var packed_w = try int8.packWeightsW8A8HadamardB256(allocator, w, sh.n, sh.k, int8.default_hadamard_seed);
        defer packed_w.deinit();
        var dev_w = try int8.MetalW8A8HadamardMatrix.upload(&device, &packed_w, .shared);
        defer dev_w.deinit();

        var x_buf = try allocAndUploadF32(&device, x);
        defer x_buf.deinit();
        var x_i8_buf = try device.allocShared(sh.m * sh.k * @sizeOf(i8));
        defer x_i8_buf.deinit();
        var x_s_buf = try device.allocShared((sh.k / 256) * sh.m * @sizeOf(f32));
        defer x_s_buf.deinit();
        var b_buf = try allocAndUploadF32(&device, bias);
        defer b_buf.deinit();
        var out_buf = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
        defer out_buf.deinit();

        const b_slice: ?BufferSlice = if (sh.bias) BufferSlice.whole(&b_buf) else null;

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        try lib.dispatchMatmulI8W8A8Hadamard(
            &enc,
            BufferSlice.whole(&x_buf),
            BufferSlice.whole(&x_i8_buf),
            BufferSlice.whole(&x_s_buf),
            &dev_w,
            b_slice,
            BufferSlice.whole(&out_buf),
            sh.m,
        );
        enc.end();
        _ = try cmd.commitAndWait(null, "nax_turbo_4_w8a8");

        try out_buf.readSlice(f32, gpu_out);

        const rel_rms = relRmsError(ref_out, gpu_out);
        const cos_sim = cosineSimilarity(ref_out, gpu_out);
        try testing.expect(rel_rms < 0.015);
        try testing.expect(cos_sim > 0.9998);
    }

    // Part C: 50x Activation Outlier-Suppression Proof (Hadamard W8A8 vs Unrotated W8A8!)
    {
        const m: usize = 64;
        const n: usize = 256;
        const k: usize = 1024;
        const x = try allocator.alloc(f32, m * k);
        defer allocator.free(x);
        const w = try allocator.alloc(f32, n * k);
        defer allocator.free(w);
        const ref_out = try allocator.alloc(f32, m * n);
        defer allocator.free(ref_out);
        const had_out = try allocator.alloc(f32, m * n);
        defer allocator.free(had_out);
        const unrot_out = try allocator.alloc(f32, m * n);
        defer allocator.free(unrot_out);

        fillDeterministicF32(x, 0x6001, 0.25);
        fillDeterministicF32(w, 0x6002, 0.25);

        // Inject massive 50x activation outliers into 2 fixed channels per 256-block across all rows!
        for (0..m) |r| {
            for (0..(k / 256)) |g| {
                const base = r * k + g * 256;
                x[base + 7] = if ((r & 1) == 0) 12.5 else -12.5; // 50x baseline 0.25 amplitude
                x[base + 113] = if ((r & 2) == 0) -12.5 else 12.5;
            }
        }

        matmulF32Ref(x, w, null, ref_out, m, n, k);

        // 1. Hadamard-rotated W8A8 via GPU pipeline
        var packed_w = try int8.packWeightsW8A8HadamardB256(allocator, w, n, k, int8.default_hadamard_seed);
        defer packed_w.deinit();
        var dev_w = try int8.MetalW8A8HadamardMatrix.upload(&device, &packed_w, .shared);
        defer dev_w.deinit();

        var x_buf = try allocAndUploadF32(&device, x);
        defer x_buf.deinit();
        var x_i8_buf = try device.allocShared(m * k * @sizeOf(i8));
        defer x_i8_buf.deinit();
        var x_s_buf = try device.allocShared((k / 256) * m * @sizeOf(f32));
        defer x_s_buf.deinit();
        var out_buf = try device.allocShared(m * n * @sizeOf(f32));
        defer out_buf.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            try lib.dispatchMatmulI8W8A8Hadamard(
                &enc,
                BufferSlice.whole(&x_buf),
                BufferSlice.whole(&x_i8_buf),
                BufferSlice.whole(&x_s_buf),
                &dev_w,
                null,
                BufferSlice.whole(&out_buf),
                m,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "w8a8_outlier_hadamard");
            try out_buf.readSlice(f32, had_out);
        }

        // 2. Unrotated block-256 W8A8 (same int8xint8->int32 GEMM kernel, no FWHT)
        const ux = try quantizeBlock256UnrotatedRef(allocator, x, m, k);
        defer allocator.free(ux.data);
        defer allocator.free(ux.scales);
        const uw = try quantizeBlock256UnrotatedRef(allocator, w, n, k);
        defer allocator.free(uw.data);
        defer allocator.free(uw.scales);

        var uw_buf = try device.allocShared(uw.data.len * @sizeOf(i8));
        defer uw_buf.deinit();
        try uw_buf.writeSlice(i8, uw.data);
        var uws_buf = try allocAndUploadF32(&device, uw.scales);
        defer uws_buf.deinit();
        try x_i8_buf.writeSlice(i8, ux.data);
        try x_s_buf.writeSlice(f32, ux.scales);

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodeMatmulI8W8A8HadamardB256(
                &enc,
                BufferSlice.whole(&x_i8_buf),
                BufferSlice.whole(&x_s_buf),
                BufferSlice.whole(&uw_buf),
                BufferSlice.whole(&uws_buf),
                null,
                BufferSlice.whole(&out_buf),
                m,
                n,
                k,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "w8a8_outlier_unrotated");
            try out_buf.readSlice(f32, unrot_out);
        }

        const had_rms = relRmsError(ref_out, had_out);
        const unrot_rms = relRmsError(ref_out, unrot_out);
        const had_cos = cosineSimilarity(ref_out, had_out);

        // Hadamard rotation must dramatically slash outlier quantization error!
        try testing.expect(had_rms < unrot_rms * 0.4);
        try testing.expect(had_rms < 0.015);
        try testing.expect(had_cos > 0.9998);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

fn envFlagEnabled(name: [:0]const u8) bool {
    const val_ptr = std.c.getenv(name.ptr) orelse return false;
    const val = std.mem.span(val_ptr);
    return std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true");
}

fn computeMedian(values: []f64) f64 {
    std.mem.sort(f64, values, {}, std.sort.asc(f64));
    const mid = values.len / 2;
    if (values.len % 2 == 1) return values[mid];
    return 0.5 * (values[mid - 1] + values[mid]);
}

const BenchStats = struct {
    median_us: f64,
    tops: f64,
    gb_s: f64,
};

fn runBench(
    device: *metal.Device,
    comptime encodeFn: anytype,
    ctx: anytype,
    ops: u64,
    bytes: u64,
    batch: usize,
    warmup: usize,
    iters: usize,
) !BenchStats {
    for (0..warmup) |_| {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        for (0..batch) |_| try encodeFn(&enc, ctx);
        enc.end();
        _ = try cmd.commitAndWait(null, "warmup");
    }

    var samples: [32]f64 = undefined;
    const n_samples: usize = @min(iters, samples.len);
    for (0..n_samples) |i| {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        for (0..batch) |_| try encodeFn(&enc, ctx);
        enc.end();
        const s = try cmd.commitAndWait(null, "bench");
        const ns: u64 = if (s.gpu_timestamps_valid and s.gpu_duration_ns > 0)
            s.gpu_duration_ns
        else
            s.host_submit_to_complete_ns;
        samples[i] = @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(batch));
    }
    const med_ns = computeMedian(samples[0..n_samples]);
    const med_s = med_ns / 1e9;
    return .{
        .median_us = med_ns / 1e3,
        .tops = if (med_s > 0.0) (@as(f64, @floatFromInt(ops)) / med_s) / 1e12 else 0.0,
        .gb_s = if (med_s > 0.0) (@as(f64, @floatFromInt(bytes)) / med_s) / 1e9 else 0.0,
    };
}

test "NAX-TURBO live M5 Max GPU microbenchmark (REFRACT_NAX_TURBO_BENCH=1)" {
    if (!envFlagEnabled("REFRACT_NAX_TURBO_BENCH")) return;

    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_lib = try train.TrainKernelLib.init(&device);
    defer train_lib.deinit();
    var int8_lib = try int8.Int8KernelLib.init(&device);
    defer int8_lib.deinit();

    std.debug.print(
        "\n=== NAX-TURBO Live GPU Microbenchmark ({s}, Apple{d}) ===\n",
        .{ device.info.name(), device.info.highest_apple_family },
    );

    // 1. BF16 NAX 64x128 + 8x8 swizzle + Split-K
    if (train_lib.hasBf16Nax()) {
        std.debug.print("\n--- BF16-NAX (64x128 + 8x8 swizzle + Split-K) ---\n", .{});
        const Bf16Shape = struct { m: usize, n: usize, k: usize };
        const bf16_shapes = [_]Bf16Shape{
            .{ .m = 4096, .n = 4096, .k = 4096 },
            .{ .m = 2048, .n = 11008, .k = 2048 },
            .{ .m = 64, .n = 2048, .k = 11008 },
            .{ .m = 64, .n = 2048, .k = 4096 },
        };
        for (bf16_shapes) |sh| {
            var x_buf = try device.allocPrivate(sh.m * sh.k * @sizeOf(u16));
            defer x_buf.deinit();
            var w_buf = try device.allocPrivate(sh.n * sh.k * @sizeOf(u16));
            defer w_buf.deinit();
            var out_buf = try device.allocPrivate(sh.m * sh.n * @sizeOf(f32));
            defer out_buf.deinit();

            const ops: u64 = 2 * @as(u64, sh.m) * @as(u64, sh.n) * @as(u64, sh.k);
            const bytes: u64 = (@as(u64, sh.m) * sh.k + @as(u64, sh.n) * sh.k) * 2 + @as(u64, sh.m) * sh.n * 4;
            const sk = train.TrainKernelLib.chooseBf16NaxSplitK(sh.m, sh.n, sh.k);

            if (sk > 1) {
                var scratch = try device.allocPrivate(train.TrainKernelLib.splitKScratchBytes(sh.m, sh.n, sk));
                defer scratch.deinit();
                const res = try runBench(&device, struct {
                    fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                        try c.lib.encodeMatmulBf16NaxSplitK(enc, c.x, c.w, null, c.out, c.scratch, c.m, c.n, c.k, c.sk);
                    }
                }.f, .{
                    .lib = &train_lib,
                    .x = BufferSlice.whole(&x_buf),
                    .w = BufferSlice.whole(&w_buf),
                    .out = BufferSlice.whole(&out_buf),
                    .scratch = BufferSlice.whole(&scratch),
                    .m = sh.m,
                    .n = sh.n,
                    .k = sh.k,
                    .sk = sk,
                }, ops, bytes, 4, 3, 15);
                std.debug.print("BF16 {d}x{d}x{d} (split_k={d}): {d:7.1} us | {d:6.2} TFLOP/s\n", .{ sh.m, sh.n, sh.k, sk, res.median_us, res.tops });
            } else {
                const res = try runBench(&device, struct {
                    fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                        try c.lib.encodeMatmulBf16Nax(enc, c.x, c.w, null, c.out, c.m, c.n, c.k);
                    }
                }.f, .{
                    .lib = &train_lib,
                    .x = BufferSlice.whole(&x_buf),
                    .w = BufferSlice.whole(&w_buf),
                    .out = BufferSlice.whole(&out_buf),
                    .m = sh.m,
                    .n = sh.n,
                    .k = sh.k,
                }, ops, bytes, 4, 3, 15);
                std.debug.print("BF16 {d}x{d}x{d} (64x128):    {d:7.1} us | {d:6.2} TFLOP/s\n", .{ sh.m, sh.n, sh.k, res.median_us, res.tops });
            }
        }
    }

    // 2. W8A8 INT8 TOP/s vs W8A16 TFLOP/s
    if (int8_lib.hasW8A8Nax() and int8_lib.hasNaxF16()) {
        std.debug.print("\n--- Prefill GEMM: W8A8 (int8xint8->int32, b=256) vs W8A16 (f16xi8->f32, 64x128) ---\n", .{});
        const PrefillShape = struct { m: usize, n: usize, k: usize };
        const p_shapes = [_]PrefillShape{
            .{ .m = 2048, .n = 4096, .k = 4096 },
            .{ .m = 4096, .n = 4096, .k = 4096 },
            .{ .m = 2048, .n = 11008, .k = 2048 },
        };
        for (p_shapes) |sh| {
            var x_f32 = try device.allocPrivate(sh.m * sh.k * @sizeOf(f32));
            defer x_f32.deinit();
            var x_f16 = try device.allocPrivate(sh.m * sh.k * @sizeOf(f16));
            defer x_f16.deinit();
            var x_i8 = try device.allocPrivate(sh.m * sh.k * @sizeOf(i8));
            defer x_i8.deinit();
            var x_s = try device.allocPrivate((sh.k / 256) * sh.m * @sizeOf(f32));
            defer x_s.deinit();
            var w_i8 = try device.allocPrivate(sh.n * sh.k * @sizeOf(i8));
            defer w_i8.deinit();
            var w_s_row = try device.allocPrivate(sh.n * @sizeOf(f32));
            defer w_s_row.deinit();
            var w_s_blk = try device.allocPrivate((sh.k / 256) * sh.n * @sizeOf(f32));
            defer w_s_blk.deinit();
            var out_buf = try device.allocPrivate(sh.m * sh.n * @sizeOf(f32));
            defer out_buf.deinit();

            const ops: u64 = 2 * @as(u64, sh.m) * @as(u64, sh.n) * @as(u64, sh.k);
            const bytes_w8a8: u64 = @as(u64, sh.m) * sh.k + @as(u64, sh.n) * sh.k + @as(u64, sh.m) * sh.n * 4;
            const bytes_w8a16: u64 = @as(u64, sh.m) * sh.k * 2 + @as(u64, sh.n) * sh.k + @as(u64, sh.m) * sh.n * 4;

            const res_w8a16 = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeMatmulNaxPerRowF16(enc, c.x, c.w, c.s, null, c.out, c.m, c.n, c.k);
                }
            }.f, .{
                .lib = &int8_lib,
                .x = BufferSlice.whole(&x_f16),
                .w = BufferSlice.whole(&w_i8),
                .s = BufferSlice.whole(&w_s_row),
                .out = BufferSlice.whole(&out_buf),
                .m = sh.m,
                .n = sh.n,
                .k = sh.k,
            }, ops, bytes_w8a16, 4, 3, 15);

            const res_w8a8 = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeMatmulI8W8A8HadamardB256(enc, c.x, c.xs, c.w, c.ws, null, c.out, c.m, c.n, c.k);
                }
            }.f, .{
                .lib = &int8_lib,
                .x = BufferSlice.whole(&x_i8),
                .xs = BufferSlice.whole(&x_s),
                .w = BufferSlice.whole(&w_i8),
                .ws = BufferSlice.whole(&w_s_blk),
                .out = BufferSlice.whole(&out_buf),
                .m = sh.m,
                .n = sh.n,
                .k = sh.k,
            }, ops, bytes_w8a8, 4, 3, 15);

            const res_w8a8_e2e = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeFwhtQuantizeI8B256(enc, c.xf32, c.xi8, c.xs, c.m, c.k, int8.default_hadamard_seed);
                    try c.lib.encodeMatmulI8W8A8HadamardB256(enc, c.xi8, c.xs, c.w, c.ws, null, c.out, c.m, c.n, c.k);
                }
            }.f, .{
                .lib = &int8_lib,
                .xf32 = BufferSlice.whole(&x_f32),
                .xi8 = BufferSlice.whole(&x_i8),
                .xs = BufferSlice.whole(&x_s),
                .w = BufferSlice.whole(&w_i8),
                .ws = BufferSlice.whole(&w_s_blk),
                .out = BufferSlice.whole(&out_buf),
                .m = sh.m,
                .n = sh.n,
                .k = sh.k,
            }, ops, bytes_w8a8, 4, 3, 15);

            std.debug.print(
                "{d}x{d}x{d}: W8A16={d:7.1}us ({d:5.2} TF/s) | W8A8-GEMM={d:7.1}us ({d:6.2} TOP/s, {d:.2}x) | W8A8-E2E={d:7.1}us ({d:6.2} TOP/s, {d:.2}x)\n",
                .{
                    sh.m,
                    sh.n,
                    sh.k,
                    res_w8a16.median_us,
                    res_w8a16.tops,
                    res_w8a8.median_us,
                    res_w8a8.tops,
                    res_w8a16.median_us / res_w8a8.median_us,
                    res_w8a8_e2e.median_us,
                    res_w8a8_e2e.tops,
                    res_w8a16.median_us / res_w8a8_e2e.median_us,
                },
            );
        }
    }

    // 3. 128-bit uint4 Decode GEMV GB/s + Per-SG Split-K M=8,16
    {
        std.debug.print("\n--- Decode GEMV (128-bit uint4) & Narrow batched_nax (M=8,16) ---\n", .{});
        const DecShape = struct { m: usize, n: usize, k: usize };
        const dec_shapes = [_]DecShape{
            .{ .m = 1, .n = 4096, .k = 4096 },
            .{ .m = 1, .n = 11008, .k = 2048 },
            .{ .m = 4, .n = 11008, .k = 2048 },
            .{ .m = 8, .n = 11008, .k = 2048 },
            .{ .m = 16, .n = 11008, .k = 2048 },
        };
        for (dec_shapes) |sh| {
            const x_host = try allocator.alloc(f32, sh.m * sh.k);
            defer allocator.free(x_host);
            fillDeterministicF32(x_host, 0x7001, 0.25);

            var x_buf = try allocAndUploadF32(&device, x_host);
            defer x_buf.deinit();
            var x_f16 = try device.allocPrivate(sh.m * sh.k * @sizeOf(f16));
            defer x_f16.deinit();
            var w_i8 = try device.allocPrivate(sh.n * sh.k * @sizeOf(i8));
            defer w_i8.deinit();
            var scales = try device.allocPrivate(sh.n * @sizeOf(f32));
            defer scales.deinit();
            var out_buf = try device.allocPrivate(sh.m * sh.n * @sizeOf(f32));
            defer out_buf.deinit();

            const ops: u64 = 2 * @as(u64, sh.m) * @as(u64, sh.n) * @as(u64, sh.k);
            if (sh.m == 1) {
                const bytes: u64 = @as(u64, sh.n) * sh.k + @as(u64, sh.n + sh.k + sh.n) * 4;
                const res = try runBench(&device, struct {
                    fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                        try c.lib.encodeMatvecPerRow(enc, c.x, c.w, c.s, null, c.out, 1, c.n, c.k);
                    }
                }.f, .{
                    .lib = &int8_lib,
                    .x = BufferSlice.whole(&x_buf),
                    .w = BufferSlice.whole(&w_i8),
                    .s = BufferSlice.whole(&scales),
                    .out = BufferSlice.whole(&out_buf),
                    .n = sh.n,
                    .k = sh.k,
                }, ops, bytes, 8, 5, 21);
                std.debug.print("Decode uint4 M=1  N={d:5} K={d:4}: {d:6.1} us | {d:5.1} GB/s\n", .{ sh.n, sh.k, res.median_us, res.gb_s });
            } else if (sh.m <= 4) {
                const bytes: u64 = @as(u64, sh.n) * sh.k + (@as(u64, sh.m) * sh.k + @as(u64, sh.m) * sh.n + sh.n) * 4;
                const res = try runBench(&device, struct {
                    fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                        try c.lib.encodeMatvecPerRowSmallM(enc, c.x, c.w, c.s, null, c.out, c.m, c.n, c.k);
                    }
                }.f, .{
                    .lib = &int8_lib,
                    .x = BufferSlice.whole(&x_buf),
                    .w = BufferSlice.whole(&w_i8),
                    .s = BufferSlice.whole(&scales),
                    .out = BufferSlice.whole(&out_buf),
                    .m = sh.m,
                    .n = sh.n,
                    .k = sh.k,
                }, ops, bytes, 8, 5, 21);
                std.debug.print("Decode uint4 M={d:<2} N={d:5} K={d:4}: {d:6.1} us | {d:5.1} GB/s\n", .{ sh.m, sh.n, sh.k, res.median_us, res.gb_s });
            } else if (int8_lib.hasNaxF16()) {
                const bytes: u64 = @as(u64, sh.n) * sh.k + @as(u64, sh.m) * sh.k * 2 + (@as(u64, sh.m) * sh.n + sh.n) * 4;
                const res = try runBench(&device, struct {
                    fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                        try c.lib.encodeMatmulNaxPerRowF16(enc, c.x, c.w, c.s, null, c.out, c.m, c.n, c.k);
                    }
                }.f, .{
                    .lib = &int8_lib,
                    .x = BufferSlice.whole(&x_f16),
                    .w = BufferSlice.whole(&w_i8),
                    .s = BufferSlice.whole(&scales),
                    .out = BufferSlice.whole(&out_buf),
                    .m = sh.m,
                    .n = sh.n,
                    .k = sh.k,
                }, ops, bytes, 8, 5, 21);
                std.debug.print("Per-SG NAX16 M={d:<2} N={d:5} K={d:4}: {d:6.1} us | {d:5.1} GB/s | {d:5.2} TF/s\n", .{ sh.m, sh.n, sh.k, res.median_us, res.gb_s, res.tops });
            }
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
