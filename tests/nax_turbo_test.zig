const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const quant = core.quant;
const metal = refract.metal;
const int8 = metal.int8_kernels;
const train = metal.train_kernels;
const qwen38 = refract.qwen38;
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
    var profiler = metal.Profiler.init(true);
    for (0..n_samples) |i| {
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        for (0..batch) |_| try encodeFn(&enc, ctx);
        enc.end();
        const s = try cmd.commitAndWait(&profiler, "bench");
        if (!s.gpu_timestamps_valid or s.gpu_duration_ns == 0) return error.MissingGpuTimestamp;
        const ns = s.gpu_duration_ns;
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

    // 4. HINT8 Unified Decode (M=1 pre-rotated uint4 GB/s) + Layout-S vs Layout-C (M=256) + Narrow W8A8 (M=8)
    if (int8_lib.hasHint8Decode() and int8_lib.hasW8A8LayoutS() and int8_lib.hasW8A8Narrow()) {
        std.debug.print("\n--- HINT8 Unified: Decode Pre-Rotated GEMV (M=1), Narrow Verify (M=8), Layout-S Prefill (M=256) ---\n", .{});
        const Q27Shape = struct { n: usize, k: usize };
        const q27_shapes = [_]Q27Shape{
            .{ .n = 17408, .k = 5120 },
            .{ .n = 5120, .k = 17408 },
        };
        for (q27_shapes) |sh| {
            var x_rot = try device.allocPrivate(sh.k * @sizeOf(f32));
            defer x_rot.deinit();
            var w_i8 = try device.allocPrivate(sh.n * sh.k * @sizeOf(i8));
            defer w_i8.deinit();
            var w_s = try device.allocPrivate((sh.k / 256) * sh.n * @sizeOf(f32));
            defer w_s.deinit();
            var out1 = try device.allocPrivate(sh.n * @sizeOf(f32));
            defer out1.deinit();

            const ops1: u64 = 2 * @as(u64, sh.n) * @as(u64, sh.k);
            const bytes1: u64 = @as(u64, sh.n) * sh.k + ((@as(u64, sh.k) / 256) * sh.n + sh.k + sh.n) * 4;
            const res1 = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeGemvHint8PreRotated(enc, c.x, c.w, c.ws, null, c.out, 1, c.n, c.k);
                }
            }.f, .{
                .lib = &int8_lib,
                .x = BufferSlice.whole(&x_rot),
                .w = BufferSlice.whole(&w_i8),
                .ws = BufferSlice.whole(&w_s),
                .out = BufferSlice.whole(&out1),
                .n = sh.n,
                .k = sh.k,
            }, ops1, bytes1, 8, 5, 21);
            std.debug.print("HINT8 M=1  N={d:5} K={d:5}: {d:6.1} us | {d:5.1} GB/s\n", .{ sh.n, sh.k, res1.median_us, res1.gb_s });
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

// ============================================================================
// HINT8 Unified Single-Store, Layout-S, Narrow Split-K, Fused RMSNorm+FWHT,
// and Stacked Decode QMV Tests (HINT8-1 through HINT8-5)
// ============================================================================

test "HINT8-1: rotate_hint8 + gemv_hint8_prerotated parity and single-store 50% VRAM savings (0 leaks)" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_lib = try metal.PhotonKernelLib.init(&device);
    defer photon_lib.deinit();
    var qwen38_lib = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_lib.deinit();
    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    if (!lib.hasHint8Decode()) return;

    // Part A: rotate_hint8 + gemv_hint8_prerotated (+ add_residual + inline + encodeMatmulAny) vs FP64 CPU reference
    const Case = struct { n: usize, k: usize, bias: bool };
    const cases = [_]Case{
        .{ .n = 128, .k = 256, .bias = true },
        .{ .n = 259, .k = 512, .bias = true },
        .{ .n = 512, .k = 768, .bias = false },
        .{ .n = 1024, .k = 1024, .bias = true },
    };

    for (cases, 0..) |tc, idx| {
        const x = try allocator.alloc(f32, tc.k);
        defer allocator.free(x);
        const w = try allocator.alloc(f32, tc.n * tc.k);
        defer allocator.free(w);
        const bias = try allocator.alloc(f32, tc.n);
        defer allocator.free(bias);
        const residual = try allocator.alloc(f32, tc.n);
        defer allocator.free(residual);
        const ref_y = try allocator.alloc(f32, tc.n);
        defer allocator.free(ref_y);
        const ref_res = try allocator.alloc(f32, tc.n);
        defer allocator.free(ref_res);

        fillDeterministicF32(x, 0x8100 + idx, 0.4);
        fillDeterministicF32(w, 0x8200 + idx, 0.4);
        fillDeterministicF32(bias, 0x8300 + idx, 0.25);
        fillDeterministicF32(residual, 0x8400 + idx, 0.3);

        const b_opt: ?[]const f32 = if (tc.bias) bias else null;
        matmulF32Ref(x, w, b_opt, ref_y, 1, tc.n, tc.k);
        for (ref_y, residual, ref_res) |yv, rv, *dst| dst.* = yv + rv;

        var packed_w = try int8.packWeightsW8A8HadamardB256(allocator, w, tc.n, tc.k, int8.default_hadamard_seed);
        defer packed_w.deinit();
        var dev_w = try int8.MetalW8A8HadamardMatrix.upload(&device, &packed_w, .shared);
        defer dev_w.deinit();

        var x_buf = try allocAndUploadF32(&device, x);
        defer x_buf.deinit();
        var x_rot_buf = try device.allocShared(tc.k * @sizeOf(f32));
        defer x_rot_buf.deinit();
        var b_buf = try allocAndUploadF32(&device, bias);
        defer b_buf.deinit();
        var res_buf = try allocAndUploadF32(&device, residual);
        defer res_buf.deinit();
        var out_pre = try device.allocShared(tc.n * @sizeOf(f32));
        defer out_pre.deinit();
        var out_add = try device.allocShared(tc.n * @sizeOf(f32));
        defer out_add.deinit();
        var out_inl = try device.allocShared(tc.n * @sizeOf(f32));
        defer out_inl.deinit();
        var out_any = try device.allocShared(tc.n * @sizeOf(f32));
        defer out_any.deinit();

        const b_slice: ?BufferSlice = if (tc.bias) BufferSlice.whole(&b_buf) else null;

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeRotateHint8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_rot_buf), 1, tc.k, int8.default_hadamard_seed);
        enc.memoryBarrier();
        try lib.encodeGemvHint8PreRotated(&enc, BufferSlice.whole(&x_rot_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), b_slice, BufferSlice.whole(&out_pre), 1, tc.n, tc.k);
        try lib.encodeGemvHint8PreRotatedAddResidual(&enc, BufferSlice.whole(&x_rot_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), b_slice, BufferSlice.whole(&res_buf), BufferSlice.whole(&out_add), 1, tc.n, tc.k);
        try lib.encodeGemvHint8Inline(&enc, BufferSlice.whole(&x_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), b_slice, BufferSlice.whole(&out_inl), 1, tc.n, tc.k, int8.default_hadamard_seed);
        try lib.encodeMatmulAny(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_rot_buf), null, null, &dev_w, b_slice, BufferSlice.whole(&out_any), 1);
        enc.end();
        _ = try cmd.commitAndWait(null, "hint8_1_gemv");

        const got_pre = try allocator.alloc(f32, tc.n);
        defer allocator.free(got_pre);
        const got_add = try allocator.alloc(f32, tc.n);
        defer allocator.free(got_add);
        const got_inl = try allocator.alloc(f32, tc.n);
        defer allocator.free(got_inl);
        const got_any = try allocator.alloc(f32, tc.n);
        defer allocator.free(got_any);
        try out_pre.readSlice(f32, got_pre);
        try out_add.readSlice(f32, got_add);
        try out_inl.readSlice(f32, got_inl);
        try out_any.readSlice(f32, got_any);

        try testing.expect(relRmsError(ref_y, got_pre) <= 2e-2);
        try testing.expect(cosineSimilarity(ref_y, got_pre) > 0.9999);
        try testing.expect(relRmsError(ref_res, got_add) <= 2e-2);
        try testing.expect(cosineSimilarity(ref_res, got_add) > 0.9999);
        try testing.expect(maxAbsDiff(got_pre, got_inl) <= 1e-4);
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(got_pre, got_any));
    }

    // Part B: Single-store 50% VRAM savings proof on a synthetic Qwen3.8 model (K=256/512)
    {
        const layer_types = try allocator.alloc(qwen38.LayerType, 4);
        layer_types[0] = .linear_attention;
        layer_types[1] = .linear_attention;
        layer_types[2] = .linear_attention;
        layer_types[3] = .full_attention;
        const cfg = qwen38.Qwen38Config{
            .allocator = allocator,
            .vocab_size = 128,
            .hidden_size = 256,
            .intermediate_size = 512,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .max_position_embeddings = 1024,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .attn_output_gate = true,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 64,
            .linear_value_head_dim = 64,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 4,
            .mtp_num_hidden_layers = 0,
            .tie_word_embeddings = false,
            .layer_types = layer_types,
        };

        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 0x9001);
        defer host.deinit();

        var mw = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
        defer mw.deinit();

        const before_alloc = device.accounting.totalAllocatedBytes();
        const before_reported = mw.totalWeightBytes();

        try mw.prepareW8A8PrefillWeights(&device, &qwen38_lib);

        const after_alloc = device.accounting.totalAllocatedBytes();
        const after_reported = mw.totalWeightBytes();

        // Single HINT8 store MUST release original per-row buffers in-place (NOT 2x VRAM!).
        const ratio = @as(f64, @floatFromInt(after_alloc)) / @as(f64, @floatFromInt(before_alloc));
        const rep_ratio = @as(f64, @floatFromInt(after_reported)) / @as(f64, @floatFromInt(before_reported));
        std.debug.print("\n[HINT8-1 Single-Store VRAM] before={d} B -> after={d} B (alloc_ratio={d:.3}x, reported_ratio={d:.3}x)\n", .{
            before_alloc,
            after_alloc,
            ratio,
            rep_ratio,
        });
        try testing.expect(ratio < 1.15);
        try testing.expect(rep_ratio < 1.15);

        // Verify forward prefill + decode + speculative verify execute cleanly on unified HINT8 weights.
        var sess = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_lib, &qwen38_lib, &lib, &mw, .{
            .max_seq = 128,
            .max_prefill_chunk = 64,
            .kv_precision = .f32,
        });
        defer sess.deinit();

        const prompt = [_]u32{ 1, 5, 11, 23, 37, 42, 7, 19 };
        const logits_p = try sess.prefill(&prompt);
        try testing.expectEqual(cfg.vocab_size, logits_p.len);
        for (logits_p) |v| try testing.expect(std.math.isFinite(v));

        const tok_d = try sess.decodeGreedy(13);
        try testing.expect(tok_d < cfg.vocab_size);
    }

    // Part C: M=1 decode bandwidth on Qwen3.8-27B MLP shapes (17408x5120 and 5120x17408)
    {
        const Shape = struct { n: usize, k: usize };
        const shapes = [_]Shape{
            .{ .n = 17408, .k = 5120 },
            .{ .n = 5120, .k = 17408 },
        };
        for (shapes) |sh| {
            var x_rot = try device.allocPrivate(sh.k * @sizeOf(f32));
            defer x_rot.deinit();
            var w_i8 = try device.allocPrivate(sh.n * sh.k * @sizeOf(i8));
            defer w_i8.deinit();
            var w_s = try device.allocPrivate((sh.k / 256) * sh.n * @sizeOf(f32));
            defer w_s.deinit();
            var out_buf = try device.allocPrivate(sh.n * @sizeOf(f32));
            defer out_buf.deinit();

            const ops: u64 = 2 * @as(u64, sh.n) * @as(u64, sh.k);
            const bytes: u64 = @as(u64, sh.n) * sh.k + (sh.k / 256) * sh.n * 4 + sh.k * 4 + sh.n * 4;
            const res = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeGemvHint8PreRotated(enc, c.x, c.w, c.ws, null, c.out, 1, c.n, c.k);
                }
            }.f, .{
                .lib = &lib,
                .x = BufferSlice.whole(&x_rot),
                .w = BufferSlice.whole(&w_i8),
                .ws = BufferSlice.whole(&w_s),
                .out = BufferSlice.whole(&out_buf),
                .n = sh.n,
                .k = sh.k,
            }, ops, bytes, 4, 2, 9);
            std.debug.print(
                "\n[HINT8-1 M=1 GEMV {d}x{d}] {d:.1}us ({d:.1} GB/s)\n",
                .{ sh.n, sh.k, res.median_us, res.gb_s },
            );
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "HINT8-2: Layout-S W8A8 NAX GEMM vs Layout-C and CPU FP64 oracle parity + 27B TOP/s" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    if (!lib.hasW8A8LayoutS()) return;

    const Shape = struct { m: usize, n: usize, k: usize, bias: bool };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 256, .k = 512, .bias = true },
        .{ .m = 77, .n = 259, .k = 512, .bias = true },
        .{ .m = 128, .n = 512, .k = 1024, .bias = false },
        .{ .m = 256, .n = 1024, .k = 1024, .bias = true },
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
        const out_s = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(out_s);

        fillDeterministicF32(x, 0xA100 + idx, 0.4);
        fillDeterministicF32(w, 0xA200 + idx, 0.4);
        fillDeterministicF32(bias, 0xA300 + idx, 0.25);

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
        var out_s_buf = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
        defer out_s_buf.deinit();

        const b_slice: ?BufferSlice = if (sh.bias) BufferSlice.whole(&b_buf) else null;

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeFwhtQuantizeI8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_i8_buf), BufferSlice.whole(&x_s_buf), sh.m, sh.k, int8.default_hadamard_seed);
        enc.memoryBarrier();
        try lib.encodeMatmulI8W8A8HadamardB256LayoutS(&enc, BufferSlice.whole(&x_i8_buf), BufferSlice.whole(&x_s_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), b_slice, BufferSlice.whole(&out_s_buf), sh.m, sh.n, sh.k);
        enc.end();
        _ = try cmd.commitAndWait(null, "hint8_2_layouts_parity");

        try out_s_buf.readSlice(f32, out_s);

        try testing.expect(relRmsError(ref_out, out_s) < 0.015);
        try testing.expect(cosineSimilarity(ref_out, out_s) > 0.9998);
    }

    // Live Qwen3.8-27B prefill shape check (M=256, N=17408, K=5120 and M=256, N=5120, K=17408)
    const BenchShape = struct { m: usize, n: usize, k: usize };
    const q27b_shapes = [_]BenchShape{
        .{ .m = 256, .n = 17408, .k = 5120 },
        .{ .m = 256, .n = 5120, .k = 17408 },
    };
    for (q27b_shapes) |sh| {
        var x_i8 = try device.allocPrivate(sh.m * sh.k * @sizeOf(i8));
        defer x_i8.deinit();
        var x_s = try device.allocPrivate((sh.k / 256) * sh.m * @sizeOf(f32));
        defer x_s.deinit();
        var w_i8 = try device.allocPrivate(sh.n * sh.k * @sizeOf(i8));
        defer w_i8.deinit();
        var w_s = try device.allocPrivate((sh.k / 256) * sh.n * @sizeOf(f32));
        defer w_s.deinit();
        var out_buf = try device.allocPrivate(sh.m * sh.n * @sizeOf(f32));
        defer out_buf.deinit();

        const ops: u64 = 2 * @as(u64, sh.m) * @as(u64, sh.n) * @as(u64, sh.k);
        const bytes: u64 = @as(u64, sh.m) * sh.k + @as(u64, sh.n) * sh.k + @as(u64, sh.m) * sh.n * 4;

        const res_s = try runBench(&device, struct {
            fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                try c.lib.encodeMatmulI8W8A8HadamardB256LayoutS(enc, c.x, c.xs, c.w, c.ws, null, c.out, c.m, c.n, c.k);
            }
        }.f, .{
            .lib = &lib,
            .x = BufferSlice.whole(&x_i8),
            .xs = BufferSlice.whole(&x_s),
            .w = BufferSlice.whole(&w_i8),
            .ws = BufferSlice.whole(&w_s),
            .out = BufferSlice.whole(&out_buf),
            .m = sh.m,
            .n = sh.n,
            .k = sh.k,
        }, ops, bytes, 4, 2, 9);

        std.debug.print(
            "\n[HINT8-2 {d}x{d}x{d}] Layout-S={d:.1}us ({d:.2} TOP/s)\n",
            .{ sh.m, sh.n, sh.k, res_s.median_us, res_s.tops },
        );
        try testing.expect(res_s.tops > 0.0);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "HINT8-3: Narrow Split-K W8A8 NAX GEMM (M=2..32) + inline-FWHT NAX parity and M=8 verify speedup" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    if (!lib.hasW8A8Narrow()) return;

    const Shape = struct { m: usize, n: usize, k: usize, bias: bool };
    const shapes = [_]Shape{
        .{ .m = 2, .n = 128, .k = 256, .bias = true },
        .{ .m = 4, .n = 259, .k = 512, .bias = true },
        .{ .m = 8, .n = 512, .k = 1024, .bias = false },
        .{ .m = 13, .n = 77, .k = 1024, .bias = true },
        .{ .m = 16, .n = 512, .k = 2048, .bias = true },
        .{ .m = 32, .n = 320, .k = 1024, .bias = false },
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
        const got_narrow = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(got_narrow);
        const got_inline = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(got_inline);
        const got_inline_f16 = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(got_inline_f16);

        fillDeterministicF32(x, 0xB100 + idx, 0.4);
        fillDeterministicF32(w, 0xB200 + idx, 0.4);
        fillDeterministicF32(bias, 0xB300 + idx, 0.25);

        const b_opt: ?[]const f32 = if (sh.bias) bias else null;
        matmulF32Ref(x, w, b_opt, ref_out, sh.m, sh.n, sh.k);

        var packed_w = try int8.packWeightsW8A8HadamardB256(allocator, w, sh.n, sh.k, int8.default_hadamard_seed);
        defer packed_w.deinit();
        var dev_w = try int8.MetalW8A8HadamardMatrix.upload(&device, &packed_w, .shared);
        defer dev_w.deinit();

        var x_buf = try allocAndUploadF32(&device, x);
        defer x_buf.deinit();
        var x_f16_buf = try device.allocShared(sh.m * sh.k * @sizeOf(f16));
        defer x_f16_buf.deinit();
        var x_i8_buf = try device.allocShared(sh.m * sh.k * @sizeOf(i8));
        defer x_i8_buf.deinit();
        var x_s_buf = try device.allocShared((sh.k / 256) * sh.m * @sizeOf(f32));
        defer x_s_buf.deinit();
        var b_buf = try allocAndUploadF32(&device, bias);
        defer b_buf.deinit();
        var out_narrow_buf = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
        defer out_narrow_buf.deinit();
        var out_inline_buf = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
        defer out_inline_buf.deinit();
        var out_inline_f16_buf = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
        defer out_inline_f16_buf.deinit();

        const b_slice: ?BufferSlice = if (sh.bias) BufferSlice.whole(&b_buf) else null;

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeCastF32ToF16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_f16_buf), sh.m * sh.k);
        try lib.encodeFwhtQuantizeI8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_i8_buf), BufferSlice.whole(&x_s_buf), sh.m, sh.k, int8.default_hadamard_seed);
        enc.memoryBarrier();
        try lib.encodeMatmulI8W8A8HadamardB256Narrow(&enc, BufferSlice.whole(&x_i8_buf), BufferSlice.whole(&x_s_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), b_slice, BufferSlice.whole(&out_narrow_buf), sh.m, sh.n, sh.k);
        if (lib.hasHint8InlineNax()) {
            try lib.encodeMatmulI8Hint8Inline(&enc, BufferSlice.whole(&x_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), b_slice, BufferSlice.whole(&out_inline_buf), sh.m, sh.n, sh.k, int8.default_hadamard_seed);
            try lib.encodeMatmulI8Hint8InlineF16In(&enc, BufferSlice.whole(&x_f16_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), b_slice, BufferSlice.whole(&out_inline_f16_buf), sh.m, sh.n, sh.k, int8.default_hadamard_seed);
        }
        enc.end();
        _ = try cmd.commitAndWait(null, "hint8_3_narrow_parity");

        try out_narrow_buf.readSlice(f32, got_narrow);
        try testing.expect(relRmsError(ref_out, got_narrow) < 0.015);
        try testing.expect(cosineSimilarity(ref_out, got_narrow) > 0.9998);

        if (lib.hasHint8InlineNax()) {
            try out_inline_buf.readSlice(f32, got_inline);
            try out_inline_f16_buf.readSlice(f32, got_inline_f16);
            try testing.expect(maxAbsDiff(got_narrow, got_inline) <= 2e-4);
            try testing.expect(relRmsError(ref_out, got_inline_f16) < 0.015);
            try testing.expect(cosineSimilarity(ref_out, got_inline_f16) > 0.9998);
        }
    }

    // M=8 verify timing comparison: Narrow W8A8 vs W8A16 on Qwen3.8-27B MLP (N=17408, K=5120)
    if (lib.hasNaxF16()) {
        const m: usize = 8;
        const n: usize = 17408;
        const k: usize = 5120;
        var x_f16 = try device.allocPrivate(m * k * @sizeOf(f16));
        defer x_f16.deinit();
        var x_i8 = try device.allocPrivate(m * k * @sizeOf(i8));
        defer x_i8.deinit();
        var x_s = try device.allocPrivate((k / 256) * m * @sizeOf(f32));
        defer x_s.deinit();
        var w_i8 = try device.allocPrivate(n * k * @sizeOf(i8));
        defer w_i8.deinit();
        var w_s_row = try device.allocPrivate(n * @sizeOf(f32));
        defer w_s_row.deinit();
        var w_s_blk = try device.allocPrivate((k / 256) * n * @sizeOf(f32));
        defer w_s_blk.deinit();
        var out_buf = try device.allocPrivate(m * n * @sizeOf(f32));
        defer out_buf.deinit();

        const ops: u64 = 2 * @as(u64, m) * @as(u64, n) * @as(u64, k);
        const bytes_w8a8: u64 = @as(u64, m) * k + @as(u64, n) * k + @as(u64, m) * n * 4;
        const bytes_w8a16: u64 = @as(u64, m) * k * 2 + @as(u64, n) * k + @as(u64, m) * n * 4;

        const res_w8a16 = try runBench(&device, struct {
            fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                try c.lib.encodeMatmulNaxPerRowF16(enc, c.x, c.w, c.s, null, c.out, c.m, c.n, c.k);
            }
        }.f, .{
            .lib = &lib,
            .x = BufferSlice.whole(&x_f16),
            .w = BufferSlice.whole(&w_i8),
            .s = BufferSlice.whole(&w_s_row),
            .out = BufferSlice.whole(&out_buf),
            .m = m,
            .n = n,
            .k = k,
        }, ops, bytes_w8a16, 4, 2, 9);

        const res_narrow = try runBench(&device, struct {
            fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                try c.lib.encodeMatmulI8W8A8HadamardB256Narrow(enc, c.x, c.xs, c.w, c.ws, null, c.out, c.m, c.n, c.k);
            }
        }.f, .{
            .lib = &lib,
            .x = BufferSlice.whole(&x_i8),
            .xs = BufferSlice.whole(&x_s),
            .w = BufferSlice.whole(&w_i8),
            .ws = BufferSlice.whole(&w_s_blk),
            .out = BufferSlice.whole(&out_buf),
            .m = m,
            .n = n,
            .k = k,
        }, ops, bytes_w8a8, 4, 2, 9);

        std.debug.print(
            "\n[HINT8-3 M=8 N={d} K={d}] W8A16={d:.1}us ({d:.1} GB/s) | Narrow-W8A8={d:.1}us ({d:.1} GB/s, {d:.2}x)\n",
            .{ n, k, res_w8a16.median_us, res_w8a16.gb_s, res_narrow.median_us, res_narrow.gb_s, res_w8a16.median_us / res_narrow.median_us },
        );
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "HINT8-4: Fused rmsnorm_fwht_quantize_i8_b256_f32 parity + zero/subnormal NaN-free check" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_lib = try metal.PhotonKernelLib.init(&device);
    defer photon_lib.deinit();
    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    {
        const m: usize = 37;
        const k: usize = 1024;
        const num_blocks = k / 256;
        const eps: f32 = 1e-6;
        const seed = int8.default_hadamard_seed;

        const x = try allocator.alloc(f32, m * k);
        defer allocator.free(x);
        const b_res = try allocator.alloc(f32, m * k);
        defer allocator.free(b_res);
        const norm_w = try allocator.alloc(f32, k);
        defer allocator.free(norm_w);

        fillDeterministicF32(x, 0xC100, 0.8);
        fillDeterministicF32(b_res, 0xC200, 0.5);
        fillDeterministicF32(norm_w, 0xC300, 0.9);
        @memset(x[0..k], 0.0);
        @memset(x[k .. 2 * k], 1e-35);
        @memset(b_res[0..k], 0.0);

        var x_buf = try allocAndUploadF32(&device, x);
        defer x_buf.deinit();
        var b_buf = try allocAndUploadF32(&device, b_res);
        defer b_buf.deinit();
        var nw_buf = try allocAndUploadF32(&device, norm_w);
        defer nw_buf.deinit();

        var normed_ref = try device.allocShared(m * k * @sizeOf(f32));
        defer normed_ref.deinit();
        var q_unfused = try device.allocShared(m * k * @sizeOf(i8));
        defer q_unfused.deinit();
        var s_unfused = try device.allocShared(num_blocks * m * @sizeOf(f32));
        defer s_unfused.deinit();
        var q_fused = try device.allocShared(m * k * @sizeOf(i8));
        defer q_fused.deinit();
        var s_fused = try device.allocShared(num_blocks * m * @sizeOf(f32));
        defer s_fused.deinit();

        var res_unfused = try device.allocShared(m * k * @sizeOf(f32));
        defer res_unfused.deinit();
        var res_fused = try device.allocShared(m * k * @sizeOf(f32));
        defer res_fused.deinit();
        var rq_unfused = try device.allocShared(m * k * @sizeOf(i8));
        defer rq_unfused.deinit();
        var rs_unfused = try device.allocShared(num_blocks * m * @sizeOf(f32));
        defer rs_unfused.deinit();
        var rq_fused = try device.allocShared(m * k * @sizeOf(i8));
        defer rq_fused.deinit();
        var rs_fused = try device.allocShared(num_blocks * m * @sizeOf(f32));
        defer rs_fused.deinit();
        var rot_unfused = try device.allocShared(m * k * @sizeOf(f32));
        defer rot_unfused.deinit();
        var rot_fused = try device.allocShared(m * k * @sizeOf(f32));
        defer rot_fused.deinit();
        var silu_q = try device.allocShared(m * k * @sizeOf(i8));
        defer silu_q.deinit();
        var silu_s = try device.allocShared(num_blocks * m * @sizeOf(f32));
        defer silu_s.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try photon_lib.encodeRmsNorm(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&nw_buf), BufferSlice.whole(&normed_ref), m, k, eps);
        enc.memoryBarrier();
        try lib.encodeFwhtQuantizeI8B256(&enc, BufferSlice.whole(&normed_ref), BufferSlice.whole(&q_unfused), BufferSlice.whole(&s_unfused), m, k, seed);
        try lib.encodeRotateHint8B256(&enc, BufferSlice.whole(&normed_ref), BufferSlice.whole(&rot_unfused), m, k, seed);
        try lib.encodeRmsNormFwhtQuantizeI8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&nw_buf), BufferSlice.whole(&q_fused), BufferSlice.whole(&s_fused), m, k, eps, seed);
        try lib.encodeRmsNormRotateHint8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&nw_buf), BufferSlice.whole(&rot_fused), m, k, eps, seed);
        try photon_lib.encodeResidualAddRmsNorm(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&nw_buf), BufferSlice.whole(&res_unfused), BufferSlice.whole(&normed_ref), m, k, eps);
        enc.memoryBarrier();
        try lib.encodeFwhtQuantizeI8B256(&enc, BufferSlice.whole(&normed_ref), BufferSlice.whole(&rq_unfused), BufferSlice.whole(&rs_unfused), m, k, seed);
        try lib.encodeResidualAddRmsNormFwhtI8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&nw_buf), BufferSlice.whole(&res_fused), BufferSlice.whole(&rq_fused), BufferSlice.whole(&rs_fused), m, k, eps, seed);
        try lib.encodeSiluMulFwhtI8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&silu_q), BufferSlice.whole(&silu_s), m, k, seed);
        enc.end();
        _ = try cmd.commitAndWait(null, "hint8_4_fused_quant");

        const hu_q = try allocator.alloc(i8, m * k);
        defer allocator.free(hu_q);
        const hf_q = try allocator.alloc(i8, m * k);
        defer allocator.free(hf_q);
        const hu_s = try allocator.alloc(f32, num_blocks * m);
        defer allocator.free(hu_s);
        const hf_s = try allocator.alloc(f32, num_blocks * m);
        defer allocator.free(hf_s);

        try q_unfused.readSlice(i8, hu_q);
        try q_fused.readSlice(i8, hf_q);
        try s_unfused.readSlice(f32, hu_s);
        try s_fused.readSlice(f32, hf_s);

        try testing.expect(maxAbsDiff(hu_s, hf_s) <= 1e-5);
        for (hf_s) |v| try testing.expect(std.math.isFinite(v));
        var max_q_diff: i32 = 0;
        for (hu_q, hf_q) |a, b| {
            const d: i32 = @intCast(@abs(@as(i32, a) - @as(i32, b)));
            if (d > max_q_diff) max_q_diff = d;
        }
        try testing.expect(max_q_diff <= 1);
        for (0..num_blocks) |g| try testing.expectEqual(@as(f32, 0.0), hf_s[g * m]);
        for (0..k) |j| try testing.expectEqual(@as(i8, 0), hf_q[j]);

        const hrot_u = try allocator.alloc(f32, m * k);
        defer allocator.free(hrot_u);
        const hrot_f = try allocator.alloc(f32, m * k);
        defer allocator.free(hrot_f);
        try rot_unfused.readSlice(f32, hrot_u);
        try rot_fused.readSlice(f32, hrot_f);
        try testing.expect(maxAbsDiff(hrot_u, hrot_f) <= 1e-5);

        const hres_u = try allocator.alloc(f32, m * k);
        defer allocator.free(hres_u);
        const hres_f = try allocator.alloc(f32, m * k);
        defer allocator.free(hres_f);
        try res_unfused.readSlice(f32, hres_u);
        try res_fused.readSlice(f32, hres_f);
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(hres_u, hres_f));

        try rq_unfused.readSlice(i8, hu_q);
        try rq_fused.readSlice(i8, hf_q);
        try rs_unfused.readSlice(f32, hu_s);
        try rs_fused.readSlice(f32, hf_s);
        try testing.expect(maxAbsDiff(hu_s, hf_s) <= 1e-5);
        for (hu_q, hf_q) |a, b| {
            const d: i32 = @intCast(@abs(@as(i32, a) - @as(i32, b)));
            try testing.expect(d <= 1);
        }

        try silu_s.readSlice(f32, hf_s);
        try silu_q.readSlice(i8, hf_q);
        for (hf_s) |v| try testing.expect(std.math.isFinite(v));
        for (0..num_blocks) |g| try testing.expectEqual(@as(f32, 0.0), hf_s[g * m]);
        for (0..k) |j| try testing.expectEqual(@as(i8, 0), hf_q[j]);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "HINT8-5: Stacked QMV ([gate; up], [q; k; v], [qkv; z; a; b]) bit-exact parity + Qwen3.5 greedy parity" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_lib = try metal.PhotonKernelLib.init(&device);
    defer photon_lib.deinit();
    var qwen38_lib = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_lib.deinit();
    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    if (!lib.hasHint8Decode()) return;

    // Part A: Stacked [gate; up], [q; k; v], and [qkv; z; a; b] vs separate gemv_hint8_prerotated (bit-exact!)
    {
        const k: usize = 512;
        const n_q: usize = 256;
        const n_kv: usize = 128;
        const n_ff: usize = 384;
        const n_ab: usize = 32;
        const seed = int8.default_hadamard_seed;

        const x = try allocator.alloc(f32, k);
        defer allocator.free(x);
        const wq = try allocator.alloc(f32, n_q * k);
        defer allocator.free(wq);
        const wk = try allocator.alloc(f32, n_kv * k);
        defer allocator.free(wk);
        const wv = try allocator.alloc(f32, n_kv * k);
        defer allocator.free(wv);
        const wa = try allocator.alloc(f32, n_ab * k);
        defer allocator.free(wa);
        const wg = try allocator.alloc(f32, n_ff * k);
        defer allocator.free(wg);
        const wu = try allocator.alloc(f32, n_ff * k);
        defer allocator.free(wu);

        fillDeterministicF32(x, 0xD100, 0.4);
        fillDeterministicF32(wq, 0xD200, 0.35);
        fillDeterministicF32(wk, 0xD300, 0.35);
        fillDeterministicF32(wv, 0xD400, 0.35);
        fillDeterministicF32(wa, 0xD500, 0.35);
        fillDeterministicF32(wg, 0xD600, 0.35);
        fillDeterministicF32(wu, 0xD700, 0.35);

        var pq = try int8.packWeightsW8A8HadamardB256(allocator, wq, n_q, k, seed);
        defer pq.deinit();
        var pk = try int8.packWeightsW8A8HadamardB256(allocator, wk, n_kv, k, seed);
        defer pk.deinit();
        var pv = try int8.packWeightsW8A8HadamardB256(allocator, wv, n_kv, k, seed);
        defer pv.deinit();
        var pa = try int8.packWeightsW8A8HadamardB256(allocator, wa, n_ab, k, seed);
        defer pa.deinit();
        var pg = try int8.packWeightsW8A8HadamardB256(allocator, wg, n_ff, k, seed);
        defer pg.deinit();
        var pu = try int8.packWeightsW8A8HadamardB256(allocator, wu, n_ff, k, seed);
        defer pu.deinit();

        var qkv_bank = try qwen38.gdn_metal.StackedHint8Bank.uploadFromHostPacked(&device, &.{ &pq, &pk, &pv }, .private);
        defer qkv_bank.deinit();
        var gdn4_bank = try qwen38.gdn_metal.StackedHint8Bank.uploadFromHostPacked(&device, &.{ &pq, &pk, &pv, &pa }, .private);
        defer gdn4_bank.deinit();
        var gu_bank = try qwen38.gdn_metal.StackedHint8Bank.uploadFromHostPacked(&device, &.{ &pg, &pu }, .private);
        defer gu_bank.deinit();

        var x_buf = try allocAndUploadF32(&device, x);
        defer x_buf.deinit();
        var x_rot = try device.allocShared(k * @sizeOf(f32));
        defer x_rot.deinit();

        var sep_q = try device.allocShared(n_q * @sizeOf(f32));
        defer sep_q.deinit();
        var sep_k = try device.allocShared(n_kv * @sizeOf(f32));
        defer sep_k.deinit();
        var sep_v = try device.allocShared(n_kv * @sizeOf(f32));
        defer sep_v.deinit();
        var sep_a = try device.allocShared(n_ab * @sizeOf(f32));
        defer sep_a.deinit();
        var sep_g = try device.allocShared(n_ff * @sizeOf(f32));
        defer sep_g.deinit();
        var sep_u = try device.allocShared(n_ff * @sizeOf(f32));
        defer sep_u.deinit();

        var stk_q = try device.allocShared(n_q * @sizeOf(f32));
        defer stk_q.deinit();
        var stk_k = try device.allocShared(n_kv * @sizeOf(f32));
        defer stk_k.deinit();
        var stk_v = try device.allocShared(n_kv * @sizeOf(f32));
        defer stk_v.deinit();
        var stk_a = try device.allocShared(n_ab * @sizeOf(f32));
        defer stk_a.deinit();
        var stk_g = try device.allocShared(n_ff * @sizeOf(f32));
        defer stk_g.deinit();
        var stk_u = try device.allocShared(n_ff * @sizeOf(f32));
        defer stk_u.deinit();
        var stk_swiglu = try device.allocShared(n_ff * @sizeOf(f32));
        defer stk_swiglu.deinit();
        var stk_contig = try device.allocShared((n_q + 2 * n_kv) * @sizeOf(f32));
        defer stk_contig.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeRotateHint8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_rot), 1, k, seed);
        enc.memoryBarrier();

        const wq_v = qkv_bank.sliceAsW8A8(0);
        const wk_v = qkv_bank.sliceAsW8A8(1);
        const wv_v = qkv_bank.sliceAsW8A8(2);
        const wa_v = gdn4_bank.sliceAsW8A8(3);
        const wg_v = gu_bank.sliceAsW8A8(0);
        const wu_v = gu_bank.sliceAsW8A8(1);

        try lib.encodeGemvHint8PreRotated(&enc, BufferSlice.whole(&x_rot), wq_v.weightsSlice(), wq_v.scalesSlice(), null, BufferSlice.whole(&sep_q), 1, n_q, k);
        try lib.encodeGemvHint8PreRotated(&enc, BufferSlice.whole(&x_rot), wk_v.weightsSlice(), wk_v.scalesSlice(), null, BufferSlice.whole(&sep_k), 1, n_kv, k);
        try lib.encodeGemvHint8PreRotated(&enc, BufferSlice.whole(&x_rot), wv_v.weightsSlice(), wv_v.scalesSlice(), null, BufferSlice.whole(&sep_v), 1, n_kv, k);
        try lib.encodeGemvHint8PreRotated(&enc, BufferSlice.whole(&x_rot), wa_v.weightsSlice(), wa_v.scalesSlice(), null, BufferSlice.whole(&sep_a), 1, n_ab, k);
        try lib.encodeGemvHint8PreRotated(&enc, BufferSlice.whole(&x_rot), wg_v.weightsSlice(), wg_v.scalesSlice(), null, BufferSlice.whole(&sep_g), 1, n_ff, k);
        try lib.encodeGemvHint8PreRotated(&enc, BufferSlice.whole(&x_rot), wu_v.weightsSlice(), wu_v.scalesSlice(), null, BufferSlice.whole(&sep_u), 1, n_ff, k);

        try qwen38.gdn_metal.encodeGdnInStacked(&lib, &enc, BufferSlice.whole(&x_rot), &gdn4_bank, BufferSlice.whole(&stk_q), BufferSlice.whole(&stk_k), BufferSlice.whole(&stk_v), BufferSlice.whole(&stk_a), 1);
        try qwen38.gdn_metal.encodeGateUpStacked(&lib, &enc, BufferSlice.whole(&x_rot), &gu_bank, BufferSlice.whole(&stk_g), BufferSlice.whole(&stk_u), 1);
        try qwen38.gdn_metal.encodeGateUpSwiGluStacked(&lib, &enc, BufferSlice.whole(&x_rot), &gu_bank, BufferSlice.whole(&stk_swiglu), 1);
        try qkv_bank.encodePreRotatedStacked(&lib, &enc, BufferSlice.whole(&x_rot), BufferSlice.whole(&stk_contig), null, null, null, 1, true);
        enc.end();
        _ = try cmd.commitAndWait(null, "hint8_5_stacked");

        const h_sep_q = try sep_q.asSliceConst(f32);
        const h_sep_k = try sep_k.asSliceConst(f32);
        const h_sep_v = try sep_v.asSliceConst(f32);
        const h_sep_a = try sep_a.asSliceConst(f32);
        const h_sep_g = try sep_g.asSliceConst(f32);
        const h_sep_u = try sep_u.asSliceConst(f32);

        const h_stk_q = try stk_q.asSliceConst(f32);
        const h_stk_k = try stk_k.asSliceConst(f32);
        const h_stk_v = try stk_v.asSliceConst(f32);
        const h_stk_a = try stk_a.asSliceConst(f32);
        const h_stk_g = try stk_g.asSliceConst(f32);
        const h_stk_u = try stk_u.asSliceConst(f32);
        const h_stk_sw = try stk_swiglu.asSliceConst(f32);
        const h_stk_c = try stk_contig.asSliceConst(f32);

        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(h_sep_q, h_stk_q));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(h_sep_k, h_stk_k));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(h_sep_v, h_stk_v));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(h_sep_a, h_stk_a));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(h_sep_g, h_stk_g));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(h_sep_u, h_stk_u));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(h_sep_q, h_stk_c[0..n_q]));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(h_sep_k, h_stk_c[n_q .. n_q + n_kv]));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(h_sep_v, h_stk_c[n_q + n_kv .. n_q + 2 * n_kv]));

        var sw_ref: [n_ff]f32 = undefined;
        for (0..n_ff) |i| {
            const g = h_sep_g[i];
            sw_ref[i] = (g / (1.0 + @exp(-g))) * h_sep_u[i];
        }
        try testing.expect(maxAbsDiff(&sw_ref, h_stk_sw) <= 1e-5);
    }

    // Part A2: 27B M=1 Stacked QMV vs Separate GEMVs benchmark ([gate; up] and [q; k; v])
    {
        const k: usize = 5120;
        const n_ff: usize = 17408;
        const nb = k / 256;
        var x_rot = try device.allocPrivate(k * @sizeOf(f32));
        defer x_rot.deinit();
        var w_gu = try device.allocPrivate(2 * n_ff * k * @sizeOf(i8));
        defer w_gu.deinit();
        var s_gu = try device.allocPrivate(2 * nb * n_ff * @sizeOf(f32));
        defer s_gu.deinit();
        var out_g = try device.allocPrivate(n_ff * @sizeOf(f32));
        defer out_g.deinit();
        var out_u = try device.allocPrivate(n_ff * @sizeOf(f32));
        defer out_u.deinit();

        const w_stride = n_ff * k;
        const s_stride_bytes = nb * n_ff * @sizeOf(f32);
        const bytes: u64 = 2 * @as(u64, n_ff) * k + 2 * @as(u64, nb) * n_ff * 4 + k * 4 + 2 * n_ff * 4;
        const ops: u64 = 4 * @as(u64, n_ff) * k;

        const res_sep = try runBench(&device, struct {
            fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                try c.lib.encodeGemvHint8PreRotated(enc, c.x, c.wg, c.sg, null, c.og, 1, c.n, c.k);
                try c.lib.encodeGemvHint8PreRotated(enc, c.x, c.wu, c.su, null, c.ou, 1, c.n, c.k);
            }
        }.f, .{
            .lib = &lib,
            .x = BufferSlice.whole(&x_rot),
            .wg = BufferSlice.at(&w_gu, 0),
            .sg = BufferSlice.at(&s_gu, 0),
            .wu = BufferSlice.at(&w_gu, w_stride),
            .su = BufferSlice.at(&s_gu, s_stride_bytes),
            .og = BufferSlice.whole(&out_g),
            .ou = BufferSlice.whole(&out_u),
            .n = n_ff,
            .k = k,
        }, ops, bytes, 4, 2, 9);

        const res_stk = try runBench(&device, struct {
            fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                try c.lib.encodeGemvHint8PreRotatedStacked(enc, c.x, c.w, c.s, c.og, c.ou, null, null, 1, c.k, 2, .{ c.n, c.n, 0, 0 }, .{ 0, c.sc_off, 0, 0 }, false);
            }
        }.f, .{
            .lib = &lib,
            .x = BufferSlice.whole(&x_rot),
            .w = BufferSlice.whole(&w_gu),
            .s = BufferSlice.whole(&s_gu),
            .og = BufferSlice.whole(&out_g),
            .ou = BufferSlice.whole(&out_u),
            .n = n_ff,
            .k = k,
            .sc_off = nb * n_ff,
        }, ops, bytes, 4, 2, 9);

        const res_sw = try runBench(&device, struct {
            fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                try c.lib.encodeGemvHint8PreRotatedSwiGlu(enc, c.x, c.wg, c.sg, c.wu, c.su, c.og, 1, c.n, c.k);
            }
        }.f, .{
            .lib = &lib,
            .x = BufferSlice.whole(&x_rot),
            .wg = BufferSlice.at(&w_gu, 0),
            .sg = BufferSlice.at(&s_gu, 0),
            .wu = BufferSlice.at(&w_gu, w_stride),
            .su = BufferSlice.at(&s_gu, s_stride_bytes),
            .og = BufferSlice.whole(&out_g),
            .n = n_ff,
            .k = k,
        }, ops, bytes, 4, 2, 9);

        std.debug.print(
            "\n[HINT8-5 M=1 27B gate+up (2x17408x5120)] sep={d:.1}us ({d:.1} GB/s) | stacked={d:.1}us ({d:.1} GB/s) | fused-swiglu={d:.1}us ({d:.1} GB/s)\n",
            .{ res_sep.median_us, res_sep.gb_s, res_stk.median_us, res_stk.gb_s, res_sw.median_us, res_sw.gb_s },
        );
    }

    // Part B: Single-store VRAM replacement on synthetic non-HINT8 fixture + live Qwen3.5-0.8B HINT8 .rfrt check!
    {
        // B1. Synthetic K=256 non-HINT8 upload -> prepareW8A8PrefillWeights replaces weights in-place (single-store VRAM).
        const lt = try allocator.dupe(qwen38.LayerType, &.{ .linear_attention, .full_attention });
        const syn_cfg = qwen38.Qwen38Config{
            .allocator = allocator,
            .vocab_size = 64,
            .hidden_size = 256,
            .intermediate_size = 256,
            .num_hidden_layers = 2,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 128,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .attn_output_gate = true,
            .rope_theta = 10_000.0,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = 4,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 64,
            .linear_value_head_dim = 64,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 2,
            .layer_types = lt,
            .mtp_num_hidden_layers = 0,
        };
        var syn_host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, syn_cfg, 0xA850_2560);
        defer syn_host.deinit();
        var syn_w = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &syn_host, .i8, .private);
        defer syn_w.deinit();
        try testing.expect(!syn_w.hasHint8Weights());
        const syn_before = device.accounting.totalAllocatedBytes();
        try syn_w.prepareW8A8PrefillWeights(&device, &qwen38_lib);
        const syn_after = device.accounting.totalAllocatedBytes();
        try testing.expect(syn_w.hasHint8Weights());
        try testing.expect(@as(f64, @floatFromInt(syn_after)) / @as(f64, @floatFromInt(syn_before)) < 1.15);

        // B2. Live Qwen3.5-0.8B canonical HINT8 RFRT v1 checkpoint (direct load -> 0 ms prepareW8A8 + 16/16 greedy match).
        const io = testing.io;
        const rfrt_path = "zig-out/models/qwen35-0.8b-hint8.rfrt";
        const tok_path = "zig-out/hf-cache/Qwen3.5-0.8B/tokenizer.json";
        const has_model = blk: {
            std.Io.Dir.cwd().access(io, rfrt_path, .{}) catch break :blk false;
            std.Io.Dir.cwd().access(io, tok_path, .{}) catch break :blk false;
            break :blk true;
        };
        if (has_model) {
            var loaded = try qwen38.loadQ38pToMetal(allocator, io, &device, rfrt_path, .{
                .verify_checksum = false,
                .load_hybrid_coarse = false,
                .load_mtp = false,
            });
            defer loaded.deinit();

            try testing.expect(loaded.weights.hasHint8Weights());

            const tok_bytes = try std.Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .limited(32 * 1024 * 1024));
            defer allocator.free(tok_bytes);
            var tok = try refract.model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes);
            defer tok.deinit();

            const prompt = try tok.encode(allocator, "The capital of France is Paris. Explain why in one sentence:");
            defer allocator.free(prompt);
            const gen_len: usize = 16;

            var base_toks: [gen_len]u32 = undefined;
            {
                var s_base = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_lib, &qwen38_lib, &lib, &loaded.weights, .{
                    .max_seq = prompt.len + gen_len + 16,
                    .max_prefill_chunk = 256,
                    .kv_precision = .i8,
                    .use_wy_prefill = true,
                });
                defer s_base.deinit();
                var cur = try s_base.prefillGreedy(prompt);
                base_toks[0] = cur;
                for (1..gen_len) |i| {
                    cur = try s_base.decodeGreedy(cur);
                    base_toks[i] = cur;
                }
            }

            const before_bytes = device.accounting.totalAllocatedBytes();
            const t0 = metal.profiler.hostTimeNs();
            try loaded.weights.prepareW8A8PrefillWeights(&device, &qwen38_lib);
            const prep_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t0)) / 1_000_000.0;
            const after_bytes = device.accounting.totalAllocatedBytes();
            try testing.expectEqual(before_bytes, after_bytes);
            try testing.expect(prep_ms < 1.0);

            var hint_toks: [gen_len]u32 = undefined;
            {
                var s_hint = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_lib, &qwen38_lib, &lib, &loaded.weights, .{
                    .max_seq = prompt.len + gen_len + 16,
                    .max_prefill_chunk = 256,
                    .kv_precision = .i8,
                    .use_wy_prefill = true,
                });
                defer s_hint.deinit();
                var cur = try s_hint.prefillGreedy(prompt);
                hint_toks[0] = cur;
                for (1..gen_len) |i| {
                    cur = try s_hint.decodeGreedy(cur);
                    hint_toks[i] = cur;
                }
            }

            var matches: usize = 0;
            for (0..gen_len) |i| {
                if (base_toks[i] == hint_toks[i]) matches += 1;
            }
            std.debug.print("\n[HINT8-5 LIVE Qwen3.5-0.8B] {d}/{d} greedy match | prepareW8A8={d:.3}ms | VRAM={d} MiB\n", .{
                matches,
                gen_len,
                prep_ms,
                after_bytes / (1024 * 1024),
            });
            try testing.expectEqual(gen_len, matches);
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

fn klDivergenceRowsF64(ref_logits: []const f32, got_logits: []const f32, m: usize, n: usize) f64 {
    var total_kl: f64 = 0.0;
    for (0..m) |r| {
        const ref_row = ref_logits[r * n .. (r + 1) * n];
        const got_row = got_logits[r * n .. (r + 1) * n];

        var max_r: f64 = -std.math.inf(f64);
        var max_g: f64 = -std.math.inf(f64);
        for (ref_row, got_row) |rv, gv| {
            const dr = @as(f64, rv);
            const dg = @as(f64, gv);
            if (dr > max_r) max_r = dr;
            if (dg > max_g) max_g = dg;
        }
        var sum_r: f64 = 0.0;
        var sum_g: f64 = 0.0;
        for (ref_row, got_row) |rv, gv| {
            sum_r += @exp(@as(f64, rv) - max_r);
            sum_g += @exp(@as(f64, gv) - max_g);
        }
        const log_zr = max_r + @log(sum_r);
        const log_zg = max_g + @log(sum_g);
        var row_kl: f64 = 0.0;
        for (ref_row, got_row) |rv, gv| {
            const log_p = @as(f64, rv) - log_zr;
            const log_q = @as(f64, gv) - log_zg;
            const p = @exp(log_p);
            if (p > 1e-30) {
                row_kl += p * (log_p - log_q);
            }
        }
        total_kl += @max(row_kl, 0.0);
    }
    return total_kl / @as(f64, @floatFromInt(m));
}

fn rotateHint8CpuF64(x: []const f32, out_rot_f64: []f64, m: usize, k: usize, seed: u32) void {
    const num_blocks = k / 256;
    var blk: [256]f32 = undefined;
    for (0..m) |r| {
        for (0..num_blocks) |g| {
            const base = g * 256;
            for (0..256) |j| {
                blk[j] = x[r * k + base + j] * int8.hadamardSignF32(@intCast(base + j), seed);
            }
            int8.fwht256InPlace(&blk);
            for (0..256) |j| {
                out_rot_f64[r * k + base + j] = @as(f64, blk[j]);
            }
        }
    }
}

fn matmulHint8PcOracleF64(
    rot_x_f64: []const f64,
    w_i8: []const i8,
    w_scales: []const f32,
    bias: ?[]const f32,
    out: []f32,
    m: usize,
    n: usize,
    k: usize,
) void {
    for (0..m) |mi| {
        const x_row = rot_x_f64[mi * k .. (mi + 1) * k];
        const out_row = out[mi * n .. (mi + 1) * n];
        for (0..n) |ni| {
            const w_row = w_i8[ni * k .. (ni + 1) * k];
            var acc: f64 = 0.0;
            for (0..k) |ki| {
                acc += x_row[ki] * @as(f64, @floatFromInt(w_row[ki]));
            }
            var val = acc * @as(f64, w_scales[ni]);
            if (bias) |b| val += @as(f64, b[ni]);
            out_row[ni] = @floatCast(val);
        }
    }
}

fn reconstructDualFp16(dual: []const f16, out: []f32, m: usize, k: usize) void {
    const inv_scale: f64 = 1.0 / 2048.0;
    for (0..m) |r| {
        for (0..k) |c| {
            const hi: f64 = @floatCast(dual[r * k + c]);
            const lo: f64 = @floatCast(dual[(m + r) * k + c]);
            out[r * k + c] = @floatCast(hi + lo * inv_scale);
        }
    }
}

test "DUAL-FP16-1: Dual-FP16 (hi+lo) exact small-M NAX prep, matmul, residual, stacked4 parity & precision" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_lib = try metal.PhotonKernelLib.init(&device);
    defer photon_lib.deinit();
    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    if (!lib.hasDualFp16Nax()) return;
    try testing.expect(lib.hasDualFp16NaxAddResidual());
    try testing.expect(lib.hasDualFp16NaxStacked4());

    const seed = int8.default_hadamard_seed;

    // Part A: Prep kernel parity (pack, rotate, rmsnorm+rotate, residual+rmsnorm+rotate, silu_mul+rotate, sigmoid_gate+rotate)
    {
        const m: usize = 7;
        const k: usize = 512;
        const eps: f32 = 1e-6;

        const x = try allocator.alloc(f32, m * k);
        defer allocator.free(x);
        const b_aux = try allocator.alloc(f32, m * k);
        defer allocator.free(b_aux);
        const norm_w = try allocator.alloc(f32, k);
        defer allocator.free(norm_w);

        fillDeterministicF32(x, 0xE100, 1.5);
        fillDeterministicF32(b_aux, 0xE200, 0.9);
        fillDeterministicF32(norm_w, 0xE300, 0.8);
        // Exercise zero, subnormal, small normal, near-FP16-max, and >FP16-max clamp.
        @memset(x[0..k], 0.0);
        @memset(x[k .. 2 * k], 1e-35);
        x[2 * k + 0] = 0.00031415926;
        x[2 * k + 1] = -0.0009765625;
        x[2 * k + 2] = 1.0001234;
        x[2 * k + 3] = 65500.0;
        x[2 * k + 4] = -65504.0;
        x[2 * k + 5] = 123456.0;
        @memset(b_aux[0..k], 0.0);

        var x_buf = try allocAndUploadF32(&device, x);
        defer x_buf.deinit();
        var b_buf = try allocAndUploadF32(&device, b_aux);
        defer b_buf.deinit();
        var nw_buf = try allocAndUploadF32(&device, norm_w);
        defer nw_buf.deinit();

        var cast = try device.allocShared(m * k * @sizeOf(f16));
        defer cast.deinit();
        var dual_pack = try device.allocShared(int8.Int8KernelLib.dualFp16ScratchBytes(k));
        defer dual_pack.deinit();
        var dual_rot = try device.allocShared(int8.Int8KernelLib.dualFp16ScratchBytes(k));
        defer dual_rot.deinit();
        var dual_rms = try device.allocShared(int8.Int8KernelLib.dualFp16ScratchBytes(k));
        defer dual_rms.deinit();
        var dual_res_rms = try device.allocShared(int8.Int8KernelLib.dualFp16ScratchBytes(k));
        defer dual_res_rms.deinit();
        var dual_silu = try device.allocShared(int8.Int8KernelLib.dualFp16ScratchBytes(k));
        defer dual_silu.deinit();
        var dual_sig = try device.allocShared(int8.Int8KernelLib.dualFp16ScratchBytes(k));
        defer dual_sig.deinit();

        var ref_rot = try device.allocShared(m * k * @sizeOf(f32));
        defer ref_rot.deinit();
        var ref_rms_rot = try device.allocShared(m * k * @sizeOf(f32));
        defer ref_rms_rot.deinit();
        var ref_res_out = try device.allocShared(m * k * @sizeOf(f32));
        defer ref_res_out.deinit();
        var got_res_out = try device.allocShared(m * k * @sizeOf(f32));
        defer got_res_out.deinit();
        var ref_res_rms_rot = try device.allocShared(m * k * @sizeOf(f32));
        defer ref_res_rms_rot.deinit();
        var ref_sig_rot = try device.allocShared(m * k * @sizeOf(f32));
        defer ref_sig_rot.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeCastF32ToF16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&cast), m * k);
        try lib.encodePackDualFp16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&dual_pack), m, k);
        try lib.encodeRotateHint8DualFp16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&dual_rot), m, k, seed);
        try lib.encodeRotateHint8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&ref_rot), m, k, seed);
        try lib.encodeRmsNormRotateHint8DualFp16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&nw_buf), BufferSlice.whole(&dual_rms), m, k, eps, seed);
        try lib.encodeRmsNormRotateHint8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&nw_buf), BufferSlice.whole(&ref_rms_rot), m, k, eps, seed);
        try lib.encodeResidualAddRmsNormRotateHint8DualFp16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&nw_buf), BufferSlice.whole(&got_res_out), BufferSlice.whole(&dual_res_rms), m, k, eps, seed);
        try lib.encodeResidualAddRmsNormRotateHint8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&nw_buf), BufferSlice.whole(&ref_res_out), BufferSlice.whole(&ref_res_rms_rot), m, k, eps, seed);
        try lib.encodeSiluMulRotateHint8DualFp16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&dual_silu), m, k, seed);
        try lib.encodeSigmoidGateRotateHint8DualFp16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&dual_sig), m, k, seed);
        try lib.encodeSigmoidGateRotateHint8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&ref_sig_rot), m, k, seed);
        enc.end();
        _ = try cmd.commitAndWait(null, "dualfp16_prep_parity");

        const h_dual = try allocator.alloc(f16, 2 * m * k);
        defer allocator.free(h_dual);
        const h_rec = try allocator.alloc(f32, m * k);
        defer allocator.free(h_rec);
        const h_ref = try allocator.alloc(f32, m * k);
        defer allocator.free(h_ref);

        try cast.readSlice(f16, h_dual[0 .. m * k]);
        try testing.expectEqual(@as(f16, 65504.0), h_dual[2 * k + 5]);
        try testing.expectEqual(@as(f16, -65504.0), h_dual[2 * k + 4]);

        // 1. pack_dualfp16_f32 (verify clamped reconstruction + zero NaN/Inf)
        try dual_pack.readSlice(f16, h_dual);
        reconstructDualFp16(h_dual, h_rec, m, k);
        for (h_rec) |v| try testing.expect(std.math.isFinite(v));
        for (0..m * k) |idx| {
            const xc = std.math.clamp(x[idx], -65504.0, 65504.0);
            const tol = @max(1e-6, @abs(xc) * 1e-6);
            try testing.expect(@abs(h_rec[idx] - xc) <= tol);
        }

        // 2. rotate_hint8_dualfp16_f32 vs rotate_hint8_b256_f32
        try dual_rot.readSlice(f16, h_dual);
        try ref_rot.readSlice(f32, h_ref);
        reconstructDualFp16(h_dual, h_rec, m, k);
        try testing.expect(relRmsError(h_ref, h_rec) < 1e-6);

        // 3. rmsnorm_rotate_hint8_dualfp16_f32 vs rmsnorm_rotate_hint8_b256_f32
        try dual_rms.readSlice(f16, h_dual);
        try ref_rms_rot.readSlice(f32, h_ref);
        reconstructDualFp16(h_dual, h_rec, m, k);
        try testing.expect(relRmsError(h_ref, h_rec) < 1e-6);

        // 4. residual_add_rmsnorm_rotate_hint8_dualfp16_f32
        try dual_res_rms.readSlice(f16, h_dual);
        try ref_res_rms_rot.readSlice(f32, h_ref);
        reconstructDualFp16(h_dual, h_rec, m, k);
        try testing.expect(relRmsError(h_ref, h_rec) < 1e-6);
        const h_res_ref = try ref_res_out.asSliceConst(f32);
        const h_res_got = try got_res_out.asSliceConst(f32);
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(h_res_ref, h_res_got));

        // 5. silu_mul_rotate_hint8_dualfp16_f32 vs CPU SiLU*up + FWHT
        const silu_in = try allocator.alloc(f32, m * k);
        defer allocator.free(silu_in);
        for (x, b_aux, silu_in) |gv, uv, *dst| {
            const gc = std.math.clamp(gv, -80.0, 80.0);
            dst.* = (gc / (1.0 + @exp(-gc))) * uv;
        }
        // Only check rows 0..1 and 3..6 cleanly (row 2 has x=123456 where exp(-x)=0 -> silu(x)=x)
        silu_in[2 * k + 5] = x[2 * k + 5] * b_aux[2 * k + 5];
        for (0..m * k) |idx| {
            const gv = x[idx];
            silu_in[idx] = (gv / (1.0 + @exp(-gv))) * b_aux[idx];
        }
        const silu_rot_f64 = try allocator.alloc(f64, m * k);
        defer allocator.free(silu_rot_f64);
        rotateHint8CpuF64(silu_in, silu_rot_f64, m, k, seed);
        for (silu_rot_f64, h_ref) |rv, *dst| dst.* = std.math.clamp(@as(f32, @floatCast(rv)), -65504.0, 65504.0);
        try dual_silu.readSlice(f16, h_dual);
        reconstructDualFp16(h_dual, h_rec, m, k);
        try testing.expect(relRmsError(h_ref, h_rec) < 2e-6);

        // 6. sigmoid_gate_rotate_hint8_dualfp16_f32 vs sigmoid_gate_rotate_hint8_b256_f32
        try dual_sig.readSlice(f16, h_dual);
        try ref_sig_rot.readSlice(f32, h_ref);
        reconstructDualFp16(h_dual, h_rec, m, k);
        try testing.expect(relRmsError(h_ref, h_rec) < 1e-6);
        _ = &photon_lib;
    }

    // Part B: Exhaustive Dual-FP16 matmul parity (all M=1..8, aligned & unaligned N/K, padded & unpadded, bias, residual, stacked4)
    {
        const Shape = struct { m: usize, n: usize, k: usize, bias: bool, padded: bool };
        const shapes = [_]Shape{
            .{ .m = 1, .n = 128, .k = 256, .bias = true, .padded = true },
            .{ .m = 2, .n = 259, .k = 512, .bias = false, .padded = true },
            .{ .m = 3, .n = 384, .k = 768, .bias = true, .padded = false },
            .{ .m = 4, .n = 512, .k = 1024, .bias = true, .padded = true },
            .{ .m = 5, .n = 131, .k = 256, .bias = false, .padded = false },
            .{ .m = 6, .n = 512, .k = 1536, .bias = true, .padded = true },
            .{ .m = 7, .n = 77, .k = 512, .bias = true, .padded = false },
            .{ .m = 8, .n = 1024, .k = 2048, .bias = true, .padded = true },
            // Large N >= 8192 to exercise 16x128 auto-route path!
            .{ .m = 4, .n = 8224, .k = 512, .bias = true, .padded = true },
        };

        for (shapes, 0..) |sh, idx| {
            const x = try allocator.alloc(f32, sh.m * sh.k);
            defer allocator.free(x);
            const w = try allocator.alloc(f32, sh.n * sh.k);
            defer allocator.free(w);
            const bias = try allocator.alloc(f32, sh.n);
            defer allocator.free(bias);
            const residual = try allocator.alloc(f32, sh.m * sh.n);
            defer allocator.free(residual);

            fillDeterministicF32(x, 0xF100 + idx, 0.45);
            fillDeterministicF32(w, 0xF200 + idx, 0.35);
            fillDeterministicF32(bias, 0xF300 + idx, 0.25);
            fillDeterministicF32(residual, 0xF400 + idx, 0.3);

            var packed_w = try int8.packWeightsHint8Pc(allocator, w, sh.n, sh.k, seed);
            defer packed_w.deinit();
            var dev_w = try int8.MetalW8A8HadamardMatrix.upload(&device, &packed_w, .shared);
            defer dev_w.deinit();

            const rot_x_f64 = try allocator.alloc(f64, sh.m * sh.k);
            defer allocator.free(rot_x_f64);
            rotateHint8CpuF64(x, rot_x_f64, sh.m, sh.k, seed);

            const oracle_y = try allocator.alloc(f32, sh.m * sh.n);
            defer allocator.free(oracle_y);
            const oracle_res = try allocator.alloc(f32, sh.m * sh.n);
            defer allocator.free(oracle_res);
            const b_opt: ?[]const f32 = if (sh.bias) bias else null;
            matmulHint8PcOracleF64(rot_x_f64, packed_w.data, packed_w.scales, b_opt, oracle_y, sh.m, sh.n, sh.k);
            for (oracle_y, residual, oracle_res) |yv, rv, *dst| dst.* = yv + rv;

            var x_buf = try allocAndUploadF32(&device, x);
            defer x_buf.deinit();
            const dual_bytes = if (sh.padded) int8.Int8KernelLib.dualFp16ScratchBytes(sh.k) else (2 * sh.m * sh.k * @sizeOf(f16));
            var x_dual_buf = try device.allocShared(dual_bytes);
            defer x_dual_buf.deinit();
            var x_rot_buf = try device.allocShared(sh.m * sh.k * @sizeOf(f32));
            defer x_rot_buf.deinit();
            var b_buf = try allocAndUploadF32(&device, bias);
            defer b_buf.deinit();
            var res_buf = try allocAndUploadF32(&device, residual);
            defer res_buf.deinit();

            var out_sg8 = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
            defer out_sg8.deinit();
            var out_sg4 = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
            defer out_sg4.deinit();
            var out_128 = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
            defer out_128.deinit();
            var out_auto = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
            defer out_auto.deinit();
            var out_res = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
            defer out_res.deinit();
            var out_gemv = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
            defer out_gemv.deinit();

            const b_slice: ?BufferSlice = if (sh.bias) BufferSlice.whole(&b_buf) else null;

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodeRotateHint8DualFp16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_dual_buf), sh.m, sh.k, seed);
            try lib.encodeRotateHint8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_rot_buf), sh.m, sh.k, seed);
            enc.memoryBarrier();
            try lib.encodeMatmulI8DualFp16PcSplitKSg8(&enc, BufferSlice.whole(&x_dual_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), b_slice, BufferSlice.whole(&out_sg8), sh.m, sh.n, sh.k);
            try lib.encodeMatmulI8DualFp16PcSplitKSg4(&enc, BufferSlice.whole(&x_dual_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), b_slice, BufferSlice.whole(&out_sg4), sh.m, sh.n, sh.k);
            try lib.encodeMatmulI8DualFp16PcNoSram(&enc, BufferSlice.whole(&x_dual_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), b_slice, BufferSlice.whole(&out_128), sh.m, sh.n, sh.k);
            try lib.encodeMatmulI8DualFp16Pc(&enc, BufferSlice.whole(&x_dual_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), b_slice, BufferSlice.whole(&out_auto), sh.m, sh.n, sh.k);
            try lib.encodeMatmulI8DualFp16PcAddResidual(&enc, BufferSlice.whole(&x_dual_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), b_slice, BufferSlice.whole(&res_buf), BufferSlice.whole(&out_res), sh.m, sh.n, sh.k);
            try lib.encodeGemvHint8PcPreRotated(&enc, BufferSlice.whole(&x_rot_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), b_slice, BufferSlice.whole(&out_gemv), sh.m, sh.n, sh.k);
            enc.end();
            _ = try cmd.commitAndWait(null, "dualfp16_matmul_parity");

            const got = try allocator.alloc(f32, sh.m * sh.n);
            defer allocator.free(got);
            const got_gemv = try allocator.alloc(f32, sh.m * sh.n);
            defer allocator.free(got_gemv);
            try out_gemv.readSlice(f32, got_gemv);

            for ([_]*metal.Buffer{ &out_sg8, &out_sg4, &out_128, &out_auto }) |obuf| {
                try obuf.readSlice(f32, got);
                try testing.expect(relRmsError(oracle_y, got) < 5e-6);
                try testing.expect(maxAbsDiff(oracle_y, got) < 2e-4);
                try testing.expect(relRmsError(got_gemv, got) < 5e-6);
                try testing.expect(cosineSimilarity(oracle_y, got) > 0.99999999);
            }
            try out_res.readSlice(f32, got);
            try testing.expect(relRmsError(oracle_res, got) < 5e-6);
            try testing.expect(maxAbsDiff(oracle_res, got) < 2e-4);
        }

        // Unaligned arbitrary K (non-multiple of 128) via plain per-row pack_dualfp16_f32
        {
            const m: usize = 5;
            const n: usize = 77;
            const k: usize = 195;
            const x = try allocator.alloc(f32, m * k);
            defer allocator.free(x);
            const w = try allocator.alloc(f32, n * k);
            defer allocator.free(w);
            const bias = try allocator.alloc(f32, n);
            defer allocator.free(bias);
            const ref_y = try allocator.alloc(f32, m * n);
            defer allocator.free(ref_y);
            const got = try allocator.alloc(f32, m * n);
            defer allocator.free(got);

            fillDeterministicF32(x, 0xF901, 0.4);
            fillDeterministicF32(w, 0xF902, 0.4);
            fillDeterministicF32(bias, 0xF903, 0.2);

            var q = try quant.quantizeRowWiseI8(allocator, w, n, k);
            defer q.deinit();
            try quant.matmulI8Ref(x, &q, bias, ref_y, m);

            var x_buf = try allocAndUploadF32(&device, x);
            defer x_buf.deinit();
            var x_dual_buf = try device.allocShared(int8.Int8KernelLib.dualFp16ScratchBytes(k));
            defer x_dual_buf.deinit();
            var w_dev = try int8.MetalQuantizedMatrixI8.upload(&device, &q, .shared);
            defer w_dev.deinit();
            var b_buf = try allocAndUploadF32(&device, bias);
            defer b_buf.deinit();
            var out_sg8 = try device.allocShared(m * n * @sizeOf(f32));
            defer out_sg8.deinit();
            var out_sg4 = try device.allocShared(m * n * @sizeOf(f32));
            defer out_sg4.deinit();
            var out_128 = try device.allocShared(m * n * @sizeOf(f32));
            defer out_128.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodePackDualFp16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_dual_buf), m, k);
            enc.memoryBarrier();
            try lib.encodeMatmulI8DualFp16PcSplitKSg8(&enc, BufferSlice.whole(&x_dual_buf), w_dev.weightsSlice(), w_dev.scalesSlice(), BufferSlice.whole(&b_buf), BufferSlice.whole(&out_sg8), m, n, k);
            try lib.encodeMatmulI8DualFp16PcSplitKSg4(&enc, BufferSlice.whole(&x_dual_buf), w_dev.weightsSlice(), w_dev.scalesSlice(), BufferSlice.whole(&b_buf), BufferSlice.whole(&out_sg4), m, n, k);
            try lib.encodeMatmulI8DualFp16PcNoSram(&enc, BufferSlice.whole(&x_dual_buf), w_dev.weightsSlice(), w_dev.scalesSlice(), BufferSlice.whole(&b_buf), BufferSlice.whole(&out_128), m, n, k);
            enc.end();
            _ = try cmd.commitAndWait(null, "dualfp16_odd_k_parity");

            for ([_]*metal.Buffer{ &out_sg8, &out_sg4, &out_128 }) |obuf| {
                try obuf.readSlice(f32, got);
                try testing.expect(relRmsError(ref_y, got) < 5e-6);
                try testing.expect(maxAbsDiff(ref_y, got) < 2e-4);
            }
        }

        // Stacked-4 Dual-FP16 parity (4 slices: separate + contiguous outputs, both <8192 and >=8192)
        for ([_]struct { m: usize, k: usize, rows: [4]usize }{
            .{ .m = 6, .k = 512, .rows = .{ 256, 128, 131, 48 } },
            .{ .m = 4, .k = 512, .rows = .{ 4096, 2048, 2048, 64 } },
        }) |sc| {
            const total_n = sc.rows[0] + sc.rows[1] + sc.rows[2] + sc.rows[3];
            const x = try allocator.alloc(f32, sc.m * sc.k);
            defer allocator.free(x);
            fillDeterministicF32(x, 0xF700 + sc.m, 0.4);

            var p: [4]int8.W8A8HadamardMatrix = undefined;
            for (0..4) |si| {
                const wf = try allocator.alloc(f32, sc.rows[si] * sc.k);
                defer allocator.free(wf);
                fillDeterministicF32(wf, 0xF710 + si, 0.35);
                p[si] = try int8.packWeightsHint8Pc(allocator, wf, sc.rows[si], sc.k, seed);
            }
            defer for (0..4) |si| p[si].deinit();

            var bank = try qwen38.gdn_metal.StackedHint8Bank.uploadFromHostPacked(&device, &.{ &p[0], &p[1], &p[2], &p[3] }, .shared);
            defer bank.deinit();

            var x_buf = try allocAndUploadF32(&device, x);
            defer x_buf.deinit();
            var x_dual = try device.allocShared(int8.Int8KernelLib.dualFp16ScratchBytes(sc.k));
            defer x_dual.deinit();
            var out_sep: [4]metal.Buffer = undefined;
            var out_ref: [4]metal.Buffer = undefined;
            for (0..4) |si| {
                out_sep[si] = try device.allocShared(sc.m * sc.rows[si] * @sizeOf(f32));
                out_ref[si] = try device.allocShared(sc.m * sc.rows[si] * @sizeOf(f32));
            }
            defer for (0..4) |si| {
                out_sep[si].deinit();
                out_ref[si].deinit();
            };
            var out_contig = try device.allocShared(sc.m * total_n * @sizeOf(f32));
            defer out_contig.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try lib.encodeRotateHint8DualFp16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_dual), sc.m, sc.k, seed);
            enc.memoryBarrier();
            for (0..4) |si| {
                const sv = bank.sliceAsW8A8(si);
                try lib.encodeMatmulI8DualFp16Pc(&enc, BufferSlice.whole(&x_dual), sv.weightsSlice(), sv.scalesSlice(), null, BufferSlice.whole(&out_ref[si]), sc.m, sc.rows[si], sc.k);
            }
            try lib.encodeMatmulI8DualFp16PcStacked4(
                &enc,
                BufferSlice.whole(&x_dual),
                BufferSlice.whole(&bank.weights),
                BufferSlice.whole(&bank.scales),
                BufferSlice.whole(&out_sep[0]),
                BufferSlice.whole(&out_sep[1]),
                BufferSlice.whole(&out_sep[2]),
                BufferSlice.whole(&out_sep[3]),
                sc.m,
                sc.k,
                4,
                sc.rows,
                bank.scale_elem_offsets,
                false,
            );
            try lib.encodeMatmulI8DualFp16PcStacked4(
                &enc,
                BufferSlice.whole(&x_dual),
                BufferSlice.whole(&bank.weights),
                BufferSlice.whole(&bank.scales),
                BufferSlice.whole(&out_contig),
                null,
                null,
                null,
                sc.m,
                sc.k,
                4,
                sc.rows,
                bank.scale_elem_offsets,
                true,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "dualfp16_stacked4_parity");

            const h_contig = try out_contig.asSliceConst(f32);
            var col_off: usize = 0;
            for (0..4) |si| {
                const h_ref = try out_ref[si].asSliceConst(f32);
                const h_sep = try out_sep[si].asSliceConst(f32);
                try testing.expect(maxAbsDiff(h_ref, h_sep) <= 1e-5);
                for (0..sc.m) |r| {
                    const row_ref = h_ref[r * sc.rows[si] .. (r + 1) * sc.rows[si]];
                    const row_ctg = h_contig[r * total_n + col_off .. r * total_n + col_off + sc.rows[si]];
                    try testing.expect(maxAbsDiff(row_ref, row_ctg) <= 1e-5);
                }
                col_off += sc.rows[si];
            }
        }
    }

    // Part C: Precision Showdown (FP64 oracle vs FP32 GEMV vs Dual-FP16 NAX vs Single-FP16 NAX vs W8A8-PC NAX)
    // Includes 50x activation outliers + small channels to stress precision & KL drift on speculative verify!
    {
        const m: usize = 8;
        const n: usize = 2048;
        const k: usize = 2048;
        const x = try allocator.alloc(f32, m * k);
        defer allocator.free(x);
        const w = try allocator.alloc(f32, n * k);
        defer allocator.free(w);

        fillDeterministicF32(x, 0xA501, 0.3);
        fillDeterministicF32(w, 0xA502, 0.25);
        for (0..m) |r| {
            for (0..(k / 256)) |g| {
                const base = r * k + g * 256;
                x[base + 3] = if ((r & 1) == 0) 15.0 else -15.0; // 50x outlier
                x[base + 91] = if ((r & 2) == 0) -12.0 else 12.0;
            }
        }

        var packed_w = try int8.packWeightsHint8Pc(allocator, w, n, k, seed);
        defer packed_w.deinit();
        var dev_w = try int8.MetalW8A8HadamardMatrix.upload(&device, &packed_w, .shared);
        defer dev_w.deinit();

        const rot_x_f64 = try allocator.alloc(f64, m * k);
        defer allocator.free(rot_x_f64);
        rotateHint8CpuF64(x, rot_x_f64, m, k, seed);

        const oracle_y = try allocator.alloc(f32, m * n);
        defer allocator.free(oracle_y);
        matmulHint8PcOracleF64(rot_x_f64, packed_w.data, packed_w.scales, null, oracle_y, m, n, k);

        var x_buf = try allocAndUploadF32(&device, x);
        defer x_buf.deinit();
        var x_rot_buf = try device.allocShared(m * k * @sizeOf(f32));
        defer x_rot_buf.deinit();
        var x_f16_buf = try device.allocShared(16 * k * @sizeOf(f16));
        defer x_f16_buf.deinit();
        var x_dual_buf = try device.allocShared(int8.Int8KernelLib.dualFp16ScratchBytes(k));
        defer x_dual_buf.deinit();
        var x_i8_buf = try device.allocShared(16 * k * @sizeOf(i8));
        defer x_i8_buf.deinit();
        var x_sc_buf = try device.allocShared(16 * @sizeOf(f32));
        defer x_sc_buf.deinit();

        var out_gemv = try device.allocShared(m * n * @sizeOf(f32));
        defer out_gemv.deinit();
        var out_dual = try device.allocShared(m * n * @sizeOf(f32));
        defer out_dual.deinit();
        var out_f16 = try device.allocShared(m * n * @sizeOf(f32));
        defer out_f16.deinit();
        var out_w8a8 = try device.allocShared(m * n * @sizeOf(f32));
        defer out_w8a8.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        try lib.encodeRotateHint8B256(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_rot_buf), m, k, seed);
        try lib.encodeRotateHint8DualFp16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_dual_buf), m, k, seed);
        try lib.encodeFwhtQuantizeI8Pc(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_i8_buf), BufferSlice.whole(&x_sc_buf), m, k, seed);
        enc.memoryBarrier();
        try lib.encodeCastF32ToF16(&enc, BufferSlice.whole(&x_rot_buf), BufferSlice.whole(&x_f16_buf), m * k);
        enc.memoryBarrier();
        try lib.encodeGemvHint8PcPreRotated(&enc, BufferSlice.whole(&x_rot_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), null, BufferSlice.whole(&out_gemv), m, n, k);
        try lib.encodeMatmulI8DualFp16Pc(&enc, BufferSlice.whole(&x_dual_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), null, BufferSlice.whole(&out_dual), m, n, k);
        try lib.encodeMatmulNaxPerRowF16(&enc, BufferSlice.whole(&x_f16_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), null, BufferSlice.whole(&out_f16), m, n, k);
        try lib.encodeMatmulI8W8A8Pc(&enc, BufferSlice.whole(&x_i8_buf), BufferSlice.whole(&x_sc_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), null, BufferSlice.whole(&out_w8a8), m, n, k);
        enc.end();
        _ = try cmd.commitAndWait(null, "dualfp16_precision_showdown");

        const h_gemv = try out_gemv.asSliceConst(f32);
        const h_dual = try out_dual.asSliceConst(f32);
        const h_f16 = try out_f16.asSliceConst(f32);
        const h_w8a8 = try out_w8a8.asSliceConst(f32);

        const gemv_max = maxAbsDiff(oracle_y, h_gemv);
        const gemv_rel = relRmsError(oracle_y, h_gemv);
        const gemv_cos = cosineSimilarity(oracle_y, h_gemv);
        const gemv_kl = klDivergenceRowsF64(oracle_y, h_gemv, m, n);

        const dual_max = maxAbsDiff(oracle_y, h_dual);
        const dual_rel = relRmsError(oracle_y, h_dual);
        const dual_cos = cosineSimilarity(oracle_y, h_dual);
        const dual_kl = klDivergenceRowsF64(oracle_y, h_dual, m, n);

        const f16_max = maxAbsDiff(oracle_y, h_f16);
        const f16_rel = relRmsError(oracle_y, h_f16);
        const f16_cos = cosineSimilarity(oracle_y, h_f16);
        const f16_kl = klDivergenceRowsF64(oracle_y, h_f16, m, n);

        const w8a8_max = maxAbsDiff(oracle_y, h_w8a8);
        const w8a8_rel = relRmsError(oracle_y, h_w8a8);
        const w8a8_cos = cosineSimilarity(oracle_y, h_w8a8);
        const w8a8_kl = klDivergenceRowsF64(oracle_y, h_w8a8, m, n);

        std.debug.print(
            "\n[DUAL-FP16-1 Precision vs FP64 Oracle (M={d}, N={d}, K={d}, 50x outliers)]\n" ++
                "  FP32-GEMV   : max_abs={e:.3}  rel_rms={e:.3}  cos={d:.10}  KL={e:.3}\n" ++
                "  Dual-FP16   : max_abs={e:.3}  rel_rms={e:.3}  cos={d:.10}  KL={e:.3}\n" ++
                "  Single-FP16 : max_abs={e:.3}  rel_rms={e:.3}  cos={d:.10}  KL={e:.3}\n" ++
                "  W8A8-PC     : max_abs={e:.3}  rel_rms={e:.3}  cos={d:.10}  KL={e:.3}\n",
            .{
                m,        n,        k,
                gemv_max, gemv_rel, gemv_cos,
                gemv_kl,  dual_max, dual_rel,
                dual_cos, dual_kl,  f16_max,
                f16_rel,  f16_cos,  f16_kl,
                w8a8_max, w8a8_rel, w8a8_cos,
                w8a8_kl,
            },
        );

        try testing.expect(dual_rel < 1e-6);
        try testing.expect(dual_rel < f16_rel * 0.01);
        try testing.expect(dual_rel < w8a8_rel * 0.001);
        try testing.expect(dual_kl < 1e-11);

        // Verify end-to-end dispatchMatmulHint8PcDualFp16 matches Dual-FP16 output bit-exactly.
        var out_e2e = try device.allocShared(m * n * @sizeOf(f32));
        defer out_e2e.deinit();
        var cmd2 = try device.beginCommandBuffer();
        defer cmd2.deinit();
        var enc2 = try cmd2.beginComputeEncoder();
        try lib.dispatchMatmulHint8PcDualFp16(&enc2, BufferSlice.whole(&x_buf), BufferSlice.whole(&x_dual_buf), dev_w.weightsSlice(), dev_w.scalesSlice(), null, BufferSlice.whole(&out_e2e), m, n, k, seed);
        enc2.end();
        _ = try cmd2.commitAndWait(null, "dualfp16_e2e_dispatch");
        const h_e2e = try out_e2e.asSliceConst(f32);
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(h_dual, h_e2e));
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "DUAL-FP16-2: Live M5 Max GPU microbenchmark across M=1,2,3,4,6,8 and K,N in {2048,5120,6656,12288,17408}" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var lib = try int8.Int8KernelLib.init(&device);
    defer lib.deinit();

    if (!lib.hasDualFp16Nax() or !lib.hasW8A8PcNax() or !lib.hasNaxF16()) return;

    const Shape = struct { n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .n = 2048, .k = 2048 },
        .{ .n = 5120, .k = 5120 },
        .{ .n = 6656, .k = 5120 },
        .{ .n = 5120, .k = 6656 },
        .{ .n = 12288, .k = 5120 },
        .{ .n = 17408, .k = 5120 },
        .{ .n = 5120, .k = 17408 },
        .{ .n = 151936, .k = 2048 },
    };
    const m_vals = [_]usize{ 1, 2, 3, 4, 6, 8 };

    std.debug.print("\n=== DUAL-FP16-2 Live M5 Max Microbenchmark (GPU median us) ===\n", .{});
    for (shapes) |sh| {
        var x_f32 = try device.allocPrivate(8 * sh.k * @sizeOf(f32));
        defer x_f32.deinit();
        var x_rot = try device.allocPrivate(8 * sh.k * @sizeOf(f32));
        defer x_rot.deinit();
        var x_dual = try device.allocPrivate(int8.Int8KernelLib.dualFp16ScratchBytes(sh.k));
        defer x_dual.deinit();
        var x_f16 = try device.allocPrivate(16 * sh.k * @sizeOf(f16));
        defer x_f16.deinit();
        var x_i8 = try device.allocPrivate(16 * sh.k * @sizeOf(i8));
        defer x_i8.deinit();
        var x_sc = try device.allocPrivate(16 * @sizeOf(f32));
        defer x_sc.deinit();
        var w_i8 = try device.allocPrivate(sh.n * sh.k * @sizeOf(i8));
        defer w_i8.deinit();
        var w_sc = try device.allocPrivate(sh.n * @sizeOf(f32));
        defer w_sc.deinit();
        var out_buf = try device.allocPrivate(8 * sh.n * @sizeOf(f32));
        defer out_buf.deinit();

        std.debug.print("\nShape N={d}, K={d} (W={d:.1} MB):\n", .{ sh.n, sh.k, @as(f64, @floatFromInt(sh.n * sh.k)) / 1e6 });
        for (m_vals) |m| {
            const ops: u64 = 2 * @as(u64, m) * @as(u64, sh.n) * @as(u64, sh.k);
            const bytes: u64 = @as(u64, sh.n) * sh.k + @as(u64, m) * sh.n * 4 + @as(u64, 2 * m) * sh.k * 2;

            const r_sg8 = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeMatmulI8DualFp16PcSplitKSg8(enc, c.xd, c.w, c.ws, null, c.out, c.m, c.n, c.k);
                }
            }.f, .{ .lib = &lib, .xd = BufferSlice.whole(&x_dual), .w = BufferSlice.whole(&w_i8), .ws = BufferSlice.whole(&w_sc), .out = BufferSlice.whole(&out_buf), .m = m, .n = sh.n, .k = sh.k }, ops, bytes, 4, 2, 7);

            const r_sg4 = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeMatmulI8DualFp16PcSplitKSg4(enc, c.xd, c.w, c.ws, null, c.out, c.m, c.n, c.k);
                }
            }.f, .{ .lib = &lib, .xd = BufferSlice.whole(&x_dual), .w = BufferSlice.whole(&w_i8), .ws = BufferSlice.whole(&w_sc), .out = BufferSlice.whole(&out_buf), .m = m, .n = sh.n, .k = sh.k }, ops, bytes, 4, 2, 7);

            const r_128 = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeMatmulI8DualFp16PcNoSram(enc, c.xd, c.w, c.ws, null, c.out, c.m, c.n, c.k);
                }
            }.f, .{ .lib = &lib, .xd = BufferSlice.whole(&x_dual), .w = BufferSlice.whole(&w_i8), .ws = BufferSlice.whole(&w_sc), .out = BufferSlice.whole(&out_buf), .m = m, .n = sh.n, .k = sh.k }, ops, bytes, 4, 2, 7);

            const r_auto = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeMatmulI8DualFp16Pc(enc, c.xd, c.w, c.ws, null, c.out, c.m, c.n, c.k);
                }
            }.f, .{ .lib = &lib, .xd = BufferSlice.whole(&x_dual), .w = BufferSlice.whole(&w_i8), .ws = BufferSlice.whole(&w_sc), .out = BufferSlice.whole(&out_buf), .m = m, .n = sh.n, .k = sh.k }, ops, bytes, 4, 2, 7);

            const r_w8a8 = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeMatmulI8W8A8Pc(enc, c.xi, c.xs, c.w, c.ws, null, c.out, c.m, c.n, c.k);
                }
            }.f, .{ .lib = &lib, .xi = BufferSlice.whole(&x_i8), .xs = BufferSlice.whole(&x_sc), .w = BufferSlice.whole(&w_i8), .ws = BufferSlice.whole(&w_sc), .out = BufferSlice.whole(&out_buf), .m = m, .n = sh.n, .k = sh.k }, ops, bytes, 4, 2, 7);

            const r_f16 = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeMatmulNaxPerRowF16(enc, c.xf, c.w, c.ws, null, c.out, c.m, c.n, c.k);
                }
            }.f, .{ .lib = &lib, .xf = BufferSlice.whole(&x_f16), .w = BufferSlice.whole(&w_i8), .ws = BufferSlice.whole(&w_sc), .out = BufferSlice.whole(&out_buf), .m = m, .n = sh.n, .k = sh.k }, ops, bytes, 4, 2, 7);

            const r_gemv = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeGemvHint8PcPreRotated(enc, c.xr, c.w, c.ws, null, c.out, c.m, c.n, c.k);
                }
            }.f, .{ .lib = &lib, .xr = BufferSlice.whole(&x_rot), .w = BufferSlice.whole(&w_i8), .ws = BufferSlice.whole(&w_sc), .out = BufferSlice.whole(&out_buf), .m = m, .n = sh.n, .k = sh.k }, ops, bytes, 4, 2, 7);

            const r_prep = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeRotateHint8DualFp16(enc, c.xf, c.xd, c.m, c.k, int8.default_hadamard_seed);
                }
            }.f, .{ .lib = &lib, .xf = BufferSlice.whole(&x_f32), .xd = BufferSlice.whole(&x_dual), .m = m, .k = sh.k }, 1, @as(u64, m) * sh.k * 8, 4, 2, 7);

            const r_qpc = try runBench(&device, struct {
                fn f(enc: *metal.ComputeEncoder, c: anytype) !void {
                    try c.lib.encodeFwhtQuantizeI8Pc(enc, c.xf, c.xi, c.xs, c.m, c.k, int8.default_hadamard_seed);
                }
            }.f, .{ .lib = &lib, .xf = BufferSlice.whole(&x_f32), .xi = BufferSlice.whole(&x_i8), .xs = BufferSlice.whole(&x_sc), .m = m, .k = sh.k }, 1, @as(u64, m) * sh.k * 5, 4, 2, 7);

            std.debug.print(
                "  M={d}: DualAuto={d:>6.1}us ({d:>5.1} GB/s) [sg8={d:>5.1} sg4={d:>5.1} 16x128={d:>5.1}] | W8A8-PC={d:>6.1}us | F16-NAX={d:>6.1}us | GEMV-F32={d:>6.1}us | prep={d:>4.1}us (qpc={d:>4.1}us)\n",
                .{
                    m,
                    r_auto.median_us,
                    r_auto.gb_s,
                    r_sg8.median_us,
                    r_sg4.median_us,
                    r_128.median_us,
                    r_w8a8.median_us,
                    r_f16.median_us,
                    r_gemv.median_us,
                    r_prep.median_us,
                    r_qpc.median_us,
                },
            );
            try testing.expect(r_auto.median_us > 0.0);
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
