const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const photon = refract.photon;
const reference = refract.reference;
const training = refract.training;
const autograd = training.autograd;
const metal_trainer = training.metal_trainer;

const Device = metal.Device;
const Profiler = metal.Profiler;
const BufferSlice = metal.BufferSlice;
const TrainKernelLib = metal.TrainKernelLib;
const PhotonKernelLib = metal.PhotonKernelLib;

fn fillDeterministic(dst: []f32, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (dst) |*v| {
        v.* = (rand.float(f32) * 2.0 - 1.0) * scale;
    }
}

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var max_err: f64 = 0.0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return std.math.inf(f64);
        const diff: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (diff > max_err) max_err = diff;
    }
    return max_err;
}

fn allocAndUpload(device: *metal.Device, data: []const f32) !metal.Buffer {
    var buf = try device.allocShared(data.len * @sizeOf(f32));
    errdefer buf.deinit();
    try buf.writeSlice(f32, data);
    return buf;
}

test "metal train kernels: matmul_grad_x_f32 and matmul_grad_w_f32 CPU-vs-Metal parity across odd and realistic shapes" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try TrainKernelLib.init(&device);
    defer kernels.deinit();
    var profiler = metal.Profiler.init(true);

    const Shape = struct { m: usize, n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .m = 1, .n = 1, .k = 1 },
        .{ .m = 5, .n = 7, .k = 9 },
        .{ .m = 13, .n = 19, .k = 17 },
        .{ .m = 31, .n = 33, .k = 35 },
        .{ .m = 32, .n = 32, .k = 32 },
        .{ .m = 65, .n = 49, .k = 63 },
        .{ .m = 64, .n = 259, .k = 256 },
        .{ .m = 128, .n = 768, .k = 256 },
        .{ .m = 256, .n = 256, .k = 768 },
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

        const cpu_y = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(cpu_y);
        const gpu_y = try allocator.alloc(f32, sh.m * sh.n);
        defer allocator.free(gpu_y);

        const cpu_dx = try allocator.alloc(f32, sh.m * sh.k);
        defer allocator.free(cpu_dx);
        const gpu_dx = try allocator.alloc(f32, sh.m * sh.k);
        defer allocator.free(gpu_dx);

        const cpu_dw = try allocator.alloc(f32, sh.n * sh.k);
        defer allocator.free(cpu_dw);
        const gpu_dw = try allocator.alloc(f32, sh.n * sh.k);
        defer allocator.free(gpu_dw);

        const cpu_db = try allocator.alloc(f32, sh.n);
        defer allocator.free(cpu_db);
        const gpu_db = try allocator.alloc(f32, sh.n);
        defer allocator.free(gpu_db);

        fillDeterministic(x, 0x100 + idx, 0.25);
        fillDeterministic(w, 0x200 + idx, 0.25);
        fillDeterministic(dy, 0x300 + idx, 0.25);
        fillDeterministic(bias, 0x400 + idx, 0.25);

        // Pre-fill dx, dw, db with non-zero initial values to test accumulate=true exactness!
        fillDeterministic(cpu_dx, 0x500 + idx, 0.15);
        @memcpy(gpu_dx, cpu_dx);
        fillDeterministic(cpu_dw, 0x600 + idx, 0.15);
        @memcpy(gpu_dw, cpu_dw);
        fillDeterministic(cpu_db, 0x700 + idx, 0.15);
        @memcpy(gpu_db, cpu_db);

        // CPU oracle
        autograd.linearForward(x, w, bias, sh.m, sh.k, sh.n, cpu_y);
        autograd.linearBackward(x, w, dy, sh.m, sh.k, sh.n, cpu_dx, cpu_dw, cpu_db);

        // Metal GPU buffers
        var x_buf = try allocAndUpload(&device, x);
        defer x_buf.deinit();
        var w_buf = try allocAndUpload(&device, w);
        defer w_buf.deinit();
        var dy_buf = try allocAndUpload(&device, dy);
        defer dy_buf.deinit();
        var b_buf = try allocAndUpload(&device, bias);
        defer b_buf.deinit();
        var y_buf = try device.allocShared(sh.m * sh.n * @sizeOf(f32));
        defer y_buf.deinit();
        var dx_buf = try allocAndUpload(&device, gpu_dx);
        defer dx_buf.deinit();
        var dw_buf = try allocAndUpload(&device, gpu_dw);
        defer dw_buf.deinit();
        var db_buf = try allocAndUpload(&device, gpu_db);
        defer db_buf.deinit();

        // Dispatch forward + all backward ops in one batched concurrent command buffer
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        try kernels.encodeMatmul(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&w_buf), BufferSlice.whole(&b_buf), BufferSlice.whole(&y_buf), sh.m, sh.n, sh.k);
        try kernels.encodeMatmulGradX(&enc, BufferSlice.whole(&dy_buf), BufferSlice.whole(&w_buf), BufferSlice.whole(&dx_buf), sh.m, sh.n, sh.k, true);
        try kernels.encodeMatmulGradW(&enc, BufferSlice.whole(&dy_buf), BufferSlice.whole(&x_buf), BufferSlice.whole(&dw_buf), sh.m, sh.n, sh.k, true);
        try kernels.encodeBiasGrad(&enc, BufferSlice.whole(&dy_buf), BufferSlice.whole(&db_buf), sh.m, sh.n, true);
        enc.end();
        const timing = try TrainKernelLib.submitAndProfile(&cmd, &profiler, "train_gemm_parity");
        try testing.expectEqual(@as(u32, 4), timing.dispatch_count);

        try y_buf.readSlice(f32, gpu_y);
        try dx_buf.readSlice(f32, gpu_dx);
        try dw_buf.readSlice(f32, gpu_dw);
        try db_buf.readSlice(f32, gpu_db);

        const y_err = maxAbsDiff(cpu_y, gpu_y);
        const dx_err = maxAbsDiff(cpu_dx, gpu_dx);
        const dw_err = maxAbsDiff(cpu_dw, gpu_dw);
        const db_err = maxAbsDiff(cpu_db, gpu_db);

        try testing.expect(y_err <= 1e-4);
        try testing.expect(dx_err <= 1e-4);
        try testing.expect(dw_err <= 1e-4);
        try testing.expect(db_err <= 1e-4);

        // Also test accumulate=false overwrite mode for GradX and GradW
        @memset(cpu_dx, 0.0);
        @memset(cpu_dw, 0.0);
        autograd.linearBackward(x, w, dy, sh.m, sh.k, sh.n, cpu_dx, cpu_dw, null);

        var cmd2 = try device.beginCommandBuffer();
        defer cmd2.deinit();
        var enc2 = try cmd2.beginComputeEncoderConcurrent();
        try kernels.encodeMatmulGradX(&enc2, BufferSlice.whole(&dy_buf), BufferSlice.whole(&w_buf), BufferSlice.whole(&dx_buf), sh.m, sh.n, sh.k, false);
        try kernels.encodeMatmulGradW(&enc2, BufferSlice.whole(&dy_buf), BufferSlice.whole(&x_buf), BufferSlice.whole(&dw_buf), sh.m, sh.n, sh.k, false);
        enc2.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd2, &profiler, "train_gemm_overwrite");

        try dx_buf.readSlice(f32, gpu_dx);
        try dw_buf.readSlice(f32, gpu_dw);
        try testing.expect(maxAbsDiff(cpu_dx, gpu_dx) <= 1e-4);
        try testing.expect(maxAbsDiff(cpu_dw, gpu_dw) <= 1e-4);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

fn verifyPhotonCpuVsMetalGradParity(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    cfg: photon.PhotonConfig,
    seed: u64,
    tokens: []const u32,
    loss_cfg: photon.LossConfig,
) !f64 {
    var weights = try reference.initSyntheticWeights(allocator, cfg, seed);
    defer weights.deinit();
    var cpu_grads = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    defer cpu_grads.deinit();
    var gpu_grads = try photon.PhotonWeights.allocZeroed(allocator, cfg);
    defer gpu_grads.deinit();

    const cpu_loss = try autograd.photonForwardBackward(allocator, &weights, &cpu_grads, tokens, null, loss_cfg, 1.0);
    const gpu_loss = try metal_trainer.photonForwardBackwardMetal(
        allocator,
        device,
        train_kernels,
        photon_kernels,
        null,
        &weights,
        &gpu_grads,
        tokens,
        null,
        loss_cfg,
        1.0,
    );

    try testing.expectApproxEqAbs(cpu_loss.token_nll, gpu_loss.token_nll, 1e-4);
    try testing.expectApproxEqAbs(cpu_loss.rec_loss, gpu_loss.rec_loss, 1e-4);
    try testing.expectApproxEqAbs(cpu_loss.total_loss, gpu_loss.total_loss, 1e-4);
    try testing.expectEqual(cpu_loss.valid_token_targets, gpu_loss.valid_token_targets);

    const cpu_pairs = try autograd.collectPhotonParamGrads(allocator, &weights, &cpu_grads);
    defer allocator.free(cpu_pairs);
    const gpu_pairs = try autograd.collectPhotonParamGrads(allocator, &weights, &gpu_grads);
    defer allocator.free(gpu_pairs);

    try testing.expectEqual(cpu_pairs.len, gpu_pairs.len);

    var worst_err: f64 = 0.0;
    for (cpu_pairs, gpu_pairs) |cp, gp| {
        const err = maxAbsDiff(cp.grad, gp.grad);
        if (err > worst_err) worst_err = err;
        if (err > 1e-4) {
            std.debug.print(
                "Metal vs CPU grad mismatch in {s}: max_abs_diff={e:.4}\n",
                .{ cp.name, err },
            );
            return error.TestExpectedApproxEqAbs;
        }
    }
    return worst_err;
}

test "metal trainer: end-to-end PHOTON L=2 gradient parity vs CPU autograd (alpha=0.0, alpha=0.25 sg/joint, GQA, odd seq_len, zero leaks)" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var train_kernels = try TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    // Realistic GQA L=2 C=[4,4] R=[2,2] config
    const cfg_gqa = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 64,
        .d_0_enc = 16,
        .d_model = 64,
        .d_ff = 128,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 16,
        .n_layers = 2,
        .chunker_type = .rmsnorm_linear,
    });

    const tokens_div = [_]u32{
        3, 12, 7,  45, 22, 8,  19, 60, 1,  33, 41, 15, 27, 9,  50, 14,
        6, 18, 29, 31, 4,  55, 11, 48, 25, 37, 2,  44, 16, 20, 39, 5,
    };

    // 1. alpha = 0.0
    const err_a0 = try verifyPhotonCpuVsMetalGradParity(
        allocator,
        &device,
        &train_kernels,
        &photon_kernels,
        cfg_gqa,
        70001,
        &tokens_div,
        .{ .alpha = 0.0, .stop_grad_target = false },
    );
    try testing.expect(err_a0 <= 1e-4);

    // 2. alpha = 0.25 (stop_grad_target = true)
    const err_a25_sg = try verifyPhotonCpuVsMetalGradParity(
        allocator,
        &device,
        &train_kernels,
        &photon_kernels,
        cfg_gqa,
        70002,
        &tokens_div,
        .{ .alpha = 0.25, .stop_grad_target = true },
    );
    try testing.expect(err_a25_sg <= 1e-4);

    // 3. alpha = 0.25 (stop_grad_target = false, joint grad)
    const err_a25_joint = try verifyPhotonCpuVsMetalGradParity(
        allocator,
        &device,
        &train_kernels,
        &photon_kernels,
        cfg_gqa,
        70003,
        &tokens_div,
        .{ .alpha = 0.25, .stop_grad_target = false },
    );
    try testing.expect(err_a25_joint <= 1e-4);

    // 4. Odd non-divisible seq_len = 21 exercising partial tail chunks in both decoders & encoders
    const tokens_odd = tokens_div[0..21];
    const err_odd = try verifyPhotonCpuVsMetalGradParity(
        allocator,
        &device,
        &train_kernels,
        &photon_kernels,
        cfg_gqa,
        70004,
        tokens_odd,
        .{ .alpha = 0.25, .stop_grad_target = true },
    );
    try testing.expect(err_odd <= 1e-4);

    // 5. pos_linear and linear chunker parity
    const other_chunkers = [_]photon.ChunkerType{ .pos_linear, .linear };
    for (other_chunkers, 0..) |ct, idx| {
        const cfg_ct = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
            .vocab_size = 32,
            .d_0_enc = 8,
            .d_model = 16,
            .d_ff = 32,
            .n_heads = 2,
            .n_kv_heads = 2,
            .head_dim = 8,
            .n_layers = 1,
            .chunker_type = ct,
        });
        const tok_small = [_]u32{ 1, 5, 3, 9, 2, 7, 4, 10, 8, 6, 12, 15 };
        const err_ct = try verifyPhotonCpuVsMetalGradParity(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            cfg_ct,
            70100 + idx,
            &tok_small,
            .{ .alpha = 0.25, .stop_grad_target = false },
        );
        try testing.expect(err_ct <= 1e-4);
    }

    // 6. Batched (B=4) parity against sequential CPU autograd accumulation
    {
        var weights = try reference.initSyntheticWeights(allocator, cfg_gqa, 70200);
        defer weights.deinit();
        var cpu_grads = try photon.PhotonWeights.allocZeroed(allocator, cfg_gqa);
        defer cpu_grads.deinit();
        var gpu_grads = try photon.PhotonWeights.allocZeroed(allocator, cfg_gqa);
        defer gpu_grads.deinit();

        const seq0 = [_]u32{ 1, 4, 9, 12, 3, 7, 15, 22, 8, 19, 30, 5, 11, 2, 17, 25 };
        const seq1 = [_]u32{ 6, 14, 2, 28, 10, 5, 33, 1, 40, 12, 7, 21, 9, 18, 4, 31 };
        const seq2 = [_]u32{ 20, 3, 15, 8, 27, 11, 6, 19, 2, 35, 13, 24, 5, 16, 29, 10 };
        const seq3 = [_]u32{ 9, 22, 17, 1, 14, 38, 7, 4, 26, 11, 3, 29, 18, 6, 12, 21 };
        const batch = [_][]const u32{ &seq0, &seq1, &seq2, &seq3 };
        const loss_cfg = photon.LossConfig{ .alpha = 0.25, .stop_grad_target = true };
        const inv_b: f32 = 0.25;

        var cpu_nll: f64 = 0.0;
        for (batch) |seq| {
            const r = try autograd.photonForwardBackward(allocator, &weights, &cpu_grads, seq, null, loss_cfg, inv_b);
            cpu_nll += @as(f64, @floatCast(r.token_nll)) * 0.25;
        }

        var mt = try metal_trainer.MetalPhotonTrainer.init(allocator, &device, &train_kernels, &photon_kernels, null, cfg_gqa);
        defer mt.deinit();
        try mt.params.uploadWeights(&weights);
        mt.params.zeroGrads();
        const gpu_res = try mt.forwardBackwardBatch(&batch, null, loss_cfg, inv_b, true);
        try mt.params.accumulateGradsToHost(&gpu_grads);

        try testing.expectApproxEqAbs(cpu_nll, @as(f64, @floatCast(gpu_res.token_nll)), 1e-4);

        const cpu_pairs = try autograd.collectPhotonParamGrads(allocator, &weights, &cpu_grads);
        defer allocator.free(cpu_pairs);
        const gpu_pairs = try autograd.collectPhotonParamGrads(allocator, &weights, &gpu_grads);
        defer allocator.free(gpu_pairs);
        for (cpu_pairs, gpu_pairs) |cp, gp| {
            try testing.expect(maxAbsDiff(cp.grad, gp.grad) <= 1e-4);
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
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

test "metal train kernels: BF16 NAX cast, matmul, grad_x, and grad_w CPU-vs-Metal parity across odd and realistic shapes" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try TrainKernelLib.init(&device);
    defer kernels.deinit();

    if (device.info.supports_apple10 and device.info.supports_metal4 and device.info.supports_bfloat16) {
        try testing.expect(kernels.hasBf16Nax());
    }
    if (!kernels.hasBf16Nax()) {
        return;
    }

    var profiler = metal.Profiler.init(true);
    const Shape = struct { m: usize, n: usize, k: usize };
    const shapes = [_]Shape{
        .{ .m = 1, .n = 1, .k = 1 },
        .{ .m = 5, .n = 7, .k = 9 },
        .{ .m = 13, .n = 19, .k = 17 },
        .{ .m = 31, .n = 33, .k = 35 },
        .{ .m = 64, .n = 64, .k = 64 },
        .{ .m = 65, .n = 49, .k = 63 },
        .{ .m = 128, .n = 128, .k = 128 },
        .{ .m = 128, .n = 259, .k = 256 },
        .{ .m = 192, .n = 576, .k = 256 },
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

        fillDeterministic(x, 0x1100 + idx, 0.25);
        fillDeterministic(w, 0x1200 + idx, 0.25);
        fillDeterministic(dy, 0x1300 + idx, 0.25);
        fillDeterministic(bias, 0x1400 + idx, 0.25);

        for (x, x_q) |v, *q| q.* = bf16BitsToF32(f32ToBf16BitsRne(v));
        for (w, w_q) |v, *q| q.* = bf16BitsToF32(f32ToBf16BitsRne(v));
        for (dy, dy_q) |v, *q| q.* = bf16BitsToF32(f32ToBf16BitsRne(v));

        fillDeterministic(cpu_dx, 0x1500 + idx, 0.15);
        @memcpy(gpu_dx, cpu_dx);
        fillDeterministic(cpu_dw, 0x1600 + idx, 0.15);
        @memcpy(gpu_dw, cpu_dw);

        // Exact CPU reference with BF16-rounded inputs and FP32 accumulation
        autograd.linearForward(x_q, w_q, bias, sh.m, sh.k, sh.n, cpu_y_bias);
        autograd.linearForward(x_q, w_q, null, sh.m, sh.k, sh.n, cpu_y_nobias);
        autograd.linearBackward(x_q, w_q, dy_q, sh.m, sh.k, sh.n, cpu_dx, cpu_dw, null);

        var x_f32_buf = try allocAndUpload(&device, x);
        defer x_f32_buf.deinit();
        var w_f32_buf = try allocAndUpload(&device, w);
        defer w_f32_buf.deinit();
        var dy_f32_buf = try allocAndUpload(&device, dy);
        defer dy_f32_buf.deinit();
        var b_buf = try allocAndUpload(&device, bias);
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
        var dx_buf = try allocAndUpload(&device, gpu_dx);
        defer dx_buf.deinit();
        var dw_buf = try allocAndUpload(&device, gpu_dw);
        defer dw_buf.deinit();

        // Dispatch cast + forward (bias & no-bias) + backward (accumulate=true) in 1 CB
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
        _ = try TrainKernelLib.submitAndProfile(&cmd, &profiler, "bf16_nax_parity");

        // Verify bit-exact FP32 -> BF16 RNE cast
        const gpu_x_bf16 = try allocator.alloc(u16, x.len);
        defer allocator.free(gpu_x_bf16);
        try x_bf16_buf.readSlice(u16, gpu_x_bf16);
        for (x, gpu_x_bf16) |v, gb| {
            try testing.expectEqual(f32ToBf16BitsRne(v), gb);
        }

        try y_bias_buf.readSlice(f32, gpu_y_bias);
        try y_nobias_buf.readSlice(f32, gpu_y_nobias);
        try dx_buf.readSlice(f32, gpu_dx);
        try dw_buf.readSlice(f32, gpu_dw);

        try testing.expect(maxAbsDiff(cpu_y_bias, gpu_y_bias) <= 1e-3);
        try testing.expect(maxAbsDiff(cpu_y_nobias, gpu_y_nobias) <= 1e-3);
        try testing.expect(maxAbsDiff(cpu_dx, gpu_dx) <= 1e-3);
        try testing.expect(maxAbsDiff(cpu_dw, gpu_dw) <= 1e-3);

        // Also test accumulate=false overwrite mode for GradX and GradW
        @memset(cpu_dx, 0.0);
        @memset(cpu_dw, 0.0);
        autograd.linearBackward(x_q, w_q, dy_q, sh.m, sh.k, sh.n, cpu_dx, cpu_dw, null);

        var cmd2 = try device.beginCommandBuffer();
        defer cmd2.deinit();
        var enc2 = try cmd2.beginComputeEncoderConcurrent();
        try kernels.encodeMatmulGradXBf16Nax(&enc2, BufferSlice.whole(&dy_bf16_buf), BufferSlice.whole(&w_bf16_buf), BufferSlice.whole(&dx_buf), sh.m, sh.n, sh.k, false);
        try kernels.encodeMatmulGradWBf16Nax(&enc2, BufferSlice.whole(&dy_bf16_buf), BufferSlice.whole(&x_bf16_buf), BufferSlice.whole(&dw_buf), sh.m, sh.n, sh.k, false);
        enc2.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd2, &profiler, "bf16_nax_overwrite");

        try dx_buf.readSlice(f32, gpu_dx);
        try dw_buf.readSlice(f32, gpu_dw);
        try testing.expect(maxAbsDiff(cpu_dx, gpu_dx) <= 1e-3);
        try testing.expect(maxAbsDiff(cpu_dw, gpu_dw) <= 1e-3);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

fn cpuCausalAttnFwd(
    allocator: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    out: []f32,
    probs_out: ?[]f32,
    num_seqs: usize,
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) !void {
    const group_size = n_heads / n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const tri_len = seq_len * (seq_len + 1) / 2;
    const scores = try allocator.alloc(f32, seq_len);
    defer allocator.free(scores);

    for (0..num_seqs) |s| {
        const q_sbase = s * seq_len * n_heads * head_dim;
        const kv_sbase = s * seq_len * n_kv_heads * head_dim;
        for (0..n_heads) |h| {
            const kv_h = h / group_size;
            const head_pbase = (s * n_heads + h) * tri_len;
            for (0..seq_len) |qp| {
                const q_off = q_sbase + (qp * n_heads + h) * head_dim;
                var max_s: f32 = -std.math.inf(f32);
                for (0..qp + 1) |kp| {
                    const k_off = kv_sbase + (kp * n_kv_heads + kv_h) * head_dim;
                    var dot: f64 = 0.0;
                    for (0..head_dim) |d| dot += @as(f64, @floatCast(q[q_off + d])) * @as(f64, @floatCast(k[k_off + d]));
                    const sc: f32 = @floatCast(dot * @as(f64, @floatCast(scale)));
                    scores[kp] = sc;
                    if (sc > max_s) max_s = sc;
                }
                var sum_e: f64 = 0.0;
                for (0..qp + 1) |kp| {
                    const e = @exp(@as(f64, @floatCast(scores[kp] - max_s)));
                    scores[kp] = @floatCast(e);
                    sum_e += e;
                }
                const inv_s: f32 = @floatCast(1.0 / sum_e);
                const row_tri = qp * (qp + 1) / 2;
                for (0..head_dim) |d| out[q_off + d] = 0.0;
                for (0..qp + 1) |kp| {
                    const p = scores[kp] * inv_s;
                    if (probs_out) |po| po[head_pbase + row_tri + kp] = p;
                    const v_off = kv_sbase + (kp * n_kv_heads + kv_h) * head_dim;
                    for (0..head_dim) |d| out[q_off + d] += p * v[v_off + d];
                }
            }
        }
    }
}

test "metal train kernels: causal Flash-SDPA parity vs CPU (GQA, non-pow2 T, head_dim<=64 & >64 fallback)" {
    const allocator = testing.allocator;

    var device = try Device.initDefault();
    defer device.deinit();
    var kernels = try TrainKernelLib.init(&device);
    defer kernels.deinit();
    var profiler = Profiler.init(false);

    const Case = struct {
        b: usize,
        t: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        save_probs: bool,
    };
    const cases = [_]Case{
        .{ .b = 2, .t = 5, .nh = 6, .nkv = 2, .hd = 16, .save_probs = true },
        .{ .b = 2, .t = 13, .nh = 9, .nkv = 3, .hd = 64, .save_probs = false },
        .{ .b = 2, .t = 37, .nh = 9, .nkv = 3, .hd = 64, .save_probs = true },
        .{ .b = 1, .t = 65, .nh = 6, .nkv = 2, .hd = 48, .save_probs = true },
        .{ .b = 2, .t = 65, .nh = 9, .nkv = 3, .hd = 64, .save_probs = false },
        .{ .b = 1, .t = 19, .nh = 4, .nkv = 2, .hd = 80, .save_probs = true }, // >64 fallback
    };

    for (cases, 0..) |cs, ci| {
        const q_len = cs.b * cs.t * cs.nh * cs.hd;
        const kv_len = cs.b * cs.t * cs.nkv * cs.hd;
        const tri_len = cs.t * (cs.t + 1) / 2;
        const p_len = cs.b * cs.nh * tri_len;

        const q = try allocator.alloc(f32, q_len);
        defer allocator.free(q);
        const k = try allocator.alloc(f32, kv_len);
        defer allocator.free(k);
        const v = try allocator.alloc(f32, kv_len);
        defer allocator.free(v);
        const cpu_out = try allocator.alloc(f32, q_len);
        defer allocator.free(cpu_out);
        const gpu_out = try allocator.alloc(f32, q_len);
        defer allocator.free(gpu_out);
        const cpu_probs = try allocator.alloc(f32, p_len);
        defer allocator.free(cpu_probs);
        const gpu_probs = try allocator.alloc(f32, p_len);
        defer allocator.free(gpu_probs);

        fillDeterministic(q, 0x3100 + ci, 0.5);
        fillDeterministic(k, 0x3200 + ci, 0.5);
        fillDeterministic(v, 0x3300 + ci, 0.5);

        try cpuCausalAttnFwd(allocator, q, k, v, cpu_out, if (cs.save_probs) cpu_probs else null, cs.b, cs.t, cs.nh, cs.nkv, cs.hd);

        var q_buf = try allocAndUpload(&device, q);
        defer q_buf.deinit();
        var k_buf = try allocAndUpload(&device, k);
        defer k_buf.deinit();
        var v_buf = try allocAndUpload(&device, v);
        defer v_buf.deinit();
        var out_buf = try device.allocShared(q_len * @sizeOf(f32));
        defer out_buf.deinit();
        var probs_buf = try device.allocShared(p_len * @sizeOf(f32));
        defer probs_buf.deinit();

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        try kernels.encodeBatchedCausalAttnFwd(
            &enc,
            BufferSlice.whole(&q_buf),
            BufferSlice.whole(&k_buf),
            BufferSlice.whole(&v_buf),
            BufferSlice.whole(&out_buf),
            if (cs.save_probs) BufferSlice.whole(&probs_buf) else null,
            cs.b,
            cs.t,
            cs.nh,
            cs.nkv,
            cs.hd,
        );
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, &profiler, "flash_causal_sdpa");

        try out_buf.readSlice(f32, gpu_out);
        try testing.expect(maxAbsDiff(cpu_out, gpu_out) <= 1e-4);

        if (cs.save_probs) {
            try probs_buf.readSlice(f32, gpu_probs);
            try testing.expect(maxAbsDiff(cpu_probs, gpu_probs) <= 1e-4);
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "metal train kernels: hidden_mse_cosine_loss_f32 finite-difference gradient parity (<= 1e-3)" {
    const allocator = testing.allocator;

    var device = try Device.initDefault();
    defer device.deinit();
    var kernels = try TrainKernelLib.init(&device);
    defer kernels.deinit();
    var profiler = Profiler.init(false);

    const num_seqs: usize = 2;
    const seq_len: usize = 6;
    const dim: usize = 24;
    const total = num_seqs * seq_len * dim;
    const w_mse: f32 = 1.25;
    const w_cos: f32 = 0.75;
    const grad_scale: f32 = 1.0 / @as(f32, @floatFromInt(num_seqs * (seq_len - 1)));

    const h_s = try allocator.alloc(f32, total);
    defer allocator.free(h_s);
    const h_t = try allocator.alloc(f32, total);
    defer allocator.free(h_t);
    const gpu_dh = try allocator.alloc(f32, total);
    defer allocator.free(gpu_dh);
    const row_mse = try allocator.alloc(f32, num_seqs * seq_len);
    defer allocator.free(row_mse);
    const row_cos = try allocator.alloc(f32, num_seqs * seq_len);
    defer allocator.free(row_cos);

    fillDeterministic(h_s, 0x4100, 0.7);
    fillDeterministic(h_t, 0x4200, 0.7);

    {
        var hs_buf = try allocAndUpload(&device, h_s);
        defer hs_buf.deinit();
        var ht_buf = try allocAndUpload(&device, h_t);
        defer ht_buf.deinit();
        var dh_buf = try device.allocShared(total * @sizeOf(f32));
        defer dh_buf.deinit();
        var mse_buf = try device.allocShared(num_seqs * seq_len * @sizeOf(f32));
        defer mse_buf.deinit();
        var cos_buf = try device.allocShared(num_seqs * seq_len * @sizeOf(f32));
        defer cos_buf.deinit();

        // Convention P alignment: start_pos=1, t_stride=1, t_offset=-1
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            try kernels.encodeHiddenMseCosineLoss(
                &enc,
                BufferSlice.whole(&hs_buf),
                BufferSlice.whole(&ht_buf),
                BufferSlice.whole(&dh_buf),
                BufferSlice.whole(&mse_buf),
                BufferSlice.whole(&cos_buf),
                num_seqs,
                seq_len,
                seq_len,
                seq_len,
                1,
                1,
                -1,
                dim,
                w_mse,
                w_cos,
                grad_scale,
                1e-8,
                true,
                false,
            );
            enc.end();
            _ = try TrainKernelLib.submitAndProfile(&cmd, &profiler, "hidden_loss_bwd");
        }

        try dh_buf.readSlice(f32, gpu_dh);
        try mse_buf.readSlice(f32, row_mse);
        try cos_buf.readSlice(f32, row_cos);
    }

    // Position p == 0 must have exact 0.0 loss and 0.0 gradient!
    for (0..num_seqs) |b| {
        const r0 = b * seq_len;
        try testing.expectEqual(@as(f32, 0.0), row_mse[r0]);
        try testing.expectEqual(@as(f32, 0.0), row_cos[r0]);
        for (0..dim) |d| {
            try testing.expectEqual(@as(f32, 0.0), gpu_dh[r0 * dim + d]);
        }
    }

    // Central finite-difference check on every element
    const evalScalarLoss = struct {
        fn run(s_all: []const f32, t_all: []const f32, b_n: usize, t_n: usize, d_n: usize, wm: f32, wc: f32, gscale: f32) f64 {
            var acc: f64 = 0.0;
            for (0..b_n) |b| {
                for (1..t_n) |p| {
                    const s_row = s_all[(b * t_n + p) * d_n ..][0..d_n];
                    const t_row = t_all[(b * t_n + (p - 1)) * d_n ..][0..d_n];
                    var sd: f64 = 0.0;
                    var dot: f64 = 0.0;
                    var ns: f64 = 0.0;
                    var nt: f64 = 0.0;
                    for (0..d_n) |d| {
                        const sv: f64 = @floatCast(s_row[d]);
                        const tv: f64 = @floatCast(t_row[d]);
                        sd += (sv - tv) * (sv - tv);
                        dot += sv * tv;
                        ns += sv * sv;
                        nt += tv * tv;
                    }
                    const mse = sd / @as(f64, @floatFromInt(d_n));
                    const cos_d = 1.0 - dot / @max(@sqrt(ns) * @sqrt(nt), 1e-8);
                    acc += @as(f64, @floatCast(gscale)) * (@as(f64, @floatCast(wm)) * mse + @as(f64, @floatCast(wc)) * cos_d);
                }
            }
            return acc;
        }
    }.run;

    const eps_fd: f32 = 1e-3;
    var max_fd_err: f64 = 0.0;
    for (0..total) |idx| {
        const orig = h_s[idx];
        h_s[idx] = orig + eps_fd;
        const l_plus = evalScalarLoss(h_s, h_t, num_seqs, seq_len, dim, w_mse, w_cos, grad_scale);
        h_s[idx] = orig - eps_fd;
        const l_minus = evalScalarLoss(h_s, h_t, num_seqs, seq_len, dim, w_mse, w_cos, grad_scale);
        h_s[idx] = orig;
        const fd_g = (l_plus - l_minus) / (2.0 * @as(f64, @floatCast(eps_fd)));
        const err = @abs(fd_g - @as(f64, @floatCast(gpu_dh[idx])));
        if (err > max_fd_err) max_fd_err = err;
    }
    try testing.expect(max_fd_err <= 1e-3);

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "metal train kernels: topk_extract_f32 exact top-K IDs, raw values & softmax probs (V up to 49,152)" {
    const allocator = testing.allocator;

    var device = try Device.initDefault();
    defer device.deinit();
    var kernels = try TrainKernelLib.init(&device);
    defer kernels.deinit();
    var profiler = Profiler.init(false);

    const Item = struct {
        val: f32,
        id: u32,
        fn lessDesc(_: void, a: @This(), b: @This()) bool {
            if (a.val != b.val) return a.val > b.val;
            return a.id < b.id;
        }
    };

    const Case = struct { b: usize, t: usize, v: usize, k: usize, skip_last: bool, probs: bool };
    const cases = [_]Case{
        .{ .b = 2, .t = 4, .v = 48, .k = 16, .skip_last = false, .probs = false },
        .{ .b = 2, .t = 5, .v = 513, .k = 64, .skip_last = true, .probs = true },
        .{ .b = 1, .t = 4, .v = 49152, .k = 64, .skip_last = true, .probs = true },
        .{ .b = 1, .t = 2, .v = 49152, .k = 64, .skip_last = false, .probs = false },
    };

    for (cases, 0..) |cs, ci| {
        const logits = try allocator.alloc(f32, cs.b * cs.t * cs.v);
        defer allocator.free(logits);
        fillDeterministic(logits, 0x5100 + ci, 8.0);
        // Inject sharp peaks in different stride buckets (including thread-0 multiples of 256!)
        for (0..cs.b * cs.t) |r| {
            const row = logits[r * cs.v ..][0..cs.v];
            var p: usize = 0;
            while (p < 12 and p * 256 < cs.v) : (p += 1) {
                row[p * 256] = 20.0 + @as(f32, @floatFromInt(p)) * 0.37;
            }
        }

        const rows_per_seq = if (cs.skip_last) cs.t - 1 else cs.t;
        const out_rows = cs.b * rows_per_seq;
        const gpu_ids = try allocator.alloc(u32, out_rows * cs.k);
        defer allocator.free(gpu_ids);
        const gpu_vals = try allocator.alloc(f32, out_rows * cs.k);
        defer allocator.free(gpu_vals);

        var l_buf = try allocAndUpload(&device, logits);
        defer l_buf.deinit();
        var ids_buf = try device.allocShared(out_rows * cs.k * @sizeOf(u32));
        defer ids_buf.deinit();
        var vals_buf = try device.allocShared(out_rows * cs.k * @sizeOf(f32));
        defer vals_buf.deinit();

        const tau: f32 = 2.0;
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        try kernels.encodeTopKExtract(
            &enc,
            BufferSlice.whole(&l_buf),
            BufferSlice.whole(&ids_buf),
            BufferSlice.whole(&vals_buf),
            cs.b,
            cs.t,
            cs.v,
            cs.k,
            cs.skip_last,
            cs.probs,
            1.0 / tau,
        );
        enc.end();
        _ = try TrainKernelLib.submitAndProfile(&cmd, &profiler, "topk_extract_test");

        try ids_buf.readSlice(u32, gpu_ids);
        try vals_buf.readSlice(f32, gpu_vals);

        const items = try allocator.alloc(Item, cs.v);
        defer allocator.free(items);

        for (0..out_rows) |orow| {
            const b = orow / rows_per_seq;
            const pos = orow % rows_per_seq;
            const src_row = logits[(b * cs.t + pos) * cs.v ..][0..cs.v];
            for (0..cs.v) |vi| items[vi] = .{ .val = src_row[vi], .id = @intCast(vi) };
            std.mem.sort(Item, items, {}, Item.lessDesc);

            const max_v = items[0].val;
            var sum_e: f64 = 0.0;
            if (cs.probs) {
                for (0..cs.k) |ki| sum_e += @exp(@as(f64, @floatCast((items[ki].val - max_v) / tau)));
            }

            var prob_sum: f64 = 0.0;
            for (0..cs.k) |ki| {
                const got_id = gpu_ids[orow * cs.k + ki];
                const got_v = gpu_vals[orow * cs.k + ki];
                try testing.expectEqual(items[ki].id, got_id);
                if (cs.probs) {
                    const exp_p: f32 = @floatCast(@exp(@as(f64, @floatCast((items[ki].val - max_v) / tau))) / sum_e);
                    try testing.expect(@abs(exp_p - got_v) <= 1e-5);
                    prob_sum += @floatCast(got_v);
                } else {
                    try testing.expectEqual(items[ki].val, got_v);
                }
            }
            if (cs.probs) {
                try testing.expect(@abs(prob_sum - 1.0) <= 1e-4);
            }
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
