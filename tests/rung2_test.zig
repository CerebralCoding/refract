const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const photon = refract.photon;
const generation = refract.generation;
const metal = refract.metal;
const training = refract.training;
const conversion = refract.conversion;
const cli = refract.cli;
const reference = refract.reference;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn quantizeRowI8Ref(src: []const f32, dst_q: []i8) f32 {
    var absmax: f32 = 0.0;
    for (src) |v| {
        const a = @abs(v);
        if (a > absmax) absmax = a;
    }
    if (absmax == 0.0) {
        @memset(dst_q, 0);
        return 0.0;
    }
    const scale = absmax / 127.0;
    const inv_scale = 127.0 / absmax;
    for (src, 0..) |v, d| {
        const r = @round(v * inv_scale);
        const clamped = std.math.clamp(r, -127.0, 127.0);
        dst_q[d] = @intFromFloat(clamped);
    }
    return scale;
}

fn cpuCausalSdpaRef(
    allocator: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    q_len: usize,
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    q_pos_offset: usize,
    out: []f32,
) !void {
    const group_size = n_heads / n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const scores = try allocator.alloc(f32, kv_len);
    defer allocator.free(scores);

    for (0..q_len) |qi| {
        const valid_kv = @min(kv_len, q_pos_offset + qi + 1);
        for (0..n_heads) |h| {
            const kvh = h / group_size;
            const q_row = q[(qi * n_heads + h) * head_dim ..][0..head_dim];
            const out_row = out[(qi * n_heads + h) * head_dim ..][0..head_dim];

            var max_s: f32 = -std.math.inf(f32);
            for (0..valid_kv) |kp| {
                const k_row = k[(kp * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                var dot: f32 = 0.0;
                for (0..head_dim) |d| dot += q_row[d] * k_row[d];
                const s = dot * scale;
                scores[kp] = s;
                if (s > max_s) max_s = s;
            }
            var sum_exp: f32 = 0.0;
            for (0..valid_kv) |kp| {
                const w = @exp(scores[kp] - max_s);
                scores[kp] = w;
                sum_exp += w;
            }
            const inv_sum: f32 = 1.0 / sum_exp;
            @memset(out_row, 0.0);
            for (0..valid_kv) |kp| {
                const p = scores[kp] * inv_sum;
                const v_row = v[(kp * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                for (0..head_dim) |d| out_row[d] += p * v_row[d];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1. INT8 KV Append + Fused Causal SDPA CPU-vs-Metal Parity (Prefill + Decode + head_dim > 256)
// ---------------------------------------------------------------------------

test "Rung 2 INT8 KV append & causal SDPA Metal vs dequantized CPU parity (<= 1e-4) and causality" {
    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch {};
        device.deinit();
    }
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var rng = reference.DeterministicRng.init(202602);

    // Test both fast online-softmax path (`head_dim = 64 <= 256`) and general two-pass fallback (`head_dim = 320 > 256`)
    for ([_]usize{ 64, 320 }) |head_dim| {
        const n_heads: usize = 6;
        const n_kv_heads: usize = 2;
        const max_seq: usize = 24;
        const pref_len: usize = 11;
        const dec_pos: usize = pref_len;

        const q_pref = try testing.allocator.alloc(f32, pref_len * n_heads * head_dim);
        defer testing.allocator.free(q_pref);
        const k_pref = try testing.allocator.alloc(f32, pref_len * n_kv_heads * head_dim);
        defer testing.allocator.free(k_pref);
        const v_pref = try testing.allocator.alloc(f32, pref_len * n_kv_heads * head_dim);
        defer testing.allocator.free(v_pref);

        for (q_pref) |*x| x.* = rng.nextUniform(-1.5, 1.5);
        for (k_pref) |*x| x.* = rng.nextUniform(-1.5, 1.5);
        for (v_pref) |*x| x.* = rng.nextUniform(-1.5, 1.5);
        // Test exact all-zero edge case on head 0 of position 2
        @memset(k_pref[(2 * n_kv_heads + 0) * head_dim ..][0..head_dim], 0.0);
        @memset(v_pref[(2 * n_kv_heads + 0) * head_dim ..][0..head_dim], 0.0);

        const q_dec = try testing.allocator.alloc(f32, n_heads * head_dim);
        defer testing.allocator.free(q_dec);
        const k_dec = try testing.allocator.alloc(f32, n_kv_heads * head_dim);
        defer testing.allocator.free(k_dec);
        const v_dec = try testing.allocator.alloc(f32, n_kv_heads * head_dim);
        defer testing.allocator.free(v_dec);
        for (q_dec) |*x| x.* = rng.nextUniform(-1.5, 1.5);
        for (k_dec) |*x| x.* = rng.nextUniform(-1.5, 1.5);
        for (v_dec) |*x| x.* = rng.nextUniform(-1.5, 1.5);

        // CPU reference: quantize -> dequantize K & V, then exact FP32 SDPA
        const kv_total = (pref_len + 1) * n_kv_heads * head_dim;
        const k_fp32_all = try testing.allocator.alloc(f32, kv_total);
        defer testing.allocator.free(k_fp32_all);
        const v_fp32_all = try testing.allocator.alloc(f32, kv_total);
        defer testing.allocator.free(v_fp32_all);
        @memcpy(k_fp32_all[0 .. pref_len * n_kv_heads * head_dim], k_pref);
        @memcpy(v_fp32_all[0 .. pref_len * n_kv_heads * head_dim], v_pref);
        @memcpy(k_fp32_all[pref_len * n_kv_heads * head_dim ..], k_dec);
        @memcpy(v_fp32_all[pref_len * n_kv_heads * head_dim ..], v_dec);

        const k_deq_all = try testing.allocator.alloc(f32, kv_total);
        defer testing.allocator.free(k_deq_all);
        const v_deq_all = try testing.allocator.alloc(f32, kv_total);
        defer testing.allocator.free(v_deq_all);
        const tmp_q = try testing.allocator.alloc(i8, head_dim);
        defer testing.allocator.free(tmp_q);

        for (0..pref_len + 1) |pos| {
            for (0..n_kv_heads) |kvh| {
                const off = (pos * n_kv_heads + kvh) * head_dim;
                const ks = quantizeRowI8Ref(k_fp32_all[off .. off + head_dim], tmp_q);
                for (0..head_dim) |d| k_deq_all[off + d] = @as(f32, @floatFromInt(tmp_q[d])) * ks;
                const vs = quantizeRowI8Ref(v_fp32_all[off .. off + head_dim], tmp_q);
                for (0..head_dim) |d| v_deq_all[off + d] = @as(f32, @floatFromInt(tmp_q[d])) * vs;
            }
        }

        const cpu_pref_deq = try testing.allocator.alloc(f32, pref_len * n_heads * head_dim);
        defer testing.allocator.free(cpu_pref_deq);
        const cpu_pref_fp32 = try testing.allocator.alloc(f32, pref_len * n_heads * head_dim);
        defer testing.allocator.free(cpu_pref_fp32);
        try cpuCausalSdpaRef(testing.allocator, q_pref, k_deq_all, v_deq_all, pref_len, pref_len, n_heads, n_kv_heads, head_dim, 0, cpu_pref_deq);
        try cpuCausalSdpaRef(testing.allocator, q_pref, k_fp32_all, v_fp32_all, pref_len, pref_len, n_heads, n_kv_heads, head_dim, 0, cpu_pref_fp32);

        const cpu_dec_deq = try testing.allocator.alloc(f32, n_heads * head_dim);
        defer testing.allocator.free(cpu_dec_deq);
        const cpu_dec_fp32 = try testing.allocator.alloc(f32, n_heads * head_dim);
        defer testing.allocator.free(cpu_dec_fp32);
        try cpuCausalSdpaRef(testing.allocator, q_dec, k_deq_all, v_deq_all, 1, pref_len + 1, n_heads, n_kv_heads, head_dim, dec_pos, cpu_dec_deq);
        try cpuCausalSdpaRef(testing.allocator, q_dec, k_fp32_all, v_fp32_all, 1, pref_len + 1, n_heads, n_kv_heads, head_dim, dec_pos, cpu_dec_fp32);

        // GPU buffers (poison unused future cache slots to prove strict causal masking)
        var q_pref_buf = try device.allocShared(q_pref.len * @sizeOf(f32));
        defer q_pref_buf.deinit();
        try q_pref_buf.writeSlice(f32, q_pref);

        var k_pref_buf = try device.allocShared(k_pref.len * @sizeOf(f32));
        defer k_pref_buf.deinit();
        try k_pref_buf.writeSlice(f32, k_pref);

        var v_pref_buf = try device.allocShared(v_pref.len * @sizeOf(f32));
        defer v_pref_buf.deinit();
        try v_pref_buf.writeSlice(f32, v_pref);

        var q_dec_buf = try device.allocShared(q_dec.len * @sizeOf(f32));
        defer q_dec_buf.deinit();
        try q_dec_buf.writeSlice(f32, q_dec);

        var k_dec_buf = try device.allocShared(k_dec.len * @sizeOf(f32));
        defer k_dec_buf.deinit();
        try k_dec_buf.writeSlice(f32, k_dec);

        var v_dec_buf = try device.allocShared(v_dec.len * @sizeOf(f32));
        defer v_dec_buf.deinit();
        try v_dec_buf.writeSlice(f32, v_dec);

        var k_cache_buf = try device.allocShared(max_seq * n_kv_heads * head_dim * @sizeOf(i8));
        defer k_cache_buf.deinit();
        @memset(try k_cache_buf.asBytesMut(), 127);

        var v_cache_buf = try device.allocShared(max_seq * n_kv_heads * head_dim * @sizeOf(i8));
        defer v_cache_buf.deinit();
        @memset(try v_cache_buf.asBytesMut(), 127);

        var k_scales_buf = try device.allocShared(max_seq * n_kv_heads * @sizeOf(f32));
        defer k_scales_buf.deinit();
        @memset(try k_scales_buf.asSliceMut(f32), std.math.nan(f32));

        var v_scales_buf = try device.allocShared(max_seq * n_kv_heads * @sizeOf(f32));
        defer v_scales_buf.deinit();
        @memset(try v_scales_buf.asSliceMut(f32), std.math.nan(f32));

        var out_pref_buf = try device.allocShared(q_pref.len * @sizeOf(f32));
        defer out_pref_buf.deinit();
        var out_dec_buf = try device.allocShared(q_dec.len * @sizeOf(f32));
        defer out_dec_buf.deinit();

        // Execute prefill append + SDPA, then decode append + SDPA in ONE command buffer
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            try kernels.encodeKvCacheAppendI8(
                &enc,
                metal.BufferSlice.whole(&k_pref_buf),
                metal.BufferSlice.whole(&v_pref_buf),
                metal.BufferSlice.whole(&k_cache_buf),
                metal.BufferSlice.whole(&v_cache_buf),
                metal.BufferSlice.whole(&k_scales_buf),
                metal.BufferSlice.whole(&v_scales_buf),
                pref_len,
                n_kv_heads,
                head_dim,
                0,
                max_seq,
            );
            enc.memoryBarrier();
            try kernels.encodeCausalSdpaKvI8(
                &enc,
                metal.BufferSlice.whole(&q_pref_buf),
                metal.BufferSlice.whole(&k_cache_buf),
                metal.BufferSlice.whole(&v_cache_buf),
                metal.BufferSlice.whole(&k_scales_buf),
                metal.BufferSlice.whole(&v_scales_buf),
                metal.BufferSlice.whole(&out_pref_buf),
                pref_len,
                pref_len,
                n_heads,
                n_kv_heads,
                head_dim,
                0,
            );
            enc.memoryBarrier();
            try kernels.encodeKvCacheAppendI8(
                &enc,
                metal.BufferSlice.whole(&k_dec_buf),
                metal.BufferSlice.whole(&v_dec_buf),
                metal.BufferSlice.whole(&k_cache_buf),
                metal.BufferSlice.whole(&v_cache_buf),
                metal.BufferSlice.whole(&k_scales_buf),
                metal.BufferSlice.whole(&v_scales_buf),
                1,
                n_kv_heads,
                head_dim,
                dec_pos,
                max_seq,
            );
            enc.memoryBarrier();
            try kernels.encodeCausalSdpaKvI8(
                &enc,
                metal.BufferSlice.whole(&q_dec_buf),
                metal.BufferSlice.whole(&k_cache_buf),
                metal.BufferSlice.whole(&v_cache_buf),
                metal.BufferSlice.whole(&k_scales_buf),
                metal.BufferSlice.whole(&v_scales_buf),
                metal.BufferSlice.whole(&out_dec_buf),
                1,
                pref_len + 1,
                n_heads,
                n_kv_heads,
                head_dim,
                dec_pos,
            );
            enc.end();
        }
        _ = try metal.PhotonKernelLib.submitAndProfile(&cmd, null, "test_kv_i8_sdpa");

        const gpu_pref = try out_pref_buf.asSliceConst(f32);
        const gpu_dec = try out_dec_buf.asSliceConst(f32);

        // Strict parity against dequantized-INT8 CPU reference (<= 1e-4) + no NaN leakage from poisoned future slots
        const pref_err_deq = maxAbsDiff(gpu_pref, cpu_pref_deq);
        const dec_err_deq = maxAbsDiff(gpu_dec, cpu_dec_deq);
        try testing.expect(pref_err_deq <= 1e-4);
        try testing.expect(dec_err_deq <= 1e-4);

        // Tight quantization fidelity against exact FP32 KV reference
        const pref_err_fp32 = maxAbsDiff(gpu_pref, cpu_pref_fp32);
        const dec_err_fp32 = maxAbsDiff(gpu_dec, cpu_dec_fp32);
        try testing.expect(pref_err_fp32 < 0.05);
        try testing.expect(dec_err_fp32 < 0.05);
    }
}

// ---------------------------------------------------------------------------
// 2. MetalSession INT8 Global KV Scaling (~3.8x at T=8192) + RecGen Release + Zero Leaks
// ---------------------------------------------------------------------------

test "Rung 2 MetalSession INT8 enc_kv ~3.8x reduction at T=8192, RecGen 0 lower dispatches, live_buffer_count == 0" {
    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch {};
        device.deinit();
    }
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    // Match SmolLM2-135M head_dim=64 & n_kv_heads=3 geometry for exact ~3.76x compression proof!
    const cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 64,
        .d_0_enc = 48,
        .d_model = 192,
        .d_ff = 256,
        .n_heads = 3,
        .n_kv_heads = 3,
        .head_dim = 64,
        .n_layers = 2,
        .local_swa_window = 16,
    });

    var weights = try reference.initSyntheticWeights(testing.allocator, cfg, 9201);
    defer weights.deinit();

    var gpu_w_f32 = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &weights, .{});
    defer gpu_w_f32.deinit();
    var gpu_w_i8 = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &weights, .{});
    defer gpu_w_i8.deinit();

    const sess_cfg = generation.SessionConfig{
        .mode = .rec_gen,
        .max_context_tokens = 8192,
        .retain_encoder_for_multiturn = true,
        .sampling = .{ .mode = .greedy, .seed = 0 },
    };

    var sess_f32 = try metal.MetalSession.initWithKvPrecision(testing.allocator, &device, &kernels, null, &gpu_w_f32, sess_cfg, .f32);
    defer sess_f32.deinit();
    var sess_i8 = try metal.MetalSession.initWithKvPrecision(testing.allocator, &device, &kernels, null, &gpu_w_i8, sess_cfg, .i8);
    defer sess_i8.deinit();

    const mem_f32_pre = sess_f32.memoryReport();
    const mem_i8_pre = sess_i8.memoryReport();

    // Verify ~3.76x reduction on coarse global enc_kv_allocated_bytes at T = 8,192
    const alloc_ratio = @as(f64, @floatFromInt(mem_f32_pre.enc_kv_allocated_bytes)) /
        @as(f64, @floatFromInt(mem_i8_pre.enc_kv_allocated_bytes));
    try testing.expect(alloc_ratio >= 3.6 and alloc_ratio <= 3.9);

    // Local O(1) dec_kv & swa_kv remain exact FP32 (identical byte footprint)
    try testing.expectEqual(mem_f32_pre.dec_kv_allocated_bytes, mem_i8_pre.dec_kv_allocated_bytes);
    try testing.expectEqual(sess_f32.swaKvAllocatedBytes(), sess_i8.swaKvAllocatedBytes());

    const prompt = [_]u32{ 3, 17, 42, 9, 1, 28, 55, 11, 4, 33, 22, 6, 19, 41, 8, 25, 12, 5, 37, 2 };
    try sess_f32.prefill(&prompt);
    try sess_i8.prefill(&prompt);

    const logits_f32_pre = try sess_f32.nextLogits();
    const logits_i8_pre = try sess_i8.nextLogits();
    const prefill_diff = maxAbsDiff(logits_f32_pre, logits_i8_pre);
    try testing.expect(std.math.isFinite(prefill_diff));
    try testing.expect(prefill_diff < 0.05);

    // Verify logical active enc_kv ratio post-prefill
    const mem_f32_post = sess_f32.memoryReport();
    const mem_i8_post = sess_i8.memoryReport();
    const logical_ratio = @as(f64, @floatFromInt(mem_f32_post.enc_kv_logical_bytes)) /
        @as(f64, @floatFromInt(mem_i8_post.enc_kv_logical_bytes));
    try testing.expect(logical_ratio >= 3.7 and logical_ratio <= 3.85);

    // Physically release lower encoders in RecGen on both sessions
    const rel_f32 = sess_f32.releaseLowerEncodersAndWeights(&gpu_w_f32);
    const rel_i8 = sess_i8.releaseLowerEncodersAndWeights(&gpu_w_i8);
    try testing.expect(rel_f32.totalAllocatedBytesReleased() > 0);
    try testing.expect(rel_i8.totalAllocatedBytesReleased() > 0);
    try testing.expect(gpu_w_i8.lowerEncodersReleased());

    // Post-release top-level KV^(2) allocation ratio remains ~3.76x smaller!
    const top_ratio = @as(f64, @floatFromInt(sess_f32.memoryReport().top_enc_kv_allocated_bytes)) /
        @as(f64, @floatFromInt(sess_i8.memoryReport().top_enc_kv_allocated_bytes));
    try testing.expect(top_ratio >= 3.6 and top_ratio <= 3.9);

    // Decode 24 tokens (crosses meta-chunk boundary + wraps W=16 SWA ring!) with 0 lower-encoder dispatches
    var gen_f32 = try sess_f32.generate(testing.allocator, .{ .max_new_tokens = 24, .capture_pre_sample_logits = true });
    defer gen_f32.deinit();
    var gen_i8 = try sess_i8.generate(testing.allocator, .{ .max_new_tokens = 24, .capture_pre_sample_logits = true });
    defer gen_i8.deinit();

    try testing.expectEqual(@as(u64, 0), sess_i8.gpu_stats.lower_encoder_decode_dispatches);
    try testing.expectEqual(@as(usize, 24), gen_i8.tokens.len);
    const dec_diff = maxAbsDiff(gen_f32.pre_sample_logits.?, gen_i8.pre_sample_logits.?);
    try testing.expect(std.math.isFinite(dec_diff));
    try testing.expect(dec_diff < 0.25);
}

// ---------------------------------------------------------------------------
// 3. JEPA Smooth-L1 L_rec Finite-Difference Gradient Check (<= 1e-3) + Scheduled Rollout Test
// ---------------------------------------------------------------------------

test "Rung 2 jepa-smooth-l1 loss & gradient finite-difference check (<= 1e-3) and Metal parity" {
    // 3a. Direct unit-level finite-difference check covering both |e| < beta and |e| > beta
    {
        const loss_cfg = photon.LossConfig{
            .alpha = 1.0,
            .rec_loss_mode = .jepa_smooth_l1,
            .rec_cos_weight = 1.0,
            .rec_l1_weight = 1.0,
            .rec_smooth_l1_beta = 0.5,
            .stop_grad_target = false,
        };
        var pred = [_]f32{ 0.15, -1.40, 0.85, -0.25, 2.10, -0.05, 0.60, -0.95 };
        var tgt = [_]f32{ -0.10, 0.30, 0.55, 0.45, -0.20, -0.12, -0.70, 0.80 };

        var g_pred: [8]f32 = @splat(0.0);
        var g_tgt: [8]f32 = @splat(0.0);
        training.autograd.recUnitLossBackward(&pred, &tgt, loss_cfg, 1.0, &g_pred, &g_tgt);

        const eps: f32 = 1e-3;
        for (0..pred.len) |i| {
            const orig = pred[i];
            pred[i] = orig + eps;
            const lp = photon.loss.recUnitLoss(&pred, &tgt, loss_cfg);
            pred[i] = orig - eps;
            const lm = photon.loss.recUnitLoss(&pred, &tgt, loss_cfg);
            pred[i] = orig;
            const fd = (lp - lm) / (2.0 * eps);
            try testing.expect(@abs(fd - g_pred[i]) <= 5e-4);
        }
        for (0..tgt.len) |i| {
            const orig = tgt[i];
            tgt[i] = orig + eps;
            const lp = photon.loss.recUnitLoss(&pred, &tgt, loss_cfg);
            tgt[i] = orig - eps;
            const lm = photon.loss.recUnitLoss(&pred, &tgt, loss_cfg);
            tgt[i] = orig;
            const fd = (lp - lm) / (2.0 * eps);
            try testing.expect(@abs(fd - g_tgt[i]) <= 5e-4);
        }
    }

    // 3b. End-to-end CPU-vs-Metal parity (W=0) AND finite-difference gradient check (<= 1e-3) on W=0 & W=4
    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch {};
        device.deinit();
    }
    var train_kernels = try metal.TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    const tokens = [_]u32{ 1, 5, 3, 12, 7, 2, 9, 4, 14, 6, 8, 11 };
    const d_cfg = conversion.calibrate.DistillLossConfig{
        .lambda_ce = 1.0,
        .lambda_kl = 0.0,
        .temperature = 2.0,
        .loss_cfg = .{
            .alpha = 0.5,
            .stop_grad_target = true,
            .rec_loss_mode = .jepa_smooth_l1,
            .rec_cos_weight = 1.0,
            .rec_l1_weight = 1.0,
            .rec_smooth_l1_beta = 1.0,
            .rec_ema_decay = 0.0,
        },
    };

    for ([_]u32{ 0, 4 }) |swa_w| {
        const cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
            .vocab_size = 16,
            .d_0_enc = 8,
            .d_model = 16,
            .d_ff = 32,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 4,
            .n_layers = 2,
            .local_swa_window = swa_w,
        });
        var weights = try reference.initSyntheticWeights(testing.allocator, cfg, 9301 + swa_w);
        defer weights.deinit();

        const mask = conversion.calibrate.TrainableMask.phase2FullBackbone(&cfg, true);

        var metal_grads = try photon.PhotonWeights.allocZeroed(testing.allocator, cfg);
        defer metal_grads.deinit();
        const metal_res = try conversion.metal_distill.photonForwardBackwardDistillMetal(
            testing.allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &weights,
            &mask,
            &metal_grads,
            &tokens,
            null,
            null,
            0,
            d_cfg,
            1.0,
        );

        const conv2_g_metal = try metal_grads.levels[1].converter.weight.asSliceConst(f32);

        if (swa_w == 0) {
            var cpu_grads = try conversion.calibrate.MaskedGrads.allocZeroed(testing.allocator, &cfg, &mask);
            defer cpu_grads.deinit();
            const cpu_res = try conversion.calibrate.photonForwardBackwardDistill(
                testing.allocator,
                &weights,
                &cpu_grads,
                &tokens,
                null,
                null,
                0,
                d_cfg,
                1.0,
            );
            try testing.expect(@abs(cpu_res.token_nll - metal_res.token_nll) <= 1e-4);
            try testing.expect(@abs(cpu_res.rec_loss - metal_res.rec_loss) <= 1e-4);
            try testing.expect(maxAbsDiff(cpu_grads.levels[1].conv_w.?, conv2_g_metal) <= 1e-4);
        }

        // Finite-difference check on converter[1] (lvl=1, directly upstream of dec[2] & JEPA L_rec) <= 1e-3
        var w_mut = try weights.clone(testing.allocator);
        defer w_mut.deinit();
        const conv2_w = try w_mut.levels[1].converter.weight.asSliceMut(f32);
        const eps: f32 = 1e-3;
        const probe_indices = [_]usize{ 0, 7, 19, 43, 91 };
        var eval_eng = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(
            testing.allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            cfg,
            .f32,
        );
        defer eval_eng.deinit();

        const batch_one = [_][]const u32{&tokens};
        for (probe_indices) |idx| {
            const orig = conv2_w[idx];
            conv2_w[idx] = orig + eps;
            try eval_eng.uploadWeights(&w_mut);
            const rp = try eval_eng.forwardBackwardBatchDistill(&batch_one, &mask, .none, d_cfg, 1.0, false);
            const lp = rp.token_nll + @as(f64, @floatCast(d_cfg.loss_cfg.alpha)) * rp.rec_loss;

            conv2_w[idx] = orig - eps;
            try eval_eng.uploadWeights(&w_mut);
            const rm = try eval_eng.forwardBackwardBatchDistill(&batch_one, &mask, .none, d_cfg, 1.0, false);
            const lm = rm.token_nll + @as(f64, @floatCast(d_cfg.loss_cfg.alpha)) * rm.rec_loss;

            conv2_w[idx] = orig;
            const fd: f32 = @floatCast((lp - lm) / (2.0 * @as(f64, eps)));
            try testing.expect(@abs(fd - conv2_g_metal[idx]) <= 1e-3);
        }
    }
}

test "Rung 2 deterministic scheduled rollout (p=0.5) + JEPA/EMA training step + coarse-prefix ablation" {
    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch {};
        device.deinit();
    }
    var train_kernels = try metal.TrainKernelLib.init(&device);
    defer train_kernels.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    const cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 16,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 4,
        .n_layers = 2,
        .local_swa_window = 4,
    });
    var w_a = try reference.initSyntheticWeights(testing.allocator, cfg, 9401);
    defer w_a.deinit();
    var w_b = try w_a.clone(testing.allocator);
    defer w_b.deinit();

    const win0 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0 };
    const win1 = [_]u32{ 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0 };
    const windows = [_][]const u32{ &win0, &win1 };

    const mask = conversion.calibrate.TrainableMask.phase2FullBackbone(&cfg, false);
    const run_cfg = conversion.metal_distill.MetalDistillConfig{
        .steps = 6,
        .batch_size = 2,
        .seed = 777,
        .adapter_lr = 1e-3,
        .min_lr = 1e-4,
        .backbone_lr_scale = 0.25,
        .warmup_steps = 1,
        .distill = .{
            .lambda_ce = 1.0,
            .lambda_kl = 0.0,
            .temperature = 2.0,
            .loss_cfg = .{
                .alpha = 0.25,
                .stop_grad_target = true,
                .rec_loss_mode = .jepa_smooth_l1,
                .rec_ema_decay = 0.99,
            },
        },
        .log_every = 0,
        .eval_every = 0,
        .precision = .f32,
        .rec_scheduled_p = 0.5,
    };

    const sum_a = try conversion.metal_distill.calibratePhotonMetal(
        testing.allocator,
        &device,
        &train_kernels,
        &photon_kernels,
        null,
        &w_a,
        mask,
        &windows,
        null,
        null,
        &windows,
        run_cfg,
        null,
    );
    const sum_b = try conversion.metal_distill.calibratePhotonMetal(
        testing.allocator,
        &device,
        &train_kernels,
        &photon_kernels,
        null,
        &w_b,
        mask,
        &windows,
        null,
        null,
        &windows,
        run_cfg,
        null,
    );

    try testing.expect(std.math.isFinite(sum_a.val_eval.token_nll));
    try testing.expect(std.math.isFinite(sum_a.val_eval.rec_loss));
    try testing.expectEqual(@as(f64, sum_a.val_eval.token_nll), sum_b.val_eval.token_nll);
    try testing.expectEqual(
        @as(f32, 0.0),
        maxAbsDiff(
            try w_a.levels[1].converter.weight.asSliceConst(f32),
            try w_b.levels[1].converter.weight.asSliceConst(f32),
        ),
    );

    // Verify coarse-prefix zeroing ablation (`conv[1] ON` vs `conv[1] ZEROED`) produces distinct NLL
    var eval_eng = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(
        testing.allocator,
        &device,
        &train_kernels,
        &photon_kernels,
        null,
        cfg,
        .f32,
    );
    defer eval_eng.deinit();
    try eval_eng.uploadWeights(&w_a);
    const ev_on = try eval_eng.evalWindowsMetalWithOptions(&windows, .{ .alpha = 0.25 }, 2, false);
    const ev_off = try eval_eng.evalWindowsMetalWithOptions(&windows, .{ .alpha = 0.25 }, 2, true);
    try testing.expect(std.math.isFinite(ev_on.token_nll));
    try testing.expect(std.math.isFinite(ev_off.token_nll));
    try testing.expect(@abs(ev_on.token_nll - ev_off.token_nll) > 1e-4);
}

// ---------------------------------------------------------------------------
// 4. CLI `--kv-quant <f32|i8>` Parsing & CPU-Backend Rejection Tests
// ---------------------------------------------------------------------------

test "Rung 2 CLI --kv-quant parsing, CPU rejection, and usage documentation" {
    {
        const cmd = try cli.parseArgs(&.{
            "generate",
            "--model",
            "m.rfrt",
            "--prompt",
            "hello",
            "--mode",
            "recgen",
            "--kv-quant",
            "i8",
        });
        try testing.expectEqual(metal.KvPrecision.i8, cmd.generate.kv_quant);
        try testing.expectEqual(cli.Backend.metal, cmd.generate.backend);
    }
    {
        const cmd = try cli.parseArgs(&.{
            "generate",
            "--model",
            "m.rfrt",
            "--prompt",
            "hello",
            "--backend",
            "cpu",
            "--kv-quant",
            "f32",
        });
        try testing.expectEqual(metal.KvPrecision.f32, cmd.generate.kv_quant);
        try testing.expectEqual(cli.Backend.cpu, cmd.generate.backend);
    }
    try testing.expectError(
        error.InvalidArgument,
        cli.parseArgs(&.{
            "generate",
            "--model",
            "m.rfrt",
            "--prompt",
            "hello",
            "--backend",
            "cpu",
            "--kv-quant",
            "i8",
        }),
    );
    try testing.expectError(
        error.InvalidArgument,
        cli.parseArgs(&.{
            "generate",
            "--model",
            "m.rfrt",
            "--prompt",
            "hello",
            "--kv-quant",
            "fp4",
        }),
    );

    var buf: std.Io.Writer.Allocating = .init(testing.allocator);
    defer buf.deinit();
    try cli.printUsage(&buf.writer);
    try testing.expect(std.mem.indexOf(u8, buf.written(), "--kv-quant <f32|i8>") != null);
}
