const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const photon = refract.photon;
const reference = refract.reference;
const gen = refract.generation;
const metal = refract.metal;
const sched = refract.scheduler;

const PhotonConfig = photon.PhotonConfig;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const BufferSlice = metal.BufferSlice;
const ConcurrentScheduler = sched.ConcurrentScheduler;

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var worst: f64 = 0.0;
    for (a, b) |x, y| {
        const d: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (d > worst) worst = d;
    }
    return worst;
}

fn makeRecallConfig() PhotonConfig {
    return PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 128,
        .d_0_enc = 16,
        .d_model = 64,
        .d_ff = 128,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 16,
        .n_layers = 2,
        .local_swa_window = 16,
        .sparse_recall_top_k = 4,
        .lightning_indexer_dim = 32,
        .lightning_indexer_heads = 2,
    }) catch unreachable;
}

test "perf_batch: batched 2-stage GPU argmax_f32 matches CPU across rows with tie-breaking and isolated non-finite detection" {
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const rows: usize = 8;
        const vocab: usize = 4099; // odd non-power-of-two

        var logits_buf = try device.allocShared(rows * vocab * @sizeOf(f32));
        defer logits_buf.deinit();
        var blk_vals = try device.allocPrivate(rows * metal.photon_kernels.ARGMAX_MAX_BLOCKS * @sizeOf(f32));
        defer blk_vals.deinit();
        var blk_idxs = try device.allocPrivate(rows * metal.photon_kernels.ARGMAX_MAX_BLOCKS * @sizeOf(u32));
        defer blk_idxs.deinit();
        var out_toks = try device.allocShared(rows * @sizeOf(u32));
        defer out_toks.deinit();

        const data = try logits_buf.asSliceMut(f32);
        var prng = std.Random.DefaultPrng.init(20260701);
        const rng = prng.random();
        for (data) |*v| v.* = (rng.float(f32) - 0.5) * 20.0;

        // Row 0: exact tie at indices 37 and 3991 -> lowest index 37 must win!
        data[0 * vocab + 37] = 99.5;
        data[0 * vocab + 3991] = 99.5;
        // Row 3: NaN injected -> row 3 must return sentinel without contaminating other rows!
        data[3 * vocab + 1024] = std.math.nan(f32);
        // Row 5: +Inf injected -> row 5 must return sentinel without contaminating other rows!
        data[5 * vocab + 2048] = std.math.inf(f32);
        // Row 7: unique max at last element
        data[7 * vocab + (vocab - 1)] = 123.25;

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoder();
            try kernels.encodeArgmaxBatched(
                &enc,
                BufferSlice.whole(&logits_buf),
                BufferSlice.whole(&blk_vals),
                BufferSlice.whole(&blk_idxs),
                BufferSlice.whole(&out_toks),
                rows,
                vocab,
            );
            enc.end();
        }
        _ = try PhotonKernelLib.submitAndProfile(&cmd, null, "test_argmax_batched");

        const gpu_out = try out_toks.asSliceConst(u32);
        for (0..rows) |r| {
            if (r == 3 or r == 5) {
                try testing.expectEqual(metal.photon_kernels.ARGMAX_NON_FINITE_SENTINEL, gpu_out[r]);
            } else {
                const cpu_tok = try gen.sampleGreedy(data[r * vocab .. (r + 1) * vocab]);
                try testing.expectEqual(cpu_tok, gpu_out[r]);
            }
        }
        try testing.expectEqual(@as(u32, 37), gpu_out[0]);
        try testing.expectEqual(@as(u32, vocab - 1), gpu_out[7]);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "perf_batch: Apple M5 NAX W8A16 small-M tiles (16x64, 32x64, 64x64) numerical parity across M = 4..32" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var int8 = try Int8KernelLib.init(&device);
    defer int8.deinit();

    if (!int8.hasNaxF16()) return;

    const live_before = device.accounting.live_buffer_count;
    {
        const n: usize = 195; // odd N crossing 64-col tiles
        const k: usize = 131; // odd K
        const w_f32 = try allocator.alloc(f32, n * k);
        defer allocator.free(w_f32);
        const bias = try allocator.alloc(f32, n);
        defer allocator.free(bias);

        var prng = std.Random.DefaultPrng.init(20260702);
        const rng = prng.random();
        for (w_f32) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
        for (bias) |*b| b.* = (rng.float(f32) - 0.5) * 0.2;

        var q = try core.quant.quantizeRowWiseI8(allocator, w_f32, n, k);
        defer q.deinit();
        var mw = try metal.int8_kernels.MetalQuantizedMatrixI8.upload(&device, &q, .private);
        defer mw.deinit();
        var b_buf = try device.allocShared(n * @sizeOf(f32));
        defer b_buf.deinit();
        try b_buf.writeSlice(f32, bias);

        for ([_]usize{ 4, 6, 8, 16, 24, 32 }) |m| {
            const x_f32 = try allocator.alloc(f32, m * k);
            defer allocator.free(x_f32);
            for (x_f32) |*v| v.* = (rng.float(f32) - 0.5) * 1.5;

            var x_buf = try device.allocShared(m * k * @sizeOf(f32));
            defer x_buf.deinit();
            try x_buf.writeSlice(f32, x_f32);
            var x16_buf = try device.allocPrivate(m * k * @sizeOf(u16));
            defer x16_buf.deinit();
            var out_buf = try device.allocShared(m * n * @sizeOf(f32));
            defer out_buf.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                try int8.encodeCastF32ToF16(&enc, BufferSlice.whole(&x_buf), BufferSlice.whole(&x16_buf), m * k);
                enc.memoryBarrier();
                try int8.encodeMatmulNaxPerRowF16(
                    &enc,
                    BufferSlice.whole(&x16_buf),
                    mw.weightsSlice(),
                    mw.scalesSlice(),
                    BufferSlice.whole(&b_buf),
                    BufferSlice.whole(&out_buf),
                    m,
                    n,
                    k,
                );
                enc.end();
            }
            _ = try Int8KernelLib.submitAndProfile(&cmd, null, "test_nax_f16_tiles");

            const gpu_out = try out_buf.asSliceConst(f32);
            var worst: f64 = 0.0;
            for (0..m) |mi| {
                for (0..n) |ni| {
                    var acc: f64 = 0.0;
                    for (0..k) |ki| {
                        const xh: f16 = @floatCast(x_f32[mi * k + ki]);
                        acc += @as(f64, @floatCast(xh)) * @as(f64, @floatFromInt(q.data[ni * k + ki]));
                    }
                    const ref = acc * @as(f64, q.scales[ni]) + @as(f64, bias[ni]);
                    const err = @abs(ref - @as(f64, gpu_out[mi * n + ni]));
                    if (err > worst) worst = err;
                }
            }
            try testing.expect(worst <= 1e-4);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "perf_batch: RecGen batched_nax c=4 & c=8 staggered rollovers + K=4 recall + lower release match solo (f32 & i8-nax16)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8 = try Int8KernelLib.init(&device);
    defer int8.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const cfg = makeRecallConfig(); // L=2, C=[4,4], B=16, W=16, K=4, H=16 halo
        var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 77001);
        defer cpu_weights.deinit();

        const max_c: usize = 8;
        const decode_steps: usize = 22; // crosses multiple C_1=4 and C_1*C_2=16 boundaries!

        // Distinct staggered prompt lengths (45..52 -> > W+B so K=4 recall + H=16 halo are active!)
        var prompts: [max_c][]u32 = undefined;
        var p_init: usize = 0;
        defer {
            for (0..p_init) |i| allocator.free(prompts[i]);
        }
        for (0..max_c) |i| {
            const p_len = 45 + i; // 45, 46, 47, 48, 49, 50, 51, 52 (all staggered mod 4 and mod 16!)
            prompts[i] = try reference.generateTokens(allocator, cfg.vocab_size, p_len, 77100 + i);
            p_init += 1;
        }

        const PrecisionCase = struct {
            prec: metal.photon_weights.WeightPrecision,
            kv: metal.KvPrecision,
            logit_tol: f64,
        };
        const cases = [_]PrecisionCase{
            .{ .prec = .f32, .kv = .f32, .logit_tol = 1e-4 },
            .{ .prec = .i8_row_f16, .kv = .i8, .logit_tol = 5e-2 },
        };

        for (cases) |tc| {
            // Compute exact solo baselines for all 8 prompts.
            var solo_tokens: [max_c][]u32 = undefined;
            var solo_logits: [max_c][]f32 = undefined;
            var s_init: usize = 0;
            defer {
                for (0..s_init) |i| {
                    allocator.free(solo_tokens[i]);
                    allocator.free(solo_logits[i]);
                }
            }

            {
                var solo_w = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{
                    .precision = tc.prec,
                });
                defer solo_w.deinit();

                for (0..max_c) |i| {
                    var solo = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &int8, &solo_w, .{
                        .mode = .rec_gen,
                        .max_context_tokens = 128,
                        .ignore_eos = true,
                        .retain_encoder_for_multiturn = false,
                        .sparse_recall_top_k_override = 4,
                        .sampling = .{ .mode = .greedy },
                    }, tc.kv);
                    defer solo.deinit();
                    try solo.prefill(prompts[i]);
                    var res = try solo.generate(allocator, .{
                        .max_new_tokens = decode_steps,
                        .capture_pre_sample_logits = true,
                    });
                    errdefer res.deinit();
                    try testing.expectEqual(@as(u64, 0), solo.gpu_stats.lower_encoder_decode_dispatches);
                    solo_tokens[i] = res.tokens;
                    solo_logits[i] = res.pre_sample_logits.?;
                    s_init += 1;
                }
            }

            // Test BOTH c = 4 and c = 8 in ExecutionMode.batched_nax with physical lower-encoder weight release!
            for ([_]usize{ 4, 8 }) |conc| {
                var batch_w = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{
                    .precision = tc.prec,
                });
                defer batch_w.deinit();

                var scheduler = try ConcurrentScheduler.init(allocator, &device, &kernels, &batch_w, .{
                    .max_concurrency = conc,
                    .execution_mode = .batched_nax,
                    .kv_precision = tc.kv,
                    .borrowed_int8_kernels = &int8,
                });
                defer scheduler.deinit();

                var req_ids: [max_c]u64 = undefined;
                for (0..conc) |i| {
                    req_ids[i] = try scheduler.submit(.{
                        .prompt = prompts[i],
                        .max_new_tokens = decode_steps,
                        .session_config = .{
                            .mode = .rec_gen,
                            .max_context_tokens = 128,
                            .ignore_eos = true,
                            .retain_encoder_for_multiturn = false,
                            .sparse_recall_top_k_override = 4,
                            .sampling = .{ .mode = .greedy },
                        },
                        .capture_pre_sample_logits = true,
                    });
                }

                // Prefill all sessions first, then physically release lower-encoder weights!
                const n_pref = try scheduler.prefillAdmitted();
                try testing.expectEqual(conc, n_pref);
                const w_rel = batch_w.releaseLowerEncoders();
                try testing.expect(w_rel.allocated_bytes_released > 0);
                try testing.expect(batch_w.lowerEncodersReleased());

                const m = try scheduler.runAll();
                try testing.expectEqual(@as(u64, conc), m.total_requests_completed);
                try testing.expectEqual(@as(u64, 0), m.total_requests_cancelled);
                try testing.expectEqual(conc, m.peak_concurrency);

                if (tc.prec == .i8_row_f16 and int8.hasNaxF16()) {
                    try testing.expect(scheduler.batchedGpuStats().int8_nax_f16_dispatches > 0);
                }

                for (0..conc) |i| {
                    const rm = try scheduler.requestMetrics(req_ids[i]);
                    try testing.expectEqual(@as(u64, 0), rm.gpu_stats.lower_encoder_decode_dispatches);
                    try testing.expectEqual(@as(u64, 0), rm.counters.enc_decode_invocations[0]);
                    try testing.expectEqual(@as(u64, 0), rm.counters.chunker_decode_invocations[0]);
                    try testing.expect(rm.counters.recall_materializations > 0);

                    const toks = try scheduler.requestTokens(req_ids[i]);
                    const logits = (try scheduler.requestCapturedLogits(req_ids[i])).?;
                    const diff = maxAbsDiff(solo_logits[i], logits);
                    try testing.expect(diff <= tc.logit_tol);
                    try testing.expectEqualSlices(u32, solo_tokens[i], toks);
                }
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "perf_batch: synchronized rollovers + fused_greedy_steps=4 match solo 100% identically (f32 & i8-nax16)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8 = try Int8KernelLib.init(&device);
    defer int8.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const cfg = makeRecallConfig();
        var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 77009);
        defer cpu_weights.deinit();

        const conc: usize = 8;
        const decode_steps: usize = 20;
        var prompts: [conc][]u32 = undefined;
        var p_init: usize = 0;
        defer {
            for (0..p_init) |i| allocator.free(prompts[i]);
        }
        // All 8 prompts have exact length 48 (synchronized C_1=4 and C_1*C_2=16 rollovers + K=4 recall!)
        for (0..conc) |i| {
            prompts[i] = try reference.generateTokens(allocator, cfg.vocab_size, 48, 77300 + i);
            p_init += 1;
        }

        for ([_]metal.photon_weights.WeightPrecision{ .f32, .i8_row_f16 }) |prec| {
            var gpu_w = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{
                .precision = prec,
            });
            defer gpu_w.deinit();

            var solo_tokens: [conc][]u32 = undefined;
            var s_init: usize = 0;
            defer {
                for (0..s_init) |i| allocator.free(solo_tokens[i]);
            }
            for (0..conc) |i| {
                var solo = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &int8, &gpu_w, .{
                    .mode = .rec_gen,
                    .max_context_tokens = 128,
                    .ignore_eos = true,
                    .sparse_recall_top_k_override = 4,
                    .sampling = .{ .mode = .greedy },
                }, if (prec == .i8_row_f16) .i8 else .f32);
                defer solo.deinit();
                try solo.prefill(prompts[i]);
                var res = try solo.generate(allocator, .{ .max_new_tokens = decode_steps });
                errdefer res.deinit();
                solo_tokens[i] = res.tokens;
                s_init += 1;
            }

            var scheduler = try ConcurrentScheduler.init(allocator, &device, &kernels, &gpu_w, .{
                .max_concurrency = conc,
                .execution_mode = .batched_nax,
                .kv_precision = if (prec == .i8_row_f16) .i8 else .f32,
                .borrowed_int8_kernels = &int8,
                .fused_greedy_steps = 4,
            });
            defer scheduler.deinit();

            var req_ids: [conc]u64 = undefined;
            for (0..conc) |i| {
                req_ids[i] = try scheduler.submit(.{
                    .prompt = prompts[i],
                    .max_new_tokens = decode_steps,
                    .session_config = .{
                        .mode = .rec_gen,
                        .max_context_tokens = 128,
                        .ignore_eos = true,
                        .sparse_recall_top_k_override = 4,
                        .sampling = .{ .mode = .greedy },
                    },
                });
            }

            const m = try scheduler.runAll();
            try testing.expectEqual(@as(u64, conc), m.total_requests_completed);
            // Fused 4-step CB must use strictly fewer CBs than 20 single-step CBs + 8 prefill CBs.
            try testing.expect(m.command_buffers_submitted < conc + decode_steps);

            for (0..conc) |i| {
                const toks = try scheduler.requestTokens(req_ids[i]);
                try testing.expectEqualSlices(u32, solo_tokens[i], toks);
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "perf_batch: strict isolation under mid-chunk cancel, early EOS, and mid-batch reset (f32 & i8-nax16)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var int8 = try Int8KernelLib.init(&device);
    defer int8.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        const cfg = makeRecallConfig();
        var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 77055);
        defer cpu_weights.deinit();

        const n_reqs: usize = 5;
        const decode_steps: usize = 18;
        var prompts: [n_reqs][]u32 = undefined;
        var p_init: usize = 0;
        defer {
            for (0..p_init) |i| allocator.free(prompts[i]);
        }
        for (0..n_reqs) |i| {
            prompts[i] = try reference.generateTokens(allocator, cfg.vocab_size, 33 + i * 3, 77500 + i);
            p_init += 1;
        }
        const reset_prompt = try reference.generateTokens(allocator, cfg.vocab_size, 39, 77999);
        defer allocator.free(reset_prompt);
        const reset_steps: usize = 10;

        for ([_]metal.photon_weights.WeightPrecision{ .f32, .i8_row_f16 }) |prec| {
            const kv: metal.KvPrecision = if (prec == .i8_row_f16) .i8 else .f32;
            const logit_tol: f64 = if (prec == .f32) 1e-4 else 5e-2;

            var gpu_w = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{
                .precision = prec,
            });
            defer gpu_w.deinit();

            // Solo baselines for survivors (0, 4), early-EOS session (2), and reset session (3 on reset_prompt).
            var solo_0_toks: []u32 = undefined;
            var solo_0_logits: []f32 = undefined;
            var solo_2_toks: []u32 = undefined;
            var solo_4_toks: []u32 = undefined;
            var solo_4_logits: []f32 = undefined;
            var solo_3r_toks: []u32 = undefined;
            var solo_3r_logits: []f32 = undefined;

            {
                var s0 = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &int8, &gpu_w, .{
                    .mode = .rec_gen,
                    .max_context_tokens = 128,
                    .ignore_eos = true,
                    .sparse_recall_top_k_override = 4,
                    .sampling = .{ .mode = .greedy },
                }, kv);
                defer s0.deinit();
                try s0.prefill(prompts[0]);
                const r0 = try s0.generate(allocator, .{ .max_new_tokens = decode_steps, .capture_pre_sample_logits = true });
                solo_0_toks = r0.tokens;
                solo_0_logits = r0.pre_sample_logits.?;
            }
            defer allocator.free(solo_0_toks);
            defer allocator.free(solo_0_logits);

            {
                var s2 = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &int8, &gpu_w, .{
                    .mode = .rec_gen,
                    .max_context_tokens = 128,
                    .ignore_eos = true,
                    .sparse_recall_top_k_override = 4,
                    .sampling = .{ .mode = .greedy },
                }, kv);
                defer s2.deinit();
                try s2.prefill(prompts[2]);
                const r2 = try s2.generate(allocator, .{ .max_new_tokens = decode_steps });
                solo_2_toks = r2.tokens;
            }
            defer allocator.free(solo_2_toks);

            {
                var s4 = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &int8, &gpu_w, .{
                    .mode = .rec_gen,
                    .max_context_tokens = 128,
                    .ignore_eos = true,
                    .sparse_recall_top_k_override = 4,
                    .sampling = .{ .mode = .greedy },
                }, kv);
                defer s4.deinit();
                try s4.prefill(prompts[4]);
                const r4 = try s4.generate(allocator, .{ .max_new_tokens = decode_steps, .capture_pre_sample_logits = true });
                solo_4_toks = r4.tokens;
                solo_4_logits = r4.pre_sample_logits.?;
            }
            defer allocator.free(solo_4_toks);
            defer allocator.free(solo_4_logits);

            {
                var s3r = try MetalSession.initWithKvPrecision(allocator, &device, &kernels, &int8, &gpu_w, .{
                    .mode = .rec_gen,
                    .max_context_tokens = 128,
                    .ignore_eos = true,
                    .sparse_recall_top_k_override = 4,
                    .sampling = .{ .mode = .greedy },
                }, kv);
                defer s3r.deinit();
                try s3r.prefill(reset_prompt);
                const r3r = try s3r.generate(allocator, .{ .max_new_tokens = reset_steps, .capture_pre_sample_logits = true });
                solo_3r_toks = r3r.tokens;
                solo_3r_logits = r3r.pre_sample_logits.?;
            }
            defer allocator.free(solo_3r_toks);
            defer allocator.free(solo_3r_logits);

            // Pick early EOS token for session 2 from its 5th solo token (index 4).
            const early_eos_tok = solo_2_toks[4];
            var expected_s2_len: usize = 5;
            for (solo_2_toks[0..5], 0..) |t, idx| {
                if (t == early_eos_tok) {
                    expected_s2_len = idx + 1;
                    break;
                }
            }

            var scheduler = try ConcurrentScheduler.init(allocator, &device, &kernels, &gpu_w, .{
                .max_concurrency = n_reqs,
                .execution_mode = .batched_nax,
                .kv_precision = kv,
                .borrowed_int8_kernels = &int8,
            });
            defer scheduler.deinit();

            var ids: [n_reqs]u64 = undefined;
            for (0..n_reqs) |i| {
                ids[i] = try scheduler.submit(.{
                    .prompt = prompts[i],
                    .max_new_tokens = decode_steps,
                    .session_config = .{
                        .mode = .rec_gen,
                        .max_context_tokens = 128,
                        .eos_token_id = if (i == 2) early_eos_tok else null,
                        .ignore_eos = (i != 2),
                        .sparse_recall_top_k_override = 4,
                        .sampling = .{ .mode = .greedy },
                    },
                    .capture_pre_sample_logits = (i == 0 or i == 3 or i == 4),
                });
            }

            // Tick 1..3: all 5 sessions run together.
            for (0..3) |_| {
                _ = try scheduler.stepTick();
            }
            // Cancel session 1 mid-chunk!
            try scheduler.cancel(ids[1]);
            try testing.expectEqual(sched.RequestStatus.cancelled, try scheduler.requestStatus(ids[1]));

            // Tick 4: sessions 0, 2, 3, 4 run.
            _ = try scheduler.stepTick();

            // Reset session 3 mid-batch with a completely different prompt!
            try scheduler.resetRequest(ids[3], reset_prompt, reset_steps);

            // Finish all remaining sessions (session 2 will hit EOS early, session 3 re-prefills & completes, 0 & 4 complete).
            const m = try scheduler.runAll();
            try testing.expectEqual(@as(u64, 4), m.total_requests_completed);
            try testing.expectEqual(@as(u64, 1), m.total_requests_cancelled);

            // Verify session 2 stopped early on EOS with exact prefix tokens!
            const m2 = try scheduler.requestMetrics(ids[2]);
            try testing.expectEqual(gen.StopReason.eos, m2.stop_reason.?);
            const t2 = try scheduler.requestTokens(ids[2]);
            try testing.expectEqual(expected_s2_len, t2.len);
            try testing.expectEqualSlices(u32, solo_2_toks[0..expected_s2_len], t2);

            // Verify surviving sessions 0 & 4 are 100% uncontaminated vs solo!
            const t0 = try scheduler.requestTokens(ids[0]);
            const l0 = (try scheduler.requestCapturedLogits(ids[0])).?;
            try testing.expectEqualSlices(u32, solo_0_toks, t0);
            try testing.expect(maxAbsDiff(solo_0_logits, l0) <= logit_tol);

            const t4 = try scheduler.requestTokens(ids[4]);
            const l4 = (try scheduler.requestCapturedLogits(ids[4])).?;
            try testing.expectEqualSlices(u32, solo_4_toks, t4);
            try testing.expect(maxAbsDiff(solo_4_logits, l4) <= logit_tol);

            // Verify reset session 3 produced exact outputs for `reset_prompt`!
            const t3 = try scheduler.requestTokens(ids[3]);
            const l3 = (try scheduler.requestCapturedLogits(ids[3])).?;
            try testing.expectEqualSlices(u32, solo_3r_toks, t3);
            try testing.expect(maxAbsDiff(solo_3r_logits, l3) <= logit_tol);

            // Confirm zero lower-encoder decode dispatches across all sessions!
            for (ids) |id| {
                const rm = try scheduler.requestMetrics(id);
                try testing.expectEqual(@as(u64, 0), rm.gpu_stats.lower_encoder_decode_dispatches);
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "perf_batch: L=1 RecGen and mixed HierGen+RecGen parity in batched_nax mode (0 leaks)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        // 1. L=1 RecGen with 4 staggered prompts
        const cfg_l1 = try PhotonConfig.initLevels(&.{4}, &.{2}, .{
            .vocab_size = 96,
            .d_0_enc = 32,
            .d_model = 32,
            .d_ff = 64,
            .n_heads = 2,
            .n_kv_heads = 2,
            .head_dim = 16,
            .n_layers = 2,
            .level1_chunker_type = .rmsnorm_linear,
            .local_swa_window = 16,
        });
        var cpu_w1 = try reference.initSyntheticWeights(allocator, cfg_l1, 78001);
        defer cpu_w1.deinit();
        var gpu_w1 = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_w1, .{});
        defer gpu_w1.deinit();

        const c1: usize = 4;
        const steps1: usize = 10;
        var prompts1: [c1][]u32 = undefined;
        var solo1: [c1][]u32 = undefined;
        var p1_init: usize = 0;
        var s1_init: usize = 0;
        defer {
            for (0..p1_init) |i| allocator.free(prompts1[i]);
            for (0..s1_init) |i| allocator.free(solo1[i]);
        }

        for (0..c1) |i| {
            prompts1[i] = try reference.generateTokens(allocator, cfg_l1.vocab_size, 5 + i, 78100 + i);
            p1_init += 1;
            var solo = try MetalSession.init(allocator, &device, &kernels, &gpu_w1, .{
                .mode = .rec_gen,
                .max_context_tokens = 64,
                .sampling = .{ .mode = .greedy },
            });
            defer solo.deinit();
            try solo.prefill(prompts1[i]);
            var r = try solo.generate(allocator, .{ .max_new_tokens = steps1 });
            errdefer r.deinit();
            solo1[i] = r.tokens;
            s1_init += 1;
        }

        var sched1 = try ConcurrentScheduler.init(allocator, &device, &kernels, &gpu_w1, .{
            .max_concurrency = c1,
            .execution_mode = .batched_nax,
        });
        defer sched1.deinit();

        var ids1: [c1]u64 = undefined;
        for (0..c1) |i| {
            ids1[i] = try sched1.submit(.{
                .prompt = prompts1[i],
                .max_new_tokens = steps1,
                .session_config = .{
                    .mode = .rec_gen,
                    .max_context_tokens = 64,
                    .sampling = .{ .mode = .greedy },
                },
            });
        }
        _ = try sched1.runAll();
        for (0..c1) |i| {
            try testing.expectEqualSlices(u32, solo1[i], try sched1.requestTokens(ids1[i]));
        }

        // 2. Mixed HierGen + RecGen + stochastic sampling in batched_nax mode
        const cfg_l2 = PhotonConfig.tinyL2ExactRec();
        var cpu_w2 = try reference.initSyntheticWeights(allocator, cfg_l2, 78201);
        defer cpu_w2.deinit();
        var gpu_w2 = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_w2, .{});
        defer gpu_w2.deinit();

        const c2: usize = 4;
        const steps2: usize = 10;
        var prompts2: [c2][]u32 = undefined;
        var cfgs2: [c2]gen.SessionConfig = undefined;
        var solo2: [c2][]u32 = undefined;
        var p2_init: usize = 0;
        var s2_init: usize = 0;
        defer {
            for (0..p2_init) |i| allocator.free(prompts2[i]);
            for (0..s2_init) |i| allocator.free(solo2[i]);
        }

        for (0..c2) |i| {
            prompts2[i] = try reference.generateTokens(allocator, cfg_l2.vocab_size, 4 + i, 78300 + i);
            p2_init += 1;
            cfgs2[i] = .{
                .mode = if (i == 0) .hier_gen else .rec_gen,
                .max_context_tokens = 64,
                .sampling = if (i % 2 == 0)
                    .{ .mode = .greedy }
                else
                    .{ .mode = .stochastic, .temperature = 0.9, .top_k = 8, .seed = 8800 + i },
            };
            var solo = try MetalSession.init(allocator, &device, &kernels, &gpu_w2, cfgs2[i]);
            defer solo.deinit();
            try solo.prefill(prompts2[i]);
            var r = try solo.generate(allocator, .{ .max_new_tokens = steps2 });
            errdefer r.deinit();
            solo2[i] = r.tokens;
            s2_init += 1;
        }

        var sched2 = try ConcurrentScheduler.init(allocator, &device, &kernels, &gpu_w2, .{
            .max_concurrency = c2,
            .execution_mode = .batched_nax,
        });
        defer sched2.deinit();
        var ids2: [c2]u64 = undefined;
        for (0..c2) |i| {
            ids2[i] = try sched2.submit(.{
                .prompt = prompts2[i],
                .max_new_tokens = steps2,
                .session_config = cfgs2[i],
            });
        }
        _ = try sched2.runAll();
        for (0..c2) |i| {
            try testing.expectEqualSlices(u32, solo2[i], try sched2.requestTokens(ids2[i]));
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
