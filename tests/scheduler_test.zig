const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const photon = refract.photon;
const reference = refract.reference;
const gen = refract.generation;
const metal = refract.metal;
const sched = refract.scheduler;

const PhotonConfig = photon.PhotonConfig;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;
const PhotonKernelLib = metal.PhotonKernelLib;
const ConcurrentScheduler = sched.ConcurrentScheduler;
const SessionMemoryEstimate = sched.SessionMemoryEstimate;

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var worst: f64 = 0.0;
    for (a, b) |x, y| {
        const d: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (d > worst) worst = d;
    }
    return worst;
}

test "G6-SCHED-1: Multi-session isolation & bit-identical parity across concurrency 1, 2, 4, 8 mixing HierGen and RecGen" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    {
        const cfg = PhotonConfig.tinyL2ExactRec(); // L=2, C=[2,2], B=4
        var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 61001);
        defer cpu_weights.deinit();
        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        const max_n: usize = 8;
        const decode_steps: usize = 12;

        // Precompute solo baselines for 8 distinct requests (mixed modes, prompts, seeds).
        var prompts: [max_n][]u32 = undefined;
        var sess_cfgs: [max_n]gen.SessionConfig = undefined;
        var solo_tokens: [max_n][]u32 = undefined;
        var solo_logits: [max_n][]f32 = undefined;
        var init_count: usize = 0;
        defer {
            for (0..init_count) |i| {
                allocator.free(prompts[i]);
                allocator.free(solo_tokens[i]);
                allocator.free(solo_logits[i]);
            }
        }

        for (0..max_n) |i| {
            const p_len = 3 + (i % 5); // 3..7 (crosses chunk/meta boundaries)
            prompts[i] = try reference.generateTokens(allocator, cfg.vocab_size, p_len, 61100 + i);
            const mode: gen.GenerationMode = if (i % 2 == 0) .hier_gen else .rec_gen;
            sess_cfgs[i] = .{
                .mode = mode,
                .max_context_tokens = 64,
                .sampling = if (i % 3 == 0)
                    .{ .mode = .greedy }
                else
                    .{ .mode = .stochastic, .temperature = 0.85, .top_k = 8, .seed = 9000 + i },
            };

            var solo = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, sess_cfgs[i]);
            defer solo.deinit();
            try solo.prefill(prompts[i]);
            var res = try solo.generate(allocator, .{
                .max_new_tokens = decode_steps,
                .capture_pre_sample_logits = true,
            });
            errdefer res.deinit();
            solo_tokens[i] = res.tokens;
            solo_logits[i] = res.pre_sample_logits.?;
            init_count += 1;
        }

        // Verify exact 0.0 bit-identical parity across concurrency = 1, 2, 4, 8 in ALL THREE execution modes.
        for ([_]usize{ 1, 2, 4, 8 }) |conc| {
            var batched_cmds: u64 = 0;
            var serial_cmds: u64 = 0;

            for ([_]sched.ExecutionMode{ .serial_per_session, .batched_command_buffer, .concurrent_queues }) |exec_mode| {
                var scheduler = try ConcurrentScheduler.init(allocator, &device, &kernels, &gpu_weights, .{
                    .max_concurrency = conc,
                    .execution_mode = exec_mode,
                });
                defer scheduler.deinit();

                var req_ids: [max_n]u64 = undefined;
                for (0..conc) |i| {
                    req_ids[i] = try scheduler.submit(.{
                        .prompt = prompts[i],
                        .max_new_tokens = decode_steps,
                        .session_config = sess_cfgs[i],
                        .capture_pre_sample_logits = true,
                    });
                }

                const m = try scheduler.runAll();
                try testing.expectEqual(@as(u64, conc), m.total_requests_completed);
                try testing.expectEqual(@as(u64, 0), m.total_requests_cancelled);
                try testing.expectEqual(conc, m.peak_concurrency);
                try testing.expect(m.total_gpu_ns > 0);
                try testing.expect(m.aggregate_decode_tok_s > 0.0);
                try testing.expect(m.mean_per_request_decode_tok_s > 0.0);

                for (0..conc) |i| {
                    const toks = try scheduler.requestTokens(req_ids[i]);
                    const logits = (try scheduler.requestCapturedLogits(req_ids[i])).?;
                    try testing.expectEqualSlices(u32, solo_tokens[i], toks);
                    try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(solo_logits[i], logits));
                }

                if (exec_mode == .batched_command_buffer) {
                    batched_cmds = m.command_buffers_submitted;
                } else {
                    serial_cmds = m.command_buffers_submitted;
                }
            }

            if (conc >= 2) {
                // Batched execution amortizes all `conc` sessions into 1 command buffer per decode tick!
                try testing.expect(batched_cmds < serial_cmds);
            }
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "G6-SCHED-2: MemoryBudget admission control, backpressure queueing, oversized rejection, and RecGen headroom" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    {
        const cfg = PhotonConfig.tinyL2ExactRec();
        var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 62001);
        defer cpu_weights.deinit();
        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        const hier_cfg = gen.SessionConfig{ .mode = .hier_gen, .max_context_tokens = 64 };
        const hier_est = try SessionMemoryEstimate.estimate(&cfg, hier_cfg, .f32);
        const rec_cfg = gen.SessionConfig{ .mode = .rec_gen, .max_context_tokens = 64 };
        const rec_est = try SessionMemoryEstimate.estimate(&cfg, rec_cfg, .f32);

        // RecGen steady-state lower-encoder KV is 0 -> strictly less than HierGen!
        try testing.expectEqual(@as(u64, 0), rec_est.levels[0].enc_kv_allocated_est_bytes);
        try testing.expect(hier_est.levels[0].enc_kv_allocated_est_bytes > 0);
        try testing.expect(rec_est.steady_state_total_bytes < hier_est.steady_state_total_bytes);

        // 1. Oversized single request fails immediately with MemoryBudgetExceeded even with queueing enabled.
        {
            var tight = try ConcurrentScheduler.init(allocator, &device, &kernels, &gpu_weights, .{
                .max_concurrency = 4,
                .max_budget_bytes = hier_est.admission_peak_bytes - 1,
                .queue_on_backpressure = true,
            });
            defer tight.deinit();
            try testing.expectError(error.MemoryBudgetExceeded, tight.submit(.{
                .prompt = &.{ 1, 2, 3 },
                .max_new_tokens = 4,
                .session_config = hier_cfg,
            }));
            try testing.expectEqual(@as(u64, 1), tight.budget.rejected_total);
        }

        // 2. Non-queueing strict backpressure rejects request #3 when budget holds only 2 sessions.
        {
            const two_slot_budget = hier_est.admission_peak_bytes * 2;
            var strict = try ConcurrentScheduler.init(allocator, &device, &kernels, &gpu_weights, .{
                .max_concurrency = 8,
                .max_budget_bytes = two_slot_budget,
                .queue_on_backpressure = false,
            });
            defer strict.deinit();

            _ = try strict.submit(.{ .prompt = &.{ 1, 2 }, .max_new_tokens = 4, .session_config = hier_cfg });
            _ = try strict.submit(.{ .prompt = &.{ 3, 4 }, .max_new_tokens = 4, .session_config = hier_cfg });
            try testing.expectError(error.MemoryBudgetExceeded, strict.submit(.{
                .prompt = &.{ 5, 6 },
                .max_new_tokens = 4,
                .session_config = hier_cfg,
            }));
            _ = try strict.runAll();
        }

        // 3. Queueing backpressure admits 2 immediately, queues 2, then admits queued work upon completion!
        {
            const two_slot_budget = hier_est.admission_peak_bytes * 2;
            var queued = try ConcurrentScheduler.init(allocator, &device, &kernels, &gpu_weights, .{
                .max_concurrency = 8,
                .max_budget_bytes = two_slot_budget,
                .queue_on_backpressure = true,
            });
            defer queued.deinit();

            const r1 = try queued.submit(.{ .prompt = &.{ 1, 2, 3 }, .max_new_tokens = 6, .session_config = hier_cfg });
            const r2 = try queued.submit(.{ .prompt = &.{ 4, 5, 6 }, .max_new_tokens = 8, .session_config = hier_cfg });
            const r3 = try queued.submit(.{ .prompt = &.{ 7, 8, 9 }, .max_new_tokens = 6, .session_config = hier_cfg });
            const r4 = try queued.submit(.{ .prompt = &.{ 10, 11, 12 }, .max_new_tokens = 6, .session_config = hier_cfg });

            try testing.expectEqual(@as(usize, 2), queued.activeCount());
            try testing.expectEqual(@as(usize, 2), queued.queuedCount());
            try testing.expectEqual(sched.RequestStatus.queued, try queued.requestStatus(r3));
            try testing.expectEqual(sched.RequestStatus.queued, try queued.requestStatus(r4));

            const m = try queued.runAll();
            try testing.expectEqual(@as(usize, 2), m.peak_concurrency);
            try testing.expectEqual(@as(usize, 2), m.peak_queued);
            try testing.expectEqual(@as(u64, 4), m.total_requests_completed);
            try testing.expectEqual(@as(usize, 6), (try queued.requestTokens(r1)).len);
            try testing.expectEqual(@as(usize, 8), (try queued.requestTokens(r2)).len);
            try testing.expectEqual(@as(usize, 6), (try queued.requestTokens(r3)).len);
            try testing.expectEqual(@as(usize, 6), (try queued.requestTokens(r4)).len);
            try testing.expectEqual(@as(u64, 0), queued.budget.reserved_bytes);
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "G6-SCHED-3: Mid-flight cancellation reclaims GPU buffers immediately without contaminating siblings" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    {
        const cfg = PhotonConfig.tinyL2ExactRec();
        var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 63001);
        defer cpu_weights.deinit();
        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        const p_keep_a = [_]u32{ 2, 5, 8, 11, 14 };
        const p_drop_b = [_]u32{ 3, 6, 9, 12 };
        const p_keep_c = [_]u32{ 15, 18, 21, 24, 27 };
        const p_drop_d = [_]u32{ 1, 7, 13, 19 };
        const steps: usize = 14;

        // Solo reference for the two surviving sessions
        var solo_a = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .sampling = .{ .mode = .greedy },
        });
        defer solo_a.deinit();
        try solo_a.prefill(&p_keep_a);
        var solo_a_res = try solo_a.generate(allocator, .{ .max_new_tokens = steps, .capture_pre_sample_logits = true });
        defer solo_a_res.deinit();

        var solo_c = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, .{
            .mode = .rec_gen,
            .max_context_tokens = 64,
            .sampling = .{ .mode = .greedy },
        });
        defer solo_c.deinit();
        try solo_c.prefill(&p_keep_c);
        var solo_c_res = try solo_c.generate(allocator, .{ .max_new_tokens = steps, .capture_pre_sample_logits = true });
        defer solo_c_res.deinit();

        var scheduler = try ConcurrentScheduler.init(allocator, &device, &kernels, &gpu_weights, .{
            .max_concurrency = 4,
            .execution_mode = .batched_command_buffer,
        });
        defer scheduler.deinit();

        const id_a = try scheduler.submit(.{
            .prompt = &p_keep_a,
            .max_new_tokens = steps,
            .session_config = .{ .mode = .hier_gen, .max_context_tokens = 64, .sampling = .{ .mode = .greedy } },
            .capture_pre_sample_logits = true,
        });
        const id_b = try scheduler.submit(.{
            .prompt = &p_drop_b,
            .max_new_tokens = steps,
            .session_config = .{ .mode = .hier_gen, .max_context_tokens = 64, .sampling = .{ .mode = .greedy } },
        });
        const id_c = try scheduler.submit(.{
            .prompt = &p_keep_c,
            .max_new_tokens = steps,
            .session_config = .{ .mode = .rec_gen, .max_context_tokens = 64, .sampling = .{ .mode = .greedy } },
            .capture_pre_sample_logits = true,
        });
        const id_d = try scheduler.submit(.{
            .prompt = &p_drop_d,
            .max_new_tokens = steps,
            .session_config = .{ .mode = .rec_gen, .max_context_tokens = 64, .sampling = .{ .mode = .greedy } },
        });

        // Step 5 ticks so all 4 sessions are mid-flight
        for (0..5) |_| {
            _ = try scheduler.stepTick();
        }
        const alloc_before_cancel = device.accounting.totalAllocatedBytes();
        const bufs_before_cancel = device.accounting.live_buffer_count;

        // Cancel id_b and id_d mid-flight -> GPU memory & buffer count MUST drop immediately!
        try scheduler.cancel(id_b);
        try scheduler.cancel(id_d);

        try testing.expect(device.accounting.totalAllocatedBytes() < alloc_before_cancel);
        try testing.expect(device.accounting.live_buffer_count < bufs_before_cancel);
        try testing.expectEqual(sched.RequestStatus.cancelled, try scheduler.requestStatus(id_b));
        try testing.expectEqual(sched.RequestStatus.cancelled, try scheduler.requestStatus(id_d));

        // Finish remaining ticks; surviving sessions MUST match solo baselines with 0.0 error!
        const m = try scheduler.runAll();
        try testing.expectEqual(@as(u64, 2), m.total_requests_completed);
        try testing.expectEqual(@as(u64, 2), m.total_requests_cancelled);
        try testing.expectEqual(@as(u64, 0), scheduler.budget.reserved_bytes);

        try testing.expectEqualSlices(u32, solo_a_res.tokens, try scheduler.requestTokens(id_a));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(solo_a_res.pre_sample_logits.?, (try scheduler.requestCapturedLogits(id_a)).?));
        try testing.expectEqualSlices(u32, solo_c_res.tokens, try scheduler.requestTokens(id_c));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(solo_c_res.pre_sample_logits.?, (try scheduler.requestCapturedLogits(id_c)).?));
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "G6-SCHED-4: Long-context memory scaling (128 -> 512 -> 2048 -> 8192) proves bounded dec_kv, 0 lower enc_kv in RecGen, and O(T/B) top scaling" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    {
        // L=2, C=[4, 4] -> B = 16 (published PHOTON compression ratio)
        const cfg = PhotonConfig.tinyL2Uniform();
        const meta_b = try cfg.metaContextSize(); // 16
        var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 64001);
        defer cpu_weights.deinit();
        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        const ctx_lens = [_]usize{ 128, 512, 2048, 8192 };
        var prev_dec_alloc: ?u64 = null;
        var prev_top_enc_logical: u64 = 0;

        for (ctx_lens) |ctx| {
            const prompt = try reference.generateTokens(allocator, cfg.vocab_size, ctx, 64100 + ctx);
            defer allocator.free(prompt);

            // Compare HierGen vs RecGen at exact context length `ctx`
            var hier_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, .{
                .mode = .hier_gen,
                .max_context_tokens = ctx + 16,
            });
            defer hier_sess.deinit();
            try hier_sess.prefill(prompt);

            var rec_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, .{
                .mode = .rec_gen,
                .max_context_tokens = ctx + 16,
            });
            defer rec_sess.deinit();
            try rec_sess.prefill(prompt);

            // 1. Local decoder GPU KV stays strictly bounded and CONSTANT across 128..8192!
            const dec_alloc = rec_sess.totalDecoderKvAllocatedBytes();
            if (prev_dec_alloc) |expected| {
                try testing.expectEqual(expected, dec_alloc);
            } else {
                prev_dec_alloc = dec_alloc;
            }
            try testing.expectEqual(dec_alloc, hier_sess.totalDecoderKvAllocatedBytes());

            // 2. RecGen lower enc_kv is strictly 0 allocated and 0 logical!
            try testing.expectEqual(@as(u64, 0), rec_sess.enc_kv[0].allocatedBytes());
            try testing.expectEqual(@as(u64, 0), rec_sess.enc_kv[0].logicalBytes());
            try testing.expect(hier_sess.enc_kv[0].allocatedBytes() > 0);
            try testing.expectEqual(ctx / cfg.chunk_sizes[0], hier_sess.encoderKvLen(0));

            // 3. Top-level enc_kv scales strictly as O(T / B) = ctx / 16!
            try testing.expectEqual(ctx / meta_b, rec_sess.encoderKvLen(1));
            try testing.expectEqual(ctx / meta_b, hier_sess.encoderKvLen(1));
            const top_logical = rec_sess.enc_kv[1].logicalBytes();
            if (prev_top_enc_logical > 0) {
                // Each step quadruples context (128 -> 512 -> 2048 -> 8192), so top logical KV quadruples!
                try testing.expectEqual(prev_top_enc_logical * 4, top_logical);
            }
            prev_top_enc_logical = top_logical;

            // 4. RecGen logical encoder KV is strictly 1/5th of HierGen (1/16 vs 1/4 + 1/16 = 5/16)!
            try testing.expectEqual(hier_sess.totalEncoderKvLogicalBytes(), top_logical * 5);
            try testing.expectEqual(top_logical, rec_sess.totalEncoderKvLogicalBytes());
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
