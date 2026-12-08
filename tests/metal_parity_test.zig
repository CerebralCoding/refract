const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const photon = refract.photon;
const reference = refract.reference;
const gen = refract.generation;
const metal = refract.metal;

const PhotonConfig = photon.PhotonConfig;
const GenerationSession = gen.GenerationSession;
const GenerationCounters = gen.GenerationCounters;
const GenerationMode = gen.GenerationMode;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;
const PhotonKernelLib = metal.PhotonKernelLib;

const PARITY_TOL: f64 = 1e-4;

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var worst: f64 = 0.0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) {
            return std.math.inf(f64);
        }
        const d: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (d > worst) worst = d;
    }
    return worst;
}

fn printStat(comptime fmt: []const u8, args: anytype) void {
    if (std.c.getenv("REFRACT_PARITY_STATS") != null) {
        std.debug.print(fmt, args);
    }
}

fn expectCountersEqual(expected: GenerationCounters, actual: GenerationCounters) !void {
    try testing.expectEqualSlices(u64, &expected.encoder_invocations, &actual.encoder_invocations);
    try testing.expectEqualSlices(u64, &expected.enc_prefill_invocations, &actual.enc_prefill_invocations);
    try testing.expectEqualSlices(u64, &expected.enc_decode_invocations, &actual.enc_decode_invocations);
    try testing.expectEqualSlices(u64, &expected.chunker_invocations, &actual.chunker_invocations);
    try testing.expectEqualSlices(u64, &expected.chunker_prefill_invocations, &actual.chunker_prefill_invocations);
    try testing.expectEqualSlices(u64, &expected.chunker_decode_invocations, &actual.chunker_decode_invocations);
    try testing.expectEqualSlices(u64, &expected.converter_invocations, &actual.converter_invocations);
    try testing.expectEqualSlices(u64, &expected.decoder_local_steps, &actual.decoder_local_steps);
    try testing.expectEqualSlices(u64, &expected.cache_updates, &actual.cache_updates);
    try testing.expectEqualSlices(u64, &expected.dec_kv_resets, &actual.dec_kv_resets);
    try testing.expectEqual(expected.tokens_ingested, actual.tokens_ingested);
    try testing.expectEqual(expected.tokens_prefilled, actual.tokens_prefilled);
    try testing.expectEqual(expected.tokens_emitted, actual.tokens_emitted);
    try testing.expectEqual(expected.eos_hit, actual.eos_hit);
    try testing.expectEqual(expected.recgen_bottleneck_updates, actual.recgen_bottleneck_updates);
    try testing.expectEqual(expected.speculative_tokens_discarded_on_eos, actual.speculative_tokens_discarded_on_eos);
    try testing.expectEqual(expected.fallback_reencode_count, actual.fallback_reencode_count);
    try testing.expectEqual(expected.fallback_to_hiergen_count, actual.fallback_to_hiergen_count);
    try testing.expectEqual(expected.fallback_reason, actual.fallback_reason);
}

fn makeTinyL1EqualDimConfig(chunk_size: usize, chunker_type: photon.ChunkerType) PhotonConfig {
    return PhotonConfig.initLevels(&.{chunk_size}, &.{2}, .{
        .vocab_size = 32,
        .d_0_enc = 16,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
        .level1_chunker_type = chunker_type,
    }) catch unreachable;
}

fn makeTinyL3UniformConfig() PhotonConfig {
    return PhotonConfig.initLevels(&.{ 2, 2, 2 }, &.{ 2, 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
    }) catch unreachable;
}

fn makeMediumL2ReleaseConfig() PhotonConfig {
    return PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 256,
        .d_0_enc = 64,
        .d_model = 128,
        .d_ff = 256,
        .n_heads = 4,
        .n_kv_heads = 4,
        .head_dim = 32,
        .n_layers = 2,
    }) catch unreachable;
}

test "G4-PARITY-1: End-to-end CPU-vs-Metal HierGen, HierGenMeta & RecGen parity across L=1, L=2 ([2,2] & [2,3]), L=3 ([2,2,2]) and all boundary prompts" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const Case = struct {
        name: []const u8,
        cfg: PhotonConfig,
        seed: u64,
    };
    const cases = [_]Case{
        .{ .name = "L1-equal-rmsnorm", .cfg = makeTinyL1EqualDimConfig(2, .rmsnorm_linear), .seed = 41001 },
        .{ .name = "L1-equal-pos", .cfg = makeTinyL1EqualDimConfig(2, .pos_linear), .seed = 41002 },
        .{ .name = "L2-2x2", .cfg = PhotonConfig.tinyL2ExactRec(), .seed = 41003 },
        .{ .name = "L2-2x3-nonuniform", .cfg = PhotonConfig.tinyL2Nonuniform(), .seed = 41004 },
        .{ .name = "L3-2x2x2", .cfg = makeTinyL3UniformConfig(), .seed = 41005 },
    };

    var global_worst_err: f64 = 0.0;
    var total_gpu_ns: u64 = 0;
    var total_cmd_bufs: u64 = 0;
    var total_rollouts: usize = 0;

    for (cases) |tc| {
        var cpu_weights = try reference.initSyntheticWeights(allocator, tc.cfg, tc.seed);
        defer cpu_weights.deinit();

        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        const c1 = tc.cfg.chunk_sizes[0];
        const meta_b = try tc.cfg.metaContextSize();
        const gen_steps = 3 * meta_b + 2;

        const prompt_lens = [_]usize{ 0, 1, c1 - 1, c1, c1 + 1, meta_b - 1, meta_b, meta_b + 1 };
        const pool = try reference.generateTokens(allocator, tc.cfg.vocab_size, meta_b + 2, tc.seed + 99);
        defer allocator.free(pool);

        const modes = [_]GenerationMode{ .hier_gen, .hier_gen_meta, .rec_gen };
        var case_worst_err: f64 = 0.0;

        for (modes) |mode| {
            for (prompt_lens) |p_len| {
                const prompt = pool[0..p_len];
                const max_ctx = p_len + gen_steps + 4;
                const sess_cfg = gen.SessionConfig{
                    .mode = mode,
                    .max_context_tokens = max_ctx,
                    .sampling = .{ .mode = .greedy },
                };

                var cpu_sess = try GenerationSession.init(allocator, &cpu_weights, sess_cfg);
                defer cpu_sess.deinit();
                var gpu_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, sess_cfg);
                defer gpu_sess.deinit();

                try gen.runPrefill(&cpu_sess, prompt);
                try gpu_sess.prefill(prompt);

                // Prefill next-logits parity
                const prefill_err = maxAbsDiff(try cpu_sess.nextLogits(), try gpu_sess.nextLogits());
                if (prefill_err > case_worst_err) case_worst_err = prefill_err;
                try testing.expect(prefill_err <= PARITY_TOL);

                var cpu_res = try gen.generate(allocator, &cpu_sess, .{
                    .max_new_tokens = gen_steps,
                    .capture_pre_sample_logits = true,
                });
                defer cpu_res.deinit();

                var gpu_res = try gpu_sess.generate(allocator, .{
                    .max_new_tokens = gen_steps,
                    .capture_pre_sample_logits = true,
                });
                defer gpu_res.deinit();

                // 100% identical greedy tokens, exact stop reason, logits <= 1e-4, 100% identical counters
                try testing.expectEqual(cpu_res.stop_reason, gpu_res.stop_reason);
                try testing.expectEqualSlices(u32, cpu_res.tokens, gpu_res.tokens);
                const roll_err = maxAbsDiff(cpu_res.pre_sample_logits.?, gpu_res.pre_sample_logits.?);
                if (roll_err > case_worst_err) case_worst_err = roll_err;
                try testing.expect(roll_err <= PARITY_TOL);
                try expectCountersEqual(cpu_sess.counters, gpu_sess.counters);

                // Strict batched submission invariant & RecGen zero lower-encoder dispatch invariant
                try testing.expectEqual(@as(u64, 1), gpu_sess.gpu_stats.prefill_command_buffers);
                try testing.expect(gpu_sess.gpu_stats.max_command_buffers_per_step <= 2);
                try testing.expect(gpu_sess.gpu_stats.total_gpu_ns > 0);
                if (mode == .rec_gen) {
                    try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
                    try testing.expectEqual(@as(u64, 0), gpu_sess.lowerEncoderAllocatedKvBytes());
                }

                total_gpu_ns += gpu_sess.gpu_stats.total_gpu_ns;
                total_cmd_bufs += gpu_sess.gpu_stats.prefill_command_buffers + gpu_sess.gpu_stats.decode_command_buffers;
                total_rollouts += 1;
            }
        }

        if (case_worst_err > global_worst_err) global_worst_err = case_worst_err;
        printStat("[G4-PARITY-1] {s}: worst_max_abs_err={e:.3}\n", .{ tc.name, case_worst_err });
    }

    printStat("[G4-PARITY-1] ALL ({d} rollouts): worst_max_abs_err={e:.3} total_cmd_bufs={d} total_gpu_ns={d}\n", .{
        total_rollouts,
        global_worst_err,
        total_cmd_bufs,
        total_gpu_ns,
    });
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "G4-PARITY-2: Intermediate GPU tensor parity (encoder states, converter prefixes, decoder reconstructions, logits) vs CPU ForwardTrace" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var profiler = metal.Profiler.init(true);

    const configs = [_]PhotonConfig{
        makeTinyL1EqualDimConfig(2, .linear),
        PhotonConfig.tinyL2ExactRec(),
        PhotonConfig.tinyL2Nonuniform(),
        makeTinyL3UniformConfig(),
        PhotonConfig.tinyL3Nonuniform(), // GQA (n_kv=2 < n_heads=4)
    };

    var worst_agg_err: f64 = 0.0;
    var worst_enc_err: f64 = 0.0;
    var worst_conv_err: f64 = 0.0;
    var worst_dec_err: f64 = 0.0;
    var worst_logit_err: f64 = 0.0;
    var worst_sess_state_err: f64 = 0.0;

    for (configs, 0..) |cfg, idx| {
        var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 42000 + idx);
        defer cpu_weights.deinit();
        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        const meta_b = try cfg.metaContextSize();
        const test_lens = [_]usize{ 0, 1, meta_b - 1, meta_b, meta_b + 3, 2 * meta_b + 1 };
        const pool = try reference.generateTokens(allocator, cfg.vocab_size, 2 * meta_b + 2, 42100 + idx);
        defer allocator.free(pool);

        for (test_lens) |seq_len| {
            const toks = pool[0..seq_len];

            var cpu_out = try photon.forward.forward(allocator, &cpu_weights, toks, .{ .capture_trace = true });
            defer cpu_out.deinit();
            const cpu_tr = &cpu_out.trace.?;

            var gpu_tr = try metal.forwardTraceMetal(allocator, &device, &kernels, &gpu_weights, toks, &profiler);
            defer gpu_tr.deinit();

            const cpu_logits = try cpu_out.logits.asSliceConst(f32);
            const l_err = maxAbsDiff(cpu_logits, gpu_tr.logits);
            worst_logit_err = @max(worst_logit_err, l_err);
            try testing.expect(l_err <= PARITY_TOL);

            for (0..cfg.num_levels) |lvl| {
                const a_err = maxAbsDiff(try cpu_tr.levels[lvl].agg_summaries.asSliceConst(f32), gpu_tr.levels[lvl].agg_summaries);
                const e_err = maxAbsDiff(try cpu_tr.levels[lvl].enc_states.asSliceConst(f32), gpu_tr.levels[lvl].enc_states);
                const c_err = maxAbsDiff(try cpu_tr.levels[lvl].conv_prefixes.asSliceConst(f32), gpu_tr.levels[lvl].conv_prefixes);
                const d_err = maxAbsDiff(try cpu_tr.levels[lvl].dec_reconstructions.asSliceConst(f32), gpu_tr.levels[lvl].dec_reconstructions);

                worst_agg_err = @max(worst_agg_err, a_err);
                worst_enc_err = @max(worst_enc_err, e_err);
                worst_conv_err = @max(worst_conv_err, c_err);
                worst_dec_err = @max(worst_dec_err, d_err);

                try testing.expect(a_err <= PARITY_TOL);
                try testing.expect(e_err <= PARITY_TOL);
                try testing.expect(c_err <= PARITY_TOL);
                try testing.expect(d_err <= PARITY_TOL);
            }
        }

        // Also compare live MetalSession intermediate debug readbacks against CPU GenerationSession
        const prompt = pool[0 .. meta_b + 1];
        var cpu_sess = try GenerationSession.init(allocator, &cpu_weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 3 * meta_b,
            .sampling = .{ .mode = .greedy },
        });
        defer cpu_sess.deinit();
        var gpu_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 3 * meta_b,
            .sampling = .{ .mode = .greedy },
        });
        defer gpu_sess.deinit();

        try gen.runPrefill(&cpu_sess, prompt);
        try gpu_sess.prefill(prompt);

        for (0..cfg.num_levels) |lvl| {
            const gpu_conv = try gpu_sess.readActiveConvPrefix(allocator, lvl);
            defer allocator.free(gpu_conv);
            const gpu_rec = try gpu_sess.readActiveRecState(allocator, lvl);
            defer allocator.free(gpu_rec);

            const ce = maxAbsDiff(cpu_sess.activeConvPrefix(lvl), gpu_conv);
            const re = maxAbsDiff(cpu_sess.activeRecState(lvl), gpu_rec);
            worst_sess_state_err = @max(worst_sess_state_err, @max(ce, re));
            try testing.expect(ce <= PARITY_TOL);
            try testing.expect(re <= PARITY_TOL);
        }
        const gpu_tok_rec = try gpu_sess.readActiveTokenRec(allocator);
        defer allocator.free(gpu_tok_rec);
        const te = maxAbsDiff(cpu_sess.active_token_rec, gpu_tok_rec);
        worst_sess_state_err = @max(worst_sess_state_err, te);
        try testing.expect(te <= PARITY_TOL);
    }

    printStat("[G4-PARITY-2] trace worst_err: agg={e:.3} enc={e:.3} conv={e:.3} dec={e:.3} logits={e:.3} sess_state={e:.3} trace_gpu_ns={d}\n", .{
        worst_agg_err,
        worst_enc_err,
        worst_conv_err,
        worst_dec_err,
        worst_logit_err,
        worst_sess_state_err,
        profiler.summary().total_gpu_duration_ns,
    });
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "G4-PARITY-3: Observable Metal lower-encoder release in RecGen (GPU KV + weight group release, driver residency, 0 lower dispatches, LowerEncodersReleased)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    {
        // Use a medium L=2 model so lower_encoder_group spans many 16 KiB Metal pages for clear driver observation.
        const cfg = makeMediumL2ReleaseConfig();
        const meta_b = try cfg.metaContextSize(); // B = 4
        const prompt_len = meta_b + 3; // 7 (partial meta-context)
        const gen_steps = 3 * meta_b + 2; // 14 (>= 3 * B)
        const max_ctx = prompt_len + gen_steps + 16;

        var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 43001);
        defer cpu_weights.deinit();

        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        const expected_lower_weight_alloc = gpu_weights.lowerEncoderAllocatedBytes();
        const expected_lower_weight_tensor = gpu_weights.lower_encoder_tensor_bytes;
        try testing.expect(expected_lower_weight_alloc > 0);
        try testing.expect(expected_lower_weight_tensor > 0);

        const prompt = try reference.generateTokens(allocator, cfg.vocab_size, prompt_len, 43002);
        defer allocator.free(prompt);

        // CPU reference RecGen with RecGenWeights
        var cpu_rec_weights = try gen.RecGenWeights.fromPhotonWeightsClone(allocator, &cpu_weights);
        defer cpu_rec_weights.deinit();
        var cpu_sess = try GenerationSession.initWithRecGenWeights(allocator, &cpu_rec_weights, .{
            .mode = .rec_gen,
            .max_context_tokens = max_ctx,
            .retain_encoder_for_multiturn = true, // defer release so we can observe exact drop explicitly
            .sampling = .{ .mode = .greedy },
        });
        defer cpu_sess.deinit();

        // Metal RecGen session (retain_encoder_for_multiturn = true initially so we observe BOTH KV & weight release explicitly)
        var gpu_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, .{
            .mode = .rec_gen,
            .max_context_tokens = max_ctx,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .mode = .greedy },
        });
        defer gpu_sess.deinit();

        try gen.runPrefill(&cpu_sess, prompt);
        try gpu_sess.prefill(prompt);

        const expected_lower_kv_alloc = gpu_sess.lowerEncoderAllocatedKvBytes();
        const expected_open_state_alloc = gpu_sess.open_enc_states[1].?.allocated_bytes;
        try testing.expect(expected_lower_kv_alloc > 0);
        try testing.expect(expected_open_state_alloc > 0);

        const tracked_before = device.accounting.totalAllocatedBytes();
        const driver_before = device.driverCurrentAllocatedBytes();
        const live_bufs_before = device.accounting.live_buffer_count;

        // Physically release BOTH lower GPU KV caches / open states AND MetalPhotonWeights.lower_encoder_group!
        _ = cpu_sess.releaseLowerEncodersAndWeights();
        const full_rep = gpu_sess.releaseLowerEncodersAndWeights(&gpu_weights);

        const tracked_after = device.accounting.totalAllocatedBytes();
        const driver_after = device.driverCurrentAllocatedBytes();
        const live_bufs_after = device.accounting.live_buffer_count;

        // Exact tracked byte accounting + observable live Metal driver residency drop
        try testing.expectEqual(expected_lower_kv_alloc, full_rep.session.kv_allocated_bytes_released);
        try testing.expectEqual(expected_open_state_alloc, full_rep.session.open_state_allocated_bytes_released);
        try testing.expectEqual(expected_lower_weight_alloc, full_rep.weights.allocated_bytes_released);
        try testing.expectEqual(expected_lower_weight_tensor, full_rep.weights.tensor_bytes_released);
        try testing.expectEqual(expected_lower_weight_alloc, gpu_weights.lower_encoder_bytes_released);
        try testing.expectEqual(
            expected_lower_kv_alloc + expected_open_state_alloc + expected_lower_weight_alloc,
            tracked_before - tracked_after,
        );
        try testing.expect(driver_after < driver_before);
        try testing.expectEqual(live_bufs_before - 3, live_bufs_after); // enc_kv[0] + open_enc_states[1] + lower_encoder_buf

        // Handles structurally null & zero resident lower bytes
        try testing.expect(gpu_weights.lower_encoder_buf == null);
        try testing.expect(gpu_weights.lowerEncodersReleased());
        try testing.expectEqual(@as(u64, 0), gpu_weights.lowerEncoderAllocatedBytes());
        try testing.expectEqual(@as(u64, 0), gpu_sess.lowerEncoderAllocatedKvBytes());
        try testing.expectError(error.LowerEncodersReleased, gpu_weights.encEmbed());
        try testing.expectError(error.LowerEncodersReleased, gpu_weights.chunker(0));
        try testing.expectError(error.LowerEncodersReleased, gpu_weights.encoder(0));

        // Idempotent second release returns 0
        const rep2 = gpu_sess.releaseLowerEncodersAndWeights(&gpu_weights);
        try testing.expectEqual(@as(u64, 0), rep2.totalAllocatedBytesReleased());

        // Continue generating >= 3 * B more tokens on Metal with lower encoders physically freed!
        var cpu_res = try gen.generate(allocator, &cpu_sess, .{
            .max_new_tokens = gen_steps,
            .capture_pre_sample_logits = true,
        });
        defer cpu_res.deinit();

        var gpu_res = try gpu_sess.generate(allocator, .{
            .max_new_tokens = gen_steps,
            .capture_pre_sample_logits = true,
        });
        defer gpu_res.deinit();

        try testing.expectEqualSlices(u32, cpu_res.tokens, gpu_res.tokens);
        const err = maxAbsDiff(cpu_res.pre_sample_logits.?, gpu_res.pre_sample_logits.?);
        try testing.expect(err <= PARITY_TOL);
        try expectCountersEqual(cpu_sess.counters, gpu_sess.counters);

        // Strictly ZERO post-prefill lower-encoder GPU dispatches and counters!
        try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
        try testing.expectEqual(@as(u64, 0), gpu_sess.counters.enc_decode_invocations[0]);
        try testing.expectEqual(@as(u64, 0), gpu_sess.counters.chunker_decode_invocations[0]);
        try testing.expect(gpu_sess.counters.recgen_bottleneck_updates >= 3);
        try testing.expect(gpu_sess.gpu_stats.top_encoder_decode_dispatches > 0);

        // Explicit error on appendTokens after lower-encoder release
        try testing.expectError(error.LowerEncodersReleased, gpu_sess.appendTokens(&.{ 1, 2 }));
        try testing.expectError(error.LowerEncodersReleased, gen.appendTokens(&cpu_sess, &.{ 1, 2 }));

        printStat(
            "[G4-PARITY-3] RecGen release: tracked_before={d} tracked_after={d} released_tracked={d} (weights={d} kv={d} open={d}) driver_before={d} driver_after={d} post_release_err={e:.3} lower_dispatches=0\n",
            .{
                tracked_before,
                tracked_after,
                tracked_before - tracked_after,
                full_rep.weights.allocated_bytes_released,
                full_rep.session.kv_allocated_bytes_released,
                full_rep.session.open_state_allocated_bytes_released,
                driver_before,
                driver_after,
                err,
            },
        );
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "G4-PARITY-3b: RecGen lower-encoder release clean deinit & retained multi-turn appendTokens parity" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    {
        const cfg = makeTinyL3UniformConfig(); // L=3, C=[2,2,2], B=8
        var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 43101);
        defer cpu_weights.deinit();
        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        const prompt_a = [_]u32{ 1, 2, 3, 4, 5 };
        const prompt_b = [_]u32{ 6, 7, 8, 9 };

        // 1. Retained multi-turn appendTokens fallback parity
        var cpu_sess = try GenerationSession.init(allocator, &cpu_weights, .{
            .mode = .rec_gen,
            .max_context_tokens = 64,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .mode = .greedy },
        });
        defer cpu_sess.deinit();
        var gpu_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, .{
            .mode = .rec_gen,
            .max_context_tokens = 64,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .mode = .greedy },
        });
        defer gpu_sess.deinit();

        try gen.runPrefill(&cpu_sess, &prompt_a);
        try gpu_sess.prefill(&prompt_a);
        _ = try gen.stepToken(&cpu_sess);
        _ = try gpu_sess.stepToken();

        try gen.appendTokens(&cpu_sess, &prompt_b);
        try gpu_sess.appendTokens(&prompt_b);

        try testing.expectEqual(@as(u64, 1), gpu_sess.counters.fallback_reencode_count);
        try testing.expectEqual(gen.FallbackReason.multiturn_append, gpu_sess.counters.fallback_reason);
        try testing.expect(maxAbsDiff(try cpu_sess.nextLogits(), try gpu_sess.nextLogits()) <= PARITY_TOL);
        try expectCountersEqual(cpu_sess.counters, gpu_sess.counters);

        // 2. Now release lower encoders + weights on L=3 and verify 0 bytes at levels 0 & 1
        const rep = gpu_sess.releaseLowerEncodersAndWeights(&gpu_weights);
        try testing.expect(rep.totalAllocatedBytesReleased() > 0);
        try testing.expectEqual(@as(u64, 0), gpu_sess.enc_kv[0].allocatedBytes());
        try testing.expectEqual(@as(u64, 0), gpu_sess.enc_kv[1].allocatedBytes());
        try testing.expect(gpu_sess.enc_kv[2].allocatedBytes() > 0);
        try testing.expectError(error.LowerEncodersReleased, gpu_sess.appendTokens(&.{1}));
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "G4-PARITY-4: Long-horizon (>= 8 * B) bounded local GPU KV cache, O(T/B) coarse cache, and batched submission proof" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    {
        const cfg = makeTinyL3UniformConfig(); // L=3, C=[2,2,2], B=8
        const meta_b = try cfg.metaContextSize(); // 8
        const gen_steps = 8 * meta_b + 3; // 67 tokens (>= 8 * B)
        const prompt = [_]u32{ 3, 7, 11 };
        const max_ctx = prompt.len + gen_steps + 8;

        var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 44001);
        defer cpu_weights.deinit();
        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        for ([_]GenerationMode{ .hier_gen, .rec_gen }) |mode| {
            var cpu_sess = try GenerationSession.init(allocator, &cpu_weights, .{
                .mode = mode,
                .max_context_tokens = max_ctx,
                .sampling = .{ .mode = .greedy },
            });
            defer cpu_sess.deinit();
            var gpu_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, .{
                .mode = mode,
                .max_context_tokens = max_ctx,
                .sampling = .{ .mode = .greedy },
            });
            defer gpu_sess.deinit();

            try gen.runPrefill(&cpu_sess, &prompt);
            try gpu_sess.prefill(&prompt);

            const initial_dec_alloc = gpu_sess.totalDecoderKvAllocatedBytes();
            const initial_mem = gpu_sess.memoryReport();
            try testing.expect(initial_dec_alloc > 0);
            if (mode == .rec_gen) {
                try testing.expectEqual(@as(u64, 0), initial_mem.lower_enc_kv_allocated_bytes);
                try testing.expectEqual(@as(u64, 0), gpu_sess.enc_kv[0].allocatedBytes());
                try testing.expectEqual(@as(u64, 0), gpu_sess.enc_kv[1].allocatedBytes());
            }

            var worst_step_err: f64 = 0.0;
            for (0..gen_steps) |_| {
                const err = maxAbsDiff(try cpu_sess.nextLogits(), try gpu_sess.nextLogits());
                worst_step_err = @max(worst_step_err, err);
                try testing.expect(err <= PARITY_TOL);

                const c_step = try gen.stepToken(&cpu_sess);
                const g_step = try gpu_sess.stepToken();
                try testing.expectEqual(c_step.token, g_step.token);
                try testing.expectEqual(c_step.position, g_step.position);

                // Strictly bounded local decoder GPU KV at every single step
                for (0..cfg.num_levels) |lvl| {
                    const max_local = cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1;
                    try testing.expect(gpu_sess.decoderKvLen(lvl) <= max_local);
                }
                try testing.expectEqual(initial_dec_alloc, gpu_sess.totalDecoderKvAllocatedBytes());

                if (mode == .rec_gen) {
                    try testing.expectEqual(@as(u64, 0), gpu_sess.lowerEncoderAllocatedKvBytes());
                    try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
                }
            }

            const total_ingested: usize = @intCast(gpu_sess.counters.tokens_ingested);
            try testing.expectEqual(total_ingested / meta_b, gpu_sess.encoderKvLen(cfg.num_levels - 1));
            try expectCountersEqual(cpu_sess.counters, gpu_sess.counters);

            // Command-batching & hardware GPU timestamp proof
            try testing.expectEqual(@as(u64, 1), gpu_sess.gpu_stats.prefill_command_buffers);
            try testing.expectEqual(@as(u64, gen_steps), gpu_sess.gpu_stats.decode_command_buffers);
            try testing.expect(gpu_sess.gpu_stats.max_command_buffers_per_step <= 2);
            try testing.expect(gpu_sess.gpu_stats.total_gpu_ns > 0);
            try testing.expect(gpu_sess.gpu_stats.valid_gpu_timestamp_samples > 0);

            const final_mem = gpu_sess.memoryReport();
            printStat(
                "[G4-PARITY-4] long-horizon {s} ({d} tokens = 8*B+3): worst_err={e:.3} cmd_per_step={d} dispatches={d} gpu_ns={d} enc_kv_logical={d} dec_kv_logical={d} lower_enc_alloc={d}\n",
                .{
                    @tagName(mode),
                    gen_steps,
                    worst_step_err,
                    gpu_sess.gpu_stats.max_command_buffers_per_step,
                    gpu_sess.gpu_stats.total_dispatches,
                    gpu_sess.gpu_stats.total_gpu_ns,
                    final_mem.enc_kv_logical_bytes,
                    final_mem.dec_kv_logical_bytes,
                    final_mem.lower_enc_kv_allocated_bytes,
                },
            );
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "G4-PARITY-5: RFRT v1 checkpoint direct Metal upload parity (learned & zeros start_latent) and interleaved session isolation" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try PhotonKernelLib.init(&device);
    defer kernels.deinit();

    {
        // Part A: RFRT v1 checkpoint -> MetalPhotonWeights parity (both .learned and .zeros start_latent)
        for ([_]photon.StartLatentMode{ .learned, .zeros }) |sl_mode| {
            const cfg = try PhotonConfig.initLevels(&.{ 2, 3 }, &.{ 2, 1 }, .{
                .vocab_size = 64,
                .d_0_enc = 16,
                .d_model = 32,
                .d_ff = 64,
                .n_heads = 4,
                .n_kv_heads = 2, // GQA
                .head_dim = 8,
                .n_layers = 2,
                .start_latent_mode = sl_mode,
            });

            var orig_weights = try reference.initSyntheticWeights(allocator, cfg, 45001);
            defer orig_weights.deinit();

            const ckpt_bytes = try gen.saveWeightsToBytes(allocator, &orig_weights, .{
                .provenance_seed = 45001,
                .max_seq_len = 128,
            });
            defer allocator.free(ckpt_bytes);

            var loaded_cpu = try gen.loadWeightsFromBytes(allocator, ckpt_bytes);
            defer loaded_cpu.deinit();

            var gpu_weights = try MetalPhotonWeights.uploadFromCheckpointBytes(allocator, &device, ckpt_bytes, .{});
            defer gpu_weights.deinit();
            try testing.expect(gpu_weights.is_synthetic_fixture);

            const prompt = [_]u32{ 5, 12, 19, 27, 33, 41, 48 };
            var cpu_sess = try GenerationSession.init(allocator, &loaded_cpu.weights, .{
                .mode = .hier_gen,
                .max_context_tokens = 64,
                .sampling = .{ .mode = .greedy },
            });
            defer cpu_sess.deinit();

            var gpu_sess = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, .{
                .mode = .hier_gen,
                .max_context_tokens = 64,
                .sampling = .{ .mode = .greedy },
            });
            defer gpu_sess.deinit();

            try gen.runPrefill(&cpu_sess, &prompt);
            try gpu_sess.prefill(&prompt);

            var cpu_res = try gen.generate(allocator, &cpu_sess, .{
                .max_new_tokens = 18,
                .capture_pre_sample_logits = true,
            });
            defer cpu_res.deinit();

            var gpu_res = try gpu_sess.generate(allocator, .{
                .max_new_tokens = 18,
                .capture_pre_sample_logits = true,
            });
            defer gpu_res.deinit();

            try testing.expectEqualSlices(u32, cpu_res.tokens, gpu_res.tokens);
            const err = maxAbsDiff(cpu_res.pre_sample_logits.?, gpu_res.pre_sample_logits.?);
            try testing.expect(err <= PARITY_TOL);
            try expectCountersEqual(cpu_sess.counters, gpu_sess.counters);
            printStat("[G4-PARITY-5] RFRT v1 ({s}) parity err={e:.3}\n", .{ @tagName(sl_mode), err });
        }

        // Part B: Interleaved concurrent MetalSession isolation (HierGen + RecGen + appendTokens + EOS + cancel + reset)
        const cfg = PhotonConfig.tinyL2ExactRec();
        var cpu_weights = try reference.initSyntheticWeights(allocator, cfg, 45100);
        defer cpu_weights.deinit();
        var gpu_weights = try MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &cpu_weights, .{});
        defer gpu_weights.deinit();

        const prompt_a = [_]u32{ 1, 4, 7, 10, 13 };
        const prompt_b = [_]u32{ 29, 25, 21, 17, 12, 8 };
        const steps: usize = 16;

        const cfg_a = gen.SessionConfig{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .sampling = .{ .mode = .stochastic, .temperature = 0.9, .top_k = 8, .seed = 777 },
        };
        const cfg_b = gen.SessionConfig{
            .mode = .rec_gen,
            .max_context_tokens = 64,
            .sampling = .{ .mode = .stochastic, .temperature = 0.85, .top_p = 0.8, .seed = 888 },
        };

        // Solo baselines
        var solo_a = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, cfg_a);
        defer solo_a.deinit();
        try solo_a.prefill(&prompt_a);
        var solo_a_res = try solo_a.generate(allocator, .{ .max_new_tokens = steps, .capture_pre_sample_logits = true });
        defer solo_a_res.deinit();

        var solo_b = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, cfg_b);
        defer solo_b.deinit();
        try solo_b.prefill(&prompt_b);
        var solo_b_res = try solo_b.generate(allocator, .{ .max_new_tokens = steps, .capture_pre_sample_logits = true });
        defer solo_b_res.deinit();

        // Interleaved execution sharing the same Device, PhotonKernelLib, and MetalPhotonWeights
        var sess_a = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, cfg_a);
        defer sess_a.deinit();
        var sess_b = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, cfg_b);
        defer sess_b.deinit();

        try sess_a.prefill(&prompt_a);
        try sess_b.prefill(&prompt_b);

        for (0..steps) |s| {
            const la_before = try sess_a.nextLogits();
            const solo_la = solo_a_res.pre_sample_logits.?[s * cfg.vocab_size .. (s + 1) * cfg.vocab_size];
            try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(solo_la, la_before));

            const ra = try sess_a.stepToken();
            try testing.expectEqual(solo_a_res.tokens[s], ra.token);

            const lb_before = try sess_b.nextLogits();
            const solo_lb = solo_b_res.pre_sample_logits.?[s * cfg.vocab_size .. (s + 1) * cfg.vocab_size];
            try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(solo_lb, lb_before));

            const rb = try sess_b.stepToken();
            try testing.expectEqual(solo_b_res.tokens[s], rb.token);
        }

        // Cancel sess_b -> immediately frees sess_b KV buffers, sess_a unaffected & keeps stepping cleanly!
        try testing.expect(sess_b.totalAllocatedKvBytes() > 0);
        sess_b.cancel();
        try testing.expectEqual(@as(u64, 0), sess_b.totalAllocatedKvBytes());
        try testing.expectError(error.Cancelled, sess_b.stepToken());
        try testing.expectError(error.Cancelled, sess_b.nextLogits());
        _ = try sess_a.stepToken();

        // Reset sess_a and replay -> exact bit-identical match with solo_a!
        try sess_a.reset();
        try sess_a.prefill(&prompt_a);
        var replay_a = try sess_a.generate(allocator, .{ .max_new_tokens = steps, .capture_pre_sample_logits = true });
        defer replay_a.deinit();
        try testing.expectEqualSlices(u32, solo_a_res.tokens, replay_a.tokens);
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(solo_a_res.pre_sample_logits.?, replay_a.pre_sample_logits.?));

        // Incremental appendTokens in HierGen matches single-shot prefill logits and CPU incremental counters!
        var cpu_inc = try GenerationSession.init(allocator, &cpu_weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .sampling = .{ .mode = .greedy },
        });
        defer cpu_inc.deinit();
        try gen.runPrefill(&cpu_inc, prompt_a[0..2]);
        try gen.appendTokens(&cpu_inc, prompt_a[2..]);

        var sess_inc = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .sampling = .{ .mode = .greedy },
        });
        defer sess_inc.deinit();
        try sess_inc.prefill(prompt_a[0..2]);
        try sess_inc.appendTokens(prompt_a[2..]);
        var sess_one = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .sampling = .{ .mode = .greedy },
        });
        defer sess_one.deinit();
        try sess_one.prefill(&prompt_a);
        try testing.expect(maxAbsDiff(try sess_one.nextLogits(), try sess_inc.nextLogits()) <= 1e-5);
        try testing.expect(maxAbsDiff(try cpu_inc.nextLogits(), try sess_inc.nextLogits()) <= PARITY_TOL);
        try expectCountersEqual(cpu_inc.counters, sess_inc.counters);
        try testing.expectEqualSlices(u64, &sess_one.counters.encoder_invocations, &sess_inc.counters.encoder_invocations);
        try testing.expectEqualSlices(u64, &sess_one.counters.chunker_invocations, &sess_inc.counters.chunker_invocations);
        try testing.expectEqualSlices(u64, &sess_one.counters.cache_updates, &sess_inc.counters.cache_updates);
        try testing.expectEqual(sess_one.counters.tokens_ingested, sess_inc.counters.tokens_ingested);
        try testing.expectEqual(sess_one.counters.tokens_prefilled, sess_inc.counters.tokens_prefilled);

        // EOS handling mid-chunk: halts cleanly without rollover
        const first_greedy_tok = solo_a_res.tokens[0];
        var sess_eos = try MetalSession.init(allocator, &device, &kernels, &gpu_weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .eos_token_id = first_greedy_tok,
            .sampling = cfg_a.sampling,
        });
        defer sess_eos.deinit();
        try sess_eos.prefill(&prompt_a);
        const eos_step = try sess_eos.stepToken();
        try testing.expect(eos_step.is_eos);
        try testing.expectEqual(first_greedy_tok, eos_step.token);
        try testing.expect(sess_eos.counters.eos_hit);
        try testing.expectError(error.AlreadyStoppedAtEos, sess_eos.stepToken());
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
