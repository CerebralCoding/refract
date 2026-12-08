const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const photon = refract.photon;
const model = refract.model;
const reference = refract.reference;
const gen = refract.generation;

const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const GenerationSession = gen.GenerationSession;

const PARITY_TOL: f32 = 1e-5;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn expectBitIdenticalF32(expected: []const f32, actual: []const f32) !void {
    try testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |e, a| {
        try testing.expectEqual(@as(u32, @bitCast(e)), @as(u32, @bitCast(a)));
    }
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

fn verifyPrefillAndRolloutParity(
    allocator: std.mem.Allocator,
    cfg: PhotonConfig,
    seed: u64,
    mode: gen.GenerationMode,
) !void {
    var weights = try reference.initSyntheticWeights(allocator, cfg, seed);
    defer weights.deinit();

    const c1 = cfg.chunk_sizes[0];
    const meta_b = try cfg.metaContextSize();

    // Sweep required boundary lengths: 0, 1, C_1-1, C_1, C_1+1, B-1, B, B+1, 2*B+1.
    const prompt_lens = [_]usize{
        0,
        1,
        c1 - 1,
        c1,
        c1 + 1,
        meta_b - 1,
        meta_b,
        meta_b + 1,
        2 * meta_b + 1,
    };

    const max_p = 2 * meta_b + 1;
    const full_pool = try reference.generateTokens(allocator, cfg.vocab_size, max_p + 1, seed ^ 0x1234_5678);
    defer allocator.free(full_pool);

    var session = try GenerationSession.init(allocator, &weights, .{
        .mode = mode,
        .max_context_tokens = 4 * meta_b + 16,
        .sampling = .{ .mode = .greedy },
    });
    defer session.deinit();

    for (prompt_lens) |p_len| {
        const prompt = full_pool[0..p_len];
        try gen.runPrefill(&session, prompt);
        const cached_logits = try session.nextLogits();

        // Convention P: `next_logits` after `t[0..p_len-1]` predicts `t[p_len]` and must match
        // uncached `photon.forward([t[0..p_len-1], dummy])[p_len]` for any valid dummy token.
        const uncached_in = try allocator.alloc(u32, p_len + 1);
        defer allocator.free(uncached_in);
        if (p_len > 0) @memcpy(uncached_in[0..p_len], prompt);
        uncached_in[p_len] = @intCast((p_len * 7 + 3) % cfg.vocab_size);

        var fwd = try photon.forward.forward(allocator, &weights, uncached_in, .{});
        defer fwd.deinit();

        const fwd_logits = try fwd.logits.asSliceConst(f32);
        const expected_row = fwd_logits[p_len * cfg.vocab_size .. (p_len + 1) * cfg.vocab_size];

        const diff = maxAbsDiff(expected_row, cached_logits);
        try testing.expect(diff <= PARITY_TOL);
    }

    // Multi-step rollout spanning multiple meta-contexts (starting from non-aligned partial prompt).
    const rollout_prompts = [_]usize{ 0, 1, c1 - 1, meta_b, meta_b + 1 };
    const gen_steps = 2 * meta_b + 3;

    for (rollout_prompts) |p_len| {
        const prompt = full_pool[0..p_len];
        try gen.runPrefill(&session, prompt);

        var res = try gen.generate(allocator, &session, .{
            .max_new_tokens = gen_steps,
            .capture_pre_sample_logits = true,
        });
        defer res.deinit();

        try testing.expectEqual(gen.StopReason.max_tokens, res.stop_reason);
        try testing.expectEqual(gen_steps, res.tokens.len);

        if (mode == .hier_gen) {
            // Uncached `photon.forward(concat(prompt, emitted))` at positions `[p_len .. p_len + gen_steps - 1]`
            // MUST match the pre-sample logits emitted before sampling each token.
            const total_seq = try allocator.alloc(u32, p_len + gen_steps);
            defer allocator.free(total_seq);
            if (p_len > 0) @memcpy(total_seq[0..p_len], prompt);
            @memcpy(total_seq[p_len..], res.tokens);

            var fwd = try photon.forward.forward(allocator, &weights, total_seq, .{});
            defer fwd.deinit();

            const fwd_logits = try fwd.logits.asSliceConst(f32);
            const expected_slice = fwd_logits[p_len * cfg.vocab_size .. (p_len + gen_steps) * cfg.vocab_size];
            const actual_slice = res.pre_sample_logits.?;

            const diff = maxAbsDiff(expected_slice, actual_slice);
            try testing.expect(diff <= PARITY_TOL);

            // Also verify final `nextLogits()` after the full rollout matches uncached forward([total_seq, dummy])[T].
            const final_in = try allocator.alloc(u32, total_seq.len + 1);
            defer allocator.free(final_in);
            @memcpy(final_in[0..total_seq.len], total_seq);
            final_in[total_seq.len] = 0;

            var fwd_final = try photon.forward.forward(allocator, &weights, final_in, .{});
            defer fwd_final.deinit();
            const final_all = try fwd_final.logits.asSliceConst(f32);
            const final_expected = final_all[total_seq.len * cfg.vocab_size .. (total_seq.len + 1) * cfg.vocab_size];
            const final_diff = maxAbsDiff(final_expected, try session.nextLogits());
            try testing.expect(final_diff <= PARITY_TOL);
        }
    }
}

test "G2-PARITY: cached vs uncached Convention-P parity across L=1, L=2 ([2,2], [2,3]), L=3 ([2,2,2], [2,3,2])" {
    const allocator = testing.allocator;

    try verifyPrefillAndRolloutParity(allocator, PhotonConfig.tinyL1(), 1001, .hier_gen);
    try verifyPrefillAndRolloutParity(allocator, PhotonConfig.tinyL2ExactRec(), 1002, .hier_gen);
    try verifyPrefillAndRolloutParity(allocator, PhotonConfig.tinyL2Nonuniform(), 1003, .hier_gen);
    try verifyPrefillAndRolloutParity(allocator, makeTinyL3UniformConfig(), 1004, .hier_gen);
    try verifyPrefillAndRolloutParity(allocator, PhotonConfig.tinyL3Nonuniform(), 1005, .hier_gen);
}

test "G2-PARITY: start_latent_mode=.zeros and pos_linear/linear chunkers maintain Convention-P parity" {
    const allocator = testing.allocator;

    const cfg_zeros = try PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 1 }, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
        .chunker_type = .pos_linear,
        .start_latent_mode = .zeros,
    });
    try verifyPrefillAndRolloutParity(allocator, cfg_zeros, 1006, .hier_gen);

    const cfg_lin = try PhotonConfig.initLevels(&.{ 2, 3 }, &.{ 1, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
        .chunker_type = .linear,
        .start_latent_mode = .learned,
    });
    try verifyPrefillAndRolloutParity(allocator, cfg_lin, 1007, .hier_gen);
}

test "G2-COUNTERS: exact encoder/chunker/cache invocation counts equal floor(T / C_{<=l}) with zero per-token re-encoding" {
    const allocator = testing.allocator;

    const configs = [_]PhotonConfig{
        PhotonConfig.tinyL1(),
        PhotonConfig.tinyL2ExactRec(),
        PhotonConfig.tinyL2Nonuniform(),
        makeTinyL3UniformConfig(),
        PhotonConfig.tinyL3Nonuniform(),
    };

    for (configs, 0..) |cfg, cfg_idx| {
        var weights = try reference.initSyntheticWeights(allocator, cfg, 2000 + cfg_idx);
        defer weights.deinit();

        const meta_b = try cfg.metaContextSize();
        const prompt_len = cfg.chunk_sizes[0] + 1;
        const prompt = try reference.generateTokens(allocator, cfg.vocab_size, prompt_len, 2100 + cfg_idx);
        defer allocator.free(prompt);

        var session = try GenerationSession.init(allocator, &weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 4 * meta_b + 16,
            .sampling = .{ .mode = .greedy },
        });
        defer session.deinit();

        try gen.runPrefill(&session, prompt);

        // Verify post-prefill counts.
        try testing.expectEqual(@as(u64, prompt_len), session.counters.tokens_ingested);
        try testing.expectEqual(@as(u64, prompt_len), session.counters.tokens_prefilled);
        try testing.expectEqual(@as(u64, 0), session.counters.tokens_emitted);
        for (0..cfg.num_levels) |lvl| {
            const stride = session.cumStride(lvl + 1);
            const expected_chunks: u64 = @intCast(prompt_len / stride);
            try testing.expectEqual(expected_chunks, session.counters.encoder_invocations[lvl]);
            try testing.expectEqual(expected_chunks, session.counters.enc_prefill_invocations[lvl]);
            try testing.expectEqual(@as(u64, 0), session.counters.enc_decode_invocations[lvl]);
            try testing.expectEqual(expected_chunks, session.counters.chunker_invocations[lvl]);
            try testing.expectEqual(expected_chunks, session.counters.cache_updates[lvl]);
            try testing.expectEqual(expected_chunks, @as(u64, session.encoderKvLen(lvl)));
        }

        // Step token-by-token through >2 full meta-contexts, checking exact counts on EVERY step.
        const steps = 2 * meta_b + 5;
        for (0..steps) |s| {
            const prev_enc = session.counters.encoder_invocations;
            const prev_conv = session.counters.converter_invocations;
            const prev_resets = session.counters.dec_kv_resets;

            const step_res = try gen.stepToken(&session);
            try testing.expect(!step_res.is_eos);
            try testing.expectEqual(prompt_len + s, step_res.position);

            const total_t = prompt_len + s + 1;
            try testing.expectEqual(@as(u64, total_t), session.counters.tokens_ingested);
            try testing.expectEqual(@as(u64, s + 1), session.counters.tokens_emitted);

            for (0..cfg.num_levels) |lvl| {
                const stride = session.cumStride(lvl + 1);
                const expected_chunks: u64 = @intCast(total_t / stride);
                try testing.expectEqual(expected_chunks, session.counters.encoder_invocations[lvl]);
                try testing.expectEqual(expected_chunks, session.counters.chunker_invocations[lvl]);
                try testing.expectEqual(expected_chunks, session.counters.cache_updates[lvl]);
                try testing.expectEqual(
                    session.counters.encoder_invocations[lvl],
                    session.counters.enc_prefill_invocations[lvl] + session.counters.enc_decode_invocations[lvl],
                );

                // Strictly zero superfluous encoder/converter/reset invocations when boundary did not complete.
                if (total_t % stride != 0) {
                    try testing.expectEqual(prev_enc[lvl], session.counters.encoder_invocations[lvl]);
                    try testing.expectEqual(prev_conv[lvl], session.counters.converter_invocations[lvl]);
                    try testing.expectEqual(prev_resets[lvl], session.counters.dec_kv_resets[lvl]);
                } else {
                    try testing.expectEqual(prev_enc[lvl] + 1, session.counters.encoder_invocations[lvl]);
                    try testing.expectEqual(prev_conv[lvl] + 1, session.counters.converter_invocations[lvl]);
                    try testing.expectEqual(prev_resets[lvl] + 1, session.counters.dec_kv_resets[lvl]);
                }
            }
        }
    }
}

test "G2-CACHE-BOUNDS: local decoder KV caches remain strictly <= R_l + C_l - 1 while encoder KV scales as M_l" {
    const allocator = testing.allocator;

    const cfg = PhotonConfig.tinyL3Nonuniform(); // L=3, C=[2,3,2], R=[2,2,2], B=12, GQA n_kv=2
    var weights = try reference.initSyntheticWeights(allocator, cfg, 3001);
    defer weights.deinit();

    const meta_b = try cfg.metaContextSize();
    const total_steps = 4 * meta_b + 5; // 53 tokens across 4+ meta-contexts

    var session = try GenerationSession.init(allocator, &weights, .{
        .mode = .hier_gen,
        .max_context_tokens = total_steps + 4,
        .sampling = .{ .mode = .stochastic, .seed = 99, .temperature = 0.9 },
    });
    defer session.deinit();

    try gen.runPrefill(&session, &.{});

    const bytes_per_slot_per_stack: u64 = 2 *
        @as(u64, cfg.n_layers) *
        @as(u64, cfg.n_kv_heads) *
        @as(u64, cfg.head_dim) *
        @sizeOf(f32);

    for (0..total_steps) |step| {
        const res = try gen.stepToken(&session);
        try testing.expect(!res.is_eos);
        const total_t = step + 1;

        var expected_enc_bytes: u64 = 0;
        var expected_dec_bytes: u64 = 0;

        for (0..cfg.num_levels) |lvl| {
            const stride = session.cumStride(lvl + 1);
            const expected_m_l = total_t / stride;
            const max_local = cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1;
            const local_len = session.decoderKvLen(lvl);

            // Strictly bounded local cache (`<= R_l + C_l - 1 < R_l + C_l`).
            try testing.expect(local_len >= cfg.prefix_lens[lvl]);
            try testing.expect(local_len <= max_local);
            try testing.expect(local_len <= cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl]);

            // Persistent coarse encoder cache scales as `M_l = floor(T / C_{<=l})`.
            try testing.expectEqual(expected_m_l, session.encoderKvLen(lvl));

            const enc_b = session.enc_kv[lvl].logicalBytes();
            const dec_b = session.dec_kv[lvl].logicalBytes();
            try testing.expectEqual(@as(u64, expected_m_l) * bytes_per_slot_per_stack, enc_b);
            try testing.expectEqual(@as(u64, local_len) * bytes_per_slot_per_stack, dec_b);

            expected_enc_bytes += enc_b;
            expected_dec_bytes += dec_b;
        }

        try testing.expectEqual(expected_enc_bytes, session.totalEncoderKvLogicalBytes());
        try testing.expectEqual(expected_dec_bytes, session.totalDecoderKvLogicalBytes());
        try testing.expectEqual(expected_enc_bytes + expected_dec_bytes, session.totalKvLogicalBytes());
    }

    // Confirm local caches were actually rewound across rollovers at every level.
    for (0..cfg.num_levels) |lvl| {
        const stride = session.cumStride(lvl + 1);
        try testing.expectEqual(@as(u64, total_steps / stride), session.counters.dec_kv_resets[lvl]);
    }
}

test "G2-LIFECYCLE: incremental append matches single-shot prefill bit-for-bit" {
    const allocator = testing.allocator;
    const cfg = PhotonConfig.tinyL2Nonuniform(); // C=[2,3], B=6
    var weights = try reference.initSyntheticWeights(allocator, cfg, 4001);
    defer weights.deinit();

    const full_prompt = try reference.generateTokens(allocator, cfg.vocab_size, 15, 4002);
    defer allocator.free(full_prompt);

    var single = try GenerationSession.init(allocator, &weights, .{
        .mode = .hier_gen,
        .max_context_tokens = 64,
        .sampling = .{ .mode = .stochastic, .seed = 777, .temperature = 0.8, .top_k = 8, .top_p = 0.9 },
    });
    defer single.deinit();
    try gen.runPrefill(&single, full_prompt);

    var incremental = try GenerationSession.init(allocator, &weights, .{
        .mode = .hier_gen,
        .max_context_tokens = 64,
        .sampling = .{ .mode = .stochastic, .seed = 777, .temperature = 0.8, .top_k = 8, .top_p = 0.9 },
    });
    defer incremental.deinit();

    // Split across empty, single-token, mid-chunk, exact-boundary, and multi-chunk turns: 0 + 1 + 2 + 3 + 4 + 5 = 15.
    try gen.runPrefill(&incremental, &.{});
    try gen.appendTokens(&incremental, full_prompt[0..1]);
    try gen.appendTokens(&incremental, full_prompt[1..3]);
    try gen.appendTokens(&incremental, full_prompt[3..6]);
    try gen.appendTokens(&incremental, full_prompt[6..10]);
    try gen.appendTokens(&incremental, full_prompt[10..15]);

    try expectBitIdenticalF32(try single.nextLogits(), try incremental.nextLogits());
    try testing.expectEqual(single.counters.tokens_ingested, incremental.counters.tokens_ingested);
    try testing.expectEqual(single.counters.encoder_invocations, incremental.counters.encoder_invocations);
    try testing.expectEqual(single.counters.chunker_invocations, incremental.counters.chunker_invocations);
    for (0..cfg.num_levels) |lvl| {
        try testing.expectEqual(single.encoderKvLen(lvl), incremental.encoderKvLen(lvl));
        try testing.expectEqual(single.decoderKvLen(lvl), incremental.decoderKvLen(lvl));
    }

    var res_single = try gen.generate(allocator, &single, .{ .max_new_tokens = 12 });
    defer res_single.deinit();
    var res_inc = try gen.generate(allocator, &incremental, .{ .max_new_tokens = 12 });
    defer res_inc.deinit();

    try testing.expectEqualSlices(u32, res_single.tokens, res_inc.tokens);
}

test "G2-LIFECYCLE: EOS mid-chunk halts cleanly without rollover or state corruption, and ignore_eos continues" {
    const allocator = testing.allocator;
    const cfg = PhotonConfig.tinyL2Uniform(); // C=[4,4], B=16
    var weights = try reference.initSyntheticWeights(allocator, cfg, 5001);
    defer weights.deinit();

    const prompt = try reference.generateTokens(allocator, cfg.vocab_size, 5, 5002); // r_1 = 1
    defer allocator.free(prompt);

    // Probe greedy rollout to identify the exact token emitted at step index 1 (mid-chunk: T=6 -> r_1 would be 2, not 4).
    var probe = try GenerationSession.init(allocator, &weights, .{
        .mode = .hier_gen,
        .max_context_tokens = 32,
        .sampling = .{ .mode = .greedy },
    });
    defer probe.deinit();
    try gen.runPrefill(&probe, prompt);
    var probe_res = try gen.generate(allocator, &probe, .{ .max_new_tokens = 6 });
    defer probe_res.deinit();

    const mid_chunk_eos_tok = probe_res.tokens[1];
    // Ensure token 0 != token 1 so we actually stop at index 1 (or stop at first occurrence if equal).
    var first_eos_idx: usize = 0;
    for (probe_res.tokens, 0..) |t, i| {
        if (t == mid_chunk_eos_tok) {
            first_eos_idx = i;
            break;
        }
    }

    var eos_session = try GenerationSession.init(allocator, &weights, .{
        .mode = .hier_gen,
        .max_context_tokens = 32,
        .eos_token_id = mid_chunk_eos_tok,
        .ignore_eos = false,
        .sampling = .{ .mode = .greedy },
    });
    defer eos_session.deinit();
    try gen.runPrefill(&eos_session, prompt);

    var eos_res = try gen.generate(allocator, &eos_session, .{ .max_new_tokens = 10 });
    defer eos_res.deinit();

    try testing.expectEqual(gen.StopReason.eos, eos_res.stop_reason);
    try testing.expect(eos_session.counters.eos_hit);
    try testing.expectEqual(first_eos_idx + 1, eos_res.tokens.len);
    try testing.expectEqual(mid_chunk_eos_tok, eos_res.tokens[eos_res.tokens.len - 1]);
    try testing.expectEqual(@as(u64, first_eos_idx + 1), eos_session.counters.tokens_emitted);
    // EOS is NOT ingested into KV caches / open_tokens (no post-EOS rollover or padding).
    try testing.expectEqual(@as(u64, prompt.len + first_eos_idx), eos_session.counters.tokens_ingested);
    try testing.expectEqual(@as(u64, (prompt.len + first_eos_idx) / cfg.chunk_sizes[0]), eos_session.counters.encoder_invocations[0]);
    try testing.expectError(error.AlreadyStoppedAtEos, gen.stepToken(&eos_session));

    // With `ignore_eos = true`, generation continues through the full requested length.
    var ignore_session = try GenerationSession.init(allocator, &weights, .{
        .mode = .hier_gen,
        .max_context_tokens = 32,
        .eos_token_id = mid_chunk_eos_tok,
        .ignore_eos = true,
        .sampling = .{ .mode = .greedy },
    });
    defer ignore_session.deinit();
    try gen.runPrefill(&ignore_session, prompt);

    var ignore_res = try gen.generate(allocator, &ignore_session, .{ .max_new_tokens = 6 });
    defer ignore_res.deinit();

    try testing.expectEqual(gen.StopReason.max_tokens, ignore_res.stop_reason);
    try testing.expect(!ignore_session.counters.eos_hit);
    try testing.expectEqualSlices(u32, probe_res.tokens, ignore_res.tokens);
}

test "G2-LIFECYCLE: reset, cancel, context limit enforcement, and .rec_gen rejection" {
    const allocator = testing.allocator;
    const cfg = PhotonConfig.tinyL2ExactRec(); // C=[2,2], B=4
    var weights = try reference.initSyntheticWeights(allocator, cfg, 6001);
    defer weights.deinit();

    // `.rec_gen` must explicitly return `error.UnsupportedMode` in Gate G2.
    try testing.expectError(
        error.UnsupportedMode,
        GenerationSession.init(allocator, &weights, .{ .mode = .rec_gen, .max_context_tokens = 16 }),
    );

    const prompt_a = try reference.generateTokens(allocator, cfg.vocab_size, 5, 6002);
    defer allocator.free(prompt_a);
    const prompt_b = try reference.generateTokens(allocator, cfg.vocab_size, 3, 6003);
    defer allocator.free(prompt_b);

    // 1. Fresh baseline run on prompt_b.
    var fresh = try GenerationSession.init(allocator, &weights, .{
        .mode = .hier_gen,
        .max_context_tokens = 10,
        .sampling = .{ .mode = .stochastic, .seed = 42, .temperature = 0.85 },
    });
    defer fresh.deinit();
    try testing.expectError(error.SessionNotPrefilled, gen.stepToken(&fresh));

    try gen.runPrefill(&fresh, prompt_b);
    const fresh_logits = try allocator.dupe(f32, try fresh.nextLogits());
    defer allocator.free(fresh_logits);
    var fresh_res = try gen.generate(allocator, &fresh, .{ .max_new_tokens = 6 });
    defer fresh_res.deinit();

    // 2. Dirty session runs prompt_a, resets, then runs prompt_b -> must be bit-identical to `fresh`.
    var reused = try GenerationSession.init(allocator, &weights, .{
        .mode = .hier_gen,
        .max_context_tokens = 10,
        .sampling = .{ .mode = .stochastic, .seed = 42, .temperature = 0.85 },
    });
    defer reused.deinit();

    try gen.runPrefill(&reused, prompt_a);
    var dirty_res = try gen.generate(allocator, &reused, .{ .max_new_tokens = 5 });
    defer dirty_res.deinit();

    try reused.reset();
    try testing.expectEqual(@as(u64, 0), reused.counters.tokens_ingested);
    try testing.expectEqual(@as(u64, 0), reused.counters.tokens_emitted);
    try testing.expectEqual(@as(u64, 0), reused.totalKvLogicalBytes());
    try testing.expectError(error.SessionNotPrefilled, gen.stepToken(&reused));

    try gen.runPrefill(&reused, prompt_b);
    try expectBitIdenticalF32(fresh_logits, try reused.nextLogits());
    var reused_res = try gen.generate(allocator, &reused, .{ .max_new_tokens = 6 });
    defer reused_res.deinit();
    try testing.expectEqualSlices(u32, fresh_res.tokens, reused_res.tokens);

    // 3. Context limit enforcement: max_context_tokens = 10.
    const too_long = try reference.generateTokens(allocator, cfg.vocab_size, 11, 6004);
    defer allocator.free(too_long);
    try testing.expectError(error.ContextLengthExceeded, gen.runPrefill(&reused, too_long));

    try gen.runPrefill(&reused, prompt_a); // 5 tokens ingested; 5 remaining before limit 10.
    try testing.expectError(error.ContextLengthExceeded, gen.appendTokens(&reused, too_long[0..6]));
    try testing.expectEqual(@as(u64, 5), reused.counters.tokens_ingested); // State preserved on rejected append.

    var lim_res = try gen.generate(allocator, &reused, .{ .max_new_tokens = 20 });
    defer lim_res.deinit();
    try testing.expectEqual(gen.StopReason.context_limit, lim_res.stop_reason);
    try testing.expectEqual(@as(usize, 5), lim_res.tokens.len);
    try testing.expectEqual(@as(u64, 10), reused.counters.tokens_ingested);
    try testing.expectError(error.ContextLengthExceeded, gen.stepToken(&reused));

    // 4. Cancellation releases KV backing buffers and blocks all operations until `reset()`.
    try testing.expect(reused.totalAllocatedKvBytes() > 0);
    reused.cancel();
    try testing.expectEqual(@as(u64, 0), reused.totalAllocatedKvBytes());
    try testing.expectEqual(@as(u64, 0), reused.totalKvLogicalBytes());
    try testing.expectError(error.Cancelled, reused.nextLogits());
    try testing.expectError(error.Cancelled, gen.runPrefill(&reused, prompt_b));
    try testing.expectError(error.Cancelled, gen.appendTokens(&reused, prompt_b));
    try testing.expectError(error.Cancelled, gen.stepToken(&reused));
    try testing.expectError(error.Cancelled, gen.generate(allocator, &reused, .{ .max_new_tokens = 1 }));

    // Reset after cancel re-allocates cleanly and restores bit-identical behavior.
    try reused.reset();
    try gen.runPrefill(&reused, prompt_b);
    try expectBitIdenticalF32(fresh_logits, try reused.nextLogits());
}

test "G2-ISOLATION: interleaved steps, reset, and cancel across two sessions have zero cross-contamination" {
    const allocator = testing.allocator;
    const cfg = PhotonConfig.tinyL2Nonuniform(); // C=[2,3], B=6
    var weights = try reference.initSyntheticWeights(allocator, cfg, 7001);
    defer weights.deinit();

    const prompt_a = try reference.generateTokens(allocator, cfg.vocab_size, 4, 7002);
    defer allocator.free(prompt_a);
    const prompt_b = try reference.generateTokens(allocator, cfg.vocab_size, 7, 7003);
    defer allocator.free(prompt_b);

    const cfg_a = gen.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 48,
        .sampling = .{ .mode = .stochastic, .seed = 111, .temperature = 0.9, .top_k = 10 },
    };
    const cfg_b = gen.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 48,
        .sampling = .{ .mode = .stochastic, .seed = 222, .temperature = 1.1, .top_p = 0.85 },
    };

    const steps = 14;

    // Isolated sequential reference runs.
    var iso_a = try GenerationSession.init(allocator, &weights, cfg_a);
    defer iso_a.deinit();
    try gen.runPrefill(&iso_a, prompt_a);
    var res_iso_a = try gen.generate(allocator, &iso_a, .{ .max_new_tokens = steps, .capture_pre_sample_logits = true });
    defer res_iso_a.deinit();

    var iso_b = try GenerationSession.init(allocator, &weights, cfg_b);
    defer iso_b.deinit();
    try gen.runPrefill(&iso_b, prompt_b);
    var res_iso_b = try gen.generate(allocator, &iso_b, .{ .max_new_tokens = steps, .capture_pre_sample_logits = true });
    defer res_iso_b.deinit();

    // Interleaved execution sharing the exact same `weights`.
    var sess_a = try GenerationSession.init(allocator, &weights, cfg_a);
    defer sess_a.deinit();
    var sess_b = try GenerationSession.init(allocator, &weights, cfg_b);
    defer sess_b.deinit();

    try gen.runPrefill(&sess_a, prompt_a);
    try gen.runPrefill(&sess_b, prompt_b);

    const v = cfg.vocab_size;
    var out_a = try allocator.alloc(u32, steps);
    defer allocator.free(out_a);
    var out_b = try allocator.alloc(u32, steps);
    defer allocator.free(out_b);

    for (0..steps) |i| {
        try expectBitIdenticalF32(res_iso_a.pre_sample_logits.?[i * v .. (i + 1) * v], try sess_a.nextLogits());
        out_a[i] = (try gen.stepToken(&sess_a)).token;

        try expectBitIdenticalF32(res_iso_b.pre_sample_logits.?[i * v .. (i + 1) * v], try sess_b.nextLogits());
        out_b[i] = (try gen.stepToken(&sess_b)).token;

        // Cancel and reset an unrelated third session mid-stream to ensure zero side effects.
        if (i == 5) {
            var sess_c = try GenerationSession.init(allocator, &weights, cfg_a);
            defer sess_c.deinit();
            try gen.runPrefill(&sess_c, prompt_b);
            _ = try gen.stepToken(&sess_c);
            sess_c.cancel();
        }
    }

    try testing.expectEqualSlices(u32, res_iso_a.tokens, out_a);
    try testing.expectEqualSlices(u32, res_iso_b.tokens, out_b);
    try expectBitIdenticalF32(try iso_a.nextLogits(), try sess_a.nextLogits());
    try expectBitIdenticalF32(try iso_b.nextLogits(), try sess_b.nextLogits());
}

test "G2-META-MODE: .hier_gen_meta matches .hier_gen on exact-consistency weights and defers encoding to meta boundaries" {
    const allocator = testing.allocator;

    // 1. On exact-consistency fixture (L=2 and L=3), `.hier_gen_meta` must match `.hier_gen` within `<= 1e-5`.
    const exact_cfgs = [_]PhotonConfig{
        PhotonConfig.tinyL2ExactRec(),
        makeTinyL3UniformConfig(),
    };

    for (exact_cfgs, 0..) |cfg, idx| {
        var weights = try reference.initExactConsistencyFixture(allocator, cfg, 8000 + idx);
        defer weights.deinit();

        const meta_b = try cfg.metaContextSize();
        const prompt = try reference.generateTokens(allocator, cfg.vocab_size, meta_b + 1, 8100 + idx);
        defer allocator.free(prompt);

        var eager_sess = try GenerationSession.init(allocator, &weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 4 * meta_b + 8,
            .sampling = .{ .mode = .greedy },
        });
        defer eager_sess.deinit();

        var meta_sess = try GenerationSession.init(allocator, &weights, .{
            .mode = .hier_gen_meta,
            .max_context_tokens = 4 * meta_b + 8,
            .sampling = .{ .mode = .greedy },
        });
        defer meta_sess.deinit();

        try gen.runPrefill(&eager_sess, prompt);
        try gen.runPrefill(&meta_sess, prompt);

        var eager_res = try gen.generate(allocator, &eager_sess, .{
            .max_new_tokens = 2 * meta_b + 2,
            .capture_pre_sample_logits = true,
        });
        defer eager_res.deinit();

        var meta_res = try gen.generate(allocator, &meta_sess, .{
            .max_new_tokens = 2 * meta_b + 2,
            .capture_pre_sample_logits = true,
        });
        defer meta_res.deinit();

        try testing.expectEqualSlices(u32, eager_res.tokens, meta_res.tokens);
        const diff = maxAbsDiff(eager_res.pre_sample_logits.?, meta_res.pre_sample_logits.?);
        try testing.expect(diff <= PARITY_TOL);
    }

    // 2. Verify deferred bottom-up encoding schedule on L=2, C=[2,2], B=4 with meta-aligned prompt T_p = 4:
    //    After 1, 2, 3 generated tokens (intra-meta-context), enc_decode_invocations[0] MUST be 0.
    //    On the 4th generated token (meta-context boundary T = 8), bottom-up encoding fires for all 2 level-0 chunks and 1 level-1 chunk.
    const cfg = PhotonConfig.tinyL2ExactRec(); // C=[2,2], B=4
    var rand_w = try reference.initSyntheticWeights(allocator, cfg, 8200);
    defer rand_w.deinit();

    var meta_sess = try GenerationSession.init(allocator, &rand_w, .{
        .mode = .hier_gen_meta,
        .max_context_tokens = 32,
        .sampling = .{ .mode = .greedy },
    });
    defer meta_sess.deinit();

    const aligned_prompt = [_]u32{ 1, 2, 3, 4 };
    try gen.runPrefill(&meta_sess, &aligned_prompt);
    try testing.expectEqual(@as(u64, 2), meta_sess.counters.enc_prefill_invocations[0]);
    try testing.expectEqual(@as(u64, 1), meta_sess.counters.enc_prefill_invocations[1]);

    // Steps 0, 1, 2 -> tokens_ingested = 5, 6, 7 (intra-meta-context): zero decode encoder calls!
    for (0..3) |_| {
        _ = try gen.stepToken(&meta_sess);
        try testing.expectEqual(@as(u64, 0), meta_sess.counters.enc_decode_invocations[0]);
        try testing.expectEqual(@as(u64, 0), meta_sess.counters.enc_decode_invocations[1]);
    }
    // Step 3 -> tokens_ingested = 8 (meta-context boundary): burst bottom-up encoding runs!
    _ = try gen.stepToken(&meta_sess);
    try testing.expectEqual(@as(u64, 2), meta_sess.counters.enc_decode_invocations[0]);
    try testing.expectEqual(@as(u64, 1), meta_sess.counters.enc_decode_invocations[1]);
    try testing.expectEqual(@as(u64, 4), meta_sess.counters.encoder_invocations[0]);
    try testing.expectEqual(@as(u64, 2), meta_sess.counters.encoder_invocations[1]);
}

test "G2-SAMPLER: deterministic greedy tie-breaking, seeded stochastic reproducibility, and invalid-param rejection" {
    const allocator = testing.allocator;

    // Greedy lowest-ID tie-breaking.
    try testing.expectEqual(@as(u32, 1), try gen.sampleGreedy(&.{ 1.5, 3.0, 3.0, 2.0 }));
    try testing.expectEqual(@as(u32, 0), try gen.sampleGreedy(&.{ -2.0, -2.0, -2.0 }));
    try testing.expectError(error.EmptyLogits, gen.sampleGreedy(&.{}));
    try testing.expectError(error.NonFiniteLogits, gen.sampleGreedy(&.{ 0.0, std.math.nan(f32), 1.0 }));
    try testing.expectError(error.NonFiniteLogits, gen.sampleGreedy(&.{ 0.0, std.math.inf(f32) }));

    // Invalid stochastic config rejection.
    try testing.expectError(error.InvalidTemperature, gen.Sampler.init(.{ .mode = .stochastic, .temperature = 0.0 }));
    try testing.expectError(error.InvalidTemperature, gen.Sampler.init(.{ .mode = .stochastic, .temperature = -0.5 }));
    try testing.expectError(error.InvalidTemperature, gen.Sampler.init(.{ .mode = .stochastic, .temperature = std.math.nan(f32) }));
    try testing.expectError(error.InvalidTemperature, gen.Sampler.init(.{ .mode = .stochastic, .temperature = std.math.inf(f32) }));
    try testing.expectError(error.InvalidTopK, gen.Sampler.init(.{ .mode = .stochastic, .top_k = 0 }));
    try testing.expectError(error.InvalidTopP, gen.Sampler.init(.{ .mode = .stochastic, .top_p = 0.0 }));
    try testing.expectError(error.InvalidTopP, gen.Sampler.init(.{ .mode = .stochastic, .top_p = -0.1 }));
    try testing.expectError(error.InvalidTopP, gen.Sampler.init(.{ .mode = .stochastic, .top_p = 1.01 }));
    try testing.expectError(error.InvalidTopP, gen.Sampler.init(.{ .mode = .stochastic, .top_p = std.math.nan(f32) }));

    // top_k = 1 always selects the deterministic argmax (with lowest-ID tie-break).
    var s_top1 = try gen.Sampler.init(.{ .mode = .stochastic, .seed = 123, .temperature = 1.5, .top_k = 1 });
    const tied_logits = [_]f32{ 0.1, 2.5, 2.5, -1.0 };
    for (0..16) |_| {
        try testing.expectEqual(@as(u32, 1), try s_top1.sample(allocator, &tied_logits));
    }

    // Seeded stochastic reproducibility and top-k / top-p support restriction.
    const dist_logits = [_]f32{ 0.1, 4.0, 3.8, -5.0, -5.0, -5.0 };
    var s1 = try gen.Sampler.init(.{ .mode = .stochastic, .seed = 0xCAFE_BABE, .temperature = 1.0, .top_k = 2, .top_p = 0.99 });
    var s2 = try gen.Sampler.init(.{ .mode = .stochastic, .seed = 0xCAFE_BABE, .temperature = 1.0, .top_k = 2, .top_p = 0.99 });

    var seq1: [32]u32 = undefined;
    var seq2: [32]u32 = undefined;
    for (0..32) |i| {
        seq1[i] = try s1.sample(allocator, &dist_logits);
        seq2[i] = try s2.sample(allocator, &dist_logits);
        // top_k = 2 restricts support exclusively to token IDs 1 and 2.
        try testing.expect(seq1[i] == 1 or seq1[i] == 2);
    }
    try testing.expectEqualSlices(u32, &seq1, &seq2);

    // Reset reproduces identical stream.
    s1.reset();
    for (0..32) |i| {
        try testing.expectEqual(seq1[i], try s1.sample(allocator, &dist_logits));
    }
}

test "G2-WEIGHTS-IO: PhotonWeights <-> RFRT v1 round-trip preserves provenance and yields bit-identical HierGen outputs" {
    const allocator = testing.allocator;

    const cfgs = [_]PhotonConfig{
        PhotonConfig.tinyL1(),
        PhotonConfig.tinyL2Uniform(),
        PhotonConfig.tinyL2Nonuniform(),
        PhotonConfig.tinyL3Nonuniform(),
        PhotonConfig.tinyL2ExactRec(),
    };

    for (cfgs, 0..) |cfg, idx| {
        const seed: u64 = 9000 + idx;
        var orig = try reference.initSyntheticWeights(allocator, cfg, seed);
        defer orig.deinit();
        try testing.expect(orig.is_synthetic_fixture);

        const rfrt_bytes = try gen.saveWeightsToBytes(allocator, &orig, .{
            .provenance_seed = seed,
            .max_seq_len = 128,
        });
        defer allocator.free(rfrt_bytes);

        var loaded = try gen.loadWeightsFromBytes(allocator, rfrt_bytes);
        defer loaded.deinit();

        // Explicit synthetic fixture provenance and metadata propagation.
        try testing.expect(loaded.weights.is_synthetic_fixture);
        try testing.expect(loaded.provenance.is_synthetic_fixture);
        try testing.expectEqual(seed, loaded.provenance.seed);
        try testing.expectEqual(@as(u32, 128), loaded.max_seq_len);
        try testing.expectEqual(orig.totalParams(), loaded.weights.totalParams());

        // Compare HierGen logits and generated token sequences bit-for-bit.
        const prompt = try reference.generateTokens(allocator, cfg.vocab_size, 5, 9100 + idx);
        defer allocator.free(prompt);

        const sess_cfg = gen.SessionConfig{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .sampling = .{ .mode = .stochastic, .seed = 555 + idx, .temperature = 0.9, .top_k = 8 },
        };

        var s_orig = try GenerationSession.init(allocator, &orig, sess_cfg);
        defer s_orig.deinit();
        var s_loaded = try GenerationSession.init(allocator, &loaded.weights, sess_cfg);
        defer s_loaded.deinit();

        try gen.runPrefill(&s_orig, prompt);
        try gen.runPrefill(&s_loaded, prompt);

        try expectBitIdenticalF32(try s_orig.nextLogits(), try s_loaded.nextLogits());

        var res_orig = try gen.generate(allocator, &s_orig, .{ .max_new_tokens = 12, .capture_pre_sample_logits = true });
        defer res_orig.deinit();
        var res_loaded = try gen.generate(allocator, &s_loaded, .{ .max_new_tokens = 12, .capture_pre_sample_logits = true });
        defer res_loaded.deinit();

        try testing.expectEqualSlices(u32, res_orig.tokens, res_loaded.tokens);
        try expectBitIdenticalF32(res_orig.pre_sample_logits.?, res_loaded.pre_sample_logits.?);
    }

    // Non-FP32 RFRT v1 checkpoint must be rejected explicitly by the FP32 CPU bridge.
    var f16_meta = model.HierarchyMeta.tinyL2ExactRec();
    f16_meta.dtype = .f16;
    const f16_bytes = try model.serializeSyntheticFixture(allocator, f16_meta, 9999);
    defer allocator.free(f16_bytes);
    try testing.expectError(error.UnsupportedCheckpointDType, gen.loadWeightsFromBytes(allocator, f16_bytes));
}
