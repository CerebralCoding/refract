const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const photon = refract.photon;
const reference = refract.reference;
const gen = refract.generation;

const PhotonConfig = photon.PhotonConfig;
const GenerationSession = gen.GenerationSession;
const RecGenWeights = gen.RecGenWeights;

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

fn expectedLowerEncoderWeightBytes(w: *const photon.PhotonWeights) u64 {
    var total_params: u64 = @intCast(w.enc_embed.desc.numel() catch unreachable);
    if (w.config.num_levels > 1) {
        for (0..w.config.num_levels - 1) |lvl| {
            total_params += w.levels[lvl].chunker.totalParams();
            total_params += w.levels[lvl].encoder.totalParams();
        }
    }
    return total_params * @sizeOf(f32);
}

test "G3-EXACT: Theorem B.6 exact-consistency parity across L=2, L=3 uniform, and L=3 nonuniform on aligned & partial prompts" {
    const allocator = testing.allocator;

    const configs = [_]PhotonConfig{
        PhotonConfig.tinyL2ExactRec(), // L=2, C=[2,2], B=4
        makeTinyL3UniformConfig(), // L=3, C=[2,2,2], B=8
        PhotonConfig.tinyL3Nonuniform(), // L=3, C=[2,3,2], B=12, GQA
    };

    for (configs, 0..) |cfg, cfg_idx| {
        var weights = try reference.initExactConsistencyFixture(allocator, cfg, 11000 + cfg_idx);
        defer weights.deinit();

        const c1 = cfg.chunk_sizes[0];
        const meta_b = try cfg.metaContextSize();
        const gen_steps = 3 * meta_b + 3;

        const prompt_lens = [_]usize{ 0, 1, c1 - 1, c1, c1 + 1, meta_b - 1, meta_b, meta_b + 1 };
        const pool = try reference.generateTokens(allocator, cfg.vocab_size, meta_b + 2, 11100 + cfg_idx);
        defer allocator.free(pool);

        for (prompt_lens) |p_len| {
            const prompt = pool[0..p_len];
            const max_ctx = p_len + gen_steps + 4;
            const sampling = gen.SamplingConfig{ .mode = .greedy };

            var hier_sess = try GenerationSession.init(allocator, &weights, .{
                .mode = .hier_gen,
                .max_context_tokens = max_ctx,
                .sampling = sampling,
            });
            defer hier_sess.deinit();

            var meta_sess = try GenerationSession.init(allocator, &weights, .{
                .mode = .hier_gen_meta,
                .max_context_tokens = max_ctx,
                .sampling = sampling,
            });
            defer meta_sess.deinit();

            var rec_sess = try GenerationSession.init(allocator, &weights, .{
                .mode = .rec_gen,
                .max_context_tokens = max_ctx,
                .sampling = sampling,
            });
            defer rec_sess.deinit();

            try gen.runPrefill(&hier_sess, prompt);
            try gen.runPrefill(&meta_sess, prompt);
            try gen.runPrefill(&rec_sess, prompt);

            var hier_res = try gen.generate(allocator, &hier_sess, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer hier_res.deinit();

            var meta_res = try gen.generate(allocator, &meta_sess, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer meta_res.deinit();

            var rec_res = try gen.generate(allocator, &rec_sess, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer rec_res.deinit();

            // Exact token and logit equivalence (`<= 1e-5`).
            try testing.expectEqualSlices(u32, hier_res.tokens, rec_res.tokens);
            try testing.expectEqualSlices(u32, meta_res.tokens, rec_res.tokens);
            try testing.expect(maxAbsDiff(hier_res.pre_sample_logits.?, rec_res.pre_sample_logits.?) <= PARITY_TOL);
            try testing.expect(maxAbsDiff(meta_res.pre_sample_logits.?, rec_res.pre_sample_logits.?) <= PARITY_TOL);

            // Strictly zero lower-encoder / lower-chunker invocations during RecGen decode!
            for (0..cfg.num_levels - 1) |lvl| {
                try testing.expectEqual(@as(u64, 0), rec_sess.counters.enc_decode_invocations[lvl]);
                try testing.expectEqual(@as(u64, 0), rec_sess.counters.chunker_decode_invocations[lvl]);
                try testing.expectEqual(@as(u64, 0), rec_sess.enc_kv[lvl].allocatedBytes());
            }
            try testing.expectEqual(@as(u64, 0), rec_sess.counters.fallback_reencode_count);
            try testing.expectEqual(@as(u64, 0), rec_sess.counters.fallback_to_hiergen_count);
        }

        // Verify drift helper agrees on exact-consistency fixture.
        const drift = try gen.measureRolloutDrift(
            allocator,
            &weights,
            pool[0..meta_b],
            .hier_gen,
            .rec_gen,
            3 * meta_b,
            .{ .mode = .greedy },
        );
        try testing.expect(drift.max_logit_abs_diff <= PARITY_TOL);
        try testing.expect(drift.mean_kl_divergence <= 1e-9);
        try testing.expect(drift.mean_rec_cosine_similarity >= 0.99999);
        try testing.expectEqual(@as(f64, 1.0), drift.token_agreement_rate);
        try testing.expectEqual(@as(?usize, null), drift.first_token_divergence_step);
    }
}

test "G3-THEOREM-B6: first-meta-context bit-identity between .rec_gen and .hier_gen_meta on arbitrary weights" {
    const allocator = testing.allocator;

    const configs = [_]PhotonConfig{
        PhotonConfig.tinyL2ExactRec(), // L=2, C=[2,2], B=4
        PhotonConfig.tinyL2Nonuniform(), // L=2, C=[2,3], B=6
        makeTinyL3UniformConfig(), // L=3, C=[2,2,2], B=8
    };

    for (configs, 0..) |cfg, idx| {
        // Generic non-consistent seeded synthetic weights.
        var weights = try reference.initSyntheticWeights(allocator, cfg, 12000 + idx);
        defer weights.deinit();

        const meta_b = try cfg.metaContextSize();
        const aligned_lens = [_]usize{ 0, meta_b, 2 * meta_b };
        const pool = try reference.generateTokens(allocator, cfg.vocab_size, 2 * meta_b, 12100 + idx);
        defer allocator.free(pool);

        for (aligned_lens) |p_len| {
            const prompt = pool[0..p_len];
            const max_ctx = p_len + 2 * meta_b + 4;
            const sampling = gen.SamplingConfig{ .mode = .stochastic, .seed = 77 + idx, .temperature = 0.9 };

            var meta_sess = try GenerationSession.init(allocator, &weights, .{
                .mode = .hier_gen_meta,
                .max_context_tokens = max_ctx,
                .sampling = sampling,
            });
            defer meta_sess.deinit();

            var rec_sess = try GenerationSession.init(allocator, &weights, .{
                .mode = .rec_gen,
                .max_context_tokens = max_ctx,
                .sampling = sampling,
            });
            defer rec_sess.deinit();

            try gen.runPrefill(&meta_sess, prompt);
            try gen.runPrefill(&rec_sess, prompt);

            // Across the ENTIRE first generated meta-context (`0 .. B - 1`, plus predicting `t[B]` from
            // `t[B - 1]` under SWA shifted-AR), `.rec_gen` and `.hier_gen_meta` execute identical hat-fed
            // top-down updates -> MUST be bit-for-bit identical!
            for (0..meta_b) |_| {
                try expectBitIdenticalF32(try meta_sess.nextLogits(), try rec_sess.nextLogits());
                const m_step = try gen.stepToken(&meta_sess);
                const r_step = try gen.stepToken(&rec_sess);
                try testing.expectEqual(m_step.token, r_step.token);
            }
            // Under split-region SWA, `t[B - 1]`'s output still used meta-context 0's prefix `U`,
            // while `t[B]` is the first token decoded against the new meta-context 1 prefix updated
            // from `X^(L-1)` in `.hier_gen_meta` vs `X_hat^(L-1)` in `.rec_gen`.
            try expectBitIdenticalF32(try meta_sess.nextLogits(), try rec_sess.nextLogits());
            const m_boundary = try gen.stepToken(&meta_sess);
            const r_boundary = try gen.stepToken(&rec_sess);
            try testing.expectEqual(m_boundary.token, r_boundary.token);

            // Immediately after ingesting `t[B]` against the diverged meta-context 1 prefix,
            // `nextLogits()` predicting `t[B + 1]` MUST diverge on arbitrary non-consistent weights!
            const post_diff = maxAbsDiff(try meta_sess.nextLogits(), try rec_sess.nextLogits());
            try testing.expect(post_diff > 1e-4);
        }
    }
}

test "G3-DRIFT: non-consistent synthetic weights exhibit quantified measurable drift between .hier_gen and .rec_gen" {
    const allocator = testing.allocator;

    const configs = [_]PhotonConfig{
        PhotonConfig.tinyL2ExactRec(), // L=2, C=[2,2], B=4
        PhotonConfig.tinyL2Nonuniform(), // L=2, C=[2,3], B=6
        PhotonConfig.tinyL3Nonuniform(), // L=3, C=[2,3,2], B=12
    };

    for (configs, 0..) |cfg, idx| {
        var weights = try reference.initSyntheticWeights(allocator, cfg, 13000 + idx);
        defer weights.deinit();

        const meta_b = try cfg.metaContextSize();
        const prompt = try reference.generateTokens(allocator, cfg.vocab_size, meta_b + 1, 13100 + idx);
        defer allocator.free(prompt);

        const steps = 4 * meta_b + 2;

        const drift_hier = try gen.measureRolloutDrift(
            allocator,
            &weights,
            prompt,
            .hier_gen,
            .rec_gen,
            steps,
            .{ .mode = .greedy },
        );

        try testing.expectEqual(steps, drift_hier.steps);
        try testing.expect(std.math.isFinite(drift_hier.max_logit_abs_diff));
        try testing.expect(std.math.isFinite(drift_hier.mean_logit_abs_diff));
        try testing.expect(std.math.isFinite(drift_hier.mean_kl_divergence));
        try testing.expect(std.math.isFinite(drift_hier.max_kl_divergence));
        try testing.expect(std.math.isFinite(drift_hier.mean_rec_cosine_similarity));
        try testing.expect(drift_hier.token_agreement_rate >= 0.0 and drift_hier.token_agreement_rate <= 1.0);

        // Non-consistent random weights MUST show measurable divergence (never silently hidden).
        try testing.expect(drift_hier.max_logit_abs_diff > 1e-3);
        try testing.expect(drift_hier.mean_kl_divergence > 0.0);
        try testing.expect(drift_hier.mean_rec_cosine_distance > 0.0);

        // Also quantify `.hier_gen_meta` vs `.rec_gen` drift over the same horizon.
        const drift_meta = try gen.measureRolloutDrift(
            allocator,
            &weights,
            prompt,
            .hier_gen_meta,
            .rec_gen,
            steps,
            .{ .mode = .greedy },
        );
        try testing.expect(drift_meta.max_logit_abs_diff > 1e-3);
        try testing.expect(drift_meta.mean_kl_divergence > 0.0);
    }
}

test "G3-RESIDENCY: physical release of lower encoder KV caches & weights proves zero post-prefill dependency" {
    const allocator = testing.allocator;

    const configs = [_]PhotonConfig{
        PhotonConfig.tinyL2Uniform(), // L=2, C=[4,4], B=16
        PhotonConfig.tinyL2Nonuniform(), // L=2, C=[2,3], B=6
        PhotonConfig.tinyL3Nonuniform(), // L=3, C=[2,3,2], B=12, GQA
    };

    for (configs, 0..) |cfg, idx| {
        var full_weights = try reference.initSyntheticWeights(allocator, cfg, 14000 + idx);
        defer full_weights.deinit();

        const meta_b = try cfg.metaContextSize();
        const prompt_len = meta_b + cfg.chunk_sizes[0] + 1;
        const prompt = try reference.generateTokens(allocator, cfg.vocab_size, prompt_len, 14100 + idx);
        defer allocator.free(prompt);

        const gen_steps = 3 * meta_b + 5;
        const max_ctx = prompt_len + gen_steps + 8;
        const sampling = gen.SamplingConfig{ .mode = .stochastic, .seed = 314 + idx, .temperature = 0.85, .top_k = 8 };

        // Baseline RecGen run with full immutable weights.
        var baseline = try GenerationSession.init(allocator, &full_weights, .{
            .mode = .rec_gen,
            .max_context_tokens = max_ctx,
            .sampling = sampling,
        });
        defer baseline.deinit();
        try gen.runPrefill(&baseline, prompt);
        var base_res = try gen.generate(allocator, &baseline, .{
            .max_new_tokens = gen_steps,
            .capture_pre_sample_logits = true,
        });
        defer base_res.deinit();

        // Physical weight residency release run using `RecGenWeights`.
        var rec_weights = try RecGenWeights.fromPhotonWeightsClone(allocator, &full_weights);
        defer rec_weights.deinit();

        const full_weight_bytes = full_weights.totalParams() * @sizeOf(f32);
        const expected_freed_weight_bytes = expectedLowerEncoderWeightBytes(&full_weights);
        try testing.expectEqual(full_weight_bytes, rec_weights.totalResidentWeightBytes());
        try testing.expectEqual(expected_freed_weight_bytes, rec_weights.lower_encoder_bytes_resident);
        try testing.expect(expected_freed_weight_bytes > 0);

        var sess = try GenerationSession.initWithRecGenWeights(allocator, &rec_weights, .{
            .mode = .rec_gen,
            .max_context_tokens = max_ctx,
            .sampling = sampling,
        });
        defer sess.deinit();

        // Prefill completes and automatically releases lower-encoder KV caches & open_enc_states.
        try gen.runPrefill(&sess, prompt);
        try testing.expect(sess.lower_encoders_released);
        try testing.expectEqual(@as(u64, 0), sess.lowerEncoderAllocatedKvBytes());
        try testing.expect(sess.lower_encoder_kv_bytes_released > 0);
        try testing.expect(sess.lower_encoder_open_state_bytes_released > 0);

        // Now physically free `enc_embed`, `lower_chunkers[0..L-2]`, and `lower_encoders[0..L-2]`.
        const freed_weights = rec_weights.releaseLowerEncoderWeights();
        try testing.expectEqual(expected_freed_weight_bytes, freed_weights);
        try testing.expectEqual(expected_freed_weight_bytes, rec_weights.lower_encoder_bytes_released);
        try testing.expectEqual(@as(u64, 0), rec_weights.lower_encoder_bytes_resident);
        try testing.expectEqual(full_weight_bytes - expected_freed_weight_bytes, rec_weights.totalResidentWeightBytes());
        try testing.expect(rec_weights.enc_embed == null);
        try testing.expect(rec_weights.lower_chunkers == null);
        try testing.expect(rec_weights.lower_encoders == null);

        // Idempotent second release returns 0.
        try testing.expectEqual(@as(u64, 0), rec_weights.releaseLowerEncoderWeights());

        // Generate `>= 3 * B` more tokens AFTER physical lower-encoder release!
        var released_res = try gen.generate(allocator, &sess, .{
            .max_new_tokens = gen_steps,
            .capture_pre_sample_logits = true,
        });
        defer released_res.deinit();

        // Must be bit-identical to unreleased baseline!
        try testing.expectEqualSlices(u32, base_res.tokens, released_res.tokens);
        try expectBitIdenticalF32(base_res.pre_sample_logits.?, released_res.pre_sample_logits.?);

        // Verify strictly zero post-prefill invocations of lower chunkers/encoders and zero fallbacks.
        for (0..cfg.num_levels - 1) |lvl| {
            try testing.expectEqual(@as(u64, 0), sess.counters.enc_decode_invocations[lvl]);
            try testing.expectEqual(@as(u64, 0), sess.counters.chunker_decode_invocations[lvl]);
            try testing.expectEqual(@as(u64, 0), sess.enc_kv[lvl].len);
            try testing.expectEqual(@as(u64, 0), sess.enc_kv[lvl].allocatedBytes());
        }
        const total_t = prompt_len + gen_steps;
        const expected_top_decode_updates: u64 = @intCast((total_t / meta_b) - (prompt_len / meta_b));
        try testing.expectEqual(expected_top_decode_updates, sess.counters.recgen_bottleneck_updates);
        try testing.expectEqual(expected_top_decode_updates, sess.counters.enc_decode_invocations[cfg.num_levels - 1]);
        try testing.expectEqual(expected_top_decode_updates, sess.counters.chunker_decode_invocations[cfg.num_levels - 1]);
        try testing.expectEqual(@as(u64, 0), sess.counters.fallback_reencode_count);
        try testing.expectEqual(@as(u64, 0), sess.counters.fallback_to_hiergen_count);

        // External `appendTokens` MUST fail explicitly with `error.LowerEncodersReleased`.
        try testing.expectError(error.LowerEncodersReleased, gen.appendTokens(&sess, &.{ 1, 2 }));
    }

    // Also test explicit `retain_encoder_for_multiturn = true` fallback accounting + manual release.
    const cfg_mt = PhotonConfig.tinyL2Nonuniform();
    var w_mt = try reference.initSyntheticWeights(allocator, cfg_mt, 14500);
    defer w_mt.deinit();

    var mt_sess = try GenerationSession.init(allocator, &w_mt, .{
        .mode = .rec_gen,
        .max_context_tokens = 64,
        .retain_encoder_for_multiturn = true,
        .sampling = .{ .mode = .greedy },
    });
    defer mt_sess.deinit();

    try gen.runPrefill(&mt_sess, &.{ 1, 2, 3, 4, 5 });
    try testing.expect(!mt_sess.lower_encoders_released);
    try testing.expect(mt_sess.lowerEncoderAllocatedKvBytes() > 0);

    // Normal recursive decode keeps fallback_reencode_count == 0.
    var r1 = try gen.generate(allocator, &mt_sess, .{ .max_new_tokens = 7 });
    defer r1.deinit();
    try testing.expectEqual(@as(u64, 0), mt_sess.counters.fallback_reencode_count);
    try testing.expectEqual(@as(u64, 0), mt_sess.counters.enc_decode_invocations[0]);

    // External multi-turn append triggers explicit counted fallback.
    try gen.appendTokens(&mt_sess, &.{ 6, 7, 8 });
    try testing.expectEqual(@as(u64, 1), mt_sess.counters.fallback_reencode_count);
    try testing.expectEqual(@as(u64, 1), mt_sess.counters.fallback_to_hiergen_count);
    try testing.expectEqual(gen.FallbackReason.multiturn_append, mt_sess.counters.fallback_reason);
    try testing.expectEqual(@as(u64, 15), mt_sess.counters.tokens_ingested);

    // Manual release drops lower-encoder KV/open-state bytes to 0 and rejects further appends.
    const rep = mt_sess.releaseLowerEncoders();
    try testing.expect(rep.totalBytesReleased() > 0);
    try testing.expectEqual(@as(u64, 0), mt_sess.lowerEncoderAllocatedKvBytes());
    try testing.expectError(error.LowerEncodersReleased, gen.appendTokens(&mt_sess, &.{9}));

    // Decode continues cleanly even after manual release.
    var r2 = try gen.generate(allocator, &mt_sess, .{ .max_new_tokens = 12 });
    defer r2.deinit();
    try testing.expectEqual(@as(usize, 12), r2.tokens.len);
}

test "G3-LONG-HORIZON: >= 10 * B rollout maintains 0-byte lower enc_kv, O(1) dec_kv, and floor(T/B) top enc_kv" {
    const allocator = testing.allocator;

    const configs = [_]PhotonConfig{
        PhotonConfig.tinyL2Nonuniform(), // L=2, C=[2,3], B=6 -> 63+ tokens
        makeTinyL3UniformConfig(), // L=3, C=[2,2,2], B=8 -> 83+ tokens
    };

    for (configs, 0..) |cfg, idx| {
        var weights = try reference.initSyntheticWeights(allocator, cfg, 15000 + idx);
        defer weights.deinit();

        const meta_b = try cfg.metaContextSize();
        const total_steps = 10 * meta_b + 3;
        const top_lvl = cfg.num_levels - 1;

        var sess = try GenerationSession.init(allocator, &weights, .{
            .mode = .rec_gen,
            .max_context_tokens = total_steps + 4,
            .sampling = .{ .mode = .stochastic, .seed = 155 + idx, .temperature = 1.0 },
        });
        defer sess.deinit();

        try gen.runPrefill(&sess, &.{});
        try testing.expect(sess.lower_encoders_released);

        const bytes_per_slot: u64 = 2 *
            @as(u64, cfg.n_layers) *
            @as(u64, cfg.n_kv_heads) *
            @as(u64, cfg.head_dim) *
            @sizeOf(f32);

        for (0..total_steps) |step| {
            const res = try gen.stepToken(&sess);
            try testing.expect(!res.is_eos);
            const t = step + 1;

            // Lower encoder KV caches remain strictly 0 bytes throughout the entire 10*B rollout.
            for (0..top_lvl) |lvl| {
                try testing.expectEqual(@as(usize, 0), sess.encoderKvLen(lvl));
                try testing.expectEqual(@as(u64, 0), sess.enc_kv[lvl].logicalBytes());
                try testing.expectEqual(@as(u64, 0), sess.enc_kv[lvl].allocatedBytes());
                try testing.expectEqual(@as(u64, 0), sess.counters.enc_decode_invocations[lvl]);
                try testing.expectEqual(@as(u64, 0), sess.counters.chunker_decode_invocations[lvl]);
            }

            // ONLY top-level encoder KV grows as `floor(T / B)`.
            const expected_top_len = t / meta_b;
            try testing.expectEqual(expected_top_len, sess.encoderKvLen(top_lvl));
            try testing.expectEqual(@as(u64, expected_top_len) * bytes_per_slot, sess.enc_kv[top_lvl].logicalBytes());
            try testing.expectEqual(@as(u64, expected_top_len) * bytes_per_slot, sess.totalEncoderKvLogicalBytes());
            try testing.expectEqual(@as(u64, expected_top_len), sess.counters.recgen_bottleneck_updates);

            // Every local decoder KV cache remains strictly bounded `<= R_l + C_l - 1`.
            for (0..cfg.num_levels) |lvl| {
                const local_len = sess.decoderKvLen(lvl);
                try testing.expect(local_len >= cfg.prefix_lens[lvl]);
                try testing.expect(local_len <= cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1);
            }
        }
    }
}

test "G3-EDGE-L1: L=1 dim-mismatch rejected explicitly, L=1 equal-dim runs cleanly with enc_embed release" {
    const allocator = testing.allocator;

    // 1. `tinyL1` has `d_0_enc = 8 != d_0_dec = 32` -> MUST fail explicitly per PHOTON_SPEC §5.1 Step 3.
    const cfg_mismatch = PhotonConfig.tinyL1();
    var w_mismatch = try reference.initSyntheticWeights(allocator, cfg_mismatch, 16000);
    defer w_mismatch.deinit();
    try testing.expectError(
        error.RecGenUnsupportedForDimMismatch,
        GenerationSession.init(allocator, &w_mismatch, .{ .mode = .rec_gen, .max_context_tokens = 32 }),
    );

    // 2. Valid L=1 configurations where `d_0_enc == d_0_dec == d_model`:
    //    both `C=[2]` (rmsnorm_linear) and `C=[1]` (concat).
    const valid_l1_cfgs = [_]PhotonConfig{
        makeTinyL1EqualDimConfig(2, .rmsnorm_linear),
        makeTinyL1EqualDimConfig(1, .concat),
    };

    for (valid_l1_cfgs, 0..) |cfg, idx| {
        var weights = try reference.initSyntheticWeights(allocator, cfg, 16100 + idx);
        defer weights.deinit();

        const c1 = cfg.chunk_sizes[0];
        const prompt_lens = [_]usize{ 0, 1, c1, c1 + 1, 2 * c1 };
        const pool = try reference.generateTokens(allocator, cfg.vocab_size, 2 * c1 + 1, 16200 + idx);
        defer allocator.free(pool);

        for (prompt_lens) |p_len| {
            const prompt = pool[0..p_len];
            var rec_weights = try RecGenWeights.fromPhotonWeightsClone(allocator, &weights);
            defer rec_weights.deinit();

            var sess = try GenerationSession.initWithRecGenWeights(allocator, &rec_weights, .{
                .mode = .rec_gen,
                .max_context_tokens = 32,
                .sampling = .{ .mode = .greedy },
            });
            defer sess.deinit();

            try gen.runPrefill(&sess, prompt);
            // Physically release `enc_embed` (zero lower levels exist when L=1, only `enc_embed` is releasable).
            const freed = rec_weights.releaseLowerEncoderWeights();
            try testing.expectEqual(expectedLowerEncoderWeightBytes(&weights), freed);
            try testing.expect(rec_weights.enc_embed == null);

            const steps = 4 * c1 + 1;
            var res = try gen.generate(allocator, &sess, .{ .max_new_tokens = steps });
            defer res.deinit();

            try testing.expectEqual(steps, res.tokens.len);
            const total_t = p_len + steps;
            try testing.expectEqual(total_t / c1, sess.encoderKvLen(0));
            try testing.expectEqual(@as(u64, (total_t / c1) - (p_len / c1)), sess.counters.recgen_bottleneck_updates);
            try testing.expect(sess.decoderKvLen(0) <= cfg.prefix_lens[0] + c1 - 1);
            try testing.expectError(error.LowerEncodersReleased, gen.appendTokens(&sess, &.{0}));
        }
    }
}

test "G3-LIFECYCLE-ISOLATION: prompt boundaries, EOS mid-chunk, reset, cancel, context limit, and interleaved isolation" {
    const allocator = testing.allocator;
    const cfg = PhotonConfig.tinyL2Nonuniform(); // L=2, C=[2,3], B=6
    var weights = try reference.initSyntheticWeights(allocator, cfg, 17000);
    defer weights.deinit();

    const c1 = cfg.chunk_sizes[0];
    const meta_b = try cfg.metaContextSize();
    const pool = try reference.generateTokens(allocator, cfg.vocab_size, meta_b + 3, 17001);
    defer allocator.free(pool);

    // 1. Prompt boundary sweep (`0, 1, C_1-1, C_1, C_1+1, B-1, B, B+1`):
    //    post-prefill logits MUST match `.hier_gen` bit-for-bit, and rollout executes cleanly.
    const boundary_lens = [_]usize{ 0, 1, c1 - 1, c1, c1 + 1, meta_b - 1, meta_b, meta_b + 1 };
    for (boundary_lens) |p_len| {
        const prompt = pool[0..p_len];
        var h_sess = try GenerationSession.init(allocator, &weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 48,
            .sampling = .{ .mode = .greedy },
        });
        defer h_sess.deinit();
        var r_sess = try GenerationSession.init(allocator, &weights, .{
            .mode = .rec_gen,
            .max_context_tokens = 48,
            .sampling = .{ .mode = .greedy },
        });
        defer r_sess.deinit();

        try gen.runPrefill(&h_sess, prompt);
        try gen.runPrefill(&r_sess, prompt);
        try expectBitIdenticalF32(try h_sess.nextLogits(), try r_sess.nextLogits());

        var r_out = try gen.generate(allocator, &r_sess, .{ .max_new_tokens = 2 * meta_b + 1 });
        defer r_out.deinit();
        try testing.expectEqual(2 * meta_b + 1, r_out.tokens.len);
        try testing.expectEqual(@as(u64, 0), r_sess.counters.enc_decode_invocations[0]);
    }

    // 2. EOS mid-chunk halts cleanly without post-EOS rollover; `ignore_eos = true` continues.
    const eos_prompt = pool[0..5]; // r_1 = 1
    var probe = try GenerationSession.init(allocator, &weights, .{
        .mode = .rec_gen,
        .max_context_tokens = 32,
        .sampling = .{ .mode = .greedy },
    });
    defer probe.deinit();
    try gen.runPrefill(&probe, eos_prompt);
    var probe_res = try gen.generate(allocator, &probe, .{ .max_new_tokens = 8 });
    defer probe_res.deinit();

    const target_eos = probe_res.tokens[2];
    var expected_eos_idx: usize = 0;
    for (probe_res.tokens, 0..) |t, i| {
        if (t == target_eos) {
            expected_eos_idx = i;
            break;
        }
    }

    var eos_sess = try GenerationSession.init(allocator, &weights, .{
        .mode = .rec_gen,
        .max_context_tokens = 32,
        .eos_token_id = target_eos,
        .ignore_eos = false,
        .sampling = .{ .mode = .greedy },
    });
    defer eos_sess.deinit();
    try gen.runPrefill(&eos_sess, eos_prompt);
    var eos_res = try gen.generate(allocator, &eos_sess, .{ .max_new_tokens = 12 });
    defer eos_res.deinit();

    try testing.expectEqual(gen.StopReason.eos, eos_res.stop_reason);
    try testing.expect(eos_sess.counters.eos_hit);
    try testing.expectEqual(expected_eos_idx + 1, eos_res.tokens.len);
    try testing.expectEqual(@as(u64, eos_prompt.len + expected_eos_idx), eos_sess.counters.tokens_ingested);
    try testing.expectError(error.AlreadyStoppedAtEos, gen.stepToken(&eos_sess));

    // 3. `reset()`, `cancel()`, and `max_context_tokens`.
    const too_long = try reference.generateTokens(allocator, cfg.vocab_size, 13, 17099);
    defer allocator.free(too_long);
    var lifec = try GenerationSession.init(allocator, &weights, .{
        .mode = .rec_gen,
        .max_context_tokens = 12,
        .sampling = .{ .mode = .stochastic, .seed = 88, .temperature = 0.9 },
    });
    defer lifec.deinit();
    try testing.expectError(error.ContextLengthExceeded, gen.runPrefill(&lifec, too_long));
    try gen.runPrefill(&lifec, pool[0..5]);
    const ref_logits = try allocator.dupe(f32, try lifec.nextLogits());
    defer allocator.free(ref_logits);
    var ref_gen = try gen.generate(allocator, &lifec, .{ .max_new_tokens = 20 });
    defer ref_gen.deinit();
    try testing.expectEqual(gen.StopReason.context_limit, ref_gen.stop_reason);
    try testing.expectEqual(@as(usize, 7), ref_gen.tokens.len);
    try testing.expectError(error.ContextLengthExceeded, gen.stepToken(&lifec));

    // Cancel frees ALL KV caches (including top-level `enc_kv[L-1]` and `dec_kv[0..L-1]`).
    lifec.cancel();
    try testing.expectEqual(@as(u64, 0), lifec.totalAllocatedKvBytes());
    try testing.expectError(error.Cancelled, gen.stepToken(&lifec));
    try testing.expectError(error.Cancelled, gen.runPrefill(&lifec, pool[0..5]));

    // Reset after cancel restores bit-identical behavior.
    try lifec.reset();
    try gen.runPrefill(&lifec, pool[0..5]);
    try expectBitIdenticalF32(ref_logits, try lifec.nextLogits());
    var after_reset = try gen.generate(allocator, &lifec, .{ .max_new_tokens = 20 });
    defer after_reset.deinit();
    try testing.expectEqualSlices(u32, ref_gen.tokens, after_reset.tokens);

    // 4. Interleaved session isolation: two `.rec_gen` sessions + one `.hier_gen` session sharing `weights`.
    const cfg_a = gen.SessionConfig{
        .mode = .rec_gen,
        .max_context_tokens = 48,
        .sampling = .{ .mode = .stochastic, .seed = 901, .temperature = 0.85, .top_k = 8 },
    };
    const cfg_b = gen.SessionConfig{
        .mode = .rec_gen,
        .max_context_tokens = 48,
        .sampling = .{ .mode = .stochastic, .seed = 902, .temperature = 1.05, .top_p = 0.9 },
    };
    const iso_steps = 15;

    var iso_a = try GenerationSession.init(allocator, &weights, cfg_a);
    defer iso_a.deinit();
    try gen.runPrefill(&iso_a, pool[0..3]);
    var iso_a_res = try gen.generate(allocator, &iso_a, .{ .max_new_tokens = iso_steps, .capture_pre_sample_logits = true });
    defer iso_a_res.deinit();

    var iso_b = try GenerationSession.init(allocator, &weights, cfg_b);
    defer iso_b.deinit();
    try gen.runPrefill(&iso_b, pool[2..9]);
    var iso_b_res = try gen.generate(allocator, &iso_b, .{ .max_new_tokens = iso_steps, .capture_pre_sample_logits = true });
    defer iso_b_res.deinit();

    var int_a = try GenerationSession.init(allocator, &weights, cfg_a);
    defer int_a.deinit();
    var int_b = try GenerationSession.init(allocator, &weights, cfg_b);
    defer int_b.deinit();
    var int_h = try GenerationSession.init(allocator, &weights, .{
        .mode = .hier_gen,
        .max_context_tokens = 48,
        .sampling = .{ .mode = .greedy },
    });
    defer int_h.deinit();

    try gen.runPrefill(&int_a, pool[0..3]);
    try gen.runPrefill(&int_b, pool[2..9]);
    try gen.runPrefill(&int_h, pool[0..5]);

    const v = cfg.vocab_size;
    for (0..iso_steps) |i| {
        try expectBitIdenticalF32(iso_a_res.pre_sample_logits.?[i * v .. (i + 1) * v], try int_a.nextLogits());
        const sa = try gen.stepToken(&int_a);
        try testing.expectEqual(iso_a_res.tokens[i], sa.token);

        try expectBitIdenticalF32(iso_b_res.pre_sample_logits.?[i * v .. (i + 1) * v], try int_b.nextLogits());
        const sb = try gen.stepToken(&int_b);
        try testing.expectEqual(iso_b_res.tokens[i], sb.token);

        _ = try gen.stepToken(&int_h);
    }
    try expectBitIdenticalF32(try iso_a.nextLogits(), try int_a.nextLogits());
    try expectBitIdenticalF32(try iso_b.nextLogits(), try int_b.nextLogits());
}
