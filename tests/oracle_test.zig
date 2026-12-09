const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const core = refract.core;
const photon = refract.photon;
const reference = refract.reference;

const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const ForwardOutput = photon.ForwardOutput;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn expectAllFinite(vals: []const f32) !void {
    for (vals) |v| {
        try testing.expect(std.math.isFinite(v));
    }
}

test "TV-01: exact parameter counts for published 600M, 900M, 1.2B (Candidate A) and tiny T1..T5" {
    // 600M (P1 Table 16)
    const cfg600_z = PhotonConfig.published600M(.zeros);
    const p600_z = try photon.param_count.compute(&cfg600_z);
    try testing.expectEqual(@as(u64, 13_312_000), p600_z.enc_embed);
    try testing.expectEqual(@as(u64, 0), p600_z.levels[0].chunker);
    try testing.expectEqual(@as(u64, 126_106_240), p600_z.levels[0].encoder);
    try testing.expectEqual(@as(u64, 11_083_904), p600_z.levels[1].chunker);
    try testing.expectEqual(@as(u64, 126_106_240), p600_z.levels[1].encoder);
    try testing.expectEqual(@as(u64, 5_541_120), p600_z.levels[1].converter);
    try testing.expectEqual(@as(u64, 126_106_240), p600_z.levels[1].decoder);
    try testing.expectEqual(@as(u64, 5_541_120), p600_z.levels[0].converter);
    try testing.expectEqual(@as(u64, 53_248_000), p600_z.dec_embed);
    try testing.expectEqual(@as(u64, 126_106_240), p600_z.levels[0].decoder);
    try testing.expectEqual(@as(u64, 53_248_000), p600_z.lm_head);
    try testing.expectEqual(@as(u64, 0), p600_z.start_latent);
    try testing.expectEqual(@as(u64, 425_988), p600_z.lightning_indexer);
    try testing.expectEqual(@as(u64, 646_825_092), p600_z.total);
    try testing.expectEqual(@as(u64, 646_825_092), p600_z.table_total_without_start_latent);

    const cfg600_l = PhotonConfig.published600M(.learned);
    const p600_l = try photon.param_count.compute(&cfg600_l);
    try testing.expectEqual(@as(u64, 646_826_756), p600_l.total);

    // 900M (P1 Table 17 + Lightning Indexer 128/4)
    const cfg900_z = PhotonConfig.published900M(.zeros);
    const p900_z = try photon.param_count.compute(&cfg900_z);
    try testing.expectEqual(@as(u64, 14_336_000), p900_z.enc_embed);
    try testing.expectEqual(@as(u64, 188_108_032), p900_z.levels[0].encoder);
    try testing.expectEqual(@as(u64, 12_854_016), p900_z.levels[1].chunker);
    try testing.expectEqual(@as(u64, 6_426_112), p900_z.levels[1].converter);
    try testing.expectEqual(@as(u64, 57_344_000), p900_z.dec_embed);
    try testing.expectEqual(@as(u64, 907_621_124), p900_z.total);

    const cfg900_l = PhotonConfig.published900M(.learned);
    const p900_l = try photon.param_count.compute(&cfg900_l);
    try testing.expectEqual(@as(u64, 907_622_916), p900_l.total);

    // 1.2B (P1 Table 18, Candidate A resolved: 1920 -> 1920, R=2 + Lightning Indexer 128/4)
    const cfg1200_z = PhotonConfig.published1_2B(.zeros);
    const p1200_z = try photon.param_count.compute(&cfg1200_z);
    try testing.expectEqual(@as(u64, 15_360_000), p1200_z.enc_embed);
    try testing.expectEqual(@as(u64, 265_445_760), p1200_z.levels[0].encoder);
    try testing.expectEqual(@as(u64, 14_755_200), p1200_z.levels[1].chunker);
    try testing.expectEqual(@as(u64, 7_376_640), p1200_z.levels[1].converter);
    try testing.expectEqual(@as(u64, 7_376_640), p1200_z.levels[0].converter);
    try testing.expectEqual(@as(u64, 61_440_000), p1200_z.dec_embed);
    try testing.expectEqual(@as(u64, 61_440_000), p1200_z.lm_head);
    try testing.expectEqual(@as(u64, 1_230_023_044), p1200_z.total);

    const cfg1200_l = PhotonConfig.published1_2B(.learned);
    const p1200_l = try photon.param_count.compute(&cfg1200_l);
    try testing.expectEqual(@as(u64, 1_230_024_964), p1200_l.total);

    // All 5 tiny configs T1..T5 (verified both analytically AND against allocated HostTensors)
    const tiny_cases = [_]struct { cfg: PhotonConfig, expected: u64 }{
        .{ .cfg = PhotonConfig.tinyL1(), .expected = 49_060 },
        .{ .cfg = PhotonConfig.tinyL2Uniform(), .expected = 96_708 },
        .{ .cfg = PhotonConfig.tinyL2Nonuniform(), .expected = 95_108 },
        .{ .cfg = PhotonConfig.tinyL3Nonuniform(), .expected = 73_732 },
        .{ .cfg = PhotonConfig.tinyL2ExactRec(), .expected = 13_634 },
    };

    for (tiny_cases) |tc| {
        const bd = try photon.param_count.compute(&tc.cfg);
        try testing.expectEqual(tc.expected, bd.total);

        var weights = try PhotonWeights.allocZeroed(testing.allocator, tc.cfg);
        defer weights.deinit();
        try testing.expectEqual(tc.expected, weights.totalParams());
    }
}

test "TV-01: D_0_enc head-divisibility exemption and invalid config rejection" {
    // D_0_enc = 7 is odd and NOT divisible by n_heads = 2, while D = 4 * 7 = 28 = 2 * 14 (even head_dim).
    // Must succeed per PHOTON_SPEC §3.2.
    const asym_ok = try PhotonConfig.initLevels(&.{ 4, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 7,
        .d_model = 28,
        .d_ff = 56,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 14,
        .n_layers = 1,
    });
    try asym_ok.validate();

    // Invalid hierarchy depth L=0
    try testing.expectError(error.InvalidHierarchyDepth, PhotonConfig.initLevels(&.{}, &.{}, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 4,
        .head_dim = 8,
        .n_layers = 1,
    }));

    // Odd head_dim (RoPE invalid)
    try testing.expectError(error.InvalidHeadConfig, PhotonConfig.initLevels(&.{2}, &.{2}, .{
        .vocab_size = 32,
        .d_0_enc = 15,
        .d_model = 30,
        .d_ff = 64,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 15,
        .n_layers = 1,
    }));

    // GQA non-divisible n_heads % n_kv_heads != 0
    try testing.expectError(error.InvalidHeadConfig, PhotonConfig.initLevels(&.{2}, &.{2}, .{
        .vocab_size = 32,
        .d_0_enc = 16,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 3,
        .head_dim = 8,
        .n_layers = 1,
    }));

    // Concat chunker dimension mismatch: C_1 * D_0_enc != D
    try testing.expectError(error.InvalidChunkerDimension, PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 10,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 4,
        .head_dim = 8,
        .n_layers = 1,
    }));

    // Latent encoder/decoder width mismatch (TV-01)
    try testing.expectError(error.LatentWidthMismatch, PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 32,
        .d_dec_latent = 24,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 4,
        .head_dim = 8,
        .n_layers = 1,
    }));

    // Weight tying rejected under asymmetry (TV-01)
    try testing.expectError(error.InvalidWeightTying, PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 4,
        .head_dim = 8,
        .n_layers = 1,
        .tie_word_embeddings = true,
    }));

    // Token-level rec loss rejected when D_0_enc != D_0_dec
    try testing.expectError(error.IncompatibleRecLossDims, PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 4,
        .head_dim = 8,
        .n_layers = 1,
        .rec_loss_include_token_level = true,
    }));

    // Out-of-range token ID rejected at runtime
    const cfg = PhotonConfig.tinyL1();
    var w = try reference.initSyntheticWeights(testing.allocator, cfg, 11);
    defer w.deinit();
    const bad_tokens = [_]u32{ 1, 2, @intCast(cfg.vocab_size), 4 };
    try testing.expectError(error.TokenIdOutOfRange, photon.forward.forward(testing.allocator, &w, &bad_tokens, .{}));
}

test "TV-02: strict causality perturbation matrix (L=2 and L=3, divisible and indivisible)" {
    const cases = [_]struct {
        cfg: PhotonConfig,
        seq_len: usize,
        perturb_positions: []const usize,
        seed: u64,
    }{
        .{
            .cfg = PhotonConfig.tinyL2Uniform(),
            .seq_len = 32,
            .perturb_positions = &.{ 1, 3, 4, 8, 15, 16, 17, 30, 31 },
            .seed = 101,
        },
        .{
            .cfg = PhotonConfig.tinyL2Uniform(),
            .seq_len = 23,
            .perturb_positions = &.{ 2, 4, 15, 16, 21, 22 },
            .seed = 102,
        },
        .{
            .cfg = PhotonConfig.tinyL3Nonuniform(),
            .seq_len = 24,
            .perturb_positions = &.{ 1, 2, 5, 6, 11, 12, 13, 22, 23 },
            .seed = 103,
        },
        .{
            .cfg = PhotonConfig.tinyL3Nonuniform(),
            .seq_len = 17,
            .perturb_positions = &.{ 1, 6, 12, 15, 16 },
            .seed = 104,
        },
    };

    for (cases) |tc| {
        var weights = try reference.initSyntheticWeights(testing.allocator, tc.cfg, tc.seed);
        defer weights.deinit();

        const base_tokens = try reference.generateTokens(testing.allocator, tc.cfg.vocab_size, tc.seq_len, tc.seed + 1000);
        defer testing.allocator.free(base_tokens);

        var base_out = try photon.forward.forward(testing.allocator, &weights, base_tokens, .{ .capture_trace = true });
        defer base_out.deinit();
        const base_logits = try base_out.logits.asSliceConst(f32);
        try expectAllFinite(base_logits);

        const mod_tokens = try testing.allocator.dupe(u32, base_tokens);
        defer testing.allocator.free(mod_tokens);
        const v = tc.cfg.vocab_size;

        for (tc.perturb_positions) |k| {
            @memcpy(mod_tokens, base_tokens);
            mod_tokens[k] = @intCast((base_tokens[k] + 7) % v);

            var mod_out = try photon.forward.forward(testing.allocator, &weights, mod_tokens, .{ .capture_trace = true });
            defer mod_out.deinit();
            const mod_logits = try mod_out.logits.asSliceConst(f32);

            // Convention P: logits[p] predicts t[p] from strict prefix t[0..p-1].
            // Perturbing t[k] MUST leave logits[0..=k] bit-identical (zero future & zero self-state leak).
            const prefix_elems = (k + 1) * v;
            try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(base_logits[0..prefix_elems], mod_logits[0..prefix_elems]));

            // Positive causal reach: perturbing t[k] MUST change downstream logits[k+1..T-1].
            if (k + 1 < tc.seq_len) {
                const suffix_diff = maxAbsDiff(base_logits[prefix_elems..], mod_logits[prefix_elems..]);
                try testing.expect(suffix_diff > 1e-6);
            }
        }

        // Module-level converter shift check: perturbing a token in meta-context 0 leaves U^(L)[0]
        // bit-identical and changes U^(L)[1].
        const meta_b = try tc.cfg.metaContextSize();
        if (tc.seq_len > meta_b) {
            @memcpy(mod_tokens, base_tokens);
            mod_tokens[0] = @intCast((base_tokens[0] + 5) % v);

            var mod_out = try photon.forward.forward(testing.allocator, &weights, mod_tokens, .{ .capture_trace = true });
            defer mod_out.deinit();

            const top_lvl = tc.cfg.num_levels - 1;
            const u_base = try base_out.trace.?.levels[top_lvl].conv_prefixes.asSliceConst(f32);
            const u_mod = try mod_out.trace.?.levels[top_lvl].conv_prefixes.asSliceConst(f32);
            const prefix_stride = tc.cfg.prefix_lens[top_lvl] * tc.cfg.decoderDimAt(top_lvl);

            try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(u_base[0..prefix_stride], u_mod[0..prefix_stride]));
            try testing.expect(maxAbsDiff(u_base[prefix_stride .. 2 * prefix_stride], u_mod[prefix_stride .. 2 * prefix_stride]) > 1e-6);
        }
    }
}

test "TV-03 & TV-05: local decoder isolation, bounded attention window, and shifted token-AR contract" {
    const cfg = PhotonConfig.tinyL2Uniform(); // C=(4,4), R=(2,2), B=16
    var weights = try reference.initSyntheticWeights(testing.allocator, cfg, 202);
    defer weights.deinit();

    // 1. Bounded local attention span check across T=64 (4 meta-contexts)
    const tokens_long = try reference.generateTokens(testing.allocator, cfg.vocab_size, 64, 203);
    defer testing.allocator.free(tokens_long);

    var out_long = try photon.forward.forward(testing.allocator, &weights, tokens_long, .{ .capture_trace = true });
    defer out_long.deinit();
    const trace = &out_long.trace.?;
    const meta_b = try cfg.metaContextSize();
    for (0..cfg.num_levels) |lvl| {
        if (lvl == 0) {
            // dec[1] uses bounded Split-Region SWA (R_1 + W + 1 + <= K * B recalled tokens).
            const max_swa_allowed = cfg.prefix_lens[0] + cfg.local_swa_window + 1 + cfg.sparse_recall_top_k * meta_b;
            try testing.expect(trace.levels[0].max_local_window_used <= max_swa_allowed);
            try testing.expect(trace.levels[0].max_local_window_used >= cfg.prefix_lens[0] + cfg.local_swa_window + 1);
        } else {
            const max_allowed = cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1;
            try testing.expect(trace.levels[lvl].max_local_window_used <= max_allowed);
            try testing.expectEqual(max_allowed, trace.levels[lvl].max_local_window_used);
        }
    }

    // 2. Direct local isolation on higher-level decoder dec[2]: chunk g=2 of dec[2] decoded solely from
    //    U^(2)[2] and its own local enc[1] states matches full forward trace bit-identically (zero cross-chunk attention).
    const g2: usize = 2;
    const c2 = cfg.chunk_sizes[1];
    const r2 = cfg.prefix_lens[1];
    const d1 = cfg.decoderDimAt(1);

    const u2_all = try trace.levels[1].conv_prefixes.asSliceConst(f32);
    const enc1_all = try trace.levels[0].enc_states.asSliceConst(f32);
    const x_hat1_all = try trace.levels[1].dec_reconstructions.asSliceConst(f32);

    const prefix_g2 = u2_all[g2 * r2 * d1 .. (g2 + 1) * r2 * d1];
    const hist_g2 = enc1_all[g2 * c2 * d1 .. (g2 * c2 + c2 - 1) * d1];

    const isolated_out = try testing.allocator.alloc(f32, c2 * d1);
    defer testing.allocator.free(isolated_out);
    try photon.forward.decodeLocalChunk(
        testing.allocator,
        &cfg,
        &weights.levels[1].decoder,
        prefix_g2,
        hist_g2,
        r2,
        c2,
        d1,
        isolated_out,
    );
    const full_chunk_g2 = x_hat1_all[g2 * c2 * d1 .. (g2 + 1) * c2 * d1];
    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(isolated_out, full_chunk_g2));

    // 3. Same-meta-context perturbation (TV-05 shifted teacher-forced local decoder contract):
    //    Perturb t[4] (first token of level-1 chunk 1 inside meta-context 0).
    //    - Chunk 0 (logits[0..3]) and self position logits[4] remain bit-identical.
    //    - Within-chunk next position logits[5] MUST change (shifted token-AR).
    //    - Perturbing t[9] (inside chunk 2) leaves chunks 0 and 1 (logits[0..7]) and logits[8..9] bit-identical.
    const t16 = tokens_long[0..16];
    var base16 = try photon.forward.forward(testing.allocator, &weights, t16, .{});
    defer base16.deinit();
    const base_l = try base16.logits.asSliceConst(f32);
    const v = cfg.vocab_size;

    const mod16 = try testing.allocator.dupe(u32, t16);
    defer testing.allocator.free(mod16);
    mod16[4] = @intCast((t16[4] + 3) % v);
    var out_mod4 = try photon.forward.forward(testing.allocator, &weights, mod16, .{});
    defer out_mod4.deinit();
    const mod4_l = try out_mod4.logits.asSliceConst(f32);

    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(base_l[0 .. 5 * v], mod4_l[0 .. 5 * v]));
    try testing.expect(maxAbsDiff(base_l[5 * v .. 6 * v], mod4_l[5 * v .. 6 * v]) > 1e-6);

    @memcpy(mod16, t16);
    mod16[9] = @intCast((t16[9] + 3) % v);
    var out_mod9 = try photon.forward.forward(testing.allocator, &weights, mod16, .{});
    defer out_mod9.deinit();
    const mod9_l = try out_mod9.logits.asSliceConst(f32);

    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(base_l[0 .. 10 * v], mod9_l[0 .. 10 * v]));
    try testing.expect(maxAbsDiff(base_l[10 * v .. 11 * v], mod9_l[10 * v .. 11 * v]) > 1e-6);
}

test "TV-06: hierarchical boundary sweep across L=1, L=2 uniform/nonuniform, and L=3" {
    const configs = [_]struct { cfg: PhotonConfig, seed: u64 }{
        .{ .cfg = PhotonConfig.tinyL1(), .seed = 301 },
        .{ .cfg = PhotonConfig.tinyL2Uniform(), .seed = 302 },
        .{ .cfg = PhotonConfig.tinyL2Nonuniform(), .seed = 303 },
        .{ .cfg = PhotonConfig.tinyL3Nonuniform(), .seed = 304 },
    };

    for (configs) |entry| {
        const cfg = entry.cfg;
        var weights = try reference.initSyntheticWeights(testing.allocator, cfg, entry.seed);
        defer weights.deinit();

        const c1 = cfg.chunk_sizes[0];
        const b = try cfg.metaContextSize();
        const full_len = 2 * b + 3;

        const full_tokens = try reference.generateTokens(testing.allocator, cfg.vocab_size, full_len, entry.seed + 500);
        defer testing.allocator.free(full_tokens);

        var full_out = try photon.forward.forward(testing.allocator, &weights, full_tokens, .{ .capture_trace = true });
        defer full_out.deinit();
        const full_logits = try full_out.logits.asSliceConst(f32);
        try expectAllFinite(full_logits);

        // Explicit T = 0 policy: empty [0, V] logits and InsufficientTokensForLoss
        var empty_out = try photon.forward.forward(testing.allocator, &weights, &.{}, .{ .capture_trace = true });
        defer empty_out.deinit();
        try testing.expectEqualSlices(usize, &.{ 0, cfg.vocab_size }, empty_out.logits.desc.shape.slice());
        try testing.expectEqual(@as(usize, 0), try empty_out.logits.desc.numel());
        try testing.expectError(
            error.InsufficientTokensForLoss,
            photon.loss.computeLoss(testing.allocator, &weights, &.{}, null, .{}),
        );

        // Explicit T = 1 policy: valid forward logits [1, V], fails shifted training loss
        var single_out = try photon.forward.forward(testing.allocator, &weights, full_tokens[0..1], .{ .capture_trace = true });
        defer single_out.deinit();
        try testing.expectEqualSlices(usize, &.{ 1, cfg.vocab_size }, single_out.logits.desc.shape.slice());
        const single_logits = try single_out.logits.asSliceConst(f32);
        try expectAllFinite(single_logits);
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(single_logits, full_logits[0..cfg.vocab_size]));
        try testing.expectError(
            error.InsufficientTokensForLoss,
            photon.loss.computeLoss(testing.allocator, &weights, full_tokens[0..1], null, .{}),
        );

        // Sweep boundary lengths: 1, C_1-1, C_1, C_1+1, B-1, B, B+1
        const lengths = [_]usize{ 1, c1 - 1, c1, c1 + 1, b - 1, b, b + 1 };
        for (lengths) |len| {
            if (len == 0 or len > full_len) continue;
            var sub_out = try photon.forward.forward(testing.allocator, &weights, full_tokens[0..len], .{ .capture_trace = true });
            defer sub_out.deinit();
            const sub_logits = try sub_out.logits.asSliceConst(f32);
            try expectAllFinite(sub_logits);

            // Prefix truncation invariance: truncated forward MUST match full forward bit-identically.
            const expected_slice = full_logits[0 .. len * cfg.vocab_size];
            try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(sub_logits, expected_slice));
        }
    }
}

test "FM-03 & TV-04: top-down recursive wiring (perturbing top-level F^(L) changes logits and token NLL at alpha=0)" {
    const configs = [_]struct { cfg: PhotonConfig, seed: u64 }{
        .{ .cfg = PhotonConfig.tinyL2Nonuniform(), .seed = 401 },
        .{ .cfg = PhotonConfig.tinyL3Nonuniform(), .seed = 402 },
    };

    for (configs) |entry| {
        const cfg = entry.cfg;
        const b = try cfg.metaContextSize();
        const seq_len = 2 * b + 2;

        var base_w = try reference.initSyntheticWeights(testing.allocator, cfg, entry.seed);
        defer base_w.deinit();
        var pert_w = try base_w.clone(testing.allocator);
        defer pert_w.deinit();

        // Perturb ONLY top-level encoder F^(L) weights.
        const top_lvl = cfg.num_levels - 1;
        const top_norm = try pert_w.levels[top_lvl].encoder.final_norm.asSliceMut(f32);
        for (top_norm) |*v| v.* += 0.5;
        const top_wq = try pert_w.levels[top_lvl].encoder.layers[0].w_q.asSliceMut(f32);
        for (top_wq) |*v| v.* += 0.25;

        const tokens = try reference.generateTokens(testing.allocator, cfg.vocab_size, seq_len, entry.seed + 77);
        defer testing.allocator.free(tokens);

        var base_out = try photon.forward.forward(testing.allocator, &base_w, tokens, .{ .capture_trace = true });
        defer base_out.deinit();
        var pert_out = try photon.forward.forward(testing.allocator, &pert_w, tokens, .{ .capture_trace = true });
        defer pert_out.deinit();

        const base_logits = try base_out.logits.asSliceConst(f32);
        const pert_logits = try pert_out.logits.asSliceConst(f32);
        const v = cfg.vocab_size;

        // Meta-context 0 (tokens 0..B-1) uses start_latent, NOT X^(L)[0]: must stay bit-identical.
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(base_logits[0 .. b * v], pert_logits[0 .. b * v]));

        // Meta-context >= 1 (tokens B..T-1) reads X^(L) -> U^(L) -> G^(L) -> ... -> G^(1) -> logits: MUST change!
        const downstream_diff = maxAbsDiff(base_logits[b * v ..], pert_logits[b * v ..]);
        try testing.expect(downstream_diff > 1e-4);

        // Token-only NLL at alpha=0 must measurably change (proving non-zero gradient path from L_token to F^(L)).
        const base_loss = try photon.loss.computeLossFromOutput(&cfg, &base_out, tokens, null, .{ .alpha = 0.0 });
        const pert_loss = try photon.loss.computeLossFromOutput(&cfg, &pert_out, tokens, null, .{ .alpha = 0.0 });
        try testing.expect(@abs(base_loss.token_nll - pert_loss.token_nll) > 1e-5);
    }
}

test "SPEC §8.4: exact-consistency algebraic fixed-point fixture (L=2 and L=3)" {
    const cases = [_]struct { cfg: PhotonConfig, seq_len: usize, seed: u64 }{
        .{ .cfg = PhotonConfig.tinyL2ExactRec(), .seq_len = 16, .seed = 501 },
        .{ .cfg = PhotonConfig.tinyL3Nonuniform(), .seq_len = 24, .seed = 502 },
    };

    for (cases) |tc| {
        var weights = try reference.initExactConsistencyFixture(testing.allocator, tc.cfg, tc.seed);
        defer weights.deinit();
        try testing.expect(weights.is_synthetic_fixture);

        const tokens = try reference.generateTokens(testing.allocator, tc.cfg.vocab_size, tc.seq_len, tc.seed + 10);
        defer testing.allocator.free(tokens);

        var out = try photon.forward.forward(testing.allocator, &weights, tokens, .{ .capture_trace = true });
        defer out.deinit();
        const trace = &out.trace.?;

        // Check X^(l-1) == X_hat^(l-1) == ones(D) to FP32 machine epsilon (< 1e-6) for all l = 2..L.
        for (1..tc.cfg.num_levels) |lvl| {
            const x_enc = try trace.levels[lvl - 1].enc_states.asSliceConst(f32);
            const x_dec = try trace.levels[lvl].dec_reconstructions.asSliceConst(f32);
            try testing.expectEqual(x_enc.len, x_dec.len);
            try testing.expect(x_enc.len > 0);

            const err = maxAbsDiff(x_enc, x_dec);
            try testing.expect(err < 1e-6);

            for (x_enc) |v| try testing.expect(@abs(v - 1.0) < 1e-6);
            for (x_dec) |v| try testing.expect(@abs(v - 1.0) < 1e-6);
        }

        // Loss L_rec must be < 1e-6.
        const loss_res = try photon.loss.computeLossFromOutput(&tc.cfg, &out, tokens, null, .{ .alpha = 0.3 });
        try testing.expect(loss_res.rec_loss < 1e-6);
        try testing.expect(std.math.isFinite(loss_res.token_nll));
        try testing.expect(std.math.isFinite(loss_res.perplexity));

        // Verify output logits remain rich and non-constant.
        const logits = try out.logits.asSliceConst(f32);
        var min_l: f32 = std.math.inf(f32);
        var max_l: f32 = -std.math.inf(f32);
        for (logits) |v| {
            if (v < min_l) min_l = v;
            if (v > max_l) max_l = v;
        }
        try testing.expect(max_l - min_l > 0.1);
    }

    // L=1 cannot build exact consistency fixture
    try testing.expectError(
        error.ExactFixtureRequiresDepthAtLeast2,
        reference.initExactConsistencyFixture(testing.allocator, PhotonConfig.tinyL1(), 503),
    );
}

test "TV-09 & SPEC §6.1: right-padding invariance, UnsupportedLeftPadding rejection, and PPL hygiene" {
    const cfg = PhotonConfig.tinyL2Uniform(); // C=(4,4), B=16
    var weights = try reference.initSyntheticWeights(testing.allocator, cfg, 601);
    defer weights.deinit();

    // Test both indivisible (T_valid=7 -> T=16) and divisible (T_valid=16 -> T=24) right-padding.
    const pad_cases = [_]struct { valid_len: usize, total_len: usize }{
        .{ .valid_len = 7, .total_len = 16 },
        .{ .valid_len = 16, .total_len = 24 },
    };

    for (pad_cases) |pc| {
        const valid_tokens = try reference.generateTokens(testing.allocator, cfg.vocab_size, pc.valid_len, 602 + pc.valid_len);
        defer testing.allocator.free(valid_tokens);

        const padded_tokens = try testing.allocator.alloc(u32, pc.total_len);
        defer testing.allocator.free(padded_tokens);
        @memcpy(padded_tokens[0..pc.valid_len], valid_tokens);
        // Fill pad slots with non-zero valid token IDs to verify pad values cannot leak.
        for (pc.valid_len..pc.total_len) |i| {
            padded_tokens[i] = @intCast((i * 13 + 5) % cfg.vocab_size);
        }

        const mask = try testing.allocator.alloc(bool, pc.total_len);
        defer testing.allocator.free(mask);
        @memset(mask[0..pc.valid_len], true);
        @memset(mask[pc.valid_len..pc.total_len], false);

        var out_unpadded = try photon.forward.forward(testing.allocator, &weights, valid_tokens, .{ .capture_trace = true });
        defer out_unpadded.deinit();
        var out_padded = try photon.forward.forward(testing.allocator, &weights, padded_tokens, .{
            .valid_mask = mask,
            .capture_trace = true,
        });
        defer out_padded.deinit();

        try testing.expectEqual(pc.valid_len, out_padded.valid_len);

        // Real-position logits MUST be bit-identical.
        const unpad_l = try out_unpadded.logits.asSliceConst(f32);
        const pad_l = try out_padded.logits.asSliceConst(f32);
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(unpad_l, pad_l[0 .. pc.valid_len * cfg.vocab_size]));

        // Loss & PPL checks for alpha=0.0 vs alpha=0.3.
        const l0_unpad = try photon.loss.computeLossFromOutput(&cfg, &out_unpadded, valid_tokens, null, .{ .alpha = 0.0 });
        const l3_unpad = try photon.loss.computeLossFromOutput(&cfg, &out_unpadded, valid_tokens, null, .{ .alpha = 0.3 });
        const l0_pad = try photon.loss.computeLossFromOutput(&cfg, &out_padded, padded_tokens, mask, .{ .alpha = 0.0 });
        const l3_pad = try photon.loss.computeLossFromOutput(&cfg, &out_padded, padded_tokens, mask, .{ .alpha = 0.3 });

        // Perplexity strictly uses token NLL alone (identical for alpha=0 vs alpha=0.3).
        try testing.expectEqual(l0_unpad.perplexity, l3_unpad.perplexity);
        try testing.expectEqual(l0_pad.perplexity, l3_pad.perplexity);
        try testing.expect(l3_unpad.rec_loss > 0.0);
        try testing.expect(@abs(l3_unpad.total_loss - (l3_unpad.token_nll + 0.3 * l3_unpad.rec_loss)) < 1e-6);

        // Strict right-padding invariance on token_nll, perplexity, rec_loss, and total_loss.
        try testing.expectEqual(l0_unpad.token_nll, l0_pad.token_nll);
        try testing.expectEqual(l0_unpad.perplexity, l0_pad.perplexity);
        try testing.expectEqual(l3_unpad.rec_loss, l3_pad.rec_loss);
        try testing.expectEqual(l3_unpad.total_loss, l3_pad.total_loss);
        try testing.expectEqual(pc.valid_len - 1, l3_pad.valid_token_targets);
        try testing.expectEqual(pc.valid_len / cfg.chunk_sizes[0], l3_pad.per_level_valid_chunks[1]);
        try testing.expect(l3_pad.stop_grad_target);
    }

    // Explicit rejection of left-padding and interior pad holes.
    const sample_tokens = [_]u32{ 1, 2, 3, 4 };
    const left_pad_mask = [_]bool{ false, true, true, true };
    const hole_pad_mask = [_]bool{ true, false, true, true };
    const bad_len_mask = [_]bool{ true, true };
    const all_pad_mask = [_]bool{ false, false, false, false };

    try testing.expectError(
        error.UnsupportedLeftPadding,
        photon.forward.forward(testing.allocator, &weights, &sample_tokens, .{ .valid_mask = &left_pad_mask }),
    );
    try testing.expectError(
        error.UnsupportedLeftPadding,
        photon.loss.computeLoss(testing.allocator, &weights, &sample_tokens, &left_pad_mask, .{}),
    );
    try testing.expectError(
        error.UnsupportedLeftPadding,
        photon.forward.forward(testing.allocator, &weights, &sample_tokens, .{ .valid_mask = &hole_pad_mask }),
    );
    try testing.expectError(
        error.InvalidPaddingMaskLength,
        photon.forward.forward(testing.allocator, &weights, &sample_tokens, .{ .valid_mask = &bad_len_mask }),
    );
    try testing.expectError(
        error.InsufficientTokensForLoss,
        photon.loss.computeLoss(testing.allocator, &weights, &sample_tokens, &all_pad_mask, .{}),
    );
    try testing.expectError(
        error.InvalidLossWeight,
        photon.loss.computeLoss(testing.allocator, &weights, &sample_tokens, null, .{ .alpha = -0.1 }),
    );
    try testing.expectError(
        error.IncompatibleRecLossDims,
        photon.loss.computeLoss(testing.allocator, &weights, &sample_tokens, null, .{
            .alpha = 0.2,
            .rec_loss_include_token_level = true,
        }),
    );

    // Symmetric token-width config (D_0_enc == D_0_dec) with optional token-level L_rec enabled.
    const sym_cfg = try PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 16,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
        .level1_chunker_type = .rmsnorm_linear,
        .rec_loss_include_token_level = true,
    });
    var sym_w = try reference.initSyntheticWeights(testing.allocator, sym_cfg, 650);
    defer sym_w.deinit();
    const sym_loss = try photon.loss.computeLoss(testing.allocator, &sym_w, &sample_tokens, null, .{
        .alpha = 0.2,
        .rec_loss_include_token_level = true,
    });
    try testing.expectEqual(@as(usize, 4), sym_loss.per_level_valid_chunks[0]);
    try testing.expectEqual(@as(usize, 2), sym_loss.per_level_valid_chunks[1]);
    try testing.expect(sym_loss.rec_loss > 0.0 and std.math.isFinite(sym_loss.rec_loss));

    // Finite-difference check on stop-grad cosine distance derivative.
    const pred = [_]f32{ 0.7, -1.2, 0.4, 0.9 };
    const tgt = [_]f32{ -0.5, 0.8, 1.1, -0.3 };
    var grad: [4]f32 = undefined;
    photon.loss.cosineDistanceGradPredStopGradTarget(&pred, &tgt, 1e-8, &grad);
    const h: f32 = 1e-4;
    for (0..4) |i| {
        var p_plus = pred;
        var p_minus = pred;
        p_plus[i] += h;
        p_minus[i] -= h;
        const fd = (photon.loss.cosineDistance(&p_plus, &tgt, 1e-8) - photon.loss.cosineDistance(&p_minus, &tgt, 1e-8)) / (2.0 * h);
        try testing.expect(@abs(grad[i] - fd) < 1e-3);
    }
}

test "deterministic golden trace reproducibility and chunker/start_latent variants" {
    const cfg = PhotonConfig.tinyL3Nonuniform();
    const tokens = try reference.generateTokens(testing.allocator, cfg.vocab_size, 25, 701);
    defer testing.allocator.free(tokens);

    var w1 = try reference.initSyntheticWeights(testing.allocator, cfg, 702);
    defer w1.deinit();
    var w2 = try reference.initSyntheticWeights(testing.allocator, cfg, 702);
    defer w2.deinit();

    var out1 = try photon.forward.forward(testing.allocator, &w1, tokens, .{ .capture_trace = true });
    defer out1.deinit();
    var out2 = try photon.forward.forward(testing.allocator, &w2, tokens, .{ .capture_trace = true });
    defer out2.deinit();

    // Bit-identical logits and every intermediate trace tensor across independent runs.
    try testing.expectEqualSlices(u8, out1.logits.rawBytesConst(), out2.logits.rawBytesConst());
    const t1 = &out1.trace.?;
    const t2 = &out2.trace.?;
    try testing.expectEqualSlices(u8, t1.enc_token_inputs.rawBytesConst(), t2.enc_token_inputs.rawBytesConst());
    try testing.expectEqualSlices(u8, t1.dec_token_inputs.rawBytesConst(), t2.dec_token_inputs.rawBytesConst());
    try testing.expectEqualSlices(u8, t1.top_shifted_latents.rawBytesConst(), t2.top_shifted_latents.rawBytesConst());
    for (0..cfg.num_levels) |lvl| {
        try testing.expectEqualSlices(u8, t1.levels[lvl].agg_summaries.rawBytesConst(), t2.levels[lvl].agg_summaries.rawBytesConst());
        try testing.expectEqualSlices(u8, t1.levels[lvl].enc_states.rawBytesConst(), t2.levels[lvl].enc_states.rawBytesConst());
        try testing.expectEqualSlices(u8, t1.levels[lvl].conv_prefixes.rawBytesConst(), t2.levels[lvl].conv_prefixes.rawBytesConst());
        try testing.expectEqualSlices(u8, t1.levels[lvl].dec_reconstructions.rawBytesConst(), t2.levels[lvl].dec_reconstructions.rawBytesConst());
    }

    // Exercise alternate chunker types (`pos_linear`, `linear`) and `start_latent_mode = .zeros`.
    const variant_cfgs = [_]PhotonConfig{
        try PhotonConfig.initLevels(&.{ 2, 3 }, &.{ 2, 1 }, .{
            .vocab_size = 32,
            .d_0_enc = 8,
            .d_model = 16,
            .d_ff = 32,
            .n_heads = 2,
            .n_kv_heads = 2,
            .head_dim = 8,
            .n_layers = 1,
            .chunker_type = .pos_linear,
            .start_latent_mode = .learned,
        }),
        try PhotonConfig.initLevels(&.{ 2, 3 }, &.{ 2, 1 }, .{
            .vocab_size = 32,
            .d_0_enc = 8,
            .d_model = 16,
            .d_ff = 32,
            .n_heads = 2,
            .n_kv_heads = 2,
            .head_dim = 8,
            .n_layers = 1,
            .chunker_type = .linear,
            .start_latent_mode = .zeros,
        }),
    };

    for (variant_cfgs, 0..) |vcfg, idx| {
        const bd = try photon.param_count.compute(&vcfg);
        var vw = try reference.initSyntheticWeights(testing.allocator, vcfg, 710 + idx);
        defer vw.deinit();
        try testing.expectEqual(bd.total, vw.totalParams());

        const vtoks = try reference.generateTokens(testing.allocator, vcfg.vocab_size, 13, 720 + idx);
        defer testing.allocator.free(vtoks);

        var vout = try photon.forward.forward(testing.allocator, &vw, vtoks, .{ .capture_trace = true });
        defer vout.deinit();
        try expectAllFinite(try vout.logits.asSliceConst(f32));

        const vloss = try photon.loss.computeLossFromOutput(&vcfg, &vout, vtoks, null, .{ .alpha = 0.2 });
        try testing.expect(std.math.isFinite(vloss.total_loss));
    }
}
