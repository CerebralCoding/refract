const std = @import("std");
const refract = @import("refract");
const core = refract.core;
const metal = refract.metal;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const conversion = refract.conversion;
const cli = refract.cli;

fn makeRung5Config(sparse_k: u32, swa_w: u32, loops: u32, mtp_k: u32) photon.PhotonConfig {
    var cfg = photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .d_0_enc = 16,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 4,
        .n_layers = 2,
        .level1_chunker_type = .rmsnorm_linear,
        .local_swa_window = swa_w,
        .top_encoder_loops = loops,
        .mtp_num_heads = mtp_k,
        .sparse_recall_top_k = sparse_k,
    }) catch unreachable;
    cfg.d_0_dec = 16;
    return cfg;
}

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn makeTestTokens(comptime len: usize, seed_offset: u32) [len]u32 {
    var out: [len]u32 = undefined;
    for (0..len) |i| {
        out[i] = @intCast((i * 37 + seed_offset + 11) % model.ByteTokenizer.VOCAB_SIZE);
    }
    return out;
}

test "Rung 5: RFRT v2 FLAG_HAS_SPARSE_RECALL round-trip, inspect & anti-spoofing" {
    const allocator = std.testing.allocator;
    const cfg = makeRung5Config(2, 8, 1, 0);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 5051);
    defer weights.deinit();

    const raw = try generation.saveWeightsToBytes(allocator, &weights, .{
        .max_seq_len = 256,
        .provenance_seed = 5051,
    });
    defer allocator.free(raw);

    // 1. Valid RFRT v2 round-trip
    var reader = try model.CheckpointReader.openBorrowed(allocator, raw);
    defer reader.deinit();
    try std.testing.expectEqual(@as(u32, model.FORMAT_VERSION_V2), reader.formatVersion());
    try std.testing.expect((std.mem.readInt(u32, raw[8..12], .little) & model.FLAG_HAS_SPARSE_RECALL) != 0);
    try std.testing.expectEqual(@as(u32, 2), reader.meta().sparse_recall_top_k);
    try std.testing.expectEqual(@as(u32, 8), reader.meta().local_swa_window);

    // Inspect output prints sparse_recall_top_k
    var inspect_buf: [4096]u8 = undefined;
    var inspect_w = std.Io.Writer.fixed(&inspect_buf);
    try cli.inspectReader(allocator, &reader, "memory://rung5.rfrt", &inspect_w);
    try std.testing.expect(std.mem.indexOf(u8, inspect_w.buffered(), "sparse_recall_top_k            : 2") != null);

    // Load back into PhotonWeights and confirm exact config
    var loaded = try generation.loadWeightsFromReader(allocator, &reader);
    defer loaded.deinit();
    try std.testing.expectEqual(@as(u32, 2), loaded.weights.config.sparse_recall_top_k);

    // Helper: update SHA256 after mutating raw header bytes
    const fixSha = struct {
        fn run(buf: []u8) void {
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(buf[0 .. buf.len - 32], &digest, .{});
            @memcpy(buf[buf.len - 32 ..], &digest);
        }
    }.run;

    // 2a. Negative: FLAG_HAS_SPARSE_RECALL set with sparse_recall_top_k == 0 -> rejected
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        // File offset: FixedHeader(128) + BaseMeta(40) + LevelMeta[0] offset 38 = 206
        std.mem.writeInt(u16, bad[206..208], 0, .little);
        fixSha(bad);
        try std.testing.expectError(error.UnsupportedFlags, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2b. Negative: FLAG_HAS_SPARSE_RECALL cleared with nonzero LevelMeta[0] bytes 38..40 -> rejected
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        const orig_flags = std.mem.readInt(u32, bad[8..12], .little);
        std.mem.writeInt(u32, bad[8..12], orig_flags & ~model.FLAG_HAS_SPARSE_RECALL, .little);
        fixSha(bad);
        try std.testing.expectError(error.InvalidMetadata, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2c. Negative: FLAG_HAS_SPARSE_RECALL set with sparse_recall_top_k > MAX_SPARSE_RECALL_K -> rejected
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u16, bad[206..208], @intCast(model.MAX_SPARSE_RECALL_K + 1), .little);
        fixSha(bad);
        try std.testing.expectError(error.InvalidHierarchyConfig, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2d. Negative: FLAG_HAS_SPARSE_RECALL set in RFRT v1 header -> rejected
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[4..8], model.FORMAT_VERSION_V1, .little);
        fixSha(bad);
        try std.testing.expectError(error.UnsupportedFlags, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2e. Negative: Nonzero LevelMeta[0] reserved byte 37 (file offset 205) -> rejected
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        bad[205] = 0x01;
        fixSha(bad);
        try std.testing.expectError(error.InvalidMetadata, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2f. Negative: Nonzero LevelMeta[1] reserved bytes 38..40 (file offset 206 + 40 = 246) -> rejected
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u16, bad[246..248], 1, .little);
        fixSha(bad);
        try std.testing.expectError(error.InvalidMetadata, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2g. Negative: FLAG_HAS_SPARSE_RECALL set with local_swa_window == 0 -> rejected
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        const orig_flags = std.mem.readInt(u32, bad[8..12], .little);
        std.mem.writeInt(u32, bad[8..12], orig_flags & ~model.FLAG_HAS_SWA_WINDOW, .little);
        // local_swa_window is at BaseMeta offset 32 -> file offset 160
        std.mem.writeInt(u32, bad[160..164], 0, .little);
        fixSha(bad);
        try std.testing.expectError(error.InvalidHierarchyConfig, model.CheckpointReader.openBorrowed(allocator, bad));
    }
}

test "Rung 5: strict causality (exact 0.0 diff on 0..p when perturbing p+1)" {
    const allocator = std.testing.allocator;
    const cfg = makeRung5Config(2, 4, 1, 0);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 5052);
    defer weights.deinit();

    var toks_a = makeTestTokens(24, 3);
    var toks_b = toks_a;
    // Perturb future token at index 17 (inside meta-context 4)
    toks_b[17] = (toks_b[17] + 19) % model.ByteTokenizer.VOCAB_SIZE;

    var out_a = try photon.forward.forward(allocator, &weights, &toks_a, .{});
    defer out_a.deinit();
    var out_b = try photon.forward.forward(allocator, &weights, &toks_b, .{});
    defer out_b.deinit();

    // Convention P: logits[0..17] depend ONLY on tokens[0..16] (strictly causal -> exact 0.0 diff!)
    const logits_a = try out_a.logits.asSliceConst(f32);
    const logits_b = try out_b.logits.asSliceConst(f32);
    const prefix_len = 18 * cfg.vocab_size;
    try std.testing.expectEqual(@as(f32, 0.0), maxAbsDiff(logits_a[0..prefix_len], logits_b[0..prefix_len]));
    // Logits at position 18 MUST differ because token 17 changed
    const post_diff = maxAbsDiff(logits_a[18 * cfg.vocab_size .. 19 * cfg.vocab_size], logits_b[18 * cfg.vocab_size .. 19 * cfg.vocab_size]);
    try std.testing.expect(post_diff > 1e-4);

    // Also verify strict causality on Apple Silicon Metal!
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var mw = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &weights, .{});
    defer mw.deinit();

    var ma = try metal.forwardTraceMetal(allocator, &device, &kernels, &mw, &toks_a, null);
    defer ma.deinit();
    var mb = try metal.forwardTraceMetal(allocator, &device, &kernels, &mw, &toks_b, null);
    defer mb.deinit();

    try std.testing.expectEqual(@as(f32, 0.0), maxAbsDiff(ma.logits[0..prefix_len], mb.logits[0..prefix_len]));
    try std.testing.expect(maxAbsDiff(logits_a, ma.logits) <= 1e-4);
    try std.testing.expect(maxAbsDiff(logits_b, mb.logits) <= 1e-4);
}

test "Rung 5: distant needle-sensitivity proof strictly beyond W (pos < p - W - 32)" {
    const allocator = std.testing.allocator;
    // B = 4, W = 8, T = 64 -> at p = 60, SWA window is [52..60], p - W - 32 = 20.
    // Perturbing token at pos = 5 (inside block m = 1, pos < p - W - 32 = 20):
    //   - With fixed coarse prefix U_k^(1) and sparse_recall_top_k == 0 -> EXACT 0.0 diff!
    //   - With fixed coarse prefix U_k^(1) and sparse_recall_top_k == 2 (selecting block 1) -> NONZERO diff!
    const cfg = makeRung5Config(2, 8, 1, 0);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 5053);
    defer weights.deinit();

    const seq_len: usize = 64;
    const num_tokens: usize = seq_len - 1; // 63
    const c_1 = cfg.chunk_sizes[0];
    const r_1 = cfg.prefix_lens[0];
    const meta_stride = try cfg.cumStride(cfg.num_levels); // 4
    const num_chunks = ((num_tokens - 1) / c_1) + 1;
    const num_metas = ((num_tokens - 1) / meta_stride) + 1;
    const d_0_dec = cfg.d0Dec();
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;

    var toks_a = makeTestTokens(seq_len, 17);
    var toks_b = toks_a;
    // Perturb distant needle token at pos = 5 (block m = 1, distance 55 >> W = 8, and 5 < 60 - 8 - 32 = 20!)
    toks_b[5] = @intCast((@as(usize, toks_b[5]) + 41) % cfg.vocab_size);

    // Fixed identical coarse prefixes `u_l1` for both A and B so coarse branch is held constant.
    const u_l1 = try allocator.alloc(f32, num_chunks * r_1 * d_0_dec);
    defer allocator.free(u_l1);
    for (u_l1, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.13) * 0.5;

    const dec_emb_table = try weights.dec_embed.asSliceConst(f32);
    const e_a = try allocator.alloc(f32, num_tokens * d_0_dec);
    defer allocator.free(e_a);
    const e_b = try allocator.alloc(f32, num_tokens * d_0_dec);
    defer allocator.free(e_b);
    try photon.ops.embedLookup(toks_a[0..num_tokens], dec_emb_table, cfg.vocab_size, d_0_dec, e_a);
    try photon.ops.embedLookup(toks_b[0..num_tokens], dec_emb_table, cfg.vocab_size, d_0_dec, e_b);

    const out_k0_a = try allocator.alloc(f32, num_tokens * d_0_dec);
    defer allocator.free(out_k0_a);
    const out_k0_b = try allocator.alloc(f32, num_tokens * d_0_dec);
    defer allocator.free(out_k0_b);
    try photon.ops.swaDecoderStackForwardWithRecall(allocator, &cfg, &weights.levels[0].decoder, u_l1, e_a, num_chunks, r_1, c_1, num_tokens, null, out_k0_a, null, null);
    try photon.ops.swaDecoderStackForwardWithRecall(allocator, &cfg, &weights.levels[0].decoder, u_l1, e_b, num_chunks, r_1, c_1, num_tokens, null, out_k0_b, null, null);

    // At p = 60 (strictly outside SWA from pos = 5), K = 0 MUST be bit-for-bit invariant (0.0 diff)!
    const p_target: usize = 60;
    try std.testing.expect(5 < p_target - cfg.local_swa_window - 32);
    try std.testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
        out_k0_a[p_target * d_0_dec .. (p_target + 1) * d_0_dec],
        out_k0_b[p_target * d_0_dec .. (p_target + 1) * d_0_dec],
    ));

    // Now enable sparse recall selecting distant block m = 1 (covering tokens 4..7) for meta-context g = 15 (p = 60..62)!
    const max_elig = photon.ops.eligibleRecallBlockCount(num_metas - 1, meta_stride, cfg.local_swa_window);
    const layer_stride = max_elig * meta_stride * kv_dim;
    const rk_a = try allocator.alloc(f32, cfg.n_layers * layer_stride);
    defer allocator.free(rk_a);
    const rv_a = try allocator.alloc(f32, cfg.n_layers * layer_stride);
    defer allocator.free(rv_a);
    const rk_b = try allocator.alloc(f32, cfg.n_layers * layer_stride);
    defer allocator.free(rk_b);
    const rv_b = try allocator.alloc(f32, cfg.n_layers * layer_stride);
    defer allocator.free(rv_b);
    const rope_starts = try allocator.alloc(usize, max_elig);
    defer allocator.free(rope_starts);
    for (0..max_elig) |m| rope_starts[m] = m * meta_stride + r_1;

    try photon.ops.materializeRecallBlocksKv(allocator, &cfg, &weights.levels[0].decoder, e_a[0 .. max_elig * meta_stride * d_0_dec], rope_starts, max_elig, meta_stride, rk_a, rv_a, layer_stride);
    try photon.ops.materializeRecallBlocksKv(allocator, &cfg, &weights.levels[0].decoder, e_b[0 .. max_elig * meta_stride * d_0_dec], rope_starts, max_elig, meta_stride, rk_b, rv_b, layer_stride);

    const sel_counts = try allocator.alloc(u32, num_metas);
    defer allocator.free(sel_counts);
    const sel_blocks = try allocator.alloc(u32, num_metas * 2);
    defer allocator.free(sel_blocks);
    @memset(sel_counts, 0);
    @memset(sel_blocks, 0);
    sel_counts[15] = 2;
    sel_blocks[15 * 2 + 0] = 1; // distant block containing pos = 5!
    sel_blocks[15 * 2 + 1] = 2;

    const out_k2_a = try allocator.alloc(f32, num_tokens * d_0_dec);
    defer allocator.free(out_k2_a);
    const out_k2_b = try allocator.alloc(f32, num_tokens * d_0_dec);
    defer allocator.free(out_k2_b);
    try photon.ops.swaDecoderStackForwardWithRecall(allocator, &cfg, &weights.levels[0].decoder, u_l1, e_a, num_chunks, r_1, c_1, num_tokens, null, out_k2_a, null, .{
        .recall_k = rk_a,
        .recall_v = rv_a,
        .layer_stride = layer_stride,
        .block_len = meta_stride,
        .max_k_blocks = 2,
        .meta_sel_counts = sel_counts,
        .meta_sel_blocks = sel_blocks,
    });
    try photon.ops.swaDecoderStackForwardWithRecall(allocator, &cfg, &weights.levels[0].decoder, u_l1, e_b, num_chunks, r_1, c_1, num_tokens, null, out_k2_b, null, .{
        .recall_k = rk_b,
        .recall_v = rv_b,
        .layer_stride = layer_stride,
        .block_len = meta_stride,
        .max_k_blocks = 2,
        .meta_sel_counts = sel_counts,
        .meta_sel_blocks = sel_blocks,
    });

    const recall_diff = maxAbsDiff(
        out_k2_a[p_target * d_0_dec .. (p_target + 1) * d_0_dec],
        out_k2_b[p_target * d_0_dec .. (p_target + 1) * d_0_dec],
    );
    try std.testing.expect(recall_diff > 1e-4);
}

test "Rung 5: CPU cached-vs-uncached (<=1e-5) & CPU-vs-Metal parity (HierGen/HierGenMeta/RecGen, i8, kv-i8, release, zero-retrain override)" {
    const allocator = std.testing.allocator;
    const cfg_k0 = makeRung5Config(0, 4, 1, 0); // zero-retrain checkpoint (K=0 in header, override K=2 at runtime!)
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg_k0, 5054);
    defer weights.deinit();

    const raw_ckpt = try generation.saveWeightsToBytes(allocator, &weights, .{
        .max_seq_len = 256,
        .provenance_seed = 5054,
    });
    defer allocator.free(raw_ckpt);
    var reader = try model.CheckpointReader.openBorrowed(allocator, raw_ckpt);
    defer reader.deinit();

    // 1. CPU cached GenerationSession (HierGen) vs CPU uncached forward() oracle (<= 1e-5!)
    {
        const full_toks = makeTestTokens(28, 7);
        const prompt_len: usize = 15; // non-aligned boundary crossing into meta-context 4, 5, 6!
        var oracle = try photon.forward.forward(allocator, &weights, &full_toks, .{
            .sparse_recall_top_k_override = 2,
        });
        defer oracle.deinit();

        var sess = try generation.GenerationSession.init(allocator, &weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 128,
            .sparse_recall_top_k_override = 2,
            .sampling = .{ .mode = .greedy, .seed = 0 },
        });
        defer sess.deinit();
        try generation.runPrefill(&sess, full_toks[0..prompt_len]);

        const v = cfg_k0.vocab_size;
        const oracle_logits = try oracle.logits.asSliceConst(f32);
        const pre_err = maxAbsDiff(try sess.nextLogits(), oracle_logits[prompt_len * v .. (prompt_len + 1) * v]);
        try std.testing.expect(pre_err <= 1e-5);

        for (prompt_len..full_toks.len - 1) |pos| {
            try generation.appendTokens(&sess, &.{full_toks[pos]});
            const step_err = maxAbsDiff(try sess.nextLogits(), oracle_logits[(pos + 1) * v .. (pos + 2) * v]);
            try std.testing.expect(step_err <= 1e-5);
        }
        try std.testing.expect(sess.counters.recall_materializations > 0);
    }

    // 2. CPU vs Metal parity across HierGen, HierGenMeta, and RecGen (with physical lower-encoder release!)
    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const modes = [_]generation.GenerationMode{ .hier_gen, .hier_gen_meta, .rec_gen };
        const prompt = makeTestTokens(19, 23);

        for (modes) |mode| {
            var mw = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{});
            defer mw.deinit();

            var cpu_rw_opt: ?generation.RecGenWeights = if (mode == .rec_gen)
                try generation.RecGenWeights.fromPhotonWeightsClone(allocator, &weights)
            else
                null;
            defer if (cpu_rw_opt) |*rw| rw.deinit();

            const sess_cfg = generation.SessionConfig{
                .mode = mode,
                .max_context_tokens = 128,
                .retain_encoder_for_multiturn = (mode == .rec_gen),
                .sparse_recall_top_k_override = 2,
                .sampling = .{ .mode = .greedy, .seed = 0 },
            };

            var cpu_sess = if (cpu_rw_opt) |*rw|
                try generation.GenerationSession.initWithRecGenWeights(allocator, rw, sess_cfg)
            else
                try generation.GenerationSession.init(allocator, &weights, sess_cfg);
            defer cpu_sess.deinit();

            var metal_sess = try metal.MetalSession.init(allocator, &device, &kernels, &mw, sess_cfg);
            defer metal_sess.deinit();

            try generation.runPrefill(&cpu_sess, &prompt);
            try metal_sess.prefill(&prompt);

            const pre_err = maxAbsDiff(try cpu_sess.nextLogits(), try metal_sess.nextLogits());
            try std.testing.expect(pre_err <= 1e-4);

            if (mode == .rec_gen) {
                const cpu_rep = cpu_sess.releaseLowerEncodersAndWeights();
                const metal_rep = metal_sess.releaseLowerEncodersAndWeights(&mw);
                try std.testing.expect(cpu_rep.totalBytesReleased() > 0);
                try std.testing.expect(metal_rep.totalAllocatedBytesReleased() > 0);
                try std.testing.expect(mw.lowerEncodersReleased());
            }

            var cpu_gen = try generation.generate(allocator, &cpu_sess, .{
                .max_new_tokens = 16,
                .capture_pre_sample_logits = true,
            });
            defer cpu_gen.deinit();
            var metal_gen = try metal_sess.generate(allocator, .{
                .max_new_tokens = 16,
                .capture_pre_sample_logits = true,
            });
            defer metal_gen.deinit();

            try std.testing.expectEqualSlices(u32, cpu_gen.tokens, metal_gen.tokens);
            try std.testing.expect(cli.countersEqual(&cpu_sess.counters, &metal_sess.counters, cfg_k0.num_levels));
            try std.testing.expect(metal_sess.counters.recall_materializations > 0);
            try std.testing.expect(metal_sess.recallKvAllocatedBytes() > 0);
            try std.testing.expect(maxAbsDiff(cpu_gen.pre_sample_logits.?, metal_gen.pre_sample_logits.?) <= 1e-4);

            if (mode == .rec_gen) {
                try std.testing.expectEqual(@as(u64, 0), metal_sess.gpu_stats.lower_encoder_decode_dispatches);
            }
        }

        // 3. RecGen with --quant i8, --quant i8-nax16, and --kv-quant i8 + lower-encoder release
        const precs = [_]metal.photon_weights.WeightPrecision{ .i8_row, .i8_row_f16 };
        for (precs) |prec| {
            var mw = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{ .precision = prec });
            defer mw.deinit();
            var ms = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &mw, .{
                .mode = .rec_gen,
                .max_context_tokens = 128,
                .retain_encoder_for_multiturn = true,
                .sparse_recall_top_k_override = 2,
                .sampling = .{ .mode = .greedy, .seed = 0 },
            }, .i8);
            defer ms.deinit();

            try ms.prefill(&prompt);
            _ = ms.releaseLowerEncodersAndWeights(&mw);
            var gen_res = try ms.generate(allocator, .{ .max_new_tokens = 16 });
            defer gen_res.deinit();

            try std.testing.expectEqual(@as(usize, 16), gen_res.tokens.len);
            try std.testing.expectEqual(@as(u64, 0), ms.gpu_stats.lower_encoder_decode_dispatches);
            try std.testing.expect(ms.counters.recall_materializations > 0);
            for (try ms.nextLogits()) |lv| try std.testing.expect(std.math.isFinite(lv));
        }

        // 4. Combined Looped enc[L] (R=2) + MTP (K=2) + Sparse Recall (K=2) parity & lossless --mtp == --no-mtp!
        {
            const cfg_combo = makeRung5Config(2, 4, 2, 2);
            var w_combo = try refract.reference.initSyntheticWeights(allocator, cfg_combo, 5055);
            defer w_combo.deinit();
            var mw = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &w_combo, .{});
            defer mw.deinit();

            var s_no_mtp = try metal.MetalSession.init(allocator, &device, &kernels, &mw, .{
                .mode = .rec_gen,
                .max_context_tokens = 128,
                .enable_mtp = false,
                .sampling = .{ .mode = .greedy, .seed = 0 },
            });
            defer s_no_mtp.deinit();
            try s_no_mtp.prefill(&prompt);
            var g_no_mtp = try s_no_mtp.generate(allocator, .{ .max_new_tokens = 16 });
            defer g_no_mtp.deinit();

            var s_mtp = try metal.MetalSession.init(allocator, &device, &kernels, &mw, .{
                .mode = .rec_gen,
                .max_context_tokens = 128,
                .enable_mtp = true,
                .sampling = .{ .mode = .greedy, .seed = 0 },
            });
            defer s_mtp.deinit();
            try s_mtp.prefill(&prompt);
            var g_mtp = try s_mtp.generate(allocator, .{ .max_new_tokens = 16 });
            defer g_mtp.deinit();

            try std.testing.expectEqualSlices(u32, g_no_mtp.tokens, g_mtp.tokens);
            try std.testing.expectEqual(@as(u64, 0), s_mtp.gpu_stats.lower_encoder_decode_dispatches);
            try std.testing.expect(s_mtp.counters.recall_materializations > 0);
        }
    }
    // Zero GPU buffer leaks!
    try std.testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
    try std.testing.expectEqual(@as(u64, 0), device.accounting.totalAllocatedBytes());
}

test "Rung 5: CLI parity --sparse-recall-k 2 --mode recgen --release-lower-encoders" {
    const allocator = std.testing.allocator;
    const cfg = makeRung5Config(0, 4, 1, 0);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 5056);
    defer weights.deinit();

    const raw_ckpt = try generation.saveWeightsToBytes(allocator, &weights, .{
        .max_seq_len = 256,
        .provenance_seed = 5056,
    });
    defer allocator.free(raw_ckpt);
    var reader = try model.CheckpointReader.openBorrowed(allocator, raw_ckpt);
    defer reader.deinit();

    var out_buf: [4096]u8 = undefined;
    var out_w = std.Io.Writer.fixed(&out_buf);
    const report = try cli.parityFromReader(allocator, &reader, .{
        .model_path = "memory://rung5_cli.rfrt",
        .prompt = "0123456789abcdefghijk", // 21 byte tokens > W=4 -> triggers recall in prefill + decode!
        .mode = .rec_gen,
        .max_tokens = 12,
        .release_lower_encoders = true,
        .sparse_recall_k = 2,
    }, &out_w);
    try std.testing.expect(report.passed);
    try std.testing.expect(report.tokens_match);
    try std.testing.expect(report.counters_match);
    try std.testing.expectEqual(@as(u64, 0), report.lower_encoder_decode_dispatches);
    try std.testing.expect(report.overall_max_abs_err <= 1e-4);
}

test "Rung 5: 3-region training forward parity & central finite-difference gradient verification (<= 1e-3)" {
    const allocator = std.testing.allocator;
    const cfg = makeRung5Config(2, 4, 1, 0);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 5057);
    defer weights.deinit();

    const toks = makeTestTokens(24, 5);
    const loss_cfg = conversion.calibrate.DistillLossConfig{
        .lambda_ce = 1.0,
        .lambda_kl = 0.0,
        .temperature = 1.0,
        .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = true },
    };

    // 1. Verify exact forward NLL parity against CPU forward() oracle (Convention P: logits[p] predicts toks[p] for p = 1..T-1)
    var cpu_fwd = try photon.forward.forward(allocator, &weights, &toks, .{});
    defer cpu_fwd.deinit();
    const cpu_logits = try cpu_fwd.logits.asSliceConst(f32);
    var cpu_nll_sum: f64 = 0.0;
    for (1..toks.len) |p| {
        const row = cpu_logits[p * cfg.vocab_size .. (p + 1) * cfg.vocab_size];
        const tgt = toks[p];
        var m: f32 = -std.math.inf(f32);
        for (row) |v| {
            if (v > m) m = v;
        }
        var se: f64 = 0.0;
        for (row) |v| se += @exp(@as(f64, @floatCast(v - m)));
        cpu_nll_sum += -(@as(f64, @floatCast(row[tgt] - m)) - @log(se));
    }
    const cpu_nll = cpu_nll_sum / @as(f64, @floatFromInt(toks.len - 1));

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var train_kernels = try metal.TrainKernelLib.init(&device);
        defer train_kernels.deinit();
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();

        const mask = conversion.calibrate.TrainableMask.phase2FullBackbone(&cfg, true);
        var grads = try photon.PhotonWeights.allocZeroed(allocator, cfg);
        defer grads.deinit();

        const m_res = try conversion.metal_distill.photonForwardBackwardDistillMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &weights,
            &mask,
            &grads,
            &toks,
            null,
            null,
            0,
            loss_cfg,
            1.0,
        );
        try std.testing.expect(@abs(m_res.token_nll - cpu_nll) <= 1e-4);

        // 2. Central finite differences (eps = 1e-3) on dec[1] weights (layers 0 & 1), dec_embed (distant recalled token!), and converter[0]
        const eps: f32 = 1e-3;
        var eval_eng = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            cfg,
            .f32,
        );
        defer eval_eng.deinit();

        const batch = [_][]const u32{&toks};
        const evalLoss = struct {
            fn run(eng: *conversion.metal_distill.MetalDistillEngine, w: *const photon.PhotonWeights, msk: *const conversion.calibrate.TrainableMask, b: []const []const u32, lc: conversion.calibrate.DistillLossConfig) !f64 {
                try eng.uploadWeights(w);
                const r = try eng.forwardBackwardBatchDistill(b, msk, .none, lc, 1.0, false);
                return r.token_nll;
            }
        }.run;

        const Probe = struct {
            name: []const u8,
            w_slice: []f32,
            g_slice: []const f32,
            idx: usize,
        };
        const distant_tok_id = toks[1]; // inside block m = 0 (recalled at meta-contexts g >= 2!)
        const probes = [_]Probe{
            .{ .name = "dec0.L0.w_q", .w_slice = try weights.levels[0].decoder.layers[0].w_q.asSliceMut(f32), .g_slice = try grads.levels[0].decoder.layers[0].w_q.asSliceConst(f32), .idx = 5 },
            .{ .name = "dec0.L0.w_k", .w_slice = try weights.levels[0].decoder.layers[0].w_k.asSliceMut(f32), .g_slice = try grads.levels[0].decoder.layers[0].w_k.asSliceConst(f32), .idx = 3 },
            .{ .name = "dec0.L0.w_v", .w_slice = try weights.levels[0].decoder.layers[0].w_v.asSliceMut(f32), .g_slice = try grads.levels[0].decoder.layers[0].w_v.asSliceConst(f32), .idx = 7 },
            .{ .name = "dec0.L0.w_o", .w_slice = try weights.levels[0].decoder.layers[0].w_o.asSliceMut(f32), .g_slice = try grads.levels[0].decoder.layers[0].w_o.asSliceConst(f32), .idx = 9 },
            .{ .name = "dec0.L0.w_gate", .w_slice = try weights.levels[0].decoder.layers[0].w_gate.asSliceMut(f32), .g_slice = try grads.levels[0].decoder.layers[0].w_gate.asSliceConst(f32), .idx = 11 },
            .{ .name = "dec0.L1.w_q", .w_slice = try weights.levels[0].decoder.layers[1].w_q.asSliceMut(f32), .g_slice = try grads.levels[0].decoder.layers[1].w_q.asSliceConst(f32), .idx = 6 },
            .{ .name = "dec0.L1.w_k", .w_slice = try weights.levels[0].decoder.layers[1].w_k.asSliceMut(f32), .g_slice = try grads.levels[0].decoder.layers[1].w_k.asSliceConst(f32), .idx = 4 },
            .{ .name = "dec0.L1.w_v", .w_slice = try weights.levels[0].decoder.layers[1].w_v.asSliceMut(f32), .g_slice = try grads.levels[0].decoder.layers[1].w_v.asSliceConst(f32), .idx = 8 },
            .{ .name = "dec_embed.distant", .w_slice = try weights.dec_embed.asSliceMut(f32), .g_slice = try grads.dec_embed.asSliceConst(f32), .idx = @as(usize, distant_tok_id) * cfg.d0Dec() + 2 },
            .{ .name = "conv0.weight", .w_slice = try weights.levels[0].converter.weight.asSliceMut(f32), .g_slice = try grads.levels[0].converter.weight.asSliceConst(f32), .idx = 10 },
        };

        for (probes) |pr| {
            const orig = pr.w_slice[pr.idx];
            pr.w_slice[pr.idx] = orig + eps;
            const l_plus = try evalLoss(&eval_eng, &weights, &mask, &batch, loss_cfg);
            pr.w_slice[pr.idx] = orig - eps;
            const l_minus = try evalLoss(&eval_eng, &weights, &mask, &batch, loss_cfg);
            pr.w_slice[pr.idx] = orig;

            const fd_grad: f64 = (l_plus - l_minus) / (2.0 * @as(f64, eps));
            const ana_grad: f64 = @floatCast(pr.g_slice[pr.idx]);
            const abs_err = @abs(fd_grad - ana_grad);
            const rel_err = abs_err / @max(1.0, @max(@abs(fd_grad), @abs(ana_grad)));
            try std.testing.expect(abs_err <= 1e-3 or rel_err <= 1e-3);
        }
    }
    try std.testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "Rung 5: deterministic Verbatim Needle-in-a-Haystack builder & Metal eval" {
    const allocator = std.testing.allocator;
    const tok = model.Tokenizer.byteTokenizer();
    var haystack: [1024]u32 = undefined;
    for (0..haystack.len) |i| {
        haystack[i] = @intCast('a' + (i % 26));
    }

    var trials = try conversion.metal_distill.buildNeedleTrials(allocator, &tok, &haystack, 4, 512, 0x52554E47_35000001, true);
    defer trials.deinit();

    try std.testing.expectEqual(@as(usize, 4), trials.trials.len);
    for (trials.trials) |tr| {
        try std.testing.expectEqual(@as(usize, 512), tr.tokens.len);
        try std.testing.expect(tr.distance >= 256);
        try std.testing.expect(tr.answer_len >= 6);
        // Exact token-ID match between needle in haystack and target answer!
        try std.testing.expectEqualSlices(
            u32,
            tr.tokens[tr.needle_code_start .. tr.needle_code_start + tr.needle_code_len],
            tr.tokens[tr.answer_start .. tr.answer_start + tr.answer_len],
        );
    }

    // Run GPU needle eval with sparse_k = 4
    const cfg = makeRung5Config(4, 128, 1, 0);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 5058);
    defer weights.deinit();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var train_kernels = try metal.TrainKernelLib.init(&device);
        defer train_kernels.deinit();
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();

        var eng = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            cfg,
            .f32,
        );
        defer eng.deinit();
        try eng.uploadWeights(&weights);

        const metrics = try conversion.metal_distill.evalNeedleTrialsMetal(&eng, trials.trials, 2, 4);
        try std.testing.expectEqual(@as(usize, 4), metrics.num_trials);
        try std.testing.expect(metrics.min_distance >= 256);
        try std.testing.expect(std.math.isFinite(metrics.needle_nll));
        try std.testing.expect(metrics.needle_ppl >= 1.0);
        try std.testing.expect(metrics.routing_hit_rate >= 0.0 and metrics.routing_hit_rate <= 1.0);
    }
    try std.testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
