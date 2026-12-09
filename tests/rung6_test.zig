const std = @import("std");
const refract = @import("refract");
const core = refract.core;
const metal = refract.metal;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const conversion = refract.conversion;
const cli = refract.cli;

fn makeRung6Config(sparse_k: u32, swa_w: u32, idx_dim: u32, idx_heads: u32) photon.PhotonConfig {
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
        .sparse_recall_top_k = sparse_k,
        .lightning_indexer_dim = idx_dim,
        .lightning_indexer_heads = idx_heads,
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
        out[i] = @intCast((i * 41 + seed_offset + 7) % model.ByteTokenizer.VOCAB_SIZE);
    }
    return out;
}

test "Rung 6: RFRT v2 FLAG_HAS_LIGHTNING_INDEXER round-trip, inspect & anti-spoofing" {
    const allocator = std.testing.allocator;
    const cfg = makeRung6Config(2, 8, 16, 4);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 6061);
    defer weights.deinit();

    // Verify exact parameter breakdown (+ 2*16*16 + 4 = 516 params)
    const brk = try photon.param_count.compute(&cfg);
    try std.testing.expectEqual(@as(u64, 2 * 16 * 16 + 4), brk.lightning_indexer);

    const raw = try generation.saveWeightsToBytes(allocator, &weights, .{
        .max_seq_len = 256,
        .provenance_seed = 6061,
    });
    defer allocator.free(raw);

    // 1. Valid RFRT v2 round-trip
    var reader = try model.CheckpointReader.openBorrowed(allocator, raw);
    defer reader.deinit();
    try std.testing.expectEqual(@as(u32, model.FORMAT_VERSION_V2), reader.formatVersion());
    const flags = std.mem.readInt(u32, raw[8..12], .little);
    try std.testing.expect((flags & model.FLAG_HAS_LIGHTNING_INDEXER) != 0);
    try std.testing.expectEqual(@as(u32, 16), reader.meta().lightning_indexer_dim);
    try std.testing.expectEqual(@as(u32, 4), reader.meta().lightning_indexer_heads);

    // Inspect prints lightning_indexer & updated sparse_recall_top_k label
    var inspect_buf: [4096]u8 = undefined;
    var inspect_w = std.Io.Writer.fixed(&inspect_buf);
    try cli.inspectReader(allocator, &reader, "memory://rung6.rfrt", &inspect_w);
    const insp = inspect_w.buffered();
    try std.testing.expect(std.mem.indexOf(u8, insp, "lightning_indexer              : dim=16 heads=4 head_dim=4") != null);
    try std.testing.expect(std.mem.indexOf(u8, insp, "lightning-indexer 3-branch recall") != null);

    // Load back into PhotonWeights and verify exact weight equality
    var loaded = try generation.loadWeightsFromReader(allocator, &reader);
    defer loaded.deinit();
    try std.testing.expectEqual(@as(u32, 16), loaded.weights.config.lightning_indexer_dim);
    try std.testing.expectEqual(@as(u32, 4), loaded.weights.config.lightning_indexer_heads);
    try std.testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
        try weights.indexer_w_q.?.asSliceConst(f32),
        try loaded.weights.indexer_w_q.?.asSliceConst(f32),
    ));
    try std.testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
        try weights.indexer_w_k.?.asSliceConst(f32),
        try loaded.weights.indexer_w_k.?.asSliceConst(f32),
    ));
    try std.testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
        try weights.indexer_w_head.?.asSliceConst(f32),
        try loaded.weights.indexer_w_head.?.asSliceConst(f32),
    ));

    const fixSha = struct {
        fn run(buf: []u8) void {
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(buf[0 .. buf.len - 32], &digest, .{});
            @memcpy(buf[buf.len - 32 ..], &digest);
        }
    }.run;

    // Section B3 offset = FixedHeader(128) + BaseMeta(40) + 2 * LevelMeta(40) = 248
    const b3_off: usize = 128 + 40 + 2 * 40;

    // 2a. Negative: FLAG_HAS_LIGHTNING_INDEXER set with dim == 0 -> rejected
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u16, bad[b3_off .. b3_off + 2], 0, .little);
        fixSha(bad);
        try std.testing.expectError(error.UnsupportedFlags, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2b. Negative: FLAG_HAS_LIGHTNING_INDEXER set with heads == 0 -> rejected
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u16, bad[b3_off + 2 .. b3_off + 4], 0, .little);
        fixSha(bad);
        try std.testing.expectError(error.UnsupportedFlags, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2c. Negative: dim % heads != 0 (dim=16, heads=3) -> rejected
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u16, bad[b3_off + 2 .. b3_off + 4], 3, .little);
        fixSha(bad);
        try std.testing.expectError(error.InvalidHierarchyConfig, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2d. Negative: non-zero reserved bytes 4..8 in IndexerHeader -> rejected
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        bad[b3_off + 4] = 0x5A;
        fixSha(bad);
        try std.testing.expectError(error.NonZeroPadding, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2e. Negative: FLAG_HAS_LIGHTNING_INDEXER set in RFRT v1 header -> rejected
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[4..8], model.FORMAT_VERSION_V1, .little);
        fixSha(bad);
        try std.testing.expectError(error.UnsupportedFlags, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2f. Negative: FLAG_HAS_LIGHTNING_INDEXER cleared while FLAG_HAS_SPARSE_RECALL stays set -> RetiredFeatureFlag
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[8..12], flags & ~model.FLAG_HAS_LIGHTNING_INDEXER, .little);
        fixSha(bad);
        try std.testing.expectError(error.RetiredFeatureFlag, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2f2. Negative: both FLAG_HAS_LIGHTNING_INDEXER and FLAG_HAS_SPARSE_RECALL cleared while meta_size includes B3 -> InvalidMetadataSize
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[8..12], flags & ~(model.FLAG_HAS_LIGHTNING_INDEXER | model.FLAG_HAS_SPARSE_RECALL), .little);
        std.mem.writeInt(u16, bad[206..208], 0, .little); // LevelMeta[0].sparse_recall_top_k
        fixSha(bad);
        try std.testing.expectError(error.InvalidMetadataSize, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2g. Negative: FLAG_HAS_LIGHTNING_INDEXER set with local_swa_window == 0 -> rejected
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[8..12], flags & ~(model.FLAG_HAS_SWA_WINDOW | model.FLAG_HAS_SPARSE_RECALL), .little);
        std.mem.writeInt(u32, bad[160..164], 0, .little); // BaseMeta.local_swa_window
        std.mem.writeInt(u16, bad[206..208], 0, .little); // LevelMeta[0].sparse_recall_top_k
        fixSha(bad);
        try std.testing.expectError(error.InvalidHierarchyConfig, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2h. Negative: FLAG_HAS_SPARSE_RECALL set with sparse_recall_top_k == 0 -> UnsupportedFlags
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u16, bad[206..208], 0, .little);
        fixSha(bad);
        try std.testing.expectError(error.UnsupportedFlags, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2i. Negative: FLAG_HAS_SPARSE_RECALL cleared with nonzero LevelMeta[0] bytes 38..40 -> InvalidMetadata
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[8..12], flags & ~model.FLAG_HAS_SPARSE_RECALL, .little);
        fixSha(bad);
        try std.testing.expectError(error.InvalidMetadata, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2j. Negative: FLAG_HAS_SPARSE_RECALL set with sparse_recall_top_k > MAX_SPARSE_RECALL_K -> InvalidHierarchyConfig
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u16, bad[206..208], @intCast(model.MAX_SPARSE_RECALL_K + 1), .little);
        fixSha(bad);
        try std.testing.expectError(error.InvalidHierarchyConfig, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2k. Negative: nonzero LevelMeta[0] reserved byte 37 (offset 205) -> InvalidMetadata
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        bad[205] = 0x01;
        fixSha(bad);
        try std.testing.expectError(error.InvalidMetadata, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2l. Negative: nonzero LevelMeta[1] reserved bytes 38..40 (offset 246) -> InvalidMetadata
    {
        const bad = try allocator.dupe(u8, raw);
        defer allocator.free(bad);
        std.mem.writeInt(u16, bad[246..248], 1, .little);
        fixSha(bad);
        try std.testing.expectError(error.InvalidMetadata, model.CheckpointReader.openBorrowed(allocator, bad));
    }
}

test "Rung 6: retired RFRT v2 flag bits (1<<3, 1<<4, unguided 1<<5) & nonzero retired metadata bytes rejected" {
    const allocator = std.testing.allocator;
    // Start from a valid SWA-only RFRT v2 checkpoint (W=8, no indexer, no sparse recall)
    const cfg_swa = makeRung6Config(0, 8, 0, 0);
    var w_swa = try refract.reference.initSyntheticWeights(allocator, cfg_swa, 6069);
    defer w_swa.deinit();

    const raw_swa = try generation.saveWeightsToBytes(allocator, &w_swa, .{
        .max_seq_len = 256,
        .provenance_seed = 6069,
    });
    defer allocator.free(raw_swa);

    const fixSha = struct {
        fn run(buf: []u8) void {
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(buf[0 .. buf.len - 32], &digest, .{});
            @memcpy(buf[buf.len - 32 ..], &digest);
        }
    }.run;

    const orig_flags = std.mem.readInt(u32, raw_swa[8..12], .little);
    try std.testing.expectEqual(@as(u32, model.FORMAT_VERSION_V2), std.mem.readInt(u32, raw_swa[4..8], .little));
    try std.testing.expect((orig_flags & model.FLAG_HAS_SWA_WINDOW) != 0);

    // 1. Retired bit 1 << 3 (FLAG_RETIRED_LOOPED_TOP_ENCODER) -> error.RetiredFeatureFlag
    {
        const bad = try allocator.dupe(u8, raw_swa);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[8..12], orig_flags | model.FLAG_RETIRED_LOOPED_TOP_ENCODER, .little);
        fixSha(bad);
        try std.testing.expectError(error.RetiredFeatureFlag, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2. Retired bit 1 << 4 (FLAG_RETIRED_MTP_HEADS) -> error.RetiredFeatureFlag
    {
        const bad = try allocator.dupe(u8, raw_swa);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[8..12], orig_flags | model.FLAG_RETIRED_MTP_HEADS, .little);
        fixSha(bad);
        try std.testing.expectError(error.RetiredFeatureFlag, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 3. Unguided FLAG_HAS_SPARSE_RECALL (1 << 5) WITHOUT FLAG_HAS_LIGHTNING_INDEXER (1 << 6) -> error.RetiredFeatureFlag
    {
        const bad = try allocator.dupe(u8, raw_swa);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[8..12], orig_flags | model.FLAG_HAS_SPARSE_RECALL, .little);
        std.mem.writeInt(u16, bad[206..208], 2, .little);
        fixSha(bad);
        try std.testing.expectError(error.RetiredFeatureFlag, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 4. Nonzero retired BaseMeta bytes 30..32 (formerly mtp_num_heads, file offset 128 + 30 = 158) -> error.InvalidMetadata
    {
        const bad = try allocator.dupe(u8, raw_swa);
        defer allocator.free(bad);
        std.mem.writeInt(u16, bad[158..160], 3, .little);
        fixSha(bad);
        try std.testing.expectError(error.InvalidMetadata, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 5. Nonzero retired BaseMeta bytes 36..40 (formerly top_encoder_loops, file offset 128 + 36 = 164) -> error.InvalidMetadata
    {
        const bad = try allocator.dupe(u8, raw_swa);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[164..168], 3, .little);
        fixSha(bad);
        try std.testing.expectError(error.InvalidMetadata, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 6. Runtime guards: sparse_recall_top_k > 0 without Lightning Indexer is rejected in config & runtime overrides!
    {
        var bad_cfg = cfg_swa;
        bad_cfg.sparse_recall_top_k = 2;
        try std.testing.expectError(error.InvalidHyperparameter, bad_cfg.validate());

        const toks = makeTestTokens(16, 1);
        try std.testing.expectError(error.InvalidHyperparameter, photon.forward.forward(allocator, &w_swa, &toks, .{
            .sparse_recall_top_k_override = 2,
        }));
        try std.testing.expectError(error.InvalidSessionConfig, generation.GenerationSession.init(allocator, &w_swa, .{
            .mode = .rec_gen,
            .max_context_tokens = 64,
            .sparse_recall_top_k_override = 2,
        }));
    }
}

test "Rung 6: strict causality (exact 0.0 diff on 0..p) & SWA exclusion check" {
    const allocator = std.testing.allocator;
    const cfg = makeRung6Config(2, 4, 16, 4);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 6062);
    defer weights.deinit();

    // Verify SWA exclusion boundary math: B=4, W=4 -> g=0,1 have 0 eligible; g=2 has 1; g=3 has 2
    try std.testing.expectEqual(@as(usize, 0), photon.ops.eligibleRecallBlockCount(0, 4, 4));
    try std.testing.expectEqual(@as(usize, 0), photon.ops.eligibleRecallBlockCount(1, 4, 4));
    try std.testing.expectEqual(@as(usize, 1), photon.ops.eligibleRecallBlockCount(2, 4, 4));
    try std.testing.expectEqual(@as(usize, 2), photon.ops.eligibleRecallBlockCount(3, 4, 4));

    const tok_a = makeTestTokens(24, 13);
    var tok_b = tok_a;
    const perturb_pos: usize = 16;
    tok_b[perturb_pos] = (tok_b[perturb_pos] + 73) % model.ByteTokenizer.VOCAB_SIZE;
    tok_b[perturb_pos + 1] = (tok_b[perturb_pos + 1] + 91) % model.ByteTokenizer.VOCAB_SIZE;

    // CPU causal check
    var trace_a = try photon.forward.forward(allocator, &weights, &tok_a, .{});
    defer trace_a.deinit();
    var trace_b = try photon.forward.forward(allocator, &weights, &tok_b, .{});
    defer trace_b.deinit();

    const v = cfg.vocab_size;
    const la = try trace_a.logits.asSliceConst(f32);
    const lb = try trace_b.logits.asSliceConst(f32);
    // Under Convention P, logits[p] depends ONLY on tokens[0..p-1]. So logits[0..=perturb_pos] must be bit-identical!
    const prefix_diff = maxAbsDiff(
        la[0 .. (perturb_pos + 1) * v],
        lb[0 .. (perturb_pos + 1) * v],
    );
    try std.testing.expectEqual(@as(f32, 0.0), prefix_diff);
    const future_diff = maxAbsDiff(
        la[(perturb_pos + 1) * v ..],
        lb[(perturb_pos + 1) * v ..],
    );
    try std.testing.expect(future_diff > 1e-4);

    // Metal causal check
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &weights, .{});
    defer gpu_w.deinit();

    var m_a = try metal.forwardTraceMetal(allocator, &device, &kernels, &gpu_w, &tok_a, null);
    defer m_a.deinit();
    var m_b = try metal.forwardTraceMetal(allocator, &device, &kernels, &gpu_w, &tok_b, null);
    defer m_b.deinit();

    try std.testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
        m_a.logits[0 .. (perturb_pos + 1) * v],
        m_b.logits[0 .. (perturb_pos + 1) * v],
    ));
    try std.testing.expect(maxAbsDiff(
        m_a.logits[(perturb_pos + 1) * v ..],
        m_b.logits[(perturb_pos + 1) * v ..],
    ) > 1e-4);

    // Confirm Lightning-Indexer sparse recall (K=2) changes logits vs K=0 override once recall activates (p >= 12)
    var trace_k0 = try photon.forward.forward(allocator, &weights, &tok_a, .{
        .sparse_recall_top_k_override = 0,
    });
    defer trace_k0.deinit();
    const l_k0 = try trace_k0.logits.asSliceConst(f32);
    try std.testing.expect(std.math.isFinite(la[23 * v]));
    try std.testing.expect(std.math.isFinite(l_k0[23 * v]));
    try std.testing.expect(maxAbsDiff(la[12 * v ..], l_k0[12 * v ..]) > 1e-4);
}

test "Rung 6: CPU cached vs uncached parity (long & short-prompt growing past W, <= 1e-5)" {
    const allocator = std.testing.allocator;
    const cfg = makeRung6Config(2, 4, 16, 4);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 6063);
    defer weights.deinit();

    const full_toks = makeTestTokens(28, 29);

    // Test both: (a) short prompt (5 tokens -> prefill_max_elig == 0, verifies prefill caches indexer_k!)
    // and (b) long prompt (17 tokens -> prefill_max_elig > 0, crosses multiple meta-contexts).
    const split_points = [_]usize{ 5, 17 };
    for (split_points) |prompt_len| {
        var sess = try generation.GenerationSession.init(allocator, &weights, .{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .sampling = .{ .temperature = 0.0 },
        });
        defer sess.deinit();

        try std.testing.expectEqualStrings("lightning", sess.indexerRoutingMode());
        try generation.runPrefill(&sess, full_toks[0..prompt_len]);

        var seq: std.ArrayList(u32) = .empty;
        defer seq.deinit(allocator);
        try seq.appendSlice(allocator, full_toks[0..prompt_len]);

        var max_diff: f32 = 0.0;
        for (0..11) |_| {
            const cached_logits = try sess.nextLogits();
            var uncached_in = try allocator.alloc(u32, seq.items.len + 1);
            defer allocator.free(uncached_in);
            @memcpy(uncached_in[0..seq.items.len], seq.items);
            uncached_in[seq.items.len] = 0;

            var trace = try photon.forward.forward(allocator, &weights, uncached_in, .{});
            defer trace.deinit();
            const t_logits = try trace.logits.asSliceConst(f32);
            const ref_row = t_logits[seq.items.len * cfg.vocab_size ..][0..cfg.vocab_size];

            const d = maxAbsDiff(cached_logits, ref_row);
            if (d > max_diff) max_diff = d;

            const step = try generation.stepToken(&sess);
            try seq.append(allocator, step.token);
        }
        try std.testing.expect(max_diff <= 1e-5);
        try std.testing.expect(sess.counters.recall_materializations > 0);
        try std.testing.expect(sess.indexerKvAllocatedBytes() > 0);
    }
}

test "Rung 6: CPU vs Metal parity (HierGen, HierGenMeta, RecGen + lower release, f32/i8/i8-nax16, kv-i8, 0 leaks)" {
    const allocator = std.testing.allocator;
    const cfg = makeRung6Config(2, 4, 16, 4);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 6064);
    defer weights.deinit();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const prompt = makeTestTokens(15, 53);

        // 1. Batched forwardTraceMetal vs CPU photon.forward
        {
            var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &weights, .{});
            defer gpu_w.deinit();
            var cpu_tr = try photon.forward.forward(allocator, &weights, &prompt, .{});
            defer cpu_tr.deinit();
            var gpu_tr = try metal.forwardTraceMetal(allocator, &device, &kernels, &gpu_w, &prompt, null);
            defer gpu_tr.deinit();
            try std.testing.expect(maxAbsDiff(try cpu_tr.logits.asSliceConst(f32), gpu_tr.logits) <= 1e-4);
        }

        // 2. Session parity across HierGen, HierGenMeta, RecGen (with physical lower-encoder release & 0 lower dispatches!)
        {
            var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &weights, .{});
            defer gpu_w.deinit();

            const modes = [_]generation.GenerationMode{ .hier_gen, .hier_gen_meta, .rec_gen };
            for (modes) |mode| {
                // Short prompt (5 tok -> grows past W=4 during decode) AND longer prompt (15 tok)
                for ([_]usize{ 5, 15 }) |plen| {
                    var cpu_sess = try generation.GenerationSession.init(allocator, &weights, .{
                        .mode = mode,
                        .max_context_tokens = 64,
                        .sampling = .{ .temperature = 0.0 },
                    });
                    defer cpu_sess.deinit();

                    var gpu_sess = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
                        .mode = mode,
                        .max_context_tokens = 64,
                        .sampling = .{ .temperature = 0.0 },
                    });
                    defer gpu_sess.deinit();

                    try std.testing.expectEqualStrings("lightning", gpu_sess.indexerRoutingMode());
                    try std.testing.expect(gpu_sess.indexerKvAllocatedBytes() > 0);

                    try generation.runPrefill(&cpu_sess, prompt[0..plen]);
                    try gpu_sess.prefill(prompt[0..plen]);

                    var max_diff: f32 = 0.0;
                    for (0..12) |_| {
                        const cl = try cpu_sess.nextLogits();
                        const gl = try gpu_sess.nextLogits();
                        const d = maxAbsDiff(cl, gl);
                        if (d > max_diff) max_diff = d;
                        const cs = try generation.stepToken(&cpu_sess);
                        const gs = try gpu_sess.stepToken();
                        try std.testing.expectEqual(cs.token, gs.token);
                    }
                    try std.testing.expect(max_diff <= 1e-4);
                    try std.testing.expectEqual(cpu_sess.counters.recall_materializations, gpu_sess.counters.recall_materializations);
                    if (mode == .rec_gen) {
                        try std.testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
                    }
                }
            }
        }

        // 3. Physical lower-encoder weight & session release in RecGen + INT8 weights + INT8 KV cache
        for ([_]metal.photon_weights.WeightPrecision{ .f32, .i8_row, .i8_row_f16 }) |w_prec| {
            for ([_]metal.KvPrecision{ .f32, .i8 }) |kv_prec| {
                var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &weights, .{
                    .precision = w_prec,
                });
                defer gpu_w.deinit();

                var gpu_sess = try metal.MetalSession.initWithKvPrecision(
                    allocator,
                    &device,
                    &kernels,
                    null,
                    &gpu_w,
                    .{
                        .mode = .rec_gen,
                        .max_context_tokens = 64,
                        .retain_encoder_for_multiturn = true,
                        .sampling = .{ .temperature = 0.0 },
                    },
                    kv_prec,
                );
                defer gpu_sess.deinit();

                try gpu_sess.prefill(&prompt);
                const rep = gpu_sess.releaseLowerEncodersAndWeights(&gpu_w);
                try std.testing.expect(rep.totalAllocatedBytesReleased() > 0);
                try std.testing.expect(gpu_w.lowerEncodersReleased());

                for (0..10) |_| {
                    const st = try gpu_sess.stepToken();
                    try std.testing.expect(st.token < cfg.vocab_size);
                }
                try std.testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
                try std.testing.expect(gpu_sess.counters.recall_materializations > 0);

                // Verify reset + cancel cleanly recycle indexer_k_buf without leaking
                gpu_sess.cancel();
                try std.testing.expectEqual(@as(u64, 0), gpu_sess.indexerKvAllocatedBytes());
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "Rung 6: Lightning Indexer finite-difference gradient check (needle CE + teacher prose KL, <= 1e-3)" {
    const allocator = std.testing.allocator;
    const cfg = makeRung6Config(2, 4, 8, 2);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 6065);
    defer weights.deinit();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var train_kernels = try metal.TrainKernelLib.init(&device);
        defer train_kernels.deinit();
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();

        const t0 = makeTestTokens(24, 101);
        const t1 = makeTestTokens(24, 211);
        const batch = [_][]const u32{ &t0, &t1 };

        // Window 0: supervised needle target (answer at meta 4, needle at block 0 -> distance >> W=4)
        // Window 1: prose window supervised by synthetic teacher block-attention distribution
        const n_metas: usize = 6; // 24 / 4 = 6
        var teacher_ba = try allocator.alloc(f32, 2 * n_metas * n_metas);
        defer allocator.free(teacher_ba);
        @memset(teacher_ba, 0.0);
        for (0..2) |b| {
            for (1..n_metas) |g| {
                for (0..g) |m| {
                    teacher_ba[(b * n_metas + g) * n_metas + m] = @as(f32, @floatFromInt((m + 1) * (b + 1))) * 0.1 + 0.05;
                }
            }
        }
        const needle_tgts = [_]?conversion.metal_distill.NeedleSupervisionTarget{
            .{ .answer_meta_start = 4, .answer_meta_end = 4, .needle_block_start = 0, .needle_block_end = 0 },
            null,
        };

        // Pure Lightning Indexer loss (lambda_ce=0, lambda_kl=0, alpha=0) so FD verifies exact indexer gradients
        // across indexer.{w_q, w_k, w_head} AND upstream enc[2] weights!
        const loss_cfg = conversion.calibrate.DistillLossConfig{
            .lambda_ce = 0.0,
            .lambda_kl = 0.0,
            .temperature = 1.0,
            .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = true },
        };
        const step_opts = conversion.metal_distill.DistillStepOptions{
            .needle_targets = &needle_tgts,
            .teacher_block_attn = teacher_ba,
            .teacher_block_attn_metas = n_metas,
            .indexer_loss_weight = 0.7,
            .indexer_prose_loss_weight = 0.4,
            .indexer_tau = 1.0,
            .indexer_enc_grad_scale = 1.0,
        };

        const mask = conversion.calibrate.TrainableMask.phase2FullBackbone(&cfg, false);
        var grads = try photon.PhotonWeights.allocZeroed(allocator, cfg);
        defer grads.deinit();

        const base_metrics = try conversion.metal_distill.photonForwardBackwardIndexerMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            &weights,
            &mask,
            &grads,
            &batch,
            loss_cfg,
            0.5,
            step_opts,
        );
        try std.testing.expect(base_metrics.indexer_needle_loss > 0.0);
        try std.testing.expect(base_metrics.indexer_prose_loss > 0.0);

        const evalTotalIdxLoss = struct {
            fn run(
                alloc: std.mem.Allocator,
                dev: *metal.Device,
                tk: *const metal.TrainKernelLib,
                pk: *const metal.PhotonKernelLib,
                w: *const photon.PhotonWeights,
                m: *const conversion.calibrate.TrainableMask,
                bt: []const []const u32,
                lc: conversion.calibrate.DistillLossConfig,
                so: conversion.metal_distill.DistillStepOptions,
            ) !f64 {
                var eng = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(alloc, dev, tk, pk, null, w.config, .f32);
                defer eng.deinit();
                try eng.uploadWeights(w);
                const r = try eng.forwardBackwardBatchDistillEx(bt, m, .none, lc, 0.5, false, so);
                return r.token_nll +
                    @as(f64, @floatCast(so.indexer_loss_weight)) * r.indexer_needle_loss +
                    @as(f64, @floatCast(so.indexer_prose_loss_weight)) * r.indexer_prose_loss;
            }
        }.run;

        const eps: f32 = 5e-4;
        const targets = [_]struct {
            name: []const u8,
            param: []f32,
            grad: []const f32,
            indices: [4]usize,
        }{
            .{
                .name = "indexer.w_q",
                .param = try weights.indexer_w_q.?.asSliceMut(f32),
                .grad = try grads.indexer_w_q.?.asSliceConst(f32),
                .indices = .{ 0, 17, 63, 127 },
            },
            .{
                .name = "indexer.w_k",
                .param = try weights.indexer_w_k.?.asSliceMut(f32),
                .grad = try grads.indexer_w_k.?.asSliceConst(f32),
                .indices = .{ 0, 19, 64, 126 },
            },
            .{
                .name = "indexer.w_head",
                .param = try weights.indexer_w_head.?.asSliceMut(f32),
                .grad = try grads.indexer_w_head.?.asSliceConst(f32),
                .indices = .{ 0, 1, 0, 1 },
            },
            .{
                .name = "enc2.final_norm",
                .param = try weights.levels[1].encoder.final_norm.asSliceMut(f32),
                .grad = try grads.levels[1].encoder.final_norm.asSliceConst(f32),
                .indices = .{ 0, 5, 10, 15 },
            },
        };

        var max_err: f64 = 0.0;
        var nonzero_checked: usize = 0;
        for (targets) |t| {
            for (t.indices) |idx| {
                const orig = t.param[idx];
                t.param[idx] = orig + eps;
                const l_plus = try evalTotalIdxLoss(allocator, &device, &train_kernels, &photon_kernels, &weights, &mask, &batch, loss_cfg, step_opts);
                t.param[idx] = orig - eps;
                const l_minus = try evalTotalIdxLoss(allocator, &device, &train_kernels, &photon_kernels, &weights, &mask, &batch, loss_cfg, step_opts);
                t.param[idx] = orig;

                const fd = (l_plus - l_minus) / (2.0 * @as(f64, @floatCast(eps)));
                const ag: f64 = @floatCast(t.grad[idx]);
                const err = @abs(fd - ag);
                if (err > max_err) max_err = err;
                if (@abs(ag) > 1e-5) nonzero_checked += 1;
            }
        }
        try std.testing.expect(nonzero_checked >= 8);
        try std.testing.expect(max_err <= 1e-3);
    }
    try std.testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "Rung 6: synthetic needle-routing convergence sanity (L_idx_needle drives routing_hit -> 100%)" {
    const allocator = std.testing.allocator;
    // Tiny L=2 SWA+Indexer model: C=[2,2] (B=4), W=8, T=32 (8 meta-contexts), K=1 (strict top-1 exact block!)
    const cfg = makeRung6Config(1, 8, 16, 4);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 6066);
    defer weights.deinit();

    // Build 16 synthetic copy windows where the needle key in meta-context 6 uniquely identifies
    // which early block (0, 1, 2, or 3) contains the matching key record!
    const num_wins: usize = 16;
    const seq_len: usize = 32;
    const win_bufs = try allocator.alloc([]u32, num_wins);
    defer {
        for (win_bufs) |w| allocator.free(w);
        allocator.free(win_bufs);
    }
    const train_wins = try allocator.alloc([]const u32, num_wins);
    defer allocator.free(train_wins);
    const needle_tgts = try allocator.alloc(?conversion.metal_distill.NeedleSupervisionTarget, num_wins);
    defer allocator.free(needle_tgts);

    const key_toks = [_]u32{ 40, 80, 120, 160 };
    for (0..num_wins) |wi| {
        const w = try allocator.alloc(u32, seq_len);
        win_bufs[wi] = w;
        train_wins[wi] = w;
        // Fill with deterministic background tokens
        for (0..seq_len) |p| w[p] = @intCast(5 + ((wi * 13 + p * 7) % 20));
        // Place all 4 distinct keys in a permuted order across blocks 0..3
        const shift = wi % 4;
        const target_key_idx = (wi / 4) % 4;
        var target_blk: usize = 0;
        for (0..4) |blk| {
            const k_idx = (blk + shift) % 4;
            w[blk * 4 + 0] = key_toks[k_idx];
            w[blk * 4 + 1] = key_toks[k_idx] + 1;
            if (k_idx == target_key_idx) target_blk = blk;
        }
        // Query key sits in meta-context 5 (tokens 20..23 -> encoded in X_5^(2)),
        // answer sits in meta-context 6 (tokens 24..27 -> eligible blocks = 0..4, strictly outside W=8!)
        w[20] = key_toks[target_key_idx];
        w[21] = key_toks[target_key_idx] + 1;
        w[24] = key_toks[target_key_idx] + 2;

        needle_tgts[wi] = .{
            .answer_meta_start = 6,
            .answer_meta_end = 6,
            .needle_block_start = target_blk,
            .needle_block_end = target_blk,
        };
    }

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var train_kernels = try metal.TrainKernelLib.init(&device);
        defer train_kernels.deinit();
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();

        const mask = conversion.calibrate.TrainableMask.phase2FullBackbone(&cfg, false);

        // Measure initial top-1 routing hit rate before training
        const evalHit = struct {
            fn run(
                alloc: std.mem.Allocator,
                dev: *metal.Device,
                tk: *const metal.TrainKernelLib,
                pk: *const metal.PhotonKernelLib,
                w: *const photon.PhotonWeights,
                m: *const conversion.calibrate.TrainableMask,
                wins: []const []const u32,
                tgts: []const ?conversion.metal_distill.NeedleSupervisionTarget,
            ) !f64 {
                var eng = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(alloc, dev, tk, pk, null, w.config, .f32);
                defer eng.deinit();
                try eng.uploadWeights(w);
                const r = try eng.forwardBackwardBatchDistillEx(
                    wins,
                    m,
                    .none,
                    .{ .lambda_ce = 0.0, .lambda_kl = 0.0, .loss_cfg = .{ .alpha = 0.0 } },
                    1.0,
                    false,
                    .{
                        .needle_targets = tgts,
                        .indexer_loss_weight = 1.0,
                    },
                );
                return r.indexer_needle_hit;
            }
        }.run;

        const hit_before = try evalHit(allocator, &device, &train_kernels, &photon_kernels, &weights, &mask, train_wins, needle_tgts);

        // Train with L_idx_needle supervision
        _ = try conversion.metal_distill.calibratePhotonMetal(
            allocator,
            &device,
            &train_kernels,
            &photon_kernels,
            null,
            &weights,
            mask,
            train_wins,
            null,
            null,
            train_wins[0..4],
            .{
                .steps = 80,
                .batch_size = 8,
                .seed = 6067,
                .adapter_lr = 4e-3,
                .min_lr = 5e-4,
                .backbone_lr_scale = 0.5,
                .vocab_lr_scale = 0.0,
                .indexer_lr_scale = 4.0,
                .indexer_loss_weight = 2.0,
                .indexer_prose_loss_weight = 0.0,
                .needle_targets = needle_tgts,
                .warmup_steps = 5,
                .distill = .{
                    .lambda_ce = 0.1,
                    .lambda_kl = 0.0,
                    .loss_cfg = .{ .alpha = 0.0 },
                },
                .log_every = 0,
                .eval_every = 0,
                .precision = .f32,
            },
            null,
        );

        const hit_after = try evalHit(allocator, &device, &train_kernels, &photon_kernels, &weights, &mask, train_wins, needle_tgts);
        try std.testing.expect(hit_after >= 0.99);
        try std.testing.expect(hit_after > hit_before + 0.25);
    }
    try std.testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

test "Rung 6: distant needle-sensitivity proof strictly beyond W (pos < p - W - 32)" {
    const allocator = std.testing.allocator;
    // B = 4, W = 8, T = 64 -> at p = 60, SWA window is [52..60], p - W - 32 = 20.
    // Perturbing token at pos = 5 (inside block m = 1, pos < p - W - 32 = 20):
    //   - With fixed coarse prefix U_k^(1) and sparse_recall_top_k == 0 -> EXACT 0.0 diff!
    //   - With fixed coarse prefix U_k^(1) and sparse_recall_top_k == 2 (selecting block 1) -> NONZERO diff!
    const cfg = makeRung6Config(2, 8, 16, 4);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 6071);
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
    toks_b[5] = @intCast((@as(usize, toks_b[5]) + 41) % cfg.vocab_size);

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

    const p_target: usize = 60;
    try std.testing.expect(5 < p_target - cfg.local_swa_window - 32);
    try std.testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
        out_k0_a[p_target * d_0_dec .. (p_target + 1) * d_0_dec],
        out_k0_b[p_target * d_0_dec .. (p_target + 1) * d_0_dec],
    ));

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
    sel_blocks[15 * 2 + 0] = 1;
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

test "Rung 6: CLI parity --sparse-recall-k 2 --mode recgen --release-lower-encoders" {
    const allocator = std.testing.allocator;
    // Header default K=0 with Lightning Indexer present -> runtime override --sparse-recall-k 2!
    const cfg = makeRung6Config(0, 4, 16, 4);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 6072);
    defer weights.deinit();

    const raw_ckpt = try generation.saveWeightsToBytes(allocator, &weights, .{
        .max_seq_len = 256,
        .provenance_seed = 6072,
    });
    defer allocator.free(raw_ckpt);
    var reader = try model.CheckpointReader.openBorrowed(allocator, raw_ckpt);
    defer reader.deinit();

    var out_buf: [4096]u8 = undefined;
    var out_w = std.Io.Writer.fixed(&out_buf);
    const report = try cli.parityFromReader(allocator, &reader, .{
        .model_path = "memory://rung6_cli.rfrt",
        .prompt = "0123456789abcdefghijk",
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

test "Rung 6: 3-region training forward parity & central finite-difference gradient verification (<= 1e-3)" {
    const allocator = std.testing.allocator;
    const cfg = makeRung6Config(2, 4, 16, 4);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 6073);
    defer weights.deinit();

    const toks = makeTestTokens(24, 5);
    const loss_cfg = conversion.calibrate.DistillLossConfig{
        .lambda_ce = 1.0,
        .lambda_kl = 0.0,
        .temperature = 1.0,
        .loss_cfg = .{ .alpha = 0.0, .stop_grad_target = true },
    };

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
        const distant_tok_id = toks[1];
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

test "Rung 6: deterministic Verbatim Needle-in-a-Haystack builder & Metal eval" {
    const allocator = std.testing.allocator;
    const tok = model.Tokenizer.byteTokenizer();
    var haystack: [1024]u32 = undefined;
    for (0..haystack.len) |i| {
        haystack[i] = @intCast('a' + (i % 26));
    }

    var trials = try conversion.metal_distill.buildNeedleTrials(allocator, &tok, &haystack, 4, 512, 0x52554E47_36000001, true);
    defer trials.deinit();

    try std.testing.expectEqual(@as(usize, 4), trials.trials.len);
    for (trials.trials) |tr| {
        try std.testing.expectEqual(@as(usize, 512), tr.tokens.len);
        try std.testing.expect(tr.distance >= 256);
        try std.testing.expect(tr.answer_len >= 6);
        try std.testing.expectEqualSlices(
            u32,
            tr.tokens[tr.needle_code_start .. tr.needle_code_start + tr.needle_code_len],
            tr.tokens[tr.answer_start .. tr.answer_start + tr.answer_len],
        );
    }

    const cfg = makeRung6Config(4, 128, 16, 4);
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 6074);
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
