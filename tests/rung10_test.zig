const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const metal = refract.metal;
const conversion = refract.conversion;

fn recomputeTrailerSha256(bytes: []u8) void {
    const body_len = bytes.len - model.schema.SHA256_SIZE;
    var digest: [model.schema.SHA256_SIZE]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes[0..body_len], &digest, .{});
    @memcpy(bytes[body_len..], &digest);
}

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

test "Rung 10: explicit RetiredFeatureFlag rejection for FLAG_RETIRED_COARSE_MOE (1<<7), 1<<3, 1<<4, and unguided 1<<5" {
    const allocator = testing.allocator;

    // Start from a valid RFRT v2 checkpoint with SWA + Lightning Indexer + Sparse Recall
    var meta = model.HierarchyMeta.tinyL2Uniform();
    meta.local_swa_window = 16;
    meta.sparse_recall_top_k = 2;
    meta.lightning_indexer_dim = 16;
    meta.lightning_indexer_heads = 4;
    try meta.validate();

    const valid_bytes = try model.serializeSyntheticFixtureWithVision(allocator, meta, null, 1001);
    defer allocator.free(valid_bytes);

    // Sanity check: baseline valid RFRT v2 opens cleanly
    {
        var reader = try model.CheckpointReader.openBorrowed(allocator, valid_bytes);
        defer reader.deinit();
        try testing.expectEqual(@as(u32, model.schema.FORMAT_VERSION_V2), reader.formatVersion());
        try testing.expectEqual(@as(u32, 16), reader.meta().local_swa_window);
        try testing.expectEqual(@as(u32, 2), reader.meta().sparse_recall_top_k);
        try testing.expectEqual(@as(u32, 16), reader.meta().lightning_indexer_dim);
    }

    const base_flags = std.mem.readInt(u32, valid_bytes[8..12], .little);

    // 1. FLAG_RETIRED_COARSE_MOE (1 << 7) -> error.RetiredFeatureFlag
    {
        const bad = try allocator.dupe(u8, valid_bytes);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[8..12], base_flags | model.FLAG_RETIRED_COARSE_MOE, .little);
        recomputeTrailerSha256(bad);
        try testing.expectError(error.RetiredFeatureFlag, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 2. FLAG_RETIRED_LOOPED_TOP_ENCODER (1 << 3) -> error.RetiredFeatureFlag
    {
        const bad = try allocator.dupe(u8, valid_bytes);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[8..12], base_flags | model.FLAG_RETIRED_LOOPED_TOP_ENCODER, .little);
        recomputeTrailerSha256(bad);
        try testing.expectError(error.RetiredFeatureFlag, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 3. FLAG_RETIRED_MTP_HEADS (1 << 4) -> error.RetiredFeatureFlag
    {
        const bad = try allocator.dupe(u8, valid_bytes);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[8..12], base_flags | model.FLAG_RETIRED_MTP_HEADS, .little);
        recomputeTrailerSha256(bad);
        try testing.expectError(error.RetiredFeatureFlag, model.CheckpointReader.openBorrowed(allocator, bad));
    }

    // 4. Unguided FLAG_HAS_SPARSE_RECALL (1 << 5) without FLAG_HAS_LIGHTNING_INDEXER (1 << 6) -> error.RetiredFeatureFlag
    {
        const bad = try allocator.dupe(u8, valid_bytes);
        defer allocator.free(bad);
        const unguided_flags = (base_flags | model.FLAG_HAS_SPARSE_RECALL) & ~model.FLAG_HAS_LIGHTNING_INDEXER;
        std.mem.writeInt(u32, bad[8..12], unguided_flags, .little);
        recomputeTrailerSha256(bad);
        try testing.expectError(error.RetiredFeatureFlag, model.CheckpointReader.openBorrowed(allocator, bad));
    }
}

test "Rung 10: SmolLM2-1.7B preset & 32:32 MHA 6L/stack W=128 + Lightning Indexer + H=16 halo CPU-vs-Metal RecGen parity (i8-nax16 + kv-i8 + lower release, 0 leaks)" {
    const allocator = testing.allocator;

    // 1. Verify exact SmolLM2-1.7B -> SmolPHOTON-1.7B-L2-U6-UNet zero-drop partition & parameter math
    const t_cfg = conversion.teacher.TeacherConfig.smolLm2_1_7B();
    try t_cfg.validate();
    try testing.expectEqual(@as(u64, 1_711_376_384), t_cfg.totalParams());

    const spec = try conversion.init.resolveTargetSpecWithLayerMap(t_cfg, .auto, .unet);
    try testing.expectEqual(conversion.init.ConversionPreset.smol1_7b, spec.resolved_preset);
    try testing.expectEqual(@as(usize, 0), spec.dropped_layers);
    try testing.expectEqual(@as(usize, 6), spec.target_cfg.n_layers);
    try testing.expectEqual(@as(usize, 512), spec.target_cfg.d_0_enc);
    try testing.expectEqual(@as(usize, 2048), spec.target_cfg.d_model);
    try testing.expectEqual(@as(usize, 32), spec.target_cfg.n_heads);
    try testing.expectEqual(@as(usize, 32), spec.target_cfg.n_kv_heads);
    try testing.expectEqual(@as(f32, 130000.0), spec.target_cfg.rope_theta);
    try testing.expectEqualSlices(usize, &.{ 3, 4, 5, 6, 7, 8 }, spec.mapping.enc1Slice());
    try testing.expectEqualSlices(usize, &.{ 9, 10, 11, 12, 13, 14 }, spec.mapping.enc2Slice());
    try testing.expectEqualSlices(usize, &.{ 15, 16, 17, 18, 19, 20 }, spec.mapping.dec2Slice());
    try testing.expectEqualSlices(usize, &.{ 0, 1, 2, 21, 22, 23 }, spec.mapping.dec1Slice());
    try testing.expectEqual(
        conversion.init.SMOLPHOTON_1_7B_L2_U6_EXACT_PARAMS,
        (try photon.param_count.compute(&spec.target_cfg)).total,
    );

    // 2. SmolLM2-1.7B-style 32:32 MHA, L=2, 6L/stack, W=128 SWA + Lightning Indexer + built-in H=16 halo
    const cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 96,
        .d_0_enc = 32,
        .d_model = 128,
        .d_ff = 256,
        .n_heads = 32,
        .n_kv_heads = 32,
        .head_dim = 4,
        .n_layers = 6,
        .rope_theta = 130000.0,
        .norm_eps = 1e-5,
        .level1_chunker_type = .concat,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
        .local_swa_window = 128,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 32,
        .lightning_indexer_heads = 4,
    });
    var weights = try refract.reference.initSyntheticWeights(allocator, cfg, 10073);
    defer weights.deinit();

    // 177 tokens = 11 full meta-contexts (176) + 1 open token -> > W=128 so eligible recall blocks >= 3
    // (covering both block m=0 and halo-warmed blocks m>=1 with H=16 causal warm-up halo!).
    var prompt: [177]u32 = undefined;
    for (0..prompt.len) |i| prompt[i] = @intCast((i * 19 + 7) % cfg.vocab_size);

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        // 2a. Exact FP32 CPU-vs-Metal RecGen parity for BOTH K=0 ablation and K=2 Lightning Indexer + H=16 halo
        for ([_]?u32{ 0, 2 }) |k_ov| {
            const sess_cfg = generation.SessionConfig{
                .mode = .rec_gen,
                .max_context_tokens = 256,
                .retain_encoder_for_multiturn = true,
                .sparse_recall_top_k_override = k_ov,
                .sampling = .{ .mode = .greedy, .seed = 0 },
            };

            var cpu_rw = try generation.RecGenWeights.fromPhotonWeightsClone(allocator, &weights);
            defer cpu_rw.deinit();
            var cpu_sess = try generation.GenerationSession.initWithRecGenWeights(allocator, &cpu_rw, sess_cfg);
            defer cpu_sess.deinit();

            var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &weights, .{
                .precision = .f32,
            });
            defer gpu_w.deinit();
            var gpu_sess = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, sess_cfg);
            defer gpu_sess.deinit();

            try generation.runPrefill(&cpu_sess, &prompt);
            try gpu_sess.prefill(&prompt);

            const cpu_pre = try cpu_sess.nextLogits();
            const gpu_pre = try gpu_sess.nextLogits();
            try testing.expect(maxAbsDiff(cpu_pre, gpu_pre) <= 1e-4);

            const cpu_rel = cpu_sess.releaseLowerEncodersAndWeights();
            const gpu_rel = gpu_sess.releaseLowerEncodersAndWeights(&gpu_w);
            try testing.expect(cpu_rel.totalBytesReleased() > 0);
            try testing.expect(gpu_rel.totalAllocatedBytesReleased() > 0);
            try testing.expect(gpu_w.lowerEncodersReleased());

            var cpu_gen = try generation.generate(allocator, &cpu_sess, .{
                .max_new_tokens = 18,
                .capture_pre_sample_logits = true,
            });
            defer cpu_gen.deinit();
            var gpu_gen = try gpu_sess.generate(allocator, .{
                .max_new_tokens = 18,
                .capture_pre_sample_logits = true,
            });
            defer gpu_gen.deinit();

            try testing.expectEqualSlices(u32, cpu_gen.tokens, gpu_gen.tokens);
            try testing.expectEqual(cpu_sess.counters, gpu_sess.counters);
            try testing.expect(maxAbsDiff(cpu_gen.pre_sample_logits.?, gpu_gen.pre_sample_logits.?) <= 1e-4);
            try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
            if (k_ov.? > 0) {
                try testing.expectEqualStrings("lightning", gpu_sess.indexerRoutingMode());
                try testing.expect(gpu_sess.counters.recall_materializations > 0);
                try testing.expect(gpu_sess.indexerKvAllocatedBytes() > 0);
                try testing.expect(gpu_sess.recallKvAllocatedBytes() > 0);
            } else {
                try testing.expectEqual(@as(u64, 0), gpu_sess.counters.recall_materializations);
            }
        }

        // 2b. Live i8-nax16 + kv-i8 + Lightning Indexer + H=16 halo + physical lower-encoder release
        var gpu_w_i8 = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &weights, .{
            .precision = .i8_row_f16,
        });
        defer gpu_w_i8.deinit();
        var gpu_sess_i8 = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &gpu_w_i8, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .mode = .greedy, .seed = 0 },
        }, .i8);
        defer gpu_sess_i8.deinit();

        try gpu_sess_i8.prefill(&prompt);
        const rel_i8 = gpu_sess_i8.releaseLowerEncodersAndWeights(&gpu_w_i8);
        try testing.expect(rel_i8.totalAllocatedBytesReleased() > 0);

        var gen_i8 = try gpu_sess_i8.generate(allocator, .{
            .max_new_tokens = 18,
            .capture_pre_sample_logits = true,
        });
        defer gen_i8.deinit();
        try testing.expectEqual(@as(usize, 18), gen_i8.tokens.len);
        for (gen_i8.pre_sample_logits.?) |v| try testing.expect(std.math.isFinite(v));
        try testing.expectEqual(@as(u64, 0), gpu_sess_i8.gpu_stats.lower_encoder_decode_dispatches);
        try testing.expect(gpu_sess_i8.counters.recall_materializations > 0);
        try testing.expectEqualStrings("lightning", gpu_sess_i8.indexerRoutingMode());
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
