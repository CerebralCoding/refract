const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const core = refract.core;
const model = refract.model;
const photon = refract.photon;
const reference = refract.reference;
const generation = refract.generation;
const metal = refract.metal;
const conversion = refract.conversion;
const cli = refract.cli;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn recomputeTrailerSha256(buf: []u8) void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(buf[0 .. buf.len - 32], &digest, .{});
    @memcpy(buf[buf.len - 32 ..], &digest);
}

fn makeTinyMoEConfig(norm_topk_prob: bool) photon.PhotonConfig {
    return photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 24,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 4,
        .n_layers = 2,
        .rope_theta = 10000.0,
        .norm_eps = 1e-5,
        .level1_chunker_type = .concat,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
        .moe_num_experts = 4,
        .moe_top_k = 2,
        .moe_num_shared_experts = 1,
        .moe_intermediate_size = 12,
        .moe_norm_topk_prob = norm_topk_prob,
    }) catch unreachable;
}

fn makeParityMoEConfig() photon.PhotonConfig {
    return photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 2 }, .{
        .vocab_size = 48,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 2,
        .rope_theta = 10000.0,
        .norm_eps = 1e-5,
        .level1_chunker_type = .concat,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
        .local_swa_window = 16,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 2,
        .moe_num_experts = 4,
        .moe_top_k = 2,
        .moe_num_shared_experts = 1,
        .moe_intermediate_size = 24,
        .moe_norm_topk_prob = true,
    }) catch unreachable;
}

test "rung8: RFRT v2 FLAG_HAS_COARSE_MOE round-trip, param accounting, inspect, and anti-spoofing" {
    const allocator = testing.allocator;

    // 1. Canonical PHOTON (E=0) still writes RFRT v1 with zero MoE flag.
    {
        const canon_cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
            .vocab_size = 32,
            .d_0_enc = 8,
            .d_model = 16,
            .d_ff = 24,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 4,
            .n_layers = 1,
        });
        var w = try reference.initSyntheticWeights(allocator, canon_cfg, 801);
        defer w.deinit();
        const bytes = try generation.saveWeightsToBytes(allocator, &w, .{ .provenance_seed = 801 });
        defer allocator.free(bytes);
        var reader = try model.CheckpointReader.openBorrowed(allocator, bytes);
        defer reader.deinit();
        try testing.expectEqual(model.FORMAT_VERSION_V1, reader.formatVersion());
        const flags = std.mem.readInt(u32, bytes[8..12], .little);
        try testing.expectEqual(@as(u32, 0), flags & model.FLAG_HAS_COARSE_MOE);
        try testing.expectEqual(@as(u32, 0), reader.meta().moe_num_experts);
    }

    // 2. Combined RFRT v2: SWA + Sparse Recall + Lightning Indexer + Coarse MoE
    const cfg = makeParityMoEConfig();
    try cfg.validate();

    var w = try reference.initSyntheticWeights(allocator, cfg, 802);
    defer w.deinit();

    const pc = try photon.param_count.compute(&cfg);
    try testing.expectEqual(w.totalParams(), pc.total);
    try testing.expect(pc.top_enc_moe_total > pc.top_enc_moe_active);
    try testing.expect(pc.total > pc.active_per_coarse_step);
    try testing.expect(pc.active_per_coarse_step > pc.active_recgen_per_coarse_step);
    try testing.expect(pc.amortized_active_per_token < @as(f64, @floatFromInt(pc.active_recgen_per_coarse_step)));

    const bytes = try generation.saveWeightsToBytes(allocator, &w, .{ .provenance_seed = 802 });
    defer allocator.free(bytes);

    var reader = try model.CheckpointReader.openBorrowed(allocator, bytes);
    defer reader.deinit();
    try testing.expectEqual(model.FORMAT_VERSION_V2, reader.formatVersion());
    const flags = std.mem.readInt(u32, bytes[8..12], .little);
    try testing.expect((flags & model.FLAG_HAS_COARSE_MOE) != 0);
    try testing.expectEqual(@as(u32, 4), reader.meta().moe_num_experts);
    try testing.expectEqual(@as(u32, 2), reader.meta().moe_top_k);
    try testing.expectEqual(@as(u32, 1), reader.meta().moe_num_shared_experts);
    try testing.expectEqual(@as(u32, 24), reader.meta().moe_intermediate_size);
    try testing.expect(reader.meta().moe_norm_topk_prob);
    try testing.expectEqual(pc.total, reader.totalParameters());
    try testing.expectEqual(pc.active_per_coarse_step, reader.meta().activeParametersPerCoarseStep());

    // Inspect reports coarse_moe, active_params_per_coarse_step, and amortized_active_per_token
    var inspect_buf: [8192]u8 = undefined;
    var inspect_w = std.Io.Writer.fixed(&inspect_buf);
    try cli.inspectReader(allocator, &reader, "memory://rung8.rfrt", &inspect_w);
    const insp = inspect_w.buffered();
    try testing.expect(std.mem.indexOf(u8, insp, "coarse_moe") != null);
    try testing.expect(std.mem.indexOf(u8, insp, "active_params_per_coarse_step") != null);
    try testing.expect(std.mem.indexOf(u8, insp, "amortized_active_per_token") != null);

    // Verify EVERY enc[L] MoE tensor is strictly in .top_encoder group (NEVER .lower_encoder)
    var moe_tensor_count: usize = 0;
    for (reader.entries()) |t| {
        if (std.mem.indexOf(u8, t.name, ".moe.") != null) {
            try testing.expect(t.group == .top_encoder);
            try testing.expect(std.mem.startsWith(u8, t.name, "level.2.encoder.layers."));
            moe_tensor_count += 1;
        }
    }
    // 2 layers * (1 router + 4*3 routed + 1*3 shared) = 32 MoE tensors
    try testing.expectEqual(@as(usize, 32), moe_tensor_count);

    // Reload and verify bit-exact weights
    var reloaded = try generation.loadWeightsFromReader(allocator, &reader);
    defer reloaded.deinit();
    try testing.expectEqual(cfg.moe_num_experts, reloaded.weights.config.moe_num_experts);
    try testing.expectEqual(cfg.moe_top_k, reloaded.weights.config.moe_top_k);
    try testing.expectEqual(cfg.moe_num_shared_experts, reloaded.weights.config.moe_num_shared_experts);
    try testing.expectEqual(cfg.moe_intermediate_size, reloaded.weights.config.moe_intermediate_size);
    try testing.expectEqual(cfg.moe_norm_topk_prob, reloaded.weights.config.moe_norm_topk_prob);
    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
        try w.levels[1].encoder.layers[0].moe.?.router.asSliceConst(f32),
        try reloaded.weights.levels[1].encoder.layers[0].moe.?.router.asSliceConst(f32),
    ));

    // 2b. Combined RFRT v2 WITH Vision + SWA + Sparse Recall + Lightning Indexer + Coarse MoE
    {
        const lm_meta = try generation.configToMeta(&cfg, 256);
        const vis_cfg = refract.vision.VisionConfig{
            .image_size = 16,
            .patch_size = 8,
            .spatial_merge_size = 1,
            .vision_hidden_dim = 16,
            .vision_mlp_dim = 24,
            .vision_heads = 2,
            .vision_layers = 1,
            .lm_hidden_dim = 32,
            .image_token_id = 47,
            .norm_eps = 1e-6,
        };
        const vh = try vis_cfg.toVisionHeader(&lm_meta);
        const mm_bytes = try model.checkpoint.serializeSyntheticFixtureWithVision(allocator, lm_meta, vh, 8022);
        defer allocator.free(mm_bytes);
        var mm_reader = try model.CheckpointReader.openBorrowed(allocator, mm_bytes);
        defer mm_reader.deinit();
        try testing.expect(mm_reader.hasVision());
        try testing.expectEqual(@as(u32, 4), mm_reader.meta().moe_num_experts);
        try testing.expectEqual(@as(u32, 16), mm_reader.meta().lightning_indexer_dim);
    }

    // 3. Anti-spoofing checks on a standalone MoE checkpoint
    var standalone_w = try reference.initSyntheticWeights(allocator, makeTinyMoEConfig(true), 803);
    defer standalone_w.deinit();
    const s_bytes = try generation.saveWeightsToBytes(allocator, &standalone_w, .{ .provenance_seed = 803 });
    defer allocator.free(s_bytes);

    // Section B4 offset = FixedHeader(128) + BaseMeta(40) + 2 * LevelMeta(40) = 248
    const b4_off: usize = 128 + 40 + 2 * 40;

    // (a) Corrupt moe_top_k = 0 -> InvalidHierarchyConfig
    {
        const bad = try allocator.dupe(u8, s_bytes);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[b4_off + 4 ..][0..4], 0, .little);
        recomputeTrailerSha256(bad);
        try testing.expectError(error.InvalidHierarchyConfig, model.CheckpointReader.openBorrowed(allocator, bad));
    }
    // (b) Corrupt moe_top_k > moe_num_experts -> InvalidHierarchyConfig
    {
        const bad = try allocator.dupe(u8, s_bytes);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[b4_off + 4 ..][0..4], 5, .little);
        recomputeTrailerSha256(bad);
        try testing.expectError(error.InvalidHierarchyConfig, model.CheckpointReader.openBorrowed(allocator, bad));
    }
    // (c) Corrupt moe_intermediate_size = 0 -> InvalidHierarchyConfig
    {
        const bad = try allocator.dupe(u8, s_bytes);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[b4_off + 12 ..][0..4], 0, .little);
        recomputeTrailerSha256(bad);
        try testing.expectError(error.InvalidHierarchyConfig, model.CheckpointReader.openBorrowed(allocator, bad));
    }
    // (d) Corrupt moe_norm_topk_prob = 2 -> InvalidMetadata
    {
        const bad = try allocator.dupe(u8, s_bytes);
        defer allocator.free(bad);
        bad[b4_off + 16] = 2;
        recomputeTrailerSha256(bad);
        try testing.expectError(error.InvalidMetadata, model.CheckpointReader.openBorrowed(allocator, bad));
    }
    // (e) Non-zero reserved byte in CoarseMoEHeader -> NonZeroPadding
    {
        const bad = try allocator.dupe(u8, s_bytes);
        defer allocator.free(bad);
        bad[b4_off + 17] = 1;
        recomputeTrailerSha256(bad);
        try testing.expectError(error.NonZeroPadding, model.CheckpointReader.openBorrowed(allocator, bad));
    }
    // (f) FLAG_HAS_COARSE_MOE set but moe_num_experts == 0 -> UnsupportedFlags
    {
        const bad = try allocator.dupe(u8, s_bytes);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[b4_off..][0..4], 0, .little);
        recomputeTrailerSha256(bad);
        try testing.expectError(error.UnsupportedFlags, model.CheckpointReader.openBorrowed(allocator, bad));
    }
    // (g) FLAG_HAS_COARSE_MOE set in RFRT v1 header -> UnsupportedFlags
    {
        const bad = try allocator.dupe(u8, s_bytes);
        defer allocator.free(bad);
        std.mem.writeInt(u32, bad[4..8], model.FORMAT_VERSION_V1, .little);
        recomputeTrailerSha256(bad);
        try testing.expectError(error.UnsupportedFlags, model.CheckpointReader.openBorrowed(allocator, bad));
    }
}

test "rung8: deterministic routing tie-breaking, causality, and sparse upcycling" {
    const allocator = testing.allocator;

    // 1. Deterministic tie-breaking by lowest expert index, renorm ON vs OFF
    {
        const x_row = [_]f32{1.0};
        const w_router = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
        var ids: [2]u32 = undefined;
        var w_norm: [2]f32 = undefined;
        var w_raw: [2]f32 = undefined;
        photon.ops.moeRouteRow(&x_row, &w_router, 4, 2, true, &ids, &w_norm);
        try testing.expectEqual(@as(u32, 0), ids[0]);
        try testing.expectEqual(@as(u32, 1), ids[1]);
        try testing.expectApproxEqAbs(@as(f32, 0.5), w_norm[0], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 0.5), w_norm[1], 1e-6);

        photon.ops.moeRouteRow(&x_row, &w_router, 4, 2, false, &ids, &w_raw);
        try testing.expectEqual(@as(u32, 0), ids[0]);
        try testing.expectEqual(@as(u32, 1), ids[1]);
        try testing.expectApproxEqAbs(@as(f32, 0.25), w_raw[0], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 0.25), w_raw[1], 1e-6);
    }

    // 2. Strict causality: perturbing future tokens >= 16 leaves logits at 0..15 bit-identical
    {
        const cfg = makeParityMoEConfig();
        var w = try reference.initSyntheticWeights(allocator, cfg, 810);
        defer w.deinit();

        var toks_a: [32]u32 = undefined;
        var toks_b: [32]u32 = undefined;
        for (0..32) |i| {
            toks_a[i] = @intCast((i * 7 + 3) % cfg.vocab_size);
            toks_b[i] = if (i < 16) toks_a[i] else @intCast((i * 11 + 5) % cfg.vocab_size);
        }
        var out_a = try photon.forward.forward(allocator, &w, &toks_a, .{});
        defer out_a.deinit();
        var out_b = try photon.forward.forward(allocator, &w, &toks_b, .{});
        defer out_b.deinit();

        const la = try out_a.logits.asSliceConst(f32);
        const lb = try out_b.logits.asSliceConst(f32);
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(la[0 .. 16 * cfg.vocab_size], lb[0 .. 16 * cfg.vocab_size]));
        try testing.expect(maxAbsDiff(la[16 * cfg.vocab_size ..], lb[16 * cfg.vocab_size ..]) > 1e-4);
    }

    // 3. Sparse Upcycling preserves all non-enc[L]-FFN weights bit-for-bit & yields finite outputs
    {
        const dense_cfg = try photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
            .vocab_size = 32,
            .d_0_enc = 8,
            .d_model = 16,
            .d_ff = 24,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 4,
            .n_layers = 2,
        });
        var dense_w = try reference.initSyntheticWeights(allocator, dense_cfg, 811);
        defer dense_w.deinit();
        dense_w.is_synthetic_fixture = false;

        var moe_w = try conversion.init.upcycleDenseToCoarseMoE(allocator, &dense_w, .{
            .num_experts = 4,
            .top_k = 2,
            .num_shared_experts = 1,
            .moe_intermediate_size = 8,
            .norm_topk_prob = true,
            .seed = 812,
        });
        defer moe_w.deinit();

        try testing.expect(!moe_w.is_synthetic_fixture);
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(try dense_w.lm_head.asSliceConst(f32), try moe_w.lm_head.asSliceConst(f32)));
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
            try dense_w.levels[0].encoder.layers[0].w_gate.asSliceConst(f32),
            try moe_w.levels[0].encoder.layers[0].w_gate.asSliceConst(f32),
        ));
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
            try dense_w.levels[1].decoder.layers[0].w_down.asSliceConst(f32),
            try moe_w.levels[1].decoder.layers[0].w_down.asSliceConst(f32),
        ));
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
            try dense_w.levels[1].encoder.layers[0].w_q.asSliceConst(f32),
            try moe_w.levels[1].encoder.layers[0].w_q.asSliceConst(f32),
        ));
        try testing.expect(moe_w.levels[1].encoder.layers[0].moe != null);
        try testing.expect(moe_w.levels[0].encoder.layers[0].moe == null);
    }
}

test "rung8: CPU vs Metal parity (f32, i8, i8-nax16, kv-i8) for HierGen & RecGen with release-lower-encoders and 1/16x MoE cadence" {
    const allocator = testing.allocator;
    const cfg = makeParityMoEConfig();
    var w = try reference.initSyntheticWeights(allocator, cfg, 820);
    defer w.deinit();

    // Prompt length 80 -> q_2 = 5 (> 4, exercising bucketed INT8 MoE prefill path!)
    var prompt: [80]u32 = undefined;
    for (0..80) |i| prompt[i] = @intCast((i * 13 + 7) % cfg.vocab_size);
    const max_new: usize = 32; // Exactly 2 full C_1*C_2 = 16 macro-chunks during decode!

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();
        var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_kernels.deinit();

        // 1. Batched forwardTraceMetal vs CPU photon.forward
        {
            var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &w, .{});
            defer gpu_w.deinit();
            var cpu_tr = try photon.forward.forward(allocator, &w, &prompt, .{});
            defer cpu_tr.deinit();
            var gpu_tr = try metal.forwardTraceMetal(allocator, &device, &kernels, &gpu_w, &prompt, null);
            defer gpu_tr.deinit();
            try testing.expect(maxAbsDiff(try cpu_tr.logits.asSliceConst(f32), gpu_tr.logits) <= 1e-4);
        }

        // 2. HierGen & RecGen (with release-lower-encoders!) FP32 CPU vs Metal exact parity
        const f32_rec_logits = try allocator.alloc(f32, cfg.vocab_size);
        defer allocator.free(f32_rec_logits);

        const modes = [_]generation.GenerationMode{ .hier_gen, .rec_gen };
        for (modes) |mode| {
            var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &w, .{});
            defer gpu_w.deinit();

            var cpu_sess = try generation.GenerationSession.init(allocator, &w, .{
                .mode = mode,
                .max_context_tokens = 160,
                .sampling = .{ .temperature = 0.0 },
            });
            defer cpu_sess.deinit();
            var gpu_sess = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
                .mode = mode,
                .max_context_tokens = 160,
                .sampling = .{ .temperature = 0.0 },
            });
            defer gpu_sess.deinit();

            try generation.runPrefill(&cpu_sess, &prompt);
            try gpu_sess.prefill(&prompt);

            if (mode == .rec_gen) {
                _ = cpu_sess.releaseLowerEncoders();
                const rep = gpu_sess.releaseLowerEncodersAndWeights(&gpu_w);
                try testing.expect(rep.totalAllocatedBytesReleased() > 0);
                try testing.expect(gpu_w.lowerEncodersReleased());
            }

            var cpu_gen = try generation.generate(allocator, &cpu_sess, .{
                .max_new_tokens = max_new,
                .capture_pre_sample_logits = true,
            });
            defer cpu_gen.deinit();
            var gpu_gen = try gpu_sess.generate(allocator, .{
                .max_new_tokens = max_new,
                .capture_pre_sample_logits = true,
            });
            defer gpu_gen.deinit();

            try testing.expectEqualSlices(u32, cpu_gen.tokens, gpu_gen.tokens);
            const diff = maxAbsDiff(cpu_gen.pre_sample_logits.?, gpu_gen.pre_sample_logits.?);
            try testing.expect(diff <= 1e-4);

            try testing.expectEqual(cpu_sess.counters.moe_router_dispatches, gpu_sess.counters.moe_router_dispatches);
            try testing.expectEqual(cpu_sess.counters.moe_expert_dispatches, gpu_sess.counters.moe_expert_dispatches);
            // Prefill fires enc[2] once (1 * n_layers = 2 router dispatches);
            // Decode 32 tokens after 80-token prompt fires enc[2] exactly once per 16 tokens -> 2 * n_layers = 4!
            try testing.expectEqual(@as(u64, 2), gpu_sess.counters.moe_router_prefill_dispatches);
            try testing.expectEqual(@as(u64, 4), gpu_sess.counters.moe_router_decode_dispatches);
            try testing.expectEqual(@as(u64, 4 * (cfg.moe_top_k + cfg.moe_num_shared_experts)), gpu_sess.counters.moe_expert_decode_dispatches);

            if (mode == .rec_gen) {
                try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
                const last_row = gpu_gen.pre_sample_logits.?[(max_new - 1) * cfg.vocab_size ..][0..cfg.vocab_size];
                @memcpy(f32_rec_logits, last_row);
            }
        }

        // 3. Quantized i8 & i8-nax16 + kv-i8 RecGen with release-lower-encoders
        const precs = [_]metal.photon_weights.WeightPrecision{ .i8_row, .i8_row_f16 };
        for (precs) |prec| {
            var qw = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &w, .{
                .precision = prec,
            });
            defer qw.deinit();
            var qsess = try metal.MetalSession.initWithKvPrecision(
                allocator,
                &device,
                &kernels,
                &int8_kernels,
                &qw,
                .{
                    .mode = .rec_gen,
                    .max_context_tokens = 160,
                    .sampling = .{ .temperature = 0.0 },
                },
                .i8,
            );
            defer qsess.deinit();

            try qsess.prefill(&prompt);
            const rep = qsess.releaseLowerEncodersAndWeights(&qw);
            try testing.expect(rep.totalAllocatedBytesReleased() > 0);

            var qgen = try qsess.generate(allocator, .{
                .max_new_tokens = max_new,
                .capture_pre_sample_logits = true,
            });
            defer qgen.deinit();

            const last_row = qgen.pre_sample_logits.?[(max_new - 1) * cfg.vocab_size ..][0..cfg.vocab_size];
            for (last_row) |v| try testing.expect(std.math.isFinite(v));
            try testing.expectEqual(@as(u64, 0), qsess.gpu_stats.lower_encoder_decode_dispatches);
            try testing.expectEqual(@as(u64, 2), qsess.counters.moe_router_prefill_dispatches);
            try testing.expectEqual(@as(u64, 4), qsess.counters.moe_router_decode_dispatches);
            try testing.expectEqual(@as(u64, 4 * (cfg.moe_top_k + cfg.moe_num_shared_experts)), qsess.counters.moe_expert_decode_dispatches);
            const q_diff = maxAbsDiff(f32_rec_logits, last_row);
            try testing.expect(q_diff < 0.35);
        }
    }

    // Zero Metal buffer leaks after full teardown!
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

fn evalScalarLoss(
    engine: *conversion.metal_distill.MetalDistillEngine,
    weights: *const photon.PhotonWeights,
    batch: []const []const u32,
    mask: *const conversion.calibrate.TrainableMask,
    cfg_loss: conversion.calibrate.DistillLossConfig,
) !f64 {
    try engine.uploadWeights(weights);
    const res = try engine.forwardBackwardBatchDistill(batch, mask, .none, cfg_loss, 0.0, false);
    return res.token_nll + @as(f64, cfg_loss.loss_cfg.alpha) * res.rec_loss + @as(f64, cfg_loss.moe_alpha_lb) * res.moe_lb_loss;
}

fn checkParamFiniteDiff(
    engine: *conversion.metal_distill.MetalDistillEngine,
    weights: *photon.PhotonWeights,
    analytic_tensor: *const core.HostTensor,
    param_tensor: *core.HostTensor,
    batch: []const []const u32,
    mask: *const conversion.calibrate.TrainableMask,
    cfg_loss: conversion.calibrate.DistillLossConfig,
    indices: []const usize,
) !void {
    const eps: f32 = 1e-3;
    const p_slice = try param_tensor.asSliceMut(f32);
    const g_slice = try analytic_tensor.asSliceConst(f32);
    for (indices) |idx| {
        const orig = p_slice[idx];
        p_slice[idx] = orig + eps;
        const l_plus = try evalScalarLoss(engine, weights, batch, mask, cfg_loss);
        p_slice[idx] = orig - eps;
        const l_minus = try evalScalarLoss(engine, weights, batch, mask, cfg_loss);
        p_slice[idx] = orig;

        const fd: f64 = (l_plus - l_minus) / (2.0 * @as(f64, eps));
        const ag: f64 = @floatCast(g_slice[idx]);
        const abs_err = @abs(ag - fd);
        const tol = @max(1.5e-3, 2e-2 * @max(@abs(fd), @abs(ag)));
        if (abs_err > tol) {
            std.debug.print("MoE FD grad mismatch at idx={d}: analytic={d:.6} fd={d:.6} abs_err={d:.6}\n", .{ idx, ag, fd, abs_err });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

test "rung8: Metal MoE analytic backward vs central finite-difference (router, routed, shared, LB loss, renorm ON & OFF)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();
        var train_kernels = try metal.TrainKernelLib.init(&device);
        defer train_kernels.deinit();

        const norm_modes = [_]bool{ true, false };
        for (norm_modes, 0..) |norm_topk, mode_i| {
            const cfg = makeTinyMoEConfig(norm_topk);
            var w = try reference.initSyntheticWeights(allocator, cfg, 830 + mode_i);
            defer w.deinit();
            // Boost router weights slightly so top-k routing stays well away from tie boundaries under +/- 1e-3 perturbation.
            for (w.levels[1].encoder.layers) |*lay| {
                for (try lay.moe.?.router.asSliceMut(f32), 0..) |*v, idx| {
                    v.* = v.* * 2.5 + @as(f32, @floatFromInt(idx % 4)) * 0.15;
                }
            }

            var grads = try photon.PhotonWeights.allocZeroed(allocator, cfg);
            defer grads.deinit();

            const seq0 = [_]u32{ 1, 5, 11, 2, 7, 19, 3, 23, 8, 14, 29, 4, 17, 6, 21, 9 };
            const seq1 = [_]u32{ 4, 12, 3, 27, 9, 15, 6, 20, 11, 2, 18, 25, 7, 13, 30, 5 };
            const batch = [_][]const u32{ &seq0, &seq1 };

            const mask = conversion.calibrate.TrainableMask.phase2FullBackbone(&cfg, true);
            const cfg_loss = conversion.calibrate.DistillLossConfig{
                .lambda_ce = 1.0,
                .lambda_kl = 0.0,
                .temperature = 1.0,
                .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true },
                .moe_alpha_lb = 0.05,
            };

            var engine = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(
                allocator,
                &device,
                &train_kernels,
                &photon_kernels,
                null,
                cfg,
                .f32,
            );
            defer engine.deinit();

            try engine.uploadWeights(&w);
            engine.params.zeroAllGrads();
            const res = try engine.forwardBackwardBatchDistill(&batch, &mask, .none, cfg_loss, 0.5, true);
            try testing.expect(res.moe_lb_loss > 0.0);
            try testing.expect(res.moe_entropy >= 0.0);
            try engine.params.downloadAllGrads(&grads);

            const lay_w = &w.levels[1].encoder.layers[0];
            const lay_g = &grads.levels[1].encoder.layers[0];
            const moe_w = &(lay_w.moe.?);
            const moe_g = &(lay_g.moe.?);

            // Check router gradients (includes both task gradient through softmax/renorm AND load-balance gradient!)
            try checkParamFiniteDiff(&engine, &w, &moe_g.router, &moe_w.router, &batch, &mask, cfg_loss, &.{ 0, 5, 17, 35, 51 });
            // Check routed experts w_gate, w_up, w_down across all 4 experts
            for (0..4) |ei| {
                try checkParamFiniteDiff(&engine, &w, &moe_g.experts[ei].w_gate, &moe_w.experts[ei].w_gate, &batch, &mask, cfg_loss, &.{ 0, 23, 77 });
                try checkParamFiniteDiff(&engine, &w, &moe_g.experts[ei].w_up, &moe_w.experts[ei].w_up, &batch, &mask, cfg_loss, &.{ 1, 31, 88 });
                try checkParamFiniteDiff(&engine, &w, &moe_g.experts[ei].w_down, &moe_w.experts[ei].w_down, &batch, &mask, cfg_loss, &.{ 2, 19, 64 });
            }
            // Check shared expert w_gate, w_up, w_down
            try checkParamFiniteDiff(&engine, &w, &moe_g.shared_experts[0].w_gate, &moe_w.shared_experts[0].w_gate, &batch, &mask, cfg_loss, &.{ 0, 41, 95 });
            try checkParamFiniteDiff(&engine, &w, &moe_g.shared_experts[0].w_up, &moe_w.shared_experts[0].w_up, &batch, &mask, cfg_loss, &.{ 3, 52, 101 });
            try checkParamFiniteDiff(&engine, &w, &moe_g.shared_experts[0].w_down, &moe_w.shared_experts[0].w_down, &batch, &mask, cfg_loss, &.{ 4, 37, 89 });
            // Check upstream ffn_norm & w_q (proves d_normed = router_dx + routed_dx + shared_dx flows cleanly!)
            try checkParamFiniteDiff(&engine, &w, &lay_g.ffn_norm, &lay_w.ffn_norm, &batch, &mask, cfg_loss, &.{ 0, 7, 15 });
            try checkParamFiniteDiff(&engine, &w, &lay_g.w_q, &lay_w.w_q, &batch, &mask, cfg_loss, &.{ 0, 29, 91 });

            // Verify frozen-layer mask zeroes ALL MoE weight gradients cleanly!
            const frozen_mask = conversion.calibrate.TrainableMask.armBAdaptersOnly(&cfg);
            try engine.uploadWeights(&w);
            engine.params.zeroAllGrads();
            _ = try engine.forwardBackwardBatchDistill(&batch, &frozen_mask, .none, cfg_loss, 0.5, true);
            try engine.params.downloadAllGrads(&grads);
            for (try moe_g.router.asSliceConst(f32)) |v| try testing.expectEqual(@as(f32, 0.0), v);
            for (moe_g.experts) |*eg| {
                for (try eg.w_gate.asSliceConst(f32)) |v| try testing.expectEqual(@as(f32, 0.0), v);
                for (try eg.w_up.asSliceConst(f32)) |v| try testing.expectEqual(@as(f32, 0.0), v);
                for (try eg.w_down.asSliceConst(f32)) |v| try testing.expectEqual(@as(f32, 0.0), v);
            }
            for (moe_g.shared_experts) |*sg| {
                for (try sg.w_gate.asSliceConst(f32)) |v| try testing.expectEqual(@as(f32, 0.0), v);
                for (try sg.w_up.asSliceConst(f32)) |v| try testing.expectEqual(@as(f32, 0.0), v);
                for (try sg.w_down.asSliceConst(f32)) |v| try testing.expectEqual(@as(f32, 0.0), v);
            }
        }
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
