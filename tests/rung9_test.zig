const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const core = refract.core;
const photon = refract.photon;
const reference = refract.reference;
const generation = refract.generation;
const metal = refract.metal;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn makeTinyHaloRecallConfig() photon.PhotonConfig {
    return .{
        .num_levels = 2,
        .chunk_sizes = .{ 2, 2, 0, 0, 0, 0, 0, 0 }, // meta_stride = 4 -> H = 4 causal warm-up halo
        .prefix_lens = .{ 2, 2, 0, 0, 0, 0, 0, 0 },
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_layers = 2,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 8,
        .local_swa_window = 8,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 8,
        .lightning_indexer_heads = 2,
    };
}

test "rung9: Exp 9A causal warm-up halo strict causality & CPU-vs-Metal parity (HierGen & RecGen)" {
    const allocator = testing.allocator;
    const cfg = makeTinyHaloRecallConfig();
    var w = try reference.initSyntheticWeights(allocator, cfg, 901);
    defer w.deinit();

    // 1. Strict causality test on materializeContiguousRecallBlocksWithHalo:
    //    meta_stride = 4, max_elig = 4 blocks (tokens 0..15).
    const meta_size: usize = 4;
    const max_elig: usize = 4;
    const n_toks = max_elig * meta_size;
    const d = cfg.d_model;
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const layer_stride = max_elig * meta_size * kv_dim;
    const r_1 = cfg.prefix_lens[0];

    const embs_base = try allocator.alloc(f32, n_toks * d);
    defer allocator.free(embs_base);
    for (embs_base, 0..) |*v, idx| {
        v.* = @sin(@as(f32, @floatFromInt(idx + 1)) * 0.37) * 0.5;
    }

    const k_base = try allocator.alloc(f32, cfg.n_layers * layer_stride);
    defer allocator.free(k_base);
    const v_base = try allocator.alloc(f32, cfg.n_layers * layer_stride);
    defer allocator.free(v_base);
    try photon.ops.materializeContiguousRecallBlocksWithHalo(
        allocator,
        &cfg,
        &w.levels[0].decoder,
        embs_base,
        max_elig,
        meta_size,
        r_1,
        k_base,
        v_base,
        layer_stride,
    );

    // Perturb ONLY block 1 (tokens 4..7):
    // - Block 0 (tokens 0..3) MUST be bitwise identical (strict causality: no future leak!).
    // - Block 1 (tokens 4..7) MUST change (direct token perturbation).
    // - Block 2 (tokens 8..11) MUST change (causal warm-up halo reads block 1!).
    // - Block 3 (tokens 12..15) MUST be bitwise identical (its halo is block 2 only, NOT block 1!).
    const embs_p1 = try allocator.dupe(f32, embs_base);
    defer allocator.free(embs_p1);
    for (4 * d..8 * d) |idx| embs_p1[idx] += 0.75;

    const k_p1 = try allocator.alloc(f32, cfg.n_layers * layer_stride);
    defer allocator.free(k_p1);
    const v_p1 = try allocator.alloc(f32, cfg.n_layers * layer_stride);
    defer allocator.free(v_p1);
    try photon.ops.materializeContiguousRecallBlocksWithHalo(
        allocator,
        &cfg,
        &w.levels[0].decoder,
        embs_p1,
        max_elig,
        meta_size,
        r_1,
        k_p1,
        v_p1,
        layer_stride,
    );

    const blk_elems = meta_size * kv_dim;
    const last_li = cfg.n_layers - 1;
    const base_last = last_li * layer_stride;

    // Block 0 unchanged (strict causality: future block 1 never leaks backward)
    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(k_base[base_last .. base_last + blk_elems], k_p1[base_last .. base_last + blk_elems]));
    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(v_base[base_last .. base_last + blk_elems], v_p1[base_last .. base_last + blk_elems]));
    // Block 1 changed
    try testing.expect(maxAbsDiff(k_base[base_last + blk_elems .. base_last + 2 * blk_elems], k_p1[base_last + blk_elems .. base_last + 2 * blk_elems]) > 1e-3);
    // Block 2 changed in deeper layer because its causal warm-up halo includes block 1!
    try testing.expect(maxAbsDiff(k_base[base_last + 2 * blk_elems .. base_last + 3 * blk_elems], k_p1[base_last + 2 * blk_elems .. base_last + 3 * blk_elems]) > 1e-4);
    // Block 3 unchanged (strictly bounded 1-block halo: only reads block 2)
    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(k_base[base_last + 3 * blk_elems .. base_last + 4 * blk_elems], k_p1[base_last + 3 * blk_elems .. base_last + 4 * blk_elems]));
    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(v_base[base_last + 3 * blk_elems .. base_last + 4 * blk_elems], v_p1[base_last + 3 * blk_elems .. base_last + 4 * blk_elems]));

    // 2. CPU vs Metal full-sequence & cached HierGen/RecGen parity with H=meta_size halo
    //    (covers BOTH m==0 and m>0 recalled blocks in prefill AND decode!).
    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();
        var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &w, .{});
        defer gpu_w.deinit();

        const prompt = [_]u32{
            1, 5,  9,  13, 2,  6,  10, 14, 3, 7,  11, 15, 4, 8,  12, 16,
            5, 9,  13, 17, 6,  10, 14, 18, 7, 11, 15, 19, 8, 12, 16, 20,
            9, 13, 17, 21, 10, 14,
        }; // 38 tokens -> 9 full metas + 2 open tokens, activates recall in prefill & decode!

        // Forward trace parity (CPU photon.forward vs Metal runForwardTrace)
        var cpu_trace = try photon.forward.forward(allocator, &w, &prompt, .{});
        defer cpu_trace.deinit();
        var gpu_trace = try metal.photon_runtime.forwardTraceMetalWithOptions(allocator, &device, &kernels, &gpu_w, &prompt, null, .{});
        defer gpu_trace.deinit();
        const trace_diff = maxAbsDiff(try cpu_trace.logits.asSliceConst(f32), gpu_trace.logits);
        try testing.expect(trace_diff <= 1e-4);

        const modes = [_]generation.GenerationMode{ .hier_gen, .rec_gen };
        for (modes) |mode| {
            var cpu_sess = try generation.GenerationSession.init(allocator, &w, .{
                .mode = mode,
                .max_context_tokens = 96,
                .sampling = .{ .temperature = 0.0 },
                .retain_encoder_for_multiturn = (mode == .rec_gen),
            });
            defer cpu_sess.deinit();

            var gpu_sess = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
                .mode = mode,
                .max_context_tokens = 96,
                .sampling = .{ .temperature = 0.0 },
                .retain_encoder_for_multiturn = (mode == .rec_gen),
            });
            defer gpu_sess.deinit();

            try generation.runPrefill(&cpu_sess, &prompt);
            try gpu_sess.prefill(&prompt);
            if (mode == .rec_gen) {
                _ = cpu_sess.releaseLowerEncoders();
                _ = gpu_sess.releaseLowerEncoders();
            }

            var cpu_gen = try generation.generate(allocator, &cpu_sess, .{ .max_new_tokens = 12, .capture_pre_sample_logits = true });
            defer cpu_gen.deinit();
            var gpu_gen = try gpu_sess.generate(allocator, .{ .max_new_tokens = 12, .capture_pre_sample_logits = true });
            defer gpu_gen.deinit();

            try testing.expectEqualSlices(u32, cpu_gen.tokens, gpu_gen.tokens);
            const gen_diff = maxAbsDiff(cpu_gen.pre_sample_logits.?, gpu_gen.pre_sample_logits.?);
            try testing.expect(gen_diff <= 1e-4);
            try testing.expect(gpu_sess.counters.recall_materializations >= 3);
            try testing.expectEqual(cpu_sess.counters.recall_materializations, gpu_sess.counters.recall_materializations);
            if (mode == .rec_gen) {
                try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
            }
        }
    }
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
