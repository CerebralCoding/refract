const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const core = refract.core;
const photon = refract.photon;
const reference = refract.reference;
const generation = refract.generation;
const metal = refract.metal;
const conversion = refract.conversion;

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

fn makeTinyMoERouterConsConfig() photon.PhotonConfig {
    return .{
        .num_levels = 2,
        .chunk_sizes = .{ 2, 2, 0, 0, 0, 0, 0, 0 },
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
        .moe_num_experts = 4,
        .moe_top_k = 2,
        .moe_num_shared_experts = 1,
        .moe_intermediate_size = 16,
        .moe_norm_topk_prob = true,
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

fn evalRouterConsLoss(
    engine: *conversion.metal_distill.MetalDistillEngine,
    weights: *const photon.PhotonWeights,
    batch: []const []const u32,
    mask: *const conversion.calibrate.TrainableMask,
    cfg_loss: conversion.calibrate.DistillLossConfig,
) !f64 {
    try engine.uploadWeights(weights);
    const res = try engine.forwardBackwardBatchDistill(batch, mask, .none, cfg_loss, 0.0, false);
    return res.token_nll +
        @as(f64, cfg_loss.loss_cfg.alpha) * res.rec_loss +
        @as(f64, cfg_loss.moe_alpha_lb) * res.moe_lb_loss +
        @as(f64, cfg_loss.moe_router_cons_weight) * res.moe_router_cons_loss;
}

fn checkRouterConsFiniteDiff(
    engine: *conversion.metal_distill.MetalDistillEngine,
    weights: *photon.PhotonWeights,
    analytic_tensor: *const core.HostTensor,
    param_tensor: *core.HostTensor,
    batch: []const []const u32,
    mask: *const conversion.calibrate.TrainableMask,
    cfg_loss: conversion.calibrate.DistillLossConfig,
    indices: []const usize,
    label: []const u8,
) !void {
    const eps: f32 = 1e-3;
    const p_slice = try param_tensor.asSliceMut(f32);
    const g_slice = try analytic_tensor.asSliceConst(f32);
    for (indices) |idx| {
        const orig = p_slice[idx];
        p_slice[idx] = orig + eps;
        const l_plus = try evalRouterConsLoss(engine, weights, batch, mask, cfg_loss);
        p_slice[idx] = orig - eps;
        const l_minus = try evalRouterConsLoss(engine, weights, batch, mask, cfg_loss);
        p_slice[idx] = orig;

        const fd: f64 = (l_plus - l_minus) / (2.0 * @as(f64, eps));
        const ag: f64 = @floatCast(g_slice[idx]);
        const abs_err = @abs(ag - fd);
        const tol = @max(1.5e-3, 2e-2 * @max(@abs(fd), @abs(ag)));
        if (abs_err > tol) {
            std.debug.print("RouterCons FD mismatch ({s}) idx={d}: analytic={d:.6} fd={d:.6} abs_err={d:.6}\n", .{
                label, idx, ag, fd, abs_err,
            });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

test "rung9: Exp 9B Coarse-MoE L_router_cons analytic backward vs central finite-difference (router, enc[L], chunker[L], dec[L], conv[L])" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    {
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();
        var train_kernels = try metal.TrainKernelLib.init(&device);
        defer train_kernels.deinit();

        const cfg = makeTinyMoERouterConsConfig();
        var w = try reference.initSyntheticWeights(allocator, cfg, 930);
        defer w.deinit();
        // Keep top-k router well away from tie boundaries under +/- 1e-3 perturbation.
        for (w.levels[1].encoder.layers) |*lay| {
            for (try lay.moe.?.router.asSliceMut(f32), 0..) |*v, idx| {
                v.* = v.* * 2.5 + @as(f32, @floatFromInt(idx % 4)) * 0.2;
            }
        }

        var grads = try photon.PhotonWeights.allocZeroed(allocator, cfg);
        defer grads.deinit();

        const seq0 = [_]u32{ 1, 5, 11, 2, 7, 19, 3, 23, 8, 14, 29, 4, 17, 6, 21, 9 };
        const seq1 = [_]u32{ 4, 12, 3, 27, 9, 15, 6, 20, 11, 2, 18, 25, 7, 13, 30, 5 };
        const batch = [_][]const u32{ &seq0, &seq1 };

        const mask = conversion.calibrate.TrainableMask.phase2FullBackbone(&cfg, true);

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

        // Part A: Full-graph FD check with stop_grad_enc = false (verifies BOTH d_r_rec and d_r_enc
        //         into W_router, enc[2] layers, chunker[2], dec[2], and conv[2]!).
        const cfg_full = conversion.calibrate.DistillLossConfig{
            .lambda_ce = 1.0,
            .lambda_kl = 0.0,
            .temperature = 1.0,
            .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true },
            .moe_alpha_lb = 0.02,
            .moe_router_cons_weight = 2.0,
            .moe_router_cons_l1_weight = 0.5,
            .moe_router_cons_beta = 0.5,
            .moe_router_cons_stop_grad_enc = false,
        };
        try engine.uploadWeights(&w);
        engine.params.zeroAllGrads();
        const res_full = try engine.forwardBackwardBatchDistill(&batch, &mask, .none, cfg_full, 0.5, true);
        try testing.expect(res_full.moe_router_cons_loss > 0.0);
        try testing.expect(res_full.moe_router_agree >= 0.0 and res_full.moe_router_agree <= 1.0);
        try engine.params.downloadAllGrads(&grads);

        // Router weights (layer 0 & layer 1)
        for (0..cfg.n_layers) |li| {
            try checkRouterConsFiniteDiff(&engine, &w, &grads.levels[1].encoder.layers[li].moe.?.router, &w.levels[1].encoder.layers[li].moe.?.router, &batch, &mask, cfg_full, &.{ 0, 7, 21, 45 }, "enc2.router");
        }
        // enc[2] attention & norm (receives d_r_rec & d_r_enc backprop!)
        try checkRouterConsFiniteDiff(&engine, &w, &grads.levels[1].encoder.layers[0].w_q, &w.levels[1].encoder.layers[0].w_q, &batch, &mask, cfg_full, &.{ 0, 19, 63 }, "enc2.w_q");
        try checkRouterConsFiniteDiff(&engine, &w, &grads.levels[1].encoder.layers[0].ffn_norm, &w.levels[1].encoder.layers[0].ffn_norm, &batch, &mask, cfg_full, &.{ 0, 5, 11 }, "enc2.ffn_norm");
        // chunker[2] (receives d_rec_agg through X_rec!)
        try checkRouterConsFiniteDiff(&engine, &w, &grads.levels[1].chunker.rmsnorm_linear.proj_weight, &w.levels[1].chunker.rmsnorm_linear.proj_weight, &batch, &mask, cfg_full, &.{ 0, 13, 47 }, "chunker2.proj");
        // dec[2] & conv[2] (lower reconstruction path generating X_rec!)
        try checkRouterConsFiniteDiff(&engine, &w, &grads.levels[1].decoder.layers[0].w_q, &w.levels[1].decoder.layers[0].w_q, &batch, &mask, cfg_full, &.{ 0, 17, 55 }, "dec2.w_q");
        try checkRouterConsFiniteDiff(&engine, &w, &grads.levels[1].decoder.layers[1].w_down, &w.levels[1].decoder.layers[1].w_down, &batch, &mask, cfg_full, &.{ 0, 29, 71 }, "dec2.w_down");
        try checkRouterConsFiniteDiff(&engine, &w, &grads.levels[1].converter.weight, &w.levels[1].converter.weight, &batch, &mask, cfg_full, &.{ 0, 23, 61 }, "conv2.weight");

        // Part B: Asymmetric stop_grad_enc = true (default training mode!):
        //         r_enc is independent of dec[2] & conv[2], so full FD on dec[2] & conv[2]
        //         must STILL match analytic backward exactly!
        const cfg_sg = conversion.calibrate.DistillLossConfig{
            .lambda_ce = 1.0,
            .lambda_kl = 0.0,
            .temperature = 1.0,
            .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true },
            .moe_alpha_lb = 0.02,
            .moe_router_cons_weight = 2.0,
            .moe_router_cons_l1_weight = 0.5,
            .moe_router_cons_beta = 0.5,
            .moe_router_cons_stop_grad_enc = true,
        };
        try engine.uploadWeights(&w);
        engine.params.zeroAllGrads();
        _ = try engine.forwardBackwardBatchDistill(&batch, &mask, .none, cfg_sg, 0.5, true);
        try engine.params.downloadAllGrads(&grads);

        try checkRouterConsFiniteDiff(&engine, &w, &grads.levels[1].decoder.layers[0].w_q, &w.levels[1].decoder.layers[0].w_q, &batch, &mask, cfg_sg, &.{ 0, 17, 55 }, "sg.dec2.w_q");
        try checkRouterConsFiniteDiff(&engine, &w, &grads.levels[1].decoder.layers[1].w_down, &w.levels[1].decoder.layers[1].w_down, &batch, &mask, cfg_sg, &.{ 0, 29, 71 }, "sg.dec2.w_down");
        try checkRouterConsFiniteDiff(&engine, &w, &grads.levels[1].converter.weight, &w.levels[1].converter.weight, &batch, &mask, cfg_sg, &.{ 0, 23, 61 }, "sg.conv2.weight");
        // Verify W_router still receives non-zero gradient under stop_grad_enc = true (via r_rec path!)
        var router_grad_norm: f64 = 0.0;
        for (try grads.levels[1].encoder.layers[0].moe.?.router.asSliceConst(f32)) |v| router_grad_norm += @as(f64, @floatCast(v)) * @as(f64, @floatCast(v));
        try testing.expect(router_grad_norm > 1e-8);
    }

    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}
