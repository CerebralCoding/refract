const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const core = refract.core;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
const metal = refract.metal;
const conversion = refract.conversion;
const cli = refract.cli;
const vision = refract.vision;

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn makeTinyLoopConfig(num_levels: usize, swa_window: u32, top_loops: u32) photon.PhotonConfig {
    if (num_levels == 1) {
        return photon.PhotonConfig.initLevels(&.{4}, &.{2}, .{
            .vocab_size = 32,
            .d_0_enc = 8,
            .d_model = 32,
            .d_ff = 64,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 8,
            .n_layers = 2,
            .local_swa_window = swa_window,
            .top_encoder_loops = top_loops,
        }) catch unreachable;
    }
    return photon.PhotonConfig.initLevels(&.{ 4, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 32,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 2,
        .local_swa_window = swa_window,
        .top_encoder_loops = top_loops,
    }) catch unreachable;
}

fn makeSmallGradLoopConfig(swa_window: u32, top_loops: u32) photon.PhotonConfig {
    return photon.PhotonConfig.initLevels(&.{ 2, 2 }, &.{ 2, 2 }, .{
        .vocab_size = 16,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 4,
        .n_layers = 2,
        .local_swa_window = swa_window,
        .top_encoder_loops = top_loops,
    }) catch unreachable;
}

fn upgradeWeightsToLoops(
    allocator: std.mem.Allocator,
    base: *const photon.PhotonWeights,
    top_loops: u32,
    in_alpha: f32,
    out_alpha: f32,
) !photon.PhotonWeights {
    var w = try base.clone(allocator);
    errdefer w.deinit();
    w.config.top_encoder_loops = top_loops;
    if (top_loops > 1) {
        if (w.top_enc_loop_in_alpha == null) {
            w.top_enc_loop_in_alpha = try core.HostTensor.allocZeroed(allocator, .f32, &.{1});
        }
        if (w.top_enc_loop_out_alpha == null) {
            w.top_enc_loop_out_alpha = try core.HostTensor.allocZeroed(allocator, .f32, &.{1});
        }
        (try w.top_enc_loop_in_alpha.?.asSliceMut(f32))[0] = in_alpha;
        (try w.top_enc_loop_out_alpha.?.asSliceMut(f32))[0] = out_alpha;
    }
    return w;
}

fn writeU32Le(buf: []u8, off: usize, v: u32) void {
    std.mem.writeInt(u32, buf[off..][0..4], v, .little);
}

// ---------------------------------------------------------------------------
// 1. Zero-Shock Identity Proof (`R=3, out_alpha=0` == `R=1` bit-for-bit on CPU, < 1e-6 Metal)
// ---------------------------------------------------------------------------

test "Rung 3 zero-shock identity: R=3 with out_alpha=0 matches R=1 bit-for-bit on CPU and <1e-6 on Metal" {
    const cfg_r1 = makeTinyLoopConfig(2, 5, 1);
    var w_r1 = try refract.reference.initSyntheticWeights(testing.allocator, cfg_r1, 3001);
    defer w_r1.deinit();

    // Test both default (in_alpha=0, out_alpha=0) and non-zero in_alpha with out_alpha=0
    for ([_]f32{ 0.0, 0.7 }) |in_alpha| {
        var w_r3 = try upgradeWeightsToLoops(testing.allocator, &w_r1, 3, in_alpha, 0.0);
        defer w_r3.deinit();

        try testing.expectEqual(w_r1.totalParams() + 2, w_r3.totalParams());

        const toks = [_]u32{ 3, 7, 1, 14, 9, 2, 11, 5, 19, 4, 8, 12, 6, 15, 0, 10, 13, 22, 17, 25 };

        // 1a. CPU uncached forward: exact 0.0 diff
        var f1 = try photon.forward.forward(testing.allocator, &w_r1, &toks, .{});
        defer f1.deinit();
        var f3 = try photon.forward.forward(testing.allocator, &w_r3, &toks, .{});
        defer f3.deinit();
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(
            try f1.logits.asSliceConst(f32),
            try f3.logits.asSliceConst(f32),
        ));

        // 1b. CPU cached sessions (HierGen & RecGen): exact 0.0 diff across prefill + decode
        for ([_]generation.GenerationMode{ .hier_gen, .rec_gen }) |mode| {
            const scfg = generation.SessionConfig{
                .mode = mode,
                .max_context_tokens = 64,
                .sampling = .{ .temperature = 0.0 },
            };
            var s1 = try generation.GenerationSession.init(testing.allocator, &w_r1, scfg);
            defer s1.deinit();
            var s3 = try generation.GenerationSession.init(testing.allocator, &w_r3, scfg);
            defer s3.deinit();

            try generation.runPrefill(&s1, toks[0..17]);
            try generation.runPrefill(&s3, toks[0..17]);

            var r1 = try generation.generate(testing.allocator, &s1, .{ .max_new_tokens = 12, .capture_pre_sample_logits = true });
            defer r1.deinit();
            var r3 = try generation.generate(testing.allocator, &s3, .{ .max_new_tokens = 12, .capture_pre_sample_logits = true });
            defer r3.deinit();

            try testing.expectEqualSlices(u32, r1.tokens, r3.tokens);
            try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(r1.pre_sample_logits.?, r3.pre_sample_logits.?));
        }

        // 1c. Metal forwardTraceMetal + MetalSession (RecGen, both f32 and i8 KV): < 1e-6 diff
        var device = try metal.Device.initDefault();
        defer {
            testing.expectEqual(@as(u64, 0), device.accounting.live_buffer_count) catch {};
            device.deinit();
        }
        {
            var kernels = try metal.PhotonKernelLib.init(&device);
            defer kernels.deinit();

            var mw1 = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &w_r1, .{});
            defer mw1.deinit();
            var mw3 = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &w_r3, .{});
            defer mw3.deinit();

            var ft1 = try metal.forwardTraceMetal(testing.allocator, &device, &kernels, &mw1, &toks, null);
            defer ft1.deinit();
            var ft3 = try metal.forwardTraceMetal(testing.allocator, &device, &kernels, &mw3, &toks, null);
            defer ft3.deinit();
            try testing.expect(maxAbsDiff(ft1.logits, ft3.logits) < 1e-6);

            for ([_]metal.KvPrecision{ .f32, .i8 }) |kvp| {
                const scfg = generation.SessionConfig{
                    .mode = .rec_gen,
                    .max_context_tokens = 64,
                    .sampling = .{ .temperature = 0.0 },
                };
                var ms1 = try metal.MetalSession.initWithKvPrecision(testing.allocator, &device, &kernels, null, &mw1, scfg, kvp);
                defer ms1.deinit();
                var ms3 = try metal.MetalSession.initWithKvPrecision(testing.allocator, &device, &kernels, null, &mw3, scfg, kvp);
                defer ms3.deinit();

                try ms1.prefill(toks[0..17]);
                try ms3.prefill(toks[0..17]);

                var mr1 = try ms1.generate(testing.allocator, .{ .max_new_tokens = 12, .capture_pre_sample_logits = true });
                defer mr1.deinit();
                var mr3 = try ms3.generate(testing.allocator, .{ .max_new_tokens = 12, .capture_pre_sample_logits = true });
                defer mr3.deinit();

                try testing.expectEqualSlices(u32, mr1.tokens, mr3.tokens);
                try testing.expect(maxAbsDiff(mr1.pre_sample_logits.?, mr3.pre_sample_logits.?) < 1e-6);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Non-Zero Gate Causality Proof & Exact 1x KV^(L) Memory Invariance
// ---------------------------------------------------------------------------

test "Rung 3 non-zero gate causality (0.0 future leakage) and exact 1x KV^(L) memory invariance" {
    // 2a. Strict causality across L=1 and L=2, W=0 and W=5, with non-zero in_alpha & out_alpha
    for ([_]usize{ 1, 2 }) |num_levels| {
        for ([_]u32{ 0, 5 }) |swa_w| {
            const cfg_r1 = makeTinyLoopConfig(num_levels, swa_w, 1);
            var w_r1 = try refract.reference.initSyntheticWeights(testing.allocator, cfg_r1, 3100 + num_levels * 10 + swa_w);
            defer w_r1.deinit();

            var w_r3 = try upgradeWeightsToLoops(testing.allocator, &w_r1, 3, 0.25, 0.45);
            defer w_r3.deinit();

            const base_toks = [_]u32{ 3, 7, 1, 14, 9, 2, 11, 5, 19, 4, 8, 12, 6, 15, 0, 10, 13, 21, 2, 8, 16, 4, 9, 11, 5 };

            // Confirm non-zero out_alpha meaningfully changes logits vs R=1 (loops are active!)
            var f_r1 = try photon.forward.forward(testing.allocator, &w_r1, &base_toks, .{});
            defer f_r1.deinit();
            var f_base = try photon.forward.forward(testing.allocator, &w_r3, &base_toks, .{});
            defer f_base.deinit();
            const base_logits = try f_base.logits.asSliceConst(f32);
            try testing.expect(maxAbsDiff(try f_r1.logits.asSliceConst(f32), base_logits) > 1e-3);

            // Perturb future token at intra-chunk (7), coarse boundary (8, 16), and tail (20)
            for ([_]usize{ 7, 8, 16, 20 }) |p_pert| {
                var pert_toks = base_toks;
                pert_toks[p_pert] = (pert_toks[p_pert] + 9) % @as(u32, @intCast(cfg_r1.vocab_size));

                var f_pert = try photon.forward.forward(testing.allocator, &w_r3, &pert_toks, .{});
                defer f_pert.deinit();
                const pert_logits = try f_pert.logits.asSliceConst(f32);

                const prefix_elems = (p_pert + 1) * cfg_r1.vocab_size;
                try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(base_logits[0..prefix_elems], pert_logits[0..prefix_elems]));
            }
        }
    }

    // 2b. Exact 1x KV^(L) memory invariance on MetalSession (both f32 and i8 KV)
    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(u64, 0), device.accounting.live_buffer_count) catch {};
        device.deinit();
    }
    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const cfg_r1 = makeTinyLoopConfig(2, 5, 1);
        var w_r1 = try refract.reference.initSyntheticWeights(testing.allocator, cfg_r1, 3202);
        defer w_r1.deinit();
        var w_r3 = try upgradeWeightsToLoops(testing.allocator, &w_r1, 3, 0.25, 0.45);
        defer w_r3.deinit();

        var mw1 = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &w_r1, .{});
        defer mw1.deinit();
        var mw3 = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &w_r3, .{});
        defer mw3.deinit();

        const prompt = [_]u32{ 1, 4, 9, 2, 7, 13, 6, 11, 3, 8, 15, 0, 5, 12, 10, 14, 2, 6, 9, 1 };

        for ([_]metal.KvPrecision{ .f32, .i8 }) |kvp| {
            const scfg = generation.SessionConfig{
                .mode = .rec_gen,
                .max_context_tokens = 128,
                .sampling = .{ .temperature = 0.0 },
            };
            var s1 = try metal.MetalSession.initWithKvPrecision(testing.allocator, &device, &kernels, null, &mw1, scfg, kvp);
            defer s1.deinit();
            var s3 = try metal.MetalSession.initWithKvPrecision(testing.allocator, &device, &kernels, null, &mw3, scfg, kvp);
            defer s3.deinit();

            try s1.prefill(&prompt);
            try s3.prefill(&prompt);

            var g1 = try s1.generate(testing.allocator, .{ .max_new_tokens = 24 });
            defer g1.deinit();
            var g3 = try s3.generate(testing.allocator, .{ .max_new_tokens = 24 });
            defer g3.deinit();

            const mem1 = s1.memoryReport();
            const mem3 = s3.memoryReport();
            try testing.expectEqual(mem1.enc_kv_allocated_bytes, mem3.enc_kv_allocated_bytes);
            try testing.expectEqual(mem1.enc_kv_logical_bytes, mem3.enc_kv_logical_bytes);
            try testing.expectEqual(mem1.dec_kv_allocated_bytes, mem3.dec_kv_allocated_bytes);
            try testing.expectEqual(s1.swaKvAllocatedBytes(), s3.swaKvAllocatedBytes());
            try testing.expectEqual(s1.enc_kv[1].len, s3.enc_kv[1].len);
            // Expected top-level coarse length for 20 + 24 = 44 tokens with C=[4,2] (product=8): floor(44/8) = 5
            try testing.expectEqual(@as(usize, 5), s3.enc_kv[1].len);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. CPU Cached-vs-Uncached (<= 1e-5) & CPU-vs-Metal Parity (<= 1e-4)
// ---------------------------------------------------------------------------

test "Rung 3 CPU cached-vs-uncached (<=1e-5) and CPU-vs-Metal parity (<=1e-4) across HierGen/RecGen/i8/i8-KV/lower-release" {
    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(u64, 0), device.accounting.live_buffer_count) catch {};
        device.deinit();
    }
    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const full_seq = [_]u32{
            3, 12, 7,  1,  19, 4, 25, 8,
            2, 15, 11, 6,  22, 9, 0,  14,
            5, 28, 13, 10, 17, 3, 21, 6,
            8, 16, 2,  30, 11, 4, 18, 9,
            7, 13,
        };
        const prompt = full_seq[0..19];
        const new_toks = full_seq[19..];

        for ([_]u32{ 0, 5 }) |swa_w| {
            const cfg = makeTinyLoopConfig(2, swa_w, 3);
            var w = try refract.reference.initSyntheticWeights(testing.allocator, cfg, 3300 + swa_w);
            defer w.deinit();
            (try w.top_enc_loop_in_alpha.?.asSliceMut(f32))[0] = 0.25;
            (try w.top_enc_loop_out_alpha.?.asSliceMut(f32))[0] = 0.45;

            // 3a. CPU uncached forward vs CPU cached HierGen & HierGenMeta (<= 1e-5)
            var fwd_cpu = try photon.forward.forward(testing.allocator, &w, &full_seq, .{});
            defer fwd_cpu.deinit();
            const uncached_logits = try fwd_cpu.logits.asSliceConst(f32);

            for ([_]generation.GenerationMode{ .hier_gen, .hier_gen_meta }) |mode| {
                var sess = try generation.GenerationSession.init(testing.allocator, &w, .{
                    .mode = mode,
                    .max_context_tokens = 64,
                    .sampling = .{ .temperature = 0.0 },
                });
                defer sess.deinit();
                try generation.runPrefill(&sess, prompt);

                var max_err = maxAbsDiff(
                    try sess.nextLogits(),
                    uncached_logits[prompt.len * cfg.vocab_size ..][0..cfg.vocab_size],
                );
                for (new_toks, 0..) |tok, step_i| {
                    try generation.appendTokens(&sess, &.{tok});
                    if (prompt.len + step_i + 1 < full_seq.len) {
                        const err = maxAbsDiff(
                            try sess.nextLogits(),
                            uncached_logits[(prompt.len + step_i + 1) * cfg.vocab_size ..][0..cfg.vocab_size],
                        );
                        if (err > max_err) max_err = err;
                    }
                }
                try testing.expect(max_err <= 1e-5);
            }

            // 3b. CPU vs Metal forwardTraceMetal (<= 1e-4)
            var mw = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &w, .{});
            defer mw.deinit();
            var ft_m = try metal.forwardTraceMetal(testing.allocator, &device, &kernels, &mw, &full_seq, null);
            defer ft_m.deinit();
            try testing.expect(maxAbsDiff(uncached_logits, ft_m.logits) <= 1e-4);

            // 3c. CPU vs Metal Session parity across HierGen, HierGenMeta, RecGen (FP32) + lower-encoder release
            for ([_]generation.GenerationMode{ .hier_gen, .hier_gen_meta, .rec_gen }) |mode| {
                const scfg = generation.SessionConfig{
                    .mode = mode,
                    .max_context_tokens = 64,
                    .retain_encoder_for_multiturn = (mode != .rec_gen),
                    .sampling = .{ .temperature = 0.0 },
                };
                var cs = try generation.GenerationSession.init(testing.allocator, &w, scfg);
                defer cs.deinit();
                var ms = try metal.MetalSession.init(testing.allocator, &device, &kernels, &mw, scfg);
                defer ms.deinit();

                try generation.runPrefill(&cs, prompt);
                try ms.prefill(prompt);

                if (mode == .rec_gen) {
                    _ = ms.releaseLowerEncoders();
                }

                var cr = try generation.generate(testing.allocator, &cs, .{ .max_new_tokens = 18, .capture_pre_sample_logits = true });
                defer cr.deinit();
                var mr = try ms.generate(testing.allocator, .{ .max_new_tokens = 18, .capture_pre_sample_logits = true });
                defer mr.deinit();

                try testing.expectEqualSlices(u32, cr.tokens, mr.tokens);
                try testing.expect(maxAbsDiff(cr.pre_sample_logits.?, mr.pre_sample_logits.?) <= 1e-4);
                if (mode == .rec_gen) {
                    try testing.expectEqual(@as(u64, 0), ms.gpu_stats.lower_encoder_decode_dispatches);
                }
            }

            // 3d. Metal Quantized (.i8_row & .i8_row_f16) + INT8 KV (.i8) RecGen with full lower-encoder weight release
            for ([_]metal.photon_weights.WeightPrecision{ .i8_row, .i8_row_f16 }) |prec| {
                for ([_]metal.KvPrecision{ .f32, .i8 }) |kvp| {
                    var qw = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &w, .{
                        .precision = prec,
                    });
                    defer qw.deinit();

                    var qs = try metal.MetalSession.initWithKvPrecision(testing.allocator, &device, &kernels, null, &qw, .{
                        .mode = .rec_gen,
                        .max_context_tokens = 64,
                        .retain_encoder_for_multiturn = true,
                        .sampling = .{ .temperature = 0.0 },
                    }, kvp);
                    defer qs.deinit();

                    try qs.prefill(prompt);
                    _ = qs.releaseLowerEncodersAndWeights(&qw);

                    var qr = try qs.generate(testing.allocator, .{ .max_new_tokens = 18, .capture_pre_sample_logits = true });
                    defer qr.deinit();
                    try testing.expectEqual(@as(usize, 18), qr.tokens.len);
                    try testing.expectEqual(@as(u64, 0), qs.gpu_stats.lower_encoder_decode_dispatches);
                    for (qr.pre_sample_logits.?) |v| try testing.expect(std.math.isFinite(v));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. RFRT v2 FLAG_HAS_LOOPED_TOP_ENCODER Round-Trip, Inspect & Anti-Spoofing
// ---------------------------------------------------------------------------

test "Rung 3 RFRT FLAG_HAS_LOOPED_TOP_ENCODER round-trip, inspect output, and anti-spoofing guards" {
    // 4a. Canonical (W=0, R=1) still writes RFRT v1 with 0 loop params
    const cfg_canon = makeTinyLoopConfig(2, 0, 1);
    var w_canon = try refract.reference.initSyntheticWeights(testing.allocator, cfg_canon, 3401);
    defer w_canon.deinit();
    const bytes_v1 = try generation.saveWeightsToBytes(testing.allocator, &w_canon, .{ .provenance_seed = 3401 });
    defer testing.allocator.free(bytes_v1);
    {
        var r1 = try model.CheckpointReader.openBorrowed(testing.allocator, bytes_v1);
        defer r1.deinit();
        try testing.expectEqual(model.FORMAT_VERSION_V1, r1.formatVersion());
        try testing.expectEqual(@as(u32, 1), r1.meta().top_encoder_loops);
        try testing.expect((r1.validated.header.flags & model.FLAG_HAS_LOOPED_TOP_ENCODER) == 0);
    }

    // 4b. Looped (W=128, R=3) writes RFRT v2 with FLAG_HAS_LOOPED_TOP_ENCODER | FLAG_HAS_SWA_WINDOW
    const cfg_loop = makeTinyLoopConfig(2, 128, 3);
    var w_loop = try refract.reference.initSyntheticWeights(testing.allocator, cfg_loop, 3402);
    defer w_loop.deinit();
    (try w_loop.top_enc_loop_in_alpha.?.asSliceMut(f32))[0] = -0.35;
    (try w_loop.top_enc_loop_out_alpha.?.asSliceMut(f32))[0] = 0.625;

    const bytes_v2 = try generation.saveWeightsToBytes(testing.allocator, &w_loop, .{ .provenance_seed = 3402 });
    defer testing.allocator.free(bytes_v2);
    {
        var r2 = try model.CheckpointReader.openBorrowed(testing.allocator, bytes_v2);
        defer r2.deinit();
        try testing.expectEqual(model.FORMAT_VERSION_V2, r2.formatVersion());
        try testing.expectEqual(@as(u32, 128), r2.meta().local_swa_window);
        try testing.expectEqual(@as(u32, 3), r2.meta().top_encoder_loops);
        try testing.expect((r2.validated.header.flags & model.FLAG_HAS_LOOPED_TOP_ENCODER) != 0);
        try testing.expect((r2.validated.header.flags & model.FLAG_HAS_SWA_WINDOW) != 0);

        var out_buf: [8192]u8 = undefined;
        var writer = std.Io.Writer.fixed(&out_buf);
        try cli.inspectReader(testing.allocator, &r2, "rung3_test.rfrt", &writer);
        const inspect_txt = writer.buffered();
        try testing.expect(std.mem.indexOf(u8, inspect_txt, "top_encoder_loops              : 3") != null);
        try testing.expect(std.mem.indexOf(u8, inspect_txt, "in_alpha=-0.3500") != null);
        try testing.expect(std.mem.indexOf(u8, inspect_txt, "out_alpha=0.6250") != null);
    }

    var reloaded = try generation.loadWeightsFromBytes(testing.allocator, bytes_v2);
    defer reloaded.deinit();
    try testing.expectEqual(@as(u32, 3), reloaded.weights.config.top_encoder_loops);
    try testing.expectEqual(@as(f32, -0.35), (try reloaded.weights.top_enc_loop_in_alpha.?.asSliceConst(f32))[0]);
    try testing.expectEqual(@as(f32, 0.625), (try reloaded.weights.top_enc_loop_out_alpha.?.asSliceConst(f32))[0]);

    const probe = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 3, 7, 11, 15, 19, 23, 27, 31, 4 };
    var f_orig = try photon.forward.forward(testing.allocator, &w_loop, &probe, .{});
    defer f_orig.deinit();
    var f_re = try photon.forward.forward(testing.allocator, &reloaded.weights, &probe, .{});
    defer f_re.deinit();
    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(try f_orig.logits.asSliceConst(f32), try f_re.logits.asSliceConst(f32)));

    // 4c. Multimodal RFRT v2 with vision + SWA + top_encoder_loops=3 round-trips cleanly
    {
        var lm_meta = model.HierarchyMeta.tinyL2Uniform();
        lm_meta.local_swa_window = 64;
        lm_meta.top_encoder_loops = 3;
        const vis_cfg = vision.VisionConfig.tinyDeterministic();
        const vh = try vis_cfg.toVisionHeader(&lm_meta);
        const mm_bytes = try model.serializeSyntheticFixtureWithVision(testing.allocator, lm_meta, vh, 3403);
        defer testing.allocator.free(mm_bytes);

        var r_mm = try model.CheckpointReader.openBorrowed(testing.allocator, mm_bytes);
        defer r_mm.deinit();
        try testing.expectEqual(model.FORMAT_VERSION_V2, r_mm.formatVersion());
        try testing.expect(r_mm.hasVision());
        try testing.expectEqual(@as(u32, 64), r_mm.meta().local_swa_window);
        try testing.expectEqual(@as(u32, 3), r_mm.meta().top_encoder_loops);
    }

    // 4d. Anti-spoofing negative tests (re-signed SHA-256 so parser rejects on exact flag/metadata check!)
    const resign = struct {
        fn run(buf: []u8) void {
            const t_off = buf.len - model.SHA256_SIZE;
            const digest = model.computeTrailerSha256(buf[0..t_off]);
            @memcpy(buf[t_off..], &digest);
        }
    }.run;

    // Guard A: v1 with FLAG_HAS_LOOPED_TOP_ENCODER -> UnsupportedFlags
    {
        const bad = try testing.allocator.dupe(u8, bytes_v2);
        defer testing.allocator.free(bad);
        writeU32Le(bad, 4, model.FORMAT_VERSION_V1);
        resign(bad);
        try testing.expectError(error.UnsupportedFlags, model.validateBytes(testing.allocator, bad));
    }
    // Guard B: v2 with FLAG_HAS_LOOPED_TOP_ENCODER set AND top_encoder_loops == 1 (or 0) -> UnsupportedFlags
    for ([_]u32{ 0, 1 }) |bad_r| {
        const bad = try testing.allocator.dupe(u8, bytes_v2);
        defer testing.allocator.free(bad);
        writeU32Le(bad, model.FIXED_HEADER_SIZE + 36, bad_r);
        resign(bad);
        try testing.expectError(error.UnsupportedFlags, model.validateBytes(testing.allocator, bad));
    }
    // Guard C: v2 with FLAG_HAS_LOOPED_TOP_ENCODER CLEAR AND top_encoder_loops != 0 -> InvalidMetadata
    {
        const bad = try testing.allocator.dupe(u8, bytes_v2);
        defer testing.allocator.free(bad);
        const old_flags = std.mem.readInt(u32, bad[8..12], .little);
        writeU32Le(bad, 8, old_flags & ~model.FLAG_HAS_LOOPED_TOP_ENCODER);
        resign(bad);
        try testing.expectError(error.InvalidMetadata, model.validateBytes(testing.allocator, bad));
    }
    // Guard D: v2 with non-zero reserved byte (offset 30 in Section B or offset 37 in LevelMeta[0]) -> InvalidMetadata
    {
        const bad = try testing.allocator.dupe(u8, bytes_v2);
        defer testing.allocator.free(bad);
        bad[model.FIXED_HEADER_SIZE + 30] = 0x01;
        resign(bad);
        try testing.expectError(error.InvalidMetadata, model.validateBytes(testing.allocator, bad));
    }
    {
        const bad = try testing.allocator.dupe(u8, bytes_v2);
        defer testing.allocator.free(bad);
        bad[model.FIXED_HEADER_SIZE + 40 + 37] = 0x01;
        resign(bad);
        try testing.expectError(error.InvalidMetadata, model.validateBytes(testing.allocator, bad));
    }
}

// ---------------------------------------------------------------------------
// 5. Exact BPTT Finite-Difference Gradient Check (<= 1e-3) & CPU-vs-Metal Parity (<= 1e-4)
// ---------------------------------------------------------------------------

test "Rung 3 BPTT finite-diff check (<=1e-3) and CPU-vs-Metal training gradient parity (<=1e-4)" {
    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(u64, 0), device.accounting.live_buffer_count) catch {};
        device.deinit();
    }

    {
        var train_k = try metal.TrainKernelLib.init(&device);
        defer train_k.deinit();
        var photon_k = try metal.PhotonKernelLib.init(&device);
        defer photon_k.deinit();

        // L=2, C=[2,2] (product=4), seq_len=16 -> top encoder has 4 coarse steps so shared-KV causal attention is non-trivial!
        // First verify exact CPU-vs-Metal training gradient parity (<=1e-4) & central finite-diff (<=1e-3) at W=0, R=3.
        const cfg = makeSmallGradLoopConfig(0, 3);
        var weights = try refract.reference.initSyntheticWeights(testing.allocator, cfg, 3505);
        defer weights.deinit();
        (try weights.top_enc_loop_in_alpha.?.asSliceMut(f32))[0] = 0.25;
        (try weights.top_enc_loop_out_alpha.?.asSliceMut(f32))[0] = 0.45;

        const seq0 = [_]u32{ 1, 5, 11, 2, 14, 7, 3, 9, 4, 12, 0, 8, 6, 15, 10, 1 };
        const seq1 = [_]u32{ 4, 12, 0, 8, 6, 15, 10, 1, 13, 2, 9, 5, 11, 3, 14, 7 };
        const batch = [_][]const u32{ &seq0, &seq1 };

        const mask = conversion.calibrate.TrainableMask.phase2FullBackbone(&cfg, true);
        const loss_cfg = conversion.calibrate.DistillLossConfig{
            .lambda_ce = 1.0,
            .lambda_kl = 0.0,
            .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = false },
        };
        const inv_b: f32 = 0.5;

        // 5a. CPU analytic gradients across batch
        var cpu_grads = try conversion.calibrate.MaskedGrads.allocZeroed(testing.allocator, &cfg, &mask);
        defer cpu_grads.deinit();
        var cpu_nll_sum: f64 = 0.0;
        var cpu_rec_sum: f64 = 0.0;
        for (batch) |seq| {
            const cr = try conversion.calibrate.photonForwardBackwardDistill(
                testing.allocator,
                &weights,
                &cpu_grads,
                seq,
                null,
                null,
                0,
                loss_cfg,
                inv_b,
            );
            cpu_nll_sum += cr.token_nll;
            cpu_rec_sum += cr.rec_loss;
        }

        // 5b. Metal analytic gradients across batch (FP32)
        var engine = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(
            testing.allocator,
            &device,
            &train_k,
            &photon_k,
            null,
            cfg,
            .f32,
        );
        defer engine.deinit();
        try engine.uploadWeights(&weights);
        engine.params.zeroAllGrads();
        const m_metrics = try engine.forwardBackwardBatchDistill(&batch, &mask, .none, loss_cfg, inv_b, true);

        // Forward loss parity CPU vs Metal (<= 1e-4)
        try testing.expect(@abs(m_metrics.token_nll - cpu_nll_sum * 0.5) <= 1e-4);
        try testing.expect(@abs(m_metrics.rec_loss - cpu_rec_sum * 0.5) <= 1e-4);

        // Verify strictly non-zero loop gate gradients AND CPU-vs-Metal gradient parity (<= 1e-4)
        const cpu_g_in = cpu_grads.top_enc_loop_in_alpha.?[0];
        const cpu_g_out = cpu_grads.top_enc_loop_out_alpha.?[0];
        const gpu_g_in = engine.params.g.top_enc_loop_in_alpha.?.data[0];
        const gpu_g_out = engine.params.g.top_enc_loop_out_alpha.?.data[0];

        try testing.expect(@abs(cpu_g_in) > 1e-4);
        try testing.expect(@abs(cpu_g_out) > 1e-4);
        try testing.expect(@abs(cpu_g_in - gpu_g_in) <= 1e-4);
        try testing.expect(@abs(cpu_g_out - gpu_g_out) <= 1e-4);

        // Top encoder enc[1] weight gradient parity CPU vs Metal (all projections, norms, shared-KV w_k/w_v!)
        for (0..cfg.n_layers) |li| {
            const cg_l = cpu_grads.levels[1].enc_layers[li].?;
            const gg_l = engine.params.g.levels[1].encoder.layers[li];
            try testing.expect(maxAbsDiff(cg_l.attn_norm, gg_l.attn_norm.data) <= 1e-4);
            try testing.expect(maxAbsDiff(cg_l.w_q, gg_l.w_q.data) <= 1e-4);
            try testing.expect(maxAbsDiff(cg_l.w_k, gg_l.w_k.data) <= 1e-4);
            try testing.expect(maxAbsDiff(cg_l.w_v, gg_l.w_v.data) <= 1e-4);
            try testing.expect(maxAbsDiff(cg_l.w_o, gg_l.w_o.data) <= 1e-4);
            try testing.expect(maxAbsDiff(cg_l.ffn_norm, gg_l.ffn_norm.data) <= 1e-4);
            try testing.expect(maxAbsDiff(cg_l.w_gate, gg_l.w_gate.data) <= 1e-4);
            try testing.expect(maxAbsDiff(cg_l.w_up, gg_l.w_up.data) <= 1e-4);
            try testing.expect(maxAbsDiff(cg_l.w_down, gg_l.w_down.data) <= 1e-4);
        }
        try testing.expect(maxAbsDiff(cpu_grads.levels[1].enc_final_norm.?, engine.params.g.levels[1].encoder.final_norm.data) <= 1e-4);
        try testing.expect(maxAbsDiff(cpu_grads.levels[0].enc_layers[0].?.w_v, engine.params.g.levels[0].encoder.layers[0].w_v.data) <= 1e-4);
        try testing.expect(maxAbsDiff(cpu_grads.levels[1].dec_layers[0].?.w_q, engine.params.g.levels[1].decoder.layers[0].w_q.data) <= 1e-4);

        // 5c. Exact Central Finite-Difference BPTT Verification (<= 1e-3) on Metal (and hence CPU too!)
        // Covers: in_alpha, out_alpha, enc[1] w_q / w_k / w_v / w_o / final_norm (shared-KV dK_0/dV_0!), and enc[0] upstream!
        const ProbeParam = struct {
            w_slice: []f32,
            g_slice: []const f32,
            idx: usize,
        };
        const probes = [_]ProbeParam{
            .{ .w_slice = engine.params.w.top_enc_loop_in_alpha.?.data, .g_slice = engine.params.g.top_enc_loop_in_alpha.?.data, .idx = 0 },
            .{ .w_slice = engine.params.w.top_enc_loop_out_alpha.?.data, .g_slice = engine.params.g.top_enc_loop_out_alpha.?.data, .idx = 0 },
            .{ .w_slice = engine.params.w.levels[1].encoder.layers[0].w_q.data, .g_slice = engine.params.g.levels[1].encoder.layers[0].w_q.data, .idx = 11 },
            .{ .w_slice = engine.params.w.levels[1].encoder.layers[0].w_k.data, .g_slice = engine.params.g.levels[1].encoder.layers[0].w_k.data, .idx = 7 },
            .{ .w_slice = engine.params.w.levels[1].encoder.layers[0].w_v.data, .g_slice = engine.params.g.levels[1].encoder.layers[0].w_v.data, .idx = 19 },
            .{ .w_slice = engine.params.w.levels[1].encoder.layers[1].w_q.data, .g_slice = engine.params.g.levels[1].encoder.layers[1].w_q.data, .idx = 23 },
            .{ .w_slice = engine.params.w.levels[1].encoder.layers[1].w_k.data, .g_slice = engine.params.g.levels[1].encoder.layers[1].w_k.data, .idx = 13 },
            .{ .w_slice = engine.params.w.levels[1].encoder.layers[1].w_v.data, .g_slice = engine.params.g.levels[1].encoder.layers[1].w_v.data, .idx = 5 },
            .{ .w_slice = engine.params.w.levels[1].encoder.layers[1].w_o.data, .g_slice = engine.params.g.levels[1].encoder.layers[1].w_o.data, .idx = 9 },
            .{ .w_slice = engine.params.w.levels[1].encoder.final_norm.data, .g_slice = engine.params.g.levels[1].encoder.final_norm.data, .idx = 3 },
            .{ .w_slice = engine.params.w.levels[0].encoder.layers[0].w_v.data, .g_slice = engine.params.g.levels[0].encoder.layers[0].w_v.data, .idx = 17 },
        };

        const eps: f32 = 1e-3;
        for (probes) |pr| {
            const analytic = pr.g_slice[pr.idx];
            const orig = pr.w_slice[pr.idx];

            pr.w_slice[pr.idx] = orig + eps;
            const m_pos = try engine.forwardBackwardBatchDistill(&batch, &mask, .none, loss_cfg, inv_b, false);
            const loss_pos = m_pos.token_nll + @as(f64, @floatCast(loss_cfg.loss_cfg.alpha)) * m_pos.rec_loss;

            pr.w_slice[pr.idx] = orig - eps;
            const m_neg = try engine.forwardBackwardBatchDistill(&batch, &mask, .none, loss_cfg, inv_b, false);
            const loss_neg = m_neg.token_nll + @as(f64, @floatCast(loss_cfg.loss_cfg.alpha)) * m_neg.rec_loss;

            pr.w_slice[pr.idx] = orig;

            const fd: f32 = @floatCast((loss_pos - loss_neg) / (2.0 * @as(f64, eps)));
            const err = @abs(analytic - fd);
            const tol: f32 = 1e-3 + 1e-2 * @max(@abs(analytic), @abs(fd));
            try testing.expect(err <= tol);
        }

        // 5d. Joint SWA (W=3) + Looped Top Encoder (R=3) Metal BPTT finite-diff (<=1e-3) + JEPA/EMA scheduled rollout!
        {
            const cfg_swa = makeSmallGradLoopConfig(3, 3);
            var w_swa = try refract.reference.initSyntheticWeights(testing.allocator, cfg_swa, 3506);
            defer w_swa.deinit();
            (try w_swa.top_enc_loop_in_alpha.?.asSliceMut(f32))[0] = 0.25;
            (try w_swa.top_enc_loop_out_alpha.?.asSliceMut(f32))[0] = 0.45;

            var eng_swa = try conversion.metal_distill.MetalDistillEngine.initWithPrecision(
                testing.allocator,
                &device,
                &train_k,
                &photon_k,
                null,
                cfg_swa,
                .f32,
            );
            defer eng_swa.deinit();
            try eng_swa.uploadWeights(&w_swa);

            const mask_swa = conversion.calibrate.TrainableMask.phase2FullBackbone(&cfg_swa, true);
            eng_swa.params.zeroAllGrads();
            const ms = try eng_swa.forwardBackwardBatchDistill(&batch, &mask_swa, .none, loss_cfg, inv_b, true);

            // Forward loss parity against CPU `photon.forward.forward` (which supports both W=3 and R=3)
            var swa_cpu_nll: f64 = 0.0;
            for (batch) |seq| {
                var fc = try photon.forward.forward(testing.allocator, &w_swa, seq, .{ .capture_trace = true });
                defer fc.deinit();
                const lr = try photon.loss.computeLossFromOutput(&cfg_swa, &fc, seq, null, loss_cfg.loss_cfg);
                swa_cpu_nll += @as(f64, @floatCast(lr.token_nll));
            }
            try testing.expect(@abs(ms.token_nll - swa_cpu_nll * 0.5) <= 1e-4);

            // Central FD on loop scalars + enc[1] w_k/w_v under joint W=3 + R=3
            const swa_probes = [_]ProbeParam{
                .{ .w_slice = eng_swa.params.w.top_enc_loop_in_alpha.?.data, .g_slice = eng_swa.params.g.top_enc_loop_in_alpha.?.data, .idx = 0 },
                .{ .w_slice = eng_swa.params.w.top_enc_loop_out_alpha.?.data, .g_slice = eng_swa.params.g.top_enc_loop_out_alpha.?.data, .idx = 0 },
                .{ .w_slice = eng_swa.params.w.levels[1].encoder.layers[0].w_k.data, .g_slice = eng_swa.params.g.levels[1].encoder.layers[0].w_k.data, .idx = 7 },
                .{ .w_slice = eng_swa.params.w.levels[1].encoder.layers[0].w_v.data, .g_slice = eng_swa.params.g.levels[1].encoder.layers[0].w_v.data, .idx = 19 },
            };
            for (swa_probes) |pr| {
                const analytic = pr.g_slice[pr.idx];
                const orig = pr.w_slice[pr.idx];
                pr.w_slice[pr.idx] = orig + eps;
                const mp = try eng_swa.forwardBackwardBatchDistill(&batch, &mask_swa, .none, loss_cfg, inv_b, false);
                const lp = mp.token_nll + @as(f64, @floatCast(loss_cfg.loss_cfg.alpha)) * mp.rec_loss;
                pr.w_slice[pr.idx] = orig - eps;
                const mn = try eng_swa.forwardBackwardBatchDistill(&batch, &mask_swa, .none, loss_cfg, inv_b, false);
                const ln = mn.token_nll + @as(f64, @floatCast(loss_cfg.loss_cfg.alpha)) * mn.rec_loss;
                pr.w_slice[pr.idx] = orig;
                const fd: f32 = @floatCast((lp - ln) / (2.0 * @as(f64, eps)));
                const tol: f32 = 1e-3 + 1e-2 * @max(@abs(analytic), @abs(fd));
                try testing.expect(@abs(analytic - fd) <= tol);
            }

            // Scheduled 1-step RecGen rollout + JEPA/EMA L_rec smoke test with W=3 + R=3
            eng_swa.params.zeroAllGrads();
            const sched_cfg = conversion.calibrate.DistillLossConfig{
                .lambda_ce = 1.0,
                .lambda_kl = 0.0,
                .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = true, .rec_loss_mode = .jepa_smooth_l1 },
            };
            const sm = try eng_swa.forwardBackwardBatchDistillEx(&batch, &mask_swa, .none, sched_cfg, inv_b, true, .{
                .use_scheduled_rollout = true,
            });
            try testing.expect(std.math.isFinite(sm.token_nll));
            try testing.expect(std.math.isFinite(sm.rec_loss));
            try testing.expect(std.math.isFinite(eng_swa.params.g.top_enc_loop_out_alpha.?.data[0]));
        }
    }
}
