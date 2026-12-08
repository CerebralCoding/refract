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

fn makeTinySwaConfig(num_levels: usize, swa_window: u32) photon.PhotonConfig {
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
    }) catch unreachable;
}

fn makeSmallGradConfig(swa_window: u32) photon.PhotonConfig {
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
    }) catch unreachable;
}

fn writeU32Le(buf: []u8, off: usize, v: u32) void {
    std.mem.writeInt(u32, buf[off..][0..4], v, .little);
}

// ---------------------------------------------------------------------------
// 1. Causality, Cross-Chunk Continuity & Exact Window-Bound Proofs
// ---------------------------------------------------------------------------

test "SWA causality perturbation, cross-chunk continuity, and exact W+1 window bound" {
    // 1a. Full-model strict token causality: perturbing token p+1 produces EXACT 0.0 diff on logits[0..p]
    for ([_]usize{ 1, 2 }) |num_levels| {
        const cfg = makeTinySwaConfig(num_levels, 5);
        var weights = try refract.reference.initSyntheticWeights(testing.allocator, cfg, 7001 + num_levels);
        defer weights.deinit();

        const base_toks = [_]u32{ 3, 7, 1, 14, 9, 2, 11, 5, 19, 4, 8, 12, 6, 15, 0, 10, 13 };
        var fwd_base = try photon.forward.forward(testing.allocator, &weights, &base_toks, .{});
        defer fwd_base.deinit();
        const base_logits = try fwd_base.logits.asSliceConst(f32);

        // Perturb at intra-chunk (p_pert=5), chunk boundary (p_pert=8), and tail (p_pert=13)
        for ([_]usize{ 5, 8, 13 }) |p_pert| {
            var pert_toks = base_toks;
            pert_toks[p_pert] = (pert_toks[p_pert] + 7) % @as(u32, @intCast(cfg.vocab_size));

            var fwd_pert = try photon.forward.forward(testing.allocator, &weights, &pert_toks, .{});
            defer fwd_pert.deinit();
            const pert_logits = try fwd_pert.logits.asSliceConst(f32);

            // Logits 0..p_pert (inclusive! predicting t[0..p_pert] from strictly prior tokens) MUST be bit-identical!
            const prefix_elems = (p_pert + 1) * cfg.vocab_size;
            try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(base_logits[0..prefix_elems], pert_logits[0..prefix_elems]));

            // Logits at p_pert + 1 MUST change (t[p_pert] directly feeds dec[1] to predict t[p_pert + 1])!
            const next_off = (p_pert + 1) * cfg.vocab_size;
            try testing.expect(maxAbsDiff(
                base_logits[next_off .. next_off + cfg.vocab_size],
                pert_logits[next_off .. next_off + cfg.vocab_size],
            ) > 1e-4);
        }
    }

    // 1b. Cross-chunk continuity & exact window boundary on single-layer dec[1] with fixed coarse prefixes U
    {
        const c_1: usize = 4;
        const r_1: usize = 2;
        const swa_w: usize = 3;
        const d: usize = 16;
        const cfg_1l = try photon.PhotonConfig.initLevels(&.{c_1}, &.{r_1}, .{
            .vocab_size = 16,
            .d_0_enc = 4,
            .d_model = d,
            .d_ff = 32,
            .n_heads = 4,
            .n_kv_heads = 2,
            .head_dim = 4,
            .n_layers = 1,
            .local_swa_window = swa_w,
        });
        var weights = try refract.reference.initSyntheticWeights(testing.allocator, cfg_1l, 8080);
        defer weights.deinit();

        const num_chunks: usize = 3;
        const num_tokens: usize = 10; // chunks 0 (0..3), 1 (4..7), 2 (8..9)
        const prefixes = try testing.allocator.alloc(f32, num_chunks * r_1 * d);
        defer testing.allocator.free(prefixes);
        const toks_a = try testing.allocator.alloc(f32, num_tokens * d);
        defer testing.allocator.free(toks_a);
        const toks_b = try testing.allocator.alloc(f32, num_tokens * d);
        defer testing.allocator.free(toks_b);

        for (prefixes, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.5;
        for (toks_a, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.17) * 0.5;
        @memcpy(toks_b, toks_a);

        const out_a = try testing.allocator.alloc(f32, num_tokens * d);
        defer testing.allocator.free(out_a);
        const out_b = try testing.allocator.alloc(f32, num_tokens * d);
        defer testing.allocator.free(out_b);

        try photon.ops.swaDecoderStackForward(
            testing.allocator,
            &cfg_1l,
            &weights.levels[0].decoder,
            prefixes,
            toks_a,
            num_chunks,
            r_1,
            c_1,
            num_tokens,
            null,
            out_a,
            null,
        );

        // Perturb token k*C_1 - 1 = 3 (last token of chunk 0).
        // With W=3, token 3 is visible to tokens 3, 4, 5, 6 (crossing into chunk 1!),
        // and OUTSIDE the window for token 7 (= 3 + W + 1), 8, 9!
        for (0..d) |j| toks_b[3 * d + j] += 2.0;

        try photon.ops.swaDecoderStackForward(
            testing.allocator,
            &cfg_1l,
            &weights.levels[0].decoder,
            prefixes,
            toks_b,
            num_chunks,
            r_1,
            c_1,
            num_tokens,
            null,
            out_b,
            null,
        );

        // Earlier tokens 0..2: exact 0.0 diff (causality)
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(out_a[0 .. 3 * d], out_b[0 .. 3 * d]));
        // Cross-chunk token p = k*C_1 = 4 (first token of chunk 1!): MUST change when W > 0!
        try testing.expect(maxAbsDiff(out_a[4 * d .. 5 * d], out_b[4 * d .. 5 * d]) > 1e-3);
        // Last in-window token p = 3 + W = 6: MUST change!
        try testing.expect(maxAbsDiff(out_a[6 * d .. 7 * d], out_b[6 * d .. 7 * d]) > 1e-4);
        // First out-of-window token p = 3 + W + 1 = 7 (i.e. perturbing p - W - 1): EXACT 0.0 diff!
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(out_a[7 * d .. num_tokens * d], out_b[7 * d .. num_tokens * d]));
    }
}

// ---------------------------------------------------------------------------
// 2. Cached vs Uncached CPU Parity (forward vs HierGen / HierGenMeta / RecGen)
// ---------------------------------------------------------------------------

test "SWA cached-vs-uncached CPU parity across prompt boundaries, >W ring wraps, appendTokens, and RecGen release" {
    const prompt_lens = [_]usize{ 0, 1, 3, 4, 5, 8, 11, 16 };
    const full_stream = [_]u32{
        2, 15, 7, 23, 0, 11, 29, 4, 18, 9, 31, 6, 14, 25, 1, 20, 8, 13, 27, 5,
    };

    for ([_]usize{ 1, 2 }) |num_levels| {
        const swa_w: u32 = 5;
        const cfg = makeTinySwaConfig(num_levels, swa_w);
        var weights = try refract.reference.initSyntheticWeights(testing.allocator, cfg, 9100 + num_levels);
        defer weights.deinit();

        const gen_steps: usize = 18; // > 3 * W (wraps ring buffer capacity 6 multiple times!)

        for (prompt_lens) |plen| {
            const prompt = full_stream[0..plen];

            var sess = try generation.GenerationSession.init(testing.allocator, &weights, .{
                .mode = .hier_gen,
                .max_context_tokens = plen + gen_steps + 8,
                .sampling = .{ .temperature = 0.0 },
            });
            defer sess.deinit();

            try generation.runPrefill(&sess, prompt);

            // Verify bounded O(1) SWA ring memory accounting
            const expected_ring_alloc: u64 = @as(u64, cfg.n_layers) * 2 * (@as(u64, swa_w) + 1) * cfg.n_kv_heads * cfg.head_dim * @sizeOf(f32);
            try testing.expectEqual(expected_ring_alloc, sess.swaKvAllocatedBytes());

            var res = try generation.generate(testing.allocator, &sess, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer res.deinit();
            try testing.expectEqual(gen_steps, res.tokens.len);

            // Reconstruct complete token sequence `prompt ++ emitted` and compare against uncached `forward()`!
            const total_toks = try testing.allocator.alloc(u32, plen + gen_steps);
            defer testing.allocator.free(total_toks);
            @memcpy(total_toks[0..plen], prompt);
            @memcpy(total_toks[plen..], res.tokens);

            var fwd = try photon.forward.forward(testing.allocator, &weights, total_toks, .{});
            defer fwd.deinit();
            const ref_logits = try fwd.logits.asSliceConst(f32);
            const cached_logits = res.pre_sample_logits.?;

            const diff = maxAbsDiff(
                ref_logits[plen * cfg.vocab_size .. (plen + gen_steps) * cfg.vocab_size],
                cached_logits,
            );
            try testing.expect(diff <= 1e-5);

            // Ring memory MUST remain strictly O(1) after > 3 * W tokens!
            try testing.expectEqual(expected_ring_alloc, sess.swaKvAllocatedBytes());
            try testing.expectEqual(expected_ring_alloc, sess.swaKvLogicalBytes());
        }

        // Verify appendTokens matches single-shot prefill bit-exact (<= 1e-5)
        {
            var s_one = try generation.GenerationSession.init(testing.allocator, &weights, .{
                .mode = .hier_gen,
                .max_context_tokens = 64,
            });
            defer s_one.deinit();
            try generation.runPrefill(&s_one, full_stream[0..13]);

            var s_inc = try generation.GenerationSession.init(testing.allocator, &weights, .{
                .mode = .hier_gen,
                .max_context_tokens = 64,
            });
            defer s_inc.deinit();
            try generation.runPrefill(&s_inc, full_stream[0..5]);
            try generation.appendTokens(&s_inc, full_stream[5..13]);

            try testing.expect(maxAbsDiff(try s_one.nextLogits(), try s_inc.nextLogits()) <= 1e-5);
        }
    }

    // Verify L=2 RecGen with physical lower-encoder release preserves SWA ring and executes with 0 lower-encoder steps
    {
        const cfg = makeTinySwaConfig(2, 5);
        var weights = try refract.reference.initSyntheticWeights(testing.allocator, cfg, 9202);
        defer weights.deinit();

        var rec_w = try generation.RecGenWeights.fromPhotonWeightsClone(testing.allocator, &weights);
        defer rec_w.deinit();

        var sess = try generation.GenerationSession.initWithRecGenWeights(testing.allocator, &rec_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 64,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .temperature = 0.0 },
        });
        defer sess.deinit();

        try generation.runPrefill(&sess, full_stream[0..9]);
        const ring_before = sess.swaKvAllocatedBytes();
        const rel = sess.releaseLowerEncodersAndWeights();
        try testing.expect(rel.totalBytesReleased() > 0);
        try testing.expectEqual(ring_before, sess.swaKvAllocatedBytes());

        var res = try generation.generate(testing.allocator, &sess, .{
            .max_new_tokens = 20,
            .capture_pre_sample_logits = true,
        });
        defer res.deinit();
        try testing.expectEqual(@as(usize, 20), res.tokens.len);
        try testing.expectEqual(@as(u64, 0), sess.counters.enc_decode_invocations[0]);
        try testing.expectEqual(@as(u64, 0), sess.counters.chunker_decode_invocations[0]);
        try testing.expect(sess.counters.recgen_bottleneck_updates >= 2);
        for (res.pre_sample_logits.?) |v| try testing.expect(std.math.isFinite(v));

        // Also test HierGenMeta on L=2 SWA
        var meta_sess = try generation.GenerationSession.init(testing.allocator, &weights, .{
            .mode = .hier_gen_meta,
            .max_context_tokens = 64,
            .sampling = .{ .temperature = 0.0 },
        });
        defer meta_sess.deinit();
        try generation.runPrefill(&meta_sess, full_stream[0..9]);
        var meta_res = try generation.generate(testing.allocator, &meta_sess, .{
            .max_new_tokens = 20,
            .capture_pre_sample_logits = true,
        });
        defer meta_res.deinit();
        try testing.expectEqual(@as(usize, 20), meta_res.tokens.len);
        for (meta_res.pre_sample_logits.?) |v| try testing.expect(std.math.isFinite(v));
    }
}

// ---------------------------------------------------------------------------
// 3. CPU vs Metal Inference Parity (HierGen, RecGen, .f32, .i8_row, .i8_row_f16)
// ---------------------------------------------------------------------------

test "SWA CPU-vs-Metal parity: forwardTrace, HierGen & RecGen >W ring wraps, .f32/.i8_row/.i8_row_f16, physical release, zero leaks" {
    var device = try metal.Device.initDefault();
    defer device.deinit();

    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const swa_w: u32 = 5;
        const cfg = makeTinySwaConfig(2, swa_w);
        var cpu_w = try refract.reference.initSyntheticWeights(testing.allocator, cfg, 9303);
        defer cpu_w.deinit();

        var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &cpu_w, .{});
        defer gpu_w.deinit();

        const prompt = [_]u32{ 4, 17, 2, 29, 8, 12, 25, 1, 19, 6, 11 }; // 11 tokens (> W+1=6, wraps during prefill!)
        const gen_steps: usize = 22; // total 33 tokens (> 5 * (W+1) ring wraps!)

        // 3a. forwardTraceMetal vs CPU forward parity (<= 1e-4)
        {
            var cpu_fwd = try photon.forward.forward(testing.allocator, &cpu_w, &prompt, .{ .capture_trace = true });
            defer cpu_fwd.deinit();
            var gpu_fwd = try metal.forwardTraceMetal(testing.allocator, &device, &kernels, &gpu_w, &prompt, null);
            defer gpu_fwd.deinit();

            const cpu_logits = try cpu_fwd.logits.asSliceConst(f32);
            const diff = maxAbsDiff(cpu_logits, gpu_fwd.logits);
            try testing.expect(diff <= 1e-4);
        }

        // 3b. HierGen CPU vs Metal FP32 long rollout (> 5x ring wraps) parity (<= 1e-4)
        for ([_]usize{ 0, 4, 8, 11 }) |plen| {
            const p_slice = prompt[0..plen];
            const sess_cfg = generation.SessionConfig{
                .mode = .hier_gen,
                .max_context_tokens = 64,
                .sampling = .{ .temperature = 0.0 },
            };

            var cpu_sess = try generation.GenerationSession.init(testing.allocator, &cpu_w, sess_cfg);
            defer cpu_sess.deinit();
            var gpu_sess = try metal.MetalSession.init(testing.allocator, &device, &kernels, &gpu_w, sess_cfg);
            defer gpu_sess.deinit();

            try generation.runPrefill(&cpu_sess, p_slice);
            try gpu_sess.prefill(p_slice);

            try testing.expect(maxAbsDiff(try cpu_sess.nextLogits(), try gpu_sess.nextLogits()) <= 1e-4);

            var cpu_res = try generation.generate(testing.allocator, &cpu_sess, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer cpu_res.deinit();

            var gpu_res = try gpu_sess.generate(testing.allocator, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer gpu_res.deinit();

            try testing.expectEqualSlices(u32, cpu_res.tokens, gpu_res.tokens);
            try testing.expect(maxAbsDiff(cpu_res.pre_sample_logits.?, gpu_res.pre_sample_logits.?) <= 1e-4);

            const expected_ring_logical: u64 = @as(u64, cfg.n_layers) * 2 * (@as(u64, swa_w) + 1) * cfg.n_kv_heads * cfg.head_dim * @sizeOf(f32);
            try testing.expectEqual(expected_ring_logical, gpu_sess.swaKvLogicalBytes());
            try testing.expect(gpu_sess.swaKvAllocatedBytes() >= expected_ring_logical);
        }

        // 3c. RecGen CPU vs Metal FP32 with physical lower-encoder release + 0 lower-encoder dispatches
        {
            var gpu_rec_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &cpu_w, .{});
            defer gpu_rec_w.deinit();

            const rec_cfg = generation.SessionConfig{
                .mode = .rec_gen,
                .max_context_tokens = 64,
                .retain_encoder_for_multiturn = true,
                .sampling = .{ .temperature = 0.0 },
            };

            var cpu_sess = try generation.GenerationSession.init(testing.allocator, &cpu_w, rec_cfg);
            defer cpu_sess.deinit();
            var gpu_sess = try metal.MetalSession.init(testing.allocator, &device, &kernels, &gpu_rec_w, rec_cfg);
            defer gpu_sess.deinit();

            try generation.runPrefill(&cpu_sess, &prompt);
            try gpu_sess.prefill(&prompt);

            const ring_alloc_before = gpu_sess.swaKvAllocatedBytes();
            const rel = gpu_sess.releaseLowerEncodersAndWeights(&gpu_rec_w);
            try testing.expect(rel.totalAllocatedBytesReleased() > 0);
            try testing.expect(rel.weights.tracked_allocated_after < rel.session.tracked_allocated_before);
            try testing.expectEqual(ring_alloc_before, gpu_sess.swaKvAllocatedBytes());

            var cpu_res = try generation.generate(testing.allocator, &cpu_sess, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer cpu_res.deinit();

            var gpu_res = try gpu_sess.generate(testing.allocator, .{
                .max_new_tokens = gen_steps,
                .capture_pre_sample_logits = true,
            });
            defer gpu_res.deinit();

            try testing.expectEqualSlices(u32, cpu_res.tokens, gpu_res.tokens);
            try testing.expect(maxAbsDiff(cpu_res.pre_sample_logits.?, gpu_res.pre_sample_logits.?) <= 1e-4);
            try testing.expectEqual(@as(u64, 0), gpu_sess.gpu_stats.lower_encoder_decode_dispatches);
            try testing.expectEqual(@as(u64, 0), gpu_sess.counters.enc_decode_invocations[0]);
            try testing.expectEqual(ring_alloc_before, gpu_sess.swaKvAllocatedBytes());
        }

        // 3d. Quantized .i8_row and .i8_row_f16 (M5 NAX) Metal SWA RecGen + HierGen verification
        for ([_]metal.photon_weights.WeightPrecision{ .i8_row, .i8_row_f16 }) |prec| {
            var q_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(testing.allocator, &device, &cpu_w, .{
                .precision = prec,
            });
            defer q_w.deinit();

            const rec_cfg = generation.SessionConfig{
                .mode = .rec_gen,
                .max_context_tokens = 64,
                .retain_encoder_for_multiturn = true,
                .sampling = .{ .temperature = 0.0 },
            };
            var q_sess = try metal.MetalSession.init(testing.allocator, &device, &kernels, &q_w, rec_cfg);
            defer q_sess.deinit();

            try q_sess.prefill(&prompt);
            _ = q_sess.releaseLowerEncodersAndWeights(&q_w);

            var q_res = try q_sess.generate(testing.allocator, .{
                .max_new_tokens = 16,
                .capture_pre_sample_logits = true,
            });
            defer q_res.deinit();

            try testing.expectEqual(@as(usize, 16), q_res.tokens.len);
            try testing.expectEqual(@as(u64, 0), q_sess.gpu_stats.lower_encoder_decode_dispatches);
            for (q_res.pre_sample_logits.?) |v| try testing.expect(std.math.isFinite(v));
        }
    }

    // Strict zero GPU buffer leak verification!
    try testing.expectEqual(@as(u64, 0), device.accounting.live_buffer_count);
    try testing.expectEqual(@as(u64, 0), device.accounting.totalAllocatedBytes());
}

// ---------------------------------------------------------------------------
// 4. RFRT v2 FLAG_HAS_SWA_WINDOW Round-Trip, CLI Inspect & Anti-Spoofing Guards
// ---------------------------------------------------------------------------

test "RFRT FLAG_HAS_SWA_WINDOW round-trip, v1/v2 compat, inspect output, and anti-spoofing rejection" {
    // 4a. Canonical W == 0 still writes RFRT v1 identically
    const cfg_canon = makeTinySwaConfig(2, 0);
    var w_canon = try refract.reference.initSyntheticWeights(testing.allocator, cfg_canon, 111);
    defer w_canon.deinit();
    const bytes_v1 = try generation.saveWeightsToBytes(testing.allocator, &w_canon, .{ .provenance_seed = 111 });
    defer testing.allocator.free(bytes_v1);
    {
        var r1 = try model.CheckpointReader.openBorrowed(testing.allocator, bytes_v1);
        defer r1.deinit();
        try testing.expectEqual(model.FORMAT_VERSION_V1, r1.formatVersion());
        try testing.expectEqual(@as(u32, 0), r1.meta().local_swa_window);
    }

    // 4b. W == 128 writes RFRT v2 with FLAG_HAS_SWA_WINDOW and round-trips bit-identically
    const cfg_swa = makeTinySwaConfig(2, 128);
    var w_swa = try refract.reference.initSyntheticWeights(testing.allocator, cfg_swa, 222);
    defer w_swa.deinit();
    const bytes_v2 = try generation.saveWeightsToBytes(testing.allocator, &w_swa, .{ .provenance_seed = 222 });
    defer testing.allocator.free(bytes_v2);
    {
        var r2 = try model.CheckpointReader.openBorrowed(testing.allocator, bytes_v2);
        defer r2.deinit();
        try testing.expectEqual(model.FORMAT_VERSION_V2, r2.formatVersion());
        try testing.expectEqual(@as(u32, 128), r2.meta().local_swa_window);
        try testing.expect((r2.validated.header.flags & model.FLAG_HAS_SWA_WINDOW) != 0);

        // Verify `refract inspect` prints `local_swa_window`
        var out_buf: [8192]u8 = undefined;
        var writer = std.Io.Writer.fixed(&out_buf);
        try cli.inspectReader(testing.allocator, &r2, "swa_test.rfrt", &writer);
        const inspect_txt = writer.buffered();
        try testing.expect(std.mem.indexOf(u8, inspect_txt, "local_swa_window               : 128") != null);
    }

    var reloaded = try generation.loadWeightsFromBytes(testing.allocator, bytes_v2);
    defer reloaded.deinit();
    try testing.expectEqual(@as(u32, 128), reloaded.weights.config.local_swa_window);

    const probe_toks = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 3 };
    var f_orig = try photon.forward.forward(testing.allocator, &w_swa, &probe_toks, .{});
    defer f_orig.deinit();
    var f_re = try photon.forward.forward(testing.allocator, &reloaded.weights, &probe_toks, .{});
    defer f_re.deinit();
    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(try f_orig.logits.asSliceConst(f32), try f_re.logits.asSliceConst(f32)));

    // 4c. Multimodal RFRT v2 with BOTH vision tower AND SWA window round-trips cleanly
    {
        var lm_meta = model.HierarchyMeta.tinyL2Uniform();
        lm_meta.local_swa_window = 64;
        const vis_cfg = vision.VisionConfig.tinyDeterministic();
        const vh = try vis_cfg.toVisionHeader(&lm_meta);
        const mm_bytes = try model.serializeSyntheticFixtureWithVision(testing.allocator, lm_meta, vh, 333);
        defer testing.allocator.free(mm_bytes);

        var r_mm = try model.CheckpointReader.openBorrowed(testing.allocator, mm_bytes);
        defer r_mm.deinit();
        try testing.expectEqual(model.FORMAT_VERSION_V2, r_mm.formatVersion());
        try testing.expect(r_mm.hasVision());
        try testing.expectEqual(@as(u32, 64), r_mm.meta().local_swa_window);
    }

    // 4d. Anti-spoofing negative tests (recomputing SHA-256 so parser rejects on exact flag/metadata check!)
    const resign = struct {
        fn run(buf: []u8) void {
            const t_off = buf.len - model.SHA256_SIZE;
            const digest = model.computeTrailerSha256(buf[0..t_off]);
            @memcpy(buf[t_off..], &digest);
        }
    }.run;

    // Guard A: v1 with FLAG_HAS_SWA_WINDOW -> UnsupportedFlags
    {
        const bad = try testing.allocator.dupe(u8, bytes_v2);
        defer testing.allocator.free(bad);
        writeU32Le(bad, 4, model.FORMAT_VERSION_V1);
        resign(bad);
        try testing.expectError(error.UnsupportedFlags, model.validateBytes(testing.allocator, bad));
    }
    // Guard B: v2 with FLAG_HAS_SWA_WINDOW set AND local_swa_window == 0 -> UnsupportedFlags
    {
        const bad = try testing.allocator.dupe(u8, bytes_v2);
        defer testing.allocator.free(bad);
        writeU32Le(bad, model.FIXED_HEADER_SIZE + 32, 0);
        resign(bad);
        try testing.expectError(error.UnsupportedFlags, model.validateBytes(testing.allocator, bad));
    }
    // Guard C: v2 with FLAG_HAS_SWA_WINDOW CLEAR AND local_swa_window > 0 -> InvalidMetadata
    {
        const bad = try testing.allocator.dupe(u8, bytes_v2);
        defer testing.allocator.free(bad);
        const old_flags = std.mem.readInt(u32, bad[8..12], .little);
        writeU32Le(bad, 8, old_flags & ~model.FLAG_HAS_SWA_WINDOW);
        resign(bad);
        try testing.expectError(error.InvalidMetadata, model.validateBytes(testing.allocator, bad));
    }
    // Guard D: v2 with non-zero reserved_lo (offset 30) or reserved_hi (offset 36) -> InvalidMetadata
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
        bad[model.FIXED_HEADER_SIZE + 36] = 0x01;
        resign(bad);
        try testing.expectError(error.InvalidMetadata, model.validateBytes(testing.allocator, bad));
    }
}

// ---------------------------------------------------------------------------
// 5. Split-Region SWA Training Forward & Backward CPU-vs-Metal + Finite-Diff Check
// ---------------------------------------------------------------------------

test "SWA training kernels: CPU-vs-Metal attn fwd/bwd gradient parity (<=1e-4) and full-model finite-diff check (<=1e-3)" {
    var device = try metal.Device.initDefault();
    defer device.deinit();

    {
        var train_k = try metal.TrainKernelLib.init(&device);
        defer train_k.deinit();
        var photon_k = try metal.PhotonKernelLib.init(&device);
        defer photon_k.deinit();

        // 5a. Direct CPU-vs-Metal forward & backward gradient parity for batched_swa_prefix_attn_* (GQA 4/2)
        {
            const B: usize = 2;
            const num_chunks: usize = 3;
            const r_1: usize = 2;
            const c_1: usize = 4;
            const num_tokens: usize = 11;
            const swa_w: usize = 5;
            const n_heads: usize = 4;
            const n_kv_heads: usize = 2;
            const head_dim: usize = 8;
            const group_size = n_heads / n_kv_heads;
            const pref_rows = num_chunks * r_1;
            const seq_rows = pref_rows + num_tokens;
            const max_keys = r_1 + swa_w + 1;
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

            const q_elems = B * seq_rows * n_heads * head_dim;
            const kv_elems = B * seq_rows * n_kv_heads * head_dim;
            const prob_elems = B * n_heads * seq_rows * max_keys;

            var q_buf = try device.allocShared(q_elems * @sizeOf(f32));
            defer q_buf.deinit();
            var k_buf = try device.allocShared(kv_elems * @sizeOf(f32));
            defer k_buf.deinit();
            var v_buf = try device.allocShared(kv_elems * @sizeOf(f32));
            defer v_buf.deinit();
            var ctx_buf = try device.allocShared(q_elems * @sizeOf(f32));
            defer ctx_buf.deinit();
            var probs_buf = try device.allocShared(prob_elems * @sizeOf(f32));
            defer probs_buf.deinit();
            var d_ctx_buf = try device.allocShared(q_elems * @sizeOf(f32));
            defer d_ctx_buf.deinit();
            var dot_pd_buf = try device.allocShared(B * seq_rows * n_heads * @sizeOf(f32));
            defer dot_pd_buf.deinit();
            var dq_buf = try device.allocShared(q_elems * @sizeOf(f32));
            defer dq_buf.deinit();
            var dk_buf = try device.allocShared(kv_elems * @sizeOf(f32));
            defer dk_buf.deinit();
            var dv_buf = try device.allocShared(kv_elems * @sizeOf(f32));
            defer dv_buf.deinit();

            const q_s = try q_buf.asSliceMut(f32);
            const k_s = try k_buf.asSliceMut(f32);
            const v_s = try v_buf.asSliceMut(f32);
            const d_ctx_s = try d_ctx_buf.asSliceMut(f32);
            for (q_s, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.11 + 0.3) * 0.7;
            for (k_s, 0..) |*x, i| x.* = @cos(@as(f32, @floatFromInt(i)) * 0.17 - 0.2) * 0.7;
            for (v_s, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.23 + 0.5) * 0.7;
            for (d_ctx_s, 0..) |*x, i| x.* = @cos(@as(f32, @floatFromInt(i)) * 0.09 + 0.1) * 0.5;

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            try train_k.encodeBatchedSwaPrefixAttnFwd(
                &enc,
                metal.BufferSlice.whole(&q_buf),
                metal.BufferSlice.whole(&k_buf),
                metal.BufferSlice.whole(&v_buf),
                metal.BufferSlice.whole(&ctx_buf),
                metal.BufferSlice.whole(&probs_buf),
                B,
                num_chunks,
                r_1,
                c_1,
                num_tokens,
                swa_w,
                n_heads,
                n_kv_heads,
                head_dim,
            );
            enc.memoryBarrier();
            try train_k.encodeBatchedSwaPrefixAttnBwd(
                &enc,
                metal.BufferSlice.whole(&q_buf),
                metal.BufferSlice.whole(&k_buf),
                metal.BufferSlice.whole(&v_buf),
                metal.BufferSlice.whole(&probs_buf),
                metal.BufferSlice.whole(&ctx_buf),
                metal.BufferSlice.whole(&d_ctx_buf),
                metal.BufferSlice.whole(&dot_pd_buf),
                metal.BufferSlice.whole(&dq_buf),
                metal.BufferSlice.whole(&dk_buf),
                metal.BufferSlice.whole(&dv_buf),
                B,
                num_chunks,
                r_1,
                c_1,
                num_tokens,
                swa_w,
                n_heads,
                n_kv_heads,
                head_dim,
            );
            enc.end();
            _ = try metal.TrainKernelLib.submitAndProfile(&cmd, null, "swa_attn_parity");

            // Pure CPU reference forward + backward
            const cpu_ctx = try testing.allocator.alloc(f32, q_elems);
            defer testing.allocator.free(cpu_ctx);
            const cpu_dq = try testing.allocator.alloc(f32, q_elems);
            defer testing.allocator.free(cpu_dq);
            const cpu_dk = try testing.allocator.alloc(f32, kv_elems);
            defer testing.allocator.free(cpu_dk);
            const cpu_dv = try testing.allocator.alloc(f32, kv_elems);
            defer testing.allocator.free(cpu_dv);
            @memset(cpu_ctx, 0.0);
            @memset(cpu_dq, 0.0);
            @memset(cpu_dk, 0.0);
            @memset(cpu_dv, 0.0);

            var scores: [max_keys]f32 = undefined;
            var probs: [max_keys]f32 = undefined;
            var k_rows: [max_keys]usize = undefined;

            for (0..B) |b| {
                const q_base_b = b * seq_rows * n_heads * head_dim;
                const kv_base_b = b * seq_rows * n_kv_heads * head_dim;
                for (0..seq_rows) |row| {
                    var total_keys: usize = 0;
                    if (row < pref_rows) {
                        const k_chunk = row / r_1;
                        const r = row % r_1;
                        for (0..r + 1) |kr| {
                            k_rows[total_keys] = k_chunk * r_1 + kr;
                            total_keys += 1;
                        }
                    } else {
                        const p = row - pref_rows;
                        const k_chunk = p / c_1;
                        for (0..r_1) |kr| {
                            k_rows[total_keys] = k_chunk * r_1 + kr;
                            total_keys += 1;
                        }
                        const q_start: usize = if (p > swa_w) p - swa_w else 0;
                        for (q_start..p + 1) |qp| {
                            k_rows[total_keys] = pref_rows + qp;
                            total_keys += 1;
                        }
                    }

                    for (0..n_heads) |h| {
                        const kv_h = h / group_size;
                        const q_off = q_base_b + (row * n_heads + h) * head_dim;
                        const q_vec = q_s[q_off..][0..head_dim];
                        const do_vec = d_ctx_s[q_off..][0..head_dim];

                        var mx: f32 = -std.math.inf(f32);
                        for (0..total_keys) |ki| {
                            const kv_off = kv_base_b + (k_rows[ki] * n_kv_heads + kv_h) * head_dim;
                            var dot: f32 = 0.0;
                            for (0..head_dim) |di| dot += q_vec[di] * k_s[kv_off + di];
                            scores[ki] = dot * scale;
                            if (scores[ki] > mx) mx = scores[ki];
                        }
                        var sum_e: f32 = 0.0;
                        for (0..total_keys) |ki| {
                            probs[ki] = @exp(scores[ki] - mx);
                            sum_e += probs[ki];
                        }
                        for (0..total_keys) |ki| probs[ki] /= sum_e;

                        const out_vec = cpu_ctx[q_off..][0..head_dim];
                        for (0..total_keys) |ki| {
                            const kv_off = kv_base_b + (k_rows[ki] * n_kv_heads + kv_h) * head_dim;
                            for (0..head_dim) |di| out_vec[di] += probs[ki] * v_s[kv_off + di];
                        }

                        var dot_pd: f32 = 0.0;
                        for (0..head_dim) |di| dot_pd += do_vec[di] * out_vec[di];

                        for (0..total_keys) |ki| {
                            const kv_off = kv_base_b + (k_rows[ki] * n_kv_heads + kv_h) * head_dim;
                            var dp: f32 = 0.0;
                            for (0..head_dim) |di| dp += do_vec[di] * v_s[kv_off + di];
                            const d_score = probs[ki] * (dp - dot_pd) * scale;
                            for (0..head_dim) |di| {
                                cpu_dq[q_off + di] += d_score * k_s[kv_off + di];
                                cpu_dk[kv_off + di] += d_score * q_vec[di];
                                cpu_dv[kv_off + di] += probs[ki] * do_vec[di];
                            }
                        }
                    }
                }
            }

            try testing.expect(maxAbsDiff(cpu_ctx, try ctx_buf.asSliceConst(f32)) <= 1e-4);
            try testing.expect(maxAbsDiff(cpu_dq, try dq_buf.asSliceConst(f32)) <= 1e-4);
            try testing.expect(maxAbsDiff(cpu_dk, try dk_buf.asSliceConst(f32)) <= 1e-4);
            try testing.expect(maxAbsDiff(cpu_dv, try dv_buf.asSliceConst(f32)) <= 1e-4);
        }

        // 5b. Full MetalDistillEngine SWA forward + backward finite-difference gradient verification (<= 1e-3)
        {
            const cfg = makeSmallGradConfig(3);
            var weights = try refract.reference.initSyntheticWeights(testing.allocator, cfg, 9505);
            defer weights.deinit();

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

            const seq0 = [_]u32{ 1, 5, 11, 2, 14, 7, 3, 9 };
            const seq1 = [_]u32{ 4, 12, 0, 8, 6, 15, 10, 1 };
            const batch = [_][]const u32{ &seq0, &seq1 };

            const mask = conversion.calibrate.TrainableMask.phase2FullBackbone(&cfg, true);
            const loss_cfg = conversion.calibrate.DistillLossConfig{
                .lambda_ce = 1.0,
                .lambda_kl = 0.0,
                .loss_cfg = .{ .alpha = 0.25, .stop_grad_target = false },
            };

            // Verify forward NLL matches CPU oracle `forward` to <= 1e-4
            const inv_b: f32 = 0.5;
            engine.params.zeroAllGrads();
            const metrics = try engine.forwardBackwardBatchDistill(&batch, &mask, .none, loss_cfg, inv_b, true);

            var cpu_nll_sum: f64 = 0.0;
            var cpu_rec_sum: f64 = 0.0;
            for (batch) |seq| {
                var f_cpu = try photon.forward.forward(testing.allocator, &weights, seq, .{ .capture_trace = true });
                defer f_cpu.deinit();
                const lr = try photon.loss.computeLossFromOutput(&cfg, &f_cpu, seq, null, loss_cfg.loss_cfg);
                cpu_nll_sum += @as(f64, @floatCast(lr.token_nll));
                cpu_rec_sum += @as(f64, @floatCast(lr.rec_loss));
            }
            try testing.expect(@abs(metrics.token_nll - cpu_nll_sum * 0.5) <= 1e-4);
            try testing.expect(@abs(metrics.rec_loss - cpu_rec_sum * 0.5) <= 1e-4);

            // Central finite-difference check across key SWA parameters (dec[0] w_q, w_k, w_v, w_o, converter[0], dec_embed, enc[0])
            const ProbeParam = struct {
                w_slice: []f32,
                g_slice: []const f32,
                idx: usize,
            };
            const probes = [_]ProbeParam{
                .{ .w_slice = engine.params.w.levels[0].decoder.layers[0].w_q.data, .g_slice = engine.params.g.levels[0].decoder.layers[0].w_q.data, .idx = 11 },
                .{ .w_slice = engine.params.w.levels[0].decoder.layers[0].w_k.data, .g_slice = engine.params.g.levels[0].decoder.layers[0].w_k.data, .idx = 7 },
                .{ .w_slice = engine.params.w.levels[0].decoder.layers[0].w_v.data, .g_slice = engine.params.g.levels[0].decoder.layers[0].w_v.data, .idx = 19 },
                .{ .w_slice = engine.params.w.levels[0].decoder.layers[1].w_q.data, .g_slice = engine.params.g.levels[0].decoder.layers[1].w_q.data, .idx = 23 },
                .{ .w_slice = engine.params.w.levels[0].decoder.layers[1].w_o.data, .g_slice = engine.params.g.levels[0].decoder.layers[1].w_o.data, .idx = 13 },
                .{ .w_slice = engine.params.w.levels[0].converter.weight.data, .g_slice = engine.params.g.levels[0].converter.weight.data, .idx = 9 },
                .{ .w_slice = engine.params.w.dec_embed.data, .g_slice = engine.params.g.dec_embed.data, .idx = 5 * cfg.d_model + 3 },
                .{ .w_slice = engine.params.w.levels[1].decoder.layers[0].w_q.data, .g_slice = engine.params.g.levels[1].decoder.layers[0].w_q.data, .idx = 5 },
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
        }
    }

    try testing.expectEqual(@as(u64, 0), device.accounting.live_buffer_count);
}
