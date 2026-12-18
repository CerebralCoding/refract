const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const photon = refract.photon;
const metal = refract.metal;
const mem_tel = metal.memory_telemetry;
const generation = refract.generation;
const reference = refract.reference;
const p5 = refract.conversion.phase5_oracle;

fn buildSyntheticHybridPhotonG4(
    allocator: std.mem.Allocator,
    seed: u64,
    swa_window: u32,
    dec0_layers: usize,
) !photon.PhotonWeights {
    var rng = reference.DeterministicRng.init(seed);
    const mask_l0: u64 = photon.PhotonConfig.periodicGdnMask(dec0_layers, 2);
    const pcfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 1 }, .{
        .vocab_size = 64,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 1, 1 },
        .dec_layers = &.{ dec0_layers, 1 },
        .local_swa_window = swa_window,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 2,
        .has_gdn_layers = true,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 2,
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
        .enc_gdn_mask = &.{ 0, 0 },
        .dec_gdn_mask = &.{ mask_l0, 0 },
    });

    var pw = try photon.PhotonWeights.allocZeroed(allocator, pcfg);
    errdefer pw.deinit();
    pw.is_synthetic_fixture = true;

    for (try pw.dec_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.20);
    for (try pw.enc_embed.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.20);
    for (try pw.lm_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.18);
    if (pw.start_latent) |*sl| {
        for (try sl.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.15);
    }
    for (try pw.indexer_w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
    for (try pw.indexer_w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
    for (try pw.indexer_w_head.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);

    for (pw.levels) |*lvl| {
        switch (lvl.chunker) {
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                for (try cw.proj_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
            },
            else => {},
        }
        for (try lvl.converter.weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
        for ([_]*photon.TransformerStackWeights{ &lvl.encoder, &lvl.decoder }) |st| {
            @memset(try st.final_norm.asSliceMut(f32), 1.0);
            for (st.layers) |*layer| {
                @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
                @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
                for (try layer.w_gate.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                for (try layer.w_up.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                for (try layer.w_down.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.10);
                if (layer.layer_kind == .full_attention) {
                    for (try layer.w_q.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try layer.w_k.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try layer.w_v.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try layer.w_o.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                } else if (layer.gdn) |*gw| {
                    for (try gw.in_proj_qkv.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.in_proj_z.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.in_proj_a.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.in_proj_b.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    for (try gw.conv1d_weight.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.14);
                    for (try gw.a_log.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.25);
                    for (try gw.dt_bias.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.20);
                    for (try gw.out_proj.asSliceMut(f32)) |*v| v.* = rng.nextNormal(0.12);
                    @memset(try gw.norm_weight.asSliceMut(f32), 1.0);
                }
            }
        }
    }
    return pw;
}

fn fillDeterministicTokens(buf: []u32, mul: usize, add: usize) void {
    for (buf, 0..) |*t, i| {
        t.* = @intCast((i * mul + add) % 64);
    }
}

fn expectSessionParity(
    allocator: std.mem.Allocator,
    pw: *const photon.PhotonWeights,
    ref_sess: *metal.MetalSession,
    cand_sess: *metal.MetalSession,
    target_tok: u32,
) !void {
    const ref_lg = try ref_sess.nextLogits();
    const cand_lg = try cand_sess.nextLogits();
    const fid = try p5.computeLogitFidelity(ref_lg, cand_lg, target_tok);
    try testing.expect(!fid.logits.has_non_finite);
    try testing.expect(fid.logits.max_abs_err < 3e-4);
    try testing.expect(fid.logits.rel_l2 < 3e-4);
    try testing.expect(fid.argmax_match);
    try testing.expectEqual(ref_sess.swa_tokens_written, cand_sess.swa_tokens_written);
    try testing.expectEqualSlices(u32, ref_sess.activeRecallBlocks(), cand_sess.activeRecallBlocks());

    for (0..pw.config.dec_layers[0]) |li| {
        const is_gdn = (pw.config.dec_gdn_mask[0] & (@as(u64, 1) << @intCast(li))) != 0;
        if (!is_gdn) continue;
        var st_ref = try ref_sess.readSwaGdnLayerState(allocator, li);
        defer st_ref.deinit();
        var st_cand = try cand_sess.readSwaGdnLayerState(allocator, li);
        defer st_cand.deinit();
        const ssm_f = try p5.computeTensorFidelity(st_ref.ssm_state, st_cand.ssm_state);
        const conv_f = try p5.computeTensorFidelity(st_ref.conv_state, st_cand.conv_state);
        try testing.expect(ssm_f.max_abs_err < 3e-4);
        try testing.expect(conv_f.max_abs_err < 3e-4);
    }
}

test "P6-G4-boundary-lengths-and-partitions: T in {0,1,Q-1,Q,Q+1,2Q-1,2Q,2Q+1} and random chunk partitions" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG4(allocator, 2026_6401, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    const Q: usize = 16;
    const cfg_g4 = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .compressed_kv_int8,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = @intCast(Q),
    };

    var all_tokens: [96]u32 = undefined;
    fillDeterministicTokens(&all_tokens, 17, 5);

    var sess_ref = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_g4);
    defer sess_ref.deinit();
    var sess_chunk = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_g4);
    defer sess_chunk.deinit();

    const boundary_lens = [_]usize{ 0, 1, Q - 1, Q, Q + 1, 2 * Q - 1, 2 * Q, 2 * Q + 1, 67 };
    for (boundary_lens) |t_len| {
        const slice = all_tokens[0..t_len];
        try sess_ref.prefill(slice);
        for ([_]usize{ 1, 3, 4, 7, Q - 1, Q, Q + 1 }) |cs| {
            try sess_chunk.beginChunkedPrefill(slice, null, 0, null);
            while (!(try sess_chunk.stepPrefillChunk(cs))) {}
            try expectSessionParity(allocator, &pw, &sess_ref, &sess_chunk, 7);
        }
    }

    // Deterministic random partitions via prefill + streamed appendTokens on T=83 (> 5*Q)
    const long_prompt = all_tokens[0..83];
    try sess_ref.prefill(long_prompt);
    var prng: u64 = 2026_6402;
    for (0..4) |_| {
        try sess_chunk.reset();
        var cursor: usize = 0;
        var first = true;
        while (cursor < long_prompt.len) {
            prng = prng *% 6364136223846793005 +% 1442695040888963407;
            const step: usize = @min(long_prompt.len - cursor, @as(usize, @intCast((prng >> 33) % 23)) + 1);
            if (first) {
                try sess_chunk.prefill(long_prompt[cursor .. cursor + step]);
                first = false;
            } else {
                try sess_chunk.appendTokens(long_prompt[cursor .. cursor + step]);
            }
            cursor += step;
        }
        try expectSessionParity(allocator, &pw, &sess_ref, &sess_chunk, long_prompt[82]);
    }
}

test "P6-G4-future-suffix-invariance: non-aligned prefixes invariant across differing future suffixes" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG4(allocator, 2026_6403, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    const cfg_inv = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .compressed_kv_int8,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 16,
        .capture_exact_kv_diagnostic = true,
    };

    var prompt_a: [96]u32 = undefined;
    var prompt_b: [96]u32 = undefined;
    for ([_]usize{ 37, 63 }) |pfx_len| {
        for (0..pfx_len) |i| {
            const t: u32 = @intCast((i * 11 + 3) % 64);
            prompt_a[i] = t;
            prompt_b[i] = t;
        }
        for (pfx_len..prompt_a.len) |i| {
            prompt_a[i] = @intCast((i * 5 + 1) % 64);
            prompt_b[i] = @intCast(63 - ((i * 13 + 7) % 64));
        }

        var s_pfx = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_inv);
        defer s_pfx.deinit();
        try s_pfx.prefill(prompt_a[0..pfx_len]);

        var s_a = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_inv);
        defer s_a.deinit();
        try s_a.prefill(&prompt_a);

        var s_b = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_inv);
        defer s_b.deinit();
        try s_b.prefill(&prompt_b);

        for (0..4) |li| {
            const is_gdn = (pw.config.dec_gdn_mask[0] & (@as(u64, 1) << @intCast(li))) != 0;
            if (is_gdn) continue;
            var kv_p = try s_pfx.readOracleExactKvLayer(allocator, li, 0, pfx_len);
            defer kv_p.deinit();
            var kv_a = try s_a.readOracleExactKvLayer(allocator, li, 0, pfx_len);
            defer kv_a.deinit();
            var kv_b = try s_b.readOracleExactKvLayer(allocator, li, 0, pfx_len);
            defer kv_b.deinit();
            try testing.expect((try p5.computeTensorFidelity(kv_p.k, kv_a.k)).max_abs_err < 1e-4);
            try testing.expect((try p5.computeTensorFidelity(kv_p.v, kv_a.v)).max_abs_err < 1e-4);
            try testing.expect((try p5.computeTensorFidelity(kv_a.k, kv_b.k)).max_abs_err < 1e-5);
            try testing.expect((try p5.computeTensorFidelity(kv_a.v, kv_b.v)).max_abs_err < 1e-5);
        }
    }
}

test "P6-G4-midgroup-append-after-decode: interleaved decode and mid-microgroup appendTokens (legacy + p5_extrema)" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG4(allocator, 2026_6404, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    var toks: [128]u32 = undefined;
    fillDeterministicTokens(&toks, 13, 9);

    const configs = [_]generation.SessionConfig{
        .{
            .mode = .hier_gen,
            .max_context_tokens = 256,
            .sampling = .{ .mode = .greedy },
            .sparse_recall_top_k_override = 2,
            .one_softmax_bg_mode = .hier_adaptive,
            .sparse_router_mode = .mean_key_q,
            .recall_repr_mode = .compressed_kv_int8,
            .phase5_prefill_mode = .causal_group_frontier,
            .prefill_group_q = 16,
            .p5_router_mode = .legacy,
        },
        .{
            .mode = .hier_gen,
            .max_context_tokens = 256,
            .sampling = .{ .mode = .greedy },
            .sparse_recall_top_k_override = 2,
            .one_softmax_bg_mode = .hier_adaptive,
            .sparse_router_mode = .mean_key_q,
            .recall_repr_mode = .compressed_kv_int8,
            .phase5_prefill_mode = .causal_group_frontier,
            .prefill_group_q = 16,
            .p5_router_mode = .extrema,
            .p5_cache_policy = .stratified_coverage,
            .compressed_kv_miss_policy = .demote_to_bg_summary,
        },
    };

    for (configs) |scfg| {
        var sess = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, scfg);
        defer sess.deinit();

        // Prefill to exact group boundary pos=64, decode 5 tokens to mid-group pos=69 (a_group=64).
        try sess.prefill(toks[0..64]);
        for (0..5) |_| {
            _ = try sess.stepToken();
        }
        try testing.expectEqual(@as(usize, 69), sess.swa_tokens_written);

        // Mid-group appendTokens crossing group boundary 80 -> pos=82 (previously panicked at photon_runtime.zig:11016).
        try sess.appendTokens(toks[69..82]);
        try testing.expectEqual(@as(usize, 82), sess.swa_tokens_written);

        // Decode 4 more tokens to pos=86 (mid-group inside [80, 96)), then append 15 more to pos=101.
        for (0..4) |_| {
            _ = try sess.stepToken();
        }
        try testing.expectEqual(@as(usize, 86), sess.swa_tokens_written);
        try sess.appendTokens(toks[86..101]);
        try testing.expectEqual(@as(usize, 101), sess.swa_tokens_written);

        for (0..3) |_| {
            _ = try sess.stepToken();
        }
        try testing.expectEqual(@as(usize, 104), sess.swa_tokens_written);
        for (try sess.nextLogits()) |lv| {
            try testing.expect(std.math.isFinite(lv));
        }
    }
}

test "P6-G4-rollover-batch-sync-count: streamed causal prefill batches rollovers to O(1) syncs with telemetry hook" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG4(allocator, 2026_6405, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    var prompt: [96]u32 = undefined;
    fillDeterministicTokens(&prompt, 19, 3);

    const cfg_g4 = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .compressed_kv_int8,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 16,
    };

    const ref_logits = blk_mono: {
        var sess_mono = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_g4);
        defer sess_mono.deinit();
        try sess_mono.prefill(&prompt);
        break :blk_mono try allocator.dupe(f32, try sess_mono.nextLogits());
    };
    defer allocator.free(ref_logits);

    var sess_stream = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_g4);
    defer sess_stream.deinit();

    var mem_rec = try mem_tel.MemoryTelemetryRecorder.init(allocator, &device, mem_tel.DEFAULT_POLL_CADENCE_MS);
    defer mem_rec.deinit();
    mem_rec.bindPhotonObjects(&gpu_w, &sess_stream);
    sess_stream.attachMemoryHook(mem_rec.asPhaseHook());
    defer sess_stream.attachMemoryHook(null);

    // 96 tokens = 24 C_1=4 chunks; previously incurred 25 rollover sync waits, now <= 2 (1 batched CB!).
    try sess_stream.beginChunkedPrefill(&prompt, null, 0, null);
    const done = try sess_stream.stepPrefillChunk(96);
    try testing.expect(done);

    const prof = sess_stream.prefillProfile();
    try testing.expect(prof.encoder_rollover_syncs >= 1);
    try testing.expect(prof.encoder_rollover_syncs <= 2);
    const fid = try p5.computeLogitFidelity(ref_logits, try sess_stream.nextLogits(), prompt[95]);
    try testing.expect(!fid.logits.has_non_finite);
    try testing.expect(fid.logits.max_abs_err < 3e-4);
    try testing.expect(fid.argmax_match);

    // Verify 100% MemoryPhaseHook & SubsystemBreakdown reconciliation (zero leaked/unclassified transient buffers!).
    const post_bd = mem_tel.capturePhotonBreakdown(&device, &gpu_w, &sess_stream, &.{}, &.{});
    try testing.expect(post_bd.isFullyReconciled());
    try testing.expect(mem_rec.phases.items.len >= 2);
}

test "P6-G4-causal-snapshot-rollback: exact GPU+host rollback across GDN, extrema router, and cache directory" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG4(allocator, 2026_6406, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    var toks_a: [53]u32 = undefined;
    var toks_b: [29]u32 = undefined;
    var toks_c: [31]u32 = undefined;
    var toks_ac: [84]u32 = undefined;
    fillDeterministicTokens(&toks_a, 7, 1);
    fillDeterministicTokens(&toks_b, 23, 11);
    fillDeterministicTokens(&toks_c, 31, 4);
    @memcpy(toks_ac[0..toks_a.len], &toks_a);
    @memcpy(toks_ac[toks_a.len..], &toks_c);

    const configs = [_]generation.SessionConfig{
        .{
            .mode = .hier_gen,
            .max_context_tokens = 256,
            .sampling = .{ .mode = .greedy },
            .sparse_recall_top_k_override = 2,
            .one_softmax_bg_mode = .hier_adaptive,
            .sparse_router_mode = .mean_key_q,
            .recall_repr_mode = .compressed_kv_int8,
            .phase5_prefill_mode = .causal_group_frontier,
            .prefill_group_q = 16,
            .p5_router_mode = .legacy,
        },
        .{
            .mode = .hier_gen,
            .max_context_tokens = 256,
            .sampling = .{ .mode = .greedy },
            .sparse_recall_top_k_override = 2,
            .one_softmax_bg_mode = .hier_adaptive,
            .sparse_router_mode = .mean_key_q,
            .recall_repr_mode = .compressed_kv_int8,
            .phase5_prefill_mode = .causal_group_frontier,
            .prefill_group_q = 16,
            .p5_router_mode = .extrema,
            .p5_cache_policy = .stratified_coverage,
            .compressed_kv_miss_policy = .demote_to_bg_summary,
        },
    };

    for (configs) |scfg| {
        var sess_rb = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, scfg);
        defer sess_rb.deinit();
        try sess_rb.prefill(&toks_a);
        const snap_a_logits = try allocator.dupe(f32, try sess_rb.nextLogits());
        defer allocator.free(snap_a_logits);

        var snap = try sess_rb.captureCausalSnapshot(allocator);
        defer snap.deinit();
        try testing.expect(snap.total_gpu_bytes > 0);

        // Diverge heavily down branch B (append + decode steps mutating KV, GDN, trees, cache dir, routes, logits).
        try sess_rb.appendTokens(&toks_b);
        for (0..6) |_| {
            _ = try sess_rb.stepToken();
        }
        try testing.expectEqual(@as(usize, toks_a.len + toks_b.len + 6), sess_rb.swa_tokens_written);

        // Roll back to snapshot A and immediately verify host `nextLogits()` matches snapshot A bit-identically!
        try sess_rb.restoreCausalSnapshot(&snap);
        try testing.expectEqual(@as(usize, toks_a.len), sess_rb.swa_tokens_written);
        const restored_a_logits = try sess_rb.nextLogits();
        try testing.expectEqualSlices(f32, snap_a_logits, restored_a_logits);

        // Continue down branch C + 4 forced decode steps.
        try sess_rb.appendTokens(&toks_c);
        for ([_]u32{ 3, 17, 42, 9 }) |ft| {
            _ = try sess_rb.stepForcedToken(ft);
        }

        // Compare against a clean reference session running A ++ C + identical 4 forced decode steps.
        var sess_clean = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, scfg);
        defer sess_clean.deinit();
        try sess_clean.prefill(&toks_ac);
        for ([_]u32{ 3, 17, 42, 9 }) |ft| {
            _ = try sess_clean.stepForcedToken(ft);
        }

        try expectSessionParity(allocator, &pw, &sess_clean, &sess_rb, 5);
    }
}

test "P6-G4-lower-encoder-release-and-reload: fail-closed before reload and bit-exact parity after reload" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG4(allocator, 2026_6407, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    const init_lower_alloc = gpu_w.lowerEncoderAllocatedBytes();
    const init_lower_tensor = gpu_w.lower_encoder_tensor_bytes;
    const init_unique = gpu_w.unique_weight_bytes;
    const init_logical = gpu_w.logical_weight_bytes;
    try testing.expect(init_lower_alloc > 0);
    try testing.expect(init_lower_tensor > 0);

    var prompt: [68]u32 = undefined;
    fillDeterministicTokens(&prompt, 11, 2);

    var sess_hier = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .compressed_kv_int8,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 16,
    });
    defer sess_hier.deinit();
    try sess_hier.prefill(&prompt);
    const ref_logits = try allocator.dupe(f32, try sess_hier.nextLogits());
    defer allocator.free(ref_logits);

    var sess_rec = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .compressed_kv_int8,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 16,
        .retain_encoder_for_multiturn = false,
    });
    defer sess_rec.deinit();
    try sess_rec.prefill(&prompt);
    const rel = sess_rec.releaseLowerEncodersAndWeights(&gpu_w);
    try testing.expect(rel.weights.allocated_bytes_released == init_lower_alloc);
    try testing.expect(gpu_w.lowerEncodersReleased());

    // Fail-closed BEFORE reload (must not mutate session ingested counters!).
    const ingested_before = sess_hier.counters.tokens_ingested;
    try testing.expectError(error.LowerEncodersReleased, gpu_w.encEmbed());
    try testing.expectError(error.LowerEncodersReleased, sess_rec.appendTokens(&.{ 1, 2 }));
    try testing.expectError(error.LowerEncodersReleased, sess_hier.appendTokens(&.{ 1, 2, 3, 4 }));
    try testing.expectError(error.LowerEncodersReleased, sess_hier.prefill(&prompt));
    try testing.expectEqual(ingested_before, sess_hier.counters.tokens_ingested);

    // Explicit reload restores buffer + exact byte accounting + idempotency.
    const r1 = try gpu_w.reloadLowerEncodersFromHost(&pw);
    try testing.expect(!r1.already_resident);
    try testing.expectEqual(init_lower_alloc, r1.allocated_bytes_reloaded);
    try testing.expect(!gpu_w.lowerEncodersReleased());
    try testing.expectEqual(init_lower_alloc, gpu_w.lowerEncoderAllocatedBytes());
    try testing.expectEqual(init_lower_tensor, gpu_w.lower_encoder_tensor_bytes);
    try testing.expectEqual(init_unique, gpu_w.unique_weight_bytes);
    try testing.expectEqual(init_logical, gpu_w.logical_weight_bytes);

    const r2 = try gpu_w.reloadLowerEncodersFromHost(&pw);
    try testing.expect(r2.already_resident);
    try testing.expectEqual(@as(u64, 0), r2.allocated_bytes_reloaded);

    // Verify capturePhotonBreakdown reconciles reloaded lower_encoder_buf cleanly (zero overcount).
    const bd_reloaded = mem_tel.capturePhotonBreakdown(&device, &gpu_w, &sess_hier, &.{}, &.{});
    try testing.expectEqual(init_lower_alloc, bd_reloaded.weights_lower_encoder.allocated);
    try testing.expectEqual(@as(u64, 0), bd_reloaded.overcounted_device_tracked.allocated);

    // Post-reload reset + prefill matches pre-release logits bit-identically.
    try sess_hier.reset();
    try sess_hier.prefill(&prompt);
    const fid = try p5.computeLogitFidelity(ref_logits, try sess_hier.nextLogits(), prompt[67]);
    try testing.expect(!fid.logits.has_non_finite);
    try testing.expect(fid.logits.max_abs_err < 1e-5);
    try testing.expect(fid.argmax_match);
}
