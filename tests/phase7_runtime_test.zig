const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const p6r = metal.photon_router_p6;
const photon = refract.photon;
const generation = refract.generation;
const reference = refract.reference;

fn buildSyntheticHybridPhotonP7(
    allocator: std.mem.Allocator,
    seed: u64,
    local_swa_window: u32,
    dec_layers: usize,
) !photon.PhotonWeights {
    var rng = reference.DeterministicRng.init(seed);
    const mask_l0: u64 = photon.PhotonConfig.periodicGdnMask(dec_layers, 2);
    const cfg = try photon.PhotonConfig.initLevels(&.{ 4, 4 }, &.{ 2, 1 }, .{
        .vocab_size = 64,
        .d_0_enc = 8,
        .d_model = 32,
        .d_ff = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 8,
        .enc_layers = &.{ 1, 1 },
        .dec_layers = &.{ dec_layers, 1 },
        .local_swa_window = local_swa_window,
        .sparse_recall_top_k = 3,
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

    var pw = try photon.PhotonWeights.allocZeroed(allocator, cfg);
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

fn maxAbsDiffF32(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn argmaxU32(logits: []const f32) u32 {
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

fn runWindowAndGetStats(
    sess: *metal.MetalSession,
    prompt: []const u32,
    cont: []const u32,
) !struct { delta: metal.MetalGpuStats, final_argmax: u32 } {
    try sess.reset();
    const before = sess.gpu_stats;
    try sess.prefill(prompt);
    for (cont) |tok| {
        _ = try sess.stepForcedToken(tok);
    }
    const after = sess.gpu_stats;
    const delta = try metal.MetalGpuStats.diffChecked(after, before);
    return .{
        .delta = delta,
        .final_argmax = argmaxU32(try sess.nextLogits()),
    };
}

fn expectDeterministicCountersEqual(a: metal.MetalGpuStats, b: metal.MetalGpuStats) !void {
    try testing.expectEqual(a.prefill_command_buffers, b.prefill_command_buffers);
    try testing.expectEqual(a.decode_command_buffers, b.decode_command_buffers);
    try testing.expectEqual(a.compressed_kv_hits, b.compressed_kv_hits);
    try testing.expectEqual(a.compressed_kv_misses, b.compressed_kv_misses);
    try testing.expectEqual(a.compressed_kv_bg_demoted_misses, b.compressed_kv_bg_demoted_misses);
    try testing.expectEqual(a.compressed_kv_fallback_blocks, b.compressed_kv_fallback_blocks);
    try testing.expectEqual(a.one_softmax_bg_chunks_attended, b.one_softmax_bg_chunks_attended);
    try testing.expectEqual(a.p6_eligible_blocks_sum, b.p6_eligible_blocks_sum);
    try testing.expectEqual(a.p6_shortlist_total, b.p6_shortlist_total);
    try testing.expectEqual(a.p6_shortlist_resident, b.p6_shortlist_resident);
    try testing.expectEqual(a.p6_selected_total, b.p6_selected_total);
    try testing.expectEqual(a.p6_selected_resident, b.p6_selected_resident);
    try testing.expectEqual(a.p6_selected_evicted, b.p6_selected_evicted);
    try testing.expectEqual(a.p6_delivered_exact_blocks, b.p6_delivered_exact_blocks);
    try testing.expectEqual(a.p6_delivered_bg_nodes, b.p6_delivered_bg_nodes);
    try testing.expectEqual(a.p6_bg_overflow_drops, b.p6_bg_overflow_drops);
}

test "P7-G1-counter-invariance: reset, repeat, permutation, snapshot rollback, diffChecked, and eviction telemetry" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_live = device.accounting.live_buffer_count;

    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        // 0. Negative test for MetalGpuStats.diffChecked regression detection
        {
            const before = metal.MetalGpuStats{ .compressed_kv_hits = 10, .p6_selected_resident = 5 };
            const after_bad = metal.MetalGpuStats{ .compressed_kv_hits = 9, .p6_selected_resident = 5 };
            try testing.expectError(error.CounterRegression, metal.MetalGpuStats.diffChecked(after_bad, before));
        }

        var pw = try buildSyntheticHybridPhotonP7(allocator, 2026_7101, 16, 4);
        defer pw.deinit();
        var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
        defer gpu_w.deinit();

    const cfg_g2b = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 3,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .p6_g2b_ckv_i8,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_kv_cache_cap_mib = 16,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 16,
        .p5_pin_sink_blocks = 1,
        .p5_cache_policy = .causal_salience_hybrid,
        .p6_router_subblock_count = 2,
        .p6_router_shortlist_alpha = 4,
        .p6_router_submodular_tau = 0.75,
        .p6_router_adaptive_cov_thresh = 0.0,
        .p6_router_k_min = 2,
        .p6_router_evicted_slack_bias = 0.0,
    };

    var prompt_a: [96]u32 = undefined;
    var prompt_b: [112]u32 = undefined;
    for (&prompt_a, 0..) |*t, i| t.* = @intCast((i * 11 + 3) % 64);
    for (&prompt_b, 0..) |*t, i| t.* = @intCast((i * 17 + 19) % 64);
    const cont_a = [_]u32{ 5, 13, 29, 41 };
    const cont_b = [_]u32{ 9, 21, 33, 45 };

    // 1. A alone on fresh session vs A twice on reused session (`total(A,A) == 2*total(A)`).
    var sess1 = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_g2b);
    defer sess1.deinit();
    const res_a1 = try runWindowAndGetStats(&sess1, &prompt_a, &cont_a);
    try testing.expect(res_a1.delta.p6_eligible_blocks_sum > 0);
    try testing.expect(res_a1.delta.p6_shortlist_total > 0);
    try testing.expectEqual(res_a1.delta.p6_shortlist_total, res_a1.delta.p6_shortlist_resident);
    try testing.expectEqual(res_a1.delta.p6_selected_total, res_a1.delta.p6_selected_resident);
    try testing.expectEqual(@as(u64, 0), res_a1.delta.p6_selected_evicted);
    try testing.expectEqual(res_a1.delta.p6_delivered_exact_blocks, res_a1.delta.compressed_kv_hits);
    try testing.expectEqual(res_a1.delta.p6_delivered_bg_nodes, res_a1.delta.one_softmax_bg_chunks_attended);

    const res_a2 = try runWindowAndGetStats(&sess1, &prompt_a, &cont_a);
    try expectDeterministicCountersEqual(res_a1.delta, res_a2.delta);
    try testing.expectEqual(res_a1.final_argmax, res_a2.final_argmax);
    try testing.expectEqual(res_a1.delta.compressed_kv_hits * 2, res_a1.delta.compressed_kv_hits + res_a2.delta.compressed_kv_hits);

    // 2. A/B vs B/A permutation invariance + fresh vs reused invariance.
    const res_b_after_a = try runWindowAndGetStats(&sess1, &prompt_b, &cont_b);

    var sess2 = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_g2b);
    defer sess2.deinit();
    const res_b_fresh = try runWindowAndGetStats(&sess2, &prompt_b, &cont_b);
    const res_a_after_b = try runWindowAndGetStats(&sess2, &prompt_a, &cont_a);

    try expectDeterministicCountersEqual(res_b_fresh.delta, res_b_after_a.delta);
    try expectDeterministicCountersEqual(res_a1.delta, res_a_after_b.delta);
    try testing.expectEqual(res_b_fresh.final_argmax, res_b_after_a.final_argmax);
    try testing.expectEqual(res_a1.final_argmax, res_a_after_b.final_argmax);

    // 3. Snapshot capture + decode + restore invariance (gpu_stats and router scratch restored).
    {
        try sess1.reset();
        try sess1.prefill(&prompt_a);
        var snap = try sess1.captureCausalSnapshot(allocator);
        defer snap.deinit();
        const stats_at_snap = sess1.gpu_stats;

        for (cont_a) |tok| _ = try sess1.stepForcedToken(tok);
        const logits_run1 = try allocator.dupe(f32, try sess1.nextLogits());
        defer allocator.free(logits_run1);
        const stats_after_run1 = try metal.MetalGpuStats.diffChecked(sess1.gpu_stats, stats_at_snap);

        try sess1.restoreCausalSnapshot(&snap);
        try expectDeterministicCountersEqual(stats_at_snap, sess1.gpu_stats);

        for (cont_a) |tok| _ = try sess1.stepForcedToken(tok);
        const stats_after_run2 = try metal.MetalGpuStats.diffChecked(sess1.gpu_stats, stats_at_snap);
        try expectDeterministicCountersEqual(stats_after_run1, stats_after_run2);
        try testing.expect(maxAbsDiffF32(logits_run1, try sess1.nextLogits()) <= 1e-5);
    }

    // 4. Intentional eviction under tight compressed-KV byte cap -> measurable shortlist availability miss
    //    (`p6_shortlist_total > p6_shortlist_resident`) while exact consumption remains resident-only.
    {
        var tight_cap_bytes: u64 = 0;
        var tight_slots: usize = 0;
        var cap_probe: u64 = 32 * 1024;
        while (cap_probe <= 2 * 1024 * 1024) : (cap_probe += 16 * 1024) {
            var s_probe = metal.MetalSession.initWithCompressedKvByteCap(allocator, &device, &kernels, &gpu_w, cfg_g2b, cap_probe) catch continue;
            const slots = s_probe.compressedKvPlan().slot_cap;
            s_probe.deinit();
            if (slots >= 1) {
                tight_cap_bytes = cap_probe;
                tight_slots = slots;
                break;
            }
        }
        try testing.expect(tight_slots >= 1);

        var cfg_ev = cfg_g2b;
        const ev_prompt_len = (tight_slots + 8) * 16;
        cfg_ev.max_context_tokens = @intCast(ev_prompt_len + 64);
        cfg_ev.p6_router_shortlist_alpha = 16; // wide shortlist so evicted blocks enter shortlist
        var sess_ev = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &device, &kernels, &gpu_w, cfg_ev, tight_cap_bytes);
        defer sess_ev.deinit();
        const actual_slots = sess_ev.compressedKvPlan().slot_cap;
        const actual_prompt_len = (actual_slots + 8) * 16;
        try testing.expect(actual_prompt_len <= cfg_ev.max_context_tokens);

        const long_prompt = try allocator.alloc(u32, actual_prompt_len);
        defer allocator.free(long_prompt);
        for (long_prompt, 0..) |*t, i| t.* = @intCast((i * 23 + 5) % 64);
        const ev_res = try runWindowAndGetStats(&sess_ev, long_prompt, &cont_b);

        try testing.expect(ev_res.delta.p6_eligible_blocks_sum > 0);
        try testing.expect(ev_res.delta.p6_shortlist_total > ev_res.delta.p6_shortlist_resident);
        try testing.expectEqual(ev_res.delta.p6_selected_total, ev_res.delta.p6_selected_resident);
        try testing.expectEqual(@as(u64, 0), ev_res.delta.p6_selected_evicted);
        try testing.expectEqual(ev_res.delta.p6_delivered_exact_blocks, ev_res.delta.p6_selected_resident);
    }
    }

    try testing.expectEqual(base_live, device.accounting.live_buffer_count);
}

test "P7-G1-layer-trace-record-replay-and-fail-closed: per-layer trace matches live routes/logits and FI_INT8_ALLHIT fails closed" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_live = device.accounting.live_buffer_count;

    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        var pw = try buildSyntheticHybridPhotonP7(allocator, 2026_7102, 16, 4);
        defer pw.deinit();
        var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
        defer gpu_w.deinit();

        const cfg_live = generation.SessionConfig{
            .mode = .hier_gen,
            .max_context_tokens = 256,
            .sampling = .{ .mode = .greedy },
            .sparse_recall_top_k_override = 3,
            .one_softmax_bg_mode = .hier_adaptive,
            .sparse_router_mode = .p6_g2b_ckv_i8,
            .recall_repr_mode = .compressed_kv_int8,
            .recall_kv_cache_cap_mib = 16,
            .phase5_prefill_mode = .causal_group_frontier,
            .prefill_group_q = 16,
            .p5_pin_sink_blocks = 1,
            .p5_cache_policy = .causal_salience_hybrid,
            .p6_router_subblock_count = 2,
            .p6_router_shortlist_alpha = 4,
            .p6_router_submodular_tau = 0.75,
            .p6_router_adaptive_cov_thresh = 0.0,
            .p6_router_k_min = 2,
            .p6_router_evicted_slack_bias = 0.0,
        };

        var prompt: [96]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 13 + 7) % 64);
        const cont = [_]u32{ 11, 22, 33, 44 };

        // 1. Live compressed G2-B session records per-layer trace across multi-microgroup prefill + 4 decode steps.
        var sess_live = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_live);
        defer sess_live.deinit();
        try testing.expectEqual(@as(usize, 2), sess_live.numFullAttnLayers());
        try sess_live.setLayerTraceRecording(true);

        var trace = metal.photon_runtime.RecordedLayerBlockTrace.init(allocator, sess_live.numFullAttnLayers());
        defer trace.deinit();

        try sess_live.prefill(&prompt);
        try sess_live.captureCurrentLayerTraceStep(prompt.len - 1, true, &trace);
        const live_pref_logits = try allocator.dupe(f32, try sess_live.nextLogits());
        defer allocator.free(live_pref_logits);

        var live_dec_logits: [cont.len][]f32 = undefined;
        var n_alloc_live: usize = 0;
        defer for (0..n_alloc_live) |i| allocator.free(live_dec_logits[i]);
        for (cont, 0..) |tok, si| {
            _ = try sess_live.stepForcedToken(tok);
            try sess_live.captureCurrentLayerTraceStep(prompt.len + si, false, &trace);
            live_dec_logits[si] = try allocator.dupe(f32, try sess_live.nextLogits());
            n_alloc_live += 1;
        }

        try testing.expect(trace.prefill_microgroup_steps.items.len >= 2);
        try testing.expectEqual(@as(usize, 1 + cont.len), trace.steps.items.len);
        for (0..2) |ord| {
            try testing.expect(trace.steps.items[0].counts[ord] > 0);
            try testing.expect(trace.steps.items[cont.len].counts[ord] > 0);
        }

        // 2. Open-loop compressed replay (`FC_open_loop` / `FI_int8_allhit`) reproduces per-layer routes & logits!
        var cfg_replay = cfg_live;
        cfg_replay.sparse_router_mode = .fixed_trace;
        cfg_replay.fail_closed_on_compressed_miss = true;
        var sess_replay = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_replay);
        defer sess_replay.deinit();
        sess_replay.setFixedLayerStepTrace(&trace);

        try sess_replay.prefill(&prompt);
        for (0..2) |ord| {
            const want = trace.steps.items[0].blocks[ord][0..trace.steps.items[0].counts[ord]];
            try testing.expectEqualSlices(u32, want, sess_replay.activeRecallBlocksForLayer(ord));
        }
        const rep_pref_logits = try sess_replay.nextLogits();
        try testing.expect(maxAbsDiffF32(live_pref_logits, rep_pref_logits) <= 2e-3);
        try testing.expectEqual(argmaxU32(live_pref_logits), argmaxU32(rep_pref_logits));

        for (cont, 0..) |tok, si| {
            _ = try sess_replay.stepForcedToken(tok);
            for (0..2) |ord| {
                const want = trace.steps.items[1 + si].blocks[ord][0..trace.steps.items[1 + si].counts[ord]];
                try testing.expectEqualSlices(u32, want, sess_replay.activeRecallBlocksForLayer(ord));
            }
            const rep_dec_logits = try sess_replay.nextLogits();
            try testing.expect(maxAbsDiffF32(live_dec_logits[si], rep_dec_logits) <= 2e-3);
            try testing.expectEqual(argmaxU32(live_dec_logits[si]), argmaxU32(rep_dec_logits));
        }

        // 3. Fail-closed on compressed KV miss (`FI_INT8_ALLHIT` negative guard):
        //    replaying a trace referencing an evicted block under tight cap MUST fail with `CompressedKvUnexpectedMiss`.
        var tight_cap_bytes: u64 = 0;
        var tight_slots: usize = 0;
        var cap_probe: u64 = 32 * 1024;
        while (cap_probe <= 2 * 1024 * 1024) : (cap_probe += 16 * 1024) {
            var s_probe = metal.MetalSession.initWithCompressedKvByteCap(allocator, &device, &kernels, &gpu_w, cfg_replay, cap_probe) catch continue;
            const slots = s_probe.compressedKvPlan().slot_cap;
            s_probe.deinit();
            if (slots >= 1) {
                tight_cap_bytes = cap_probe;
                tight_slots = slots;
                break;
            }
        }
        try testing.expect(tight_slots >= 1);
        const miss_prompt_len = (tight_slots + 8) * 16;
        const miss_prompt = try allocator.alloc(u32, miss_prompt_len);
        defer allocator.free(miss_prompt);
        for (miss_prompt, 0..) |*t, i| t.* = @intCast((i * 19 + 3) % 64);

        var cfg_fail = cfg_replay;
        cfg_fail.max_context_tokens = @intCast(miss_prompt_len + 64);
        cfg_fail.p5_cache_policy = .recency_ring;
        var sess_fail = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &device, &kernels, &gpu_w, cfg_fail, tight_cap_bytes);
        defer sess_fail.deinit();
        var miss_trace = metal.photon_runtime.RecordedLayerBlockTrace.init(allocator, 2);
        defer miss_trace.deinit();
        var step0 = metal.photon_runtime.RecordedLayerBlockStep{ .pos = miss_prompt_len - 1, .is_prefill = true, .num_layers = 2 };
        var step1 = metal.photon_runtime.RecordedLayerBlockStep{ .pos = miss_prompt_len, .is_prefill = false, .num_layers = 2 };
        // Under recency_ring with `tight_slots` capacity and `tight_slots + 8` blocks, block 1 is guaranteed evicted!
        for (0..2) |ord| {
            step0.counts[ord] = 2;
            step0.blocks[ord][0] = 0;
            step0.blocks[ord][1] = 1;
            step1.counts[ord] = 2;
            step1.blocks[ord][0] = 0;
            step1.blocks[ord][1] = 1;
        }
        try miss_trace.steps.append(allocator, step0);
        try miss_trace.steps.append(allocator, step1);
        sess_fail.setFixedLayerStepTrace(&miss_trace);
        try testing.expectError(error.CompressedKvUnexpectedMiss, sess_fail.prefill(miss_prompt));

        // 4. Decoupled `Q_tile=64, Q_route=16` (`OP-P6-Bal` cadence) live record -> `Q=16, Q_route=0` replay:
        //    verifies all sub-group anchors inside a 64-token tile are recorded and replayed with exact route & logit parity!
        {
            var pw_q64 = try buildSyntheticHybridPhotonP7(allocator, 2026_7103, 64, 4);
            defer pw_q64.deinit();
            var gpu_w64 = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw_q64, .{ .storage_mode = .shared });
            defer gpu_w64.deinit();

            var cfg_dec_live = cfg_live;
            cfg_dec_live.max_context_tokens = 256;
            cfg_dec_live.prefill_group_q = 64;
            cfg_dec_live.p6_prefill_route_q = 16;

            var prompt_q64: [192]u32 = undefined;
            for (&prompt_q64, 0..) |*t, i| t.* = @intCast((i * 7 + 11) % 64);

            var s_dec_live = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w64, cfg_dec_live);
            defer s_dec_live.deinit();
            try s_dec_live.setLayerTraceRecording(true);

            var trace_q64 = metal.photon_runtime.RecordedLayerBlockTrace.init(allocator, s_dec_live.numFullAttnLayers());
            defer trace_q64.deinit();

            try s_dec_live.prefill(&prompt_q64);
            try s_dec_live.captureCurrentLayerTraceStep(prompt_q64.len - 1, true, &trace_q64);
            const dec_pref_logits = try allocator.dupe(f32, try s_dec_live.nextLogits());
            defer allocator.free(dec_pref_logits);

            var dec_step_logits: [cont.len][]f32 = undefined;
            var n_dec_alloc: usize = 0;
            defer for (0..n_dec_alloc) |i| allocator.free(dec_step_logits[i]);
            for (cont, 0..) |tok, si| {
                _ = try s_dec_live.stepForcedToken(tok);
                try s_dec_live.captureCurrentLayerTraceStep(prompt_q64.len + si, false, &trace_q64);
                dec_step_logits[si] = try allocator.dupe(f32, try s_dec_live.nextLogits());
                n_dec_alloc += 1;
            }

            // Tile [128..192) has 4 sub-group anchors (128, 144, 160, 176), plus tile [64..128) has anchors (80, 96, 112) with elig > 0 => 7 sub-group anchors!
            try testing.expectEqual(@as(usize, 7), trace_q64.prefill_microgroup_steps.items.len);
            const expected_anchors = [_]usize{ 80, 96, 112, 128, 144, 160, 176 };
            for (expected_anchors, 0..) |want_pos, ai| {
                try testing.expectEqual(want_pos, trace_q64.prefill_microgroup_steps.items[ai].pos);
            }

            // Replay at `Q=16, Q_route=0` matching every recorded sub-group anchor!
            var cfg_dec_rep = cfg_dec_live;
            cfg_dec_rep.sparse_router_mode = .fixed_trace;
            cfg_dec_rep.prefill_group_q = 16;
            cfg_dec_rep.p6_prefill_route_q = 0;
            cfg_dec_rep.fail_closed_on_compressed_miss = true;

            var s_dec_rep = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w64, cfg_dec_rep);
            defer s_dec_rep.deinit();
            s_dec_rep.setFixedLayerStepTrace(&trace_q64);

            try s_dec_rep.prefill(&prompt_q64);
            for (0..2) |ord| {
                const want = trace_q64.steps.items[0].blocks[ord][0..trace_q64.steps.items[0].counts[ord]];
                try testing.expectEqualSlices(u32, want, s_dec_rep.activeRecallBlocksForLayer(ord));
            }
            const rep_q64_pref = try s_dec_rep.nextLogits();
            try testing.expect(maxAbsDiffF32(dec_pref_logits, rep_q64_pref) <= 2e-3);
            try testing.expectEqual(argmaxU32(dec_pref_logits), argmaxU32(rep_q64_pref));

            for (cont, 0..) |tok, si| {
                _ = try s_dec_rep.stepForcedToken(tok);
                for (0..2) |ord| {
                    const want = trace_q64.steps.items[1 + si].blocks[ord][0..trace_q64.steps.items[1 + si].counts[ord]];
                    try testing.expectEqualSlices(u32, want, s_dec_rep.activeRecallBlocksForLayer(ord));
                }
                const rep_q64_dec = try s_dec_rep.nextLogits();
                try testing.expect(maxAbsDiffF32(dec_step_logits[si], rep_q64_dec) <= 2e-3);
                try testing.expectEqual(argmaxU32(dec_step_logits[si]), argmaxU32(rep_q64_dec));
            }
        }
    }

    try testing.expectEqual(base_live, device.accounting.live_buffer_count);
}

test "P7-G1-quantization-guard-source-key-bound: CPU & Metal verify 0.00345 nats ties-to-even gap vs source-key outward bound" {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_live = device.accounting.live_buffer_count;

    {
        var kernels = try metal.PhotonKernelLib.init(&device);
        defer kernels.deinit();

        const num_blocks: usize = 3; // block 0 = exact tie 0.50; block 1 = below tie 0.499; block 2 = above tie 0.501
        const block_size: usize = 16;
        const subblock_count: usize = 2; // B_sub = 8
        const n_heads: usize = 1;
        const n_kv_heads: usize = 1;
        const head_dim: usize = 4; // >=4 for float4/char4 alignment; coords 2..3 are 0.0
        const kv_stride = n_kv_heads * head_dim;
        const total_toks = num_blocks * block_size;

        // Construct Section 3.4 adversarial 8-row sub-block repeated twice for B=16:
        //   7 rows = (x_coord, 1.0, 0, 0), 1 row = (x_coord, 1.27, 0, 0)
        //   - Block 0 (x=0.500): on rows 0..6, 0.5 / (1.0/127) = 63.5 -> rint = 64 -> deq = 64/127 = 0.5039370 > 0.5000005!
        //   - Block 1 (x=0.4999): just below tie: 0.4999 * 127 = 63.487 -> rint = 63 -> deq = 63/127 = 0.4960630 < 0.5000005
        //   - Block 2 (x=0.5000004): just above tie (still inside ceil bin 50*0.01000001 = 0.5000005):
        //     0.5000004 * 127 = 63.50005 -> rint = 64 -> deq = 64/127 = 0.5039370 > 0.5000005 (+0.00345 nats gap!)
        const x_vals = [num_blocks]f32{ 0.500, 0.4999, 0.5000004 };
        const k_tokens = try allocator.alloc(f32, total_toks * kv_stride);
        defer allocator.free(k_tokens);
        @memset(k_tokens, 0.0);
        for (0..num_blocks) |blk| {
            for (0..subblock_count) |sb| {
                for (0..8) |row| {
                    const tok = blk * block_size + sb * 8 + row;
                    const off = tok * kv_stride;
                    k_tokens[off + 0] = x_vals[blk];
                    k_tokens[off + 1] = if (row < 7) 1.0 else 1.27;
                }
            }
        }
        // Choose q = (sqrt(head_dim), 0, 0, 0) so dot(q, k) / sqrt(head_dim) == k[0] exactly.
        const q_host = [head_dim]f32{ @sqrt(@as(f32, @floatFromInt(head_dim))), 0.0, 0.0, 0.0 };

        // 1. CPU source-key outward bound vs CPU resident INT8 (rint ties-to-even) token LSE.
        var ext_cpu = try p6r.buildCertifiedExtremaI8(allocator, k_tokens, num_blocks, block_size, subblock_count, n_kv_heads, head_dim);
        defer ext_cpu.deinit();

        var cpu_s1_ub: [num_blocks]f64 = undefined;
        var cpu_s2_i8_lse: [num_blocks]f64 = undefined;
        for (0..num_blocks) |blk| {
            const b = p6r.scoreBlockExtremaI8Head(&q_host, ext_cpu.k_min_i8, ext_cpu.k_max_i8, ext_cpu.scales, blk, 0, block_size, subblock_count, n_kv_heads, head_dim);
            cpu_s1_ub[blk] = b.log_mass_ub;

            // Exact resident INT8 quantization matching `quantize_kv_blocks_i8_f32` (`rint`, scale = max(absmax/127, 1e-8)).
            var max_s: f64 = -std.math.inf(f64);
            var scores: [block_size]f64 = undefined;
            for (0..block_size) |s| {
                const off = (blk * block_size + s) * kv_stride;
                const amax = @max(@abs(k_tokens[off + 0]), @abs(k_tokens[off + 1]));
                const sc: f32 = @max(amax / 127.0, 1.0e-8);
                const q0: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(@as(f32, k_tokens[off + 0] / sc)))), -127, 127);
                // Ties-to-even (`@floor(x + 0.5)` with even tie break) for exact 63.5 -> 64:
                const raw = k_tokens[off + 0] / sc;
                const floor_r = @floor(raw);
                const frac = raw - floor_r;
                const rint_f: f32 = if (frac > 0.5)
                    floor_r + 1.0
                else if (frac < 0.5)
                    floor_r
                else if (@mod(floor_r, 2.0) == 0.0)
                    floor_r
                else
                    floor_r + 1.0;
                _ = q0;
                const q0_even: f32 = std.math.clamp(rint_f, -127.0, 127.0);
                const deq0: f64 = @as(f64, q0_even * sc);
                scores[s] = deq0;
                if (deq0 > max_s) max_s = deq0;
            }
            var sum_e: f64 = 0.0;
            for (scores) |sc| sum_e += @exp(sc - max_s);
            cpu_s2_i8_lse[blk] = max_s + @log(sum_e);
        }

        // Exact Section 3.4 tie gap: resident INT8 LSE exceeds source-key outward bound by ~0.00345 nats!
        const cpu_gap_tie = cpu_s2_i8_lse[0] - cpu_s1_ub[0];
        try testing.expect(cpu_gap_tie > 0.0033 and cpu_gap_tie < 0.0036);
        // Below-tie (0.4999 -> rounds down to 63): resident INT8 LSE stays strictly below source-key bound.
        try testing.expect(cpu_s2_i8_lse[1] < cpu_s1_ub[1]);
        // Above-tie (0.5000004 -> rounds up to 64 inside the same outward bin 50): reproduces the ~0.00345 nats positive gap.
        const cpu_gap_above = cpu_s2_i8_lse[2] - cpu_s1_ub[2];
        try testing.expect(cpu_gap_above > 0.0033 and cpu_gap_above < 0.0036);

        // 2. Metal GPU parity: `build_kv_extrema_i8_f32` + `p6_stage1_score_extrema_i8_f32` vs
        //    `quantize_kv_blocks_i8_f32` + `p6_stage2_score_shortlist_ckv_i8_f32`.
        var k_buf = try device.allocShared(k_tokens.len * @sizeOf(f32));
        defer k_buf.deinit();
        try k_buf.writeSlice(f32, k_tokens);
        var v_buf = try device.allocShared(k_tokens.len * @sizeOf(f32));
        defer v_buf.deinit();
        @memset(try v_buf.asBytesMut(), 0);
        var q_buf = try device.allocShared(q_host.len * @sizeOf(f32));
        defer q_buf.deinit();
        try q_buf.writeSlice(f32, &q_host);

        const ext_entries = num_blocks * subblock_count;
        var ext_min = try device.allocShared(ext_entries * kv_stride);
        defer ext_min.deinit();
        var ext_max = try device.allocShared(ext_entries * kv_stride);
        defer ext_max.deinit();
        var ext_sc = try device.allocShared(ext_entries * n_kv_heads * @sizeOf(f32));
        defer ext_sc.deinit();

        var ckv_k = try device.allocShared(total_toks * kv_stride);
        defer ckv_k.deinit();
        var ckv_v = try device.allocShared(total_toks * kv_stride);
        defer ckv_v.deinit();
        var ckv_ks = try device.allocShared(total_toks * n_kv_heads * @sizeOf(f32));
        defer ckv_ks.deinit();
        var ckv_vs = try device.allocShared(total_toks * n_kv_heads * @sizeOf(f32));
        defer ckv_vs.deinit();

        const slot_ids = [_]u32{ 0, 1, 2 };
        var dst_slots = try device.allocShared(slot_ids.len * @sizeOf(u32));
        defer dst_slots.deinit();
        try dst_slots.writeSlice(u32, &slot_ids);

        var s1_out = try device.allocShared(n_heads * num_blocks * @sizeOf(f32));
        defer s1_out.deinit();
        var sl_cnt = try device.allocShared(@sizeOf(u32));
        defer sl_cnt.deinit();
        try sl_cnt.writeSlice(u32, &[_]u32{num_blocks});
        var s2_out = try device.allocShared(n_heads * num_blocks * @sizeOf(f32));
        defer s2_out.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();

            try kernels.encodeBuildKvExtremaI8(
                &enc,
                metal.BufferSlice.whole(&k_buf),
                metal.BufferSlice.whole(&ext_min),
                metal.BufferSlice.whole(&ext_max),
                metal.BufferSlice.whole(&ext_sc),
                0,
                0,
                num_blocks,
                block_size,
                subblock_count,
                0,
                n_kv_heads,
                head_dim,
            );
            try kernels.encodeQuantizeKvBlocksI8(
                &enc,
                metal.BufferSlice.whole(&k_buf),
                metal.BufferSlice.whole(&v_buf),
                metal.BufferSlice.whole(&dst_slots),
                metal.BufferSlice.whole(&ckv_k),
                metal.BufferSlice.whole(&ckv_v),
                metal.BufferSlice.whole(&ckv_ks),
                metal.BufferSlice.whole(&ckv_vs),
                0,
                num_blocks,
                block_size,
                0,
                n_kv_heads,
                head_dim,
            );
            enc.memoryBarrier();
            try kernels.encodeP6Stage1ScoreExtremaI8(
                &enc,
                metal.BufferSlice.whole(&q_buf),
                metal.BufferSlice.whole(&ext_min),
                metal.BufferSlice.whole(&ext_max),
                metal.BufferSlice.whole(&ext_sc),
                metal.BufferSlice.whole(&s1_out),
                num_blocks,
                block_size,
                subblock_count,
                n_heads,
                n_kv_heads,
                head_dim,
            );
            enc.memoryBarrier();
            try kernels.encodeP6Stage2ScoreShortlistCkvI8(
                &enc,
                metal.BufferSlice.whole(&q_buf),
                metal.BufferSlice.whole(&ckv_k),
                metal.BufferSlice.whole(&ckv_ks),
                metal.BufferSlice.whole(&s1_out),
                metal.BufferSlice.whole(&dst_slots),
                metal.BufferSlice.whole(&dst_slots),
                metal.BufferSlice.whole(&sl_cnt),
                metal.BufferSlice.whole(&s2_out),
                num_blocks,
                num_blocks,
                block_size,
                n_heads,
                n_kv_heads,
                head_dim,
                0.0,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "p7_g1_quant_guard_test");
        }

        const gpu_s1 = try s1_out.asSliceConst(f32);
        const gpu_s2 = try s2_out.asSliceConst(f32);
        for (0..num_blocks) |blk| {
            try testing.expect(@abs(@as(f64, gpu_s1[blk]) - cpu_s1_ub[blk]) <= 1e-4);
            try testing.expect(@abs(@as(f64, gpu_s2[blk]) - cpu_s2_i8_lse[blk]) <= 1e-4);
        }
        const gpu_gap_tie = @as(f64, gpu_s2[0]) - @as(f64, gpu_s1[0]);
        try testing.expect(gpu_gap_tie > 0.0033 and gpu_gap_tie < 0.0036);
        try testing.expect(gpu_s2[1] < gpu_s1[1]);
        try testing.expect(gpu_s2[2] > gpu_s1[2]);
    }

    try testing.expectEqual(base_live, device.accounting.live_buffer_count);
}
