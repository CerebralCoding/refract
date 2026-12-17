const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const photon = refract.photon;
const metal = refract.metal;
const rt = metal.photon_runtime;
const router_p5 = metal.photon_router_p5;
const cache_p5 = metal.photon_cache_policy_p5;
const generation = refract.generation;
const reference = refract.reference;
const p5 = refract.conversion.phase5_oracle;
const Phase5RouterMode = generation.session.Phase5RouterMode;
const Phase5CachePolicy = generation.session.Phase5CachePolicy;
const CompressedKvMissPolicy = generation.session.CompressedKvMissPolicy;

fn buildSyntheticHybridPhotonG3(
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
        .sparse_recall_top_k = 4,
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

// ============================================================================
// CPU Acceptance Tests (AWSP-P5-G3-RUNTIME-CPU)
// ============================================================================

test "AWSP-P5-G3-RUNTIME-CPU: config enums, slot mapping, and memory accounting helpers" {
    try testing.expectEqual(Phase5RouterMode.legacy, Phase5RouterMode.parse("legacy").?);
    try testing.expectEqual(Phase5RouterMode.extrema, Phase5RouterMode.parse("extrema").?);
    try testing.expectEqual(Phase5RouterMode.pool_max_extrema, Phase5RouterMode.parse("pool_max_extrema").?);
    try testing.expectEqual(Phase5RouterMode.pool_lse_extrema, Phase5RouterMode.parse("pool_lse_extrema").?);
    try testing.expectEqual(Phase5RouterMode.two_stage_rerank, Phase5RouterMode.parse("two_stage_rerank").?);
    try testing.expect(Phase5RouterMode.parse("invalid") == null);
    try testing.expect(!Phase5RouterMode.legacy.isExtrema());
    try testing.expect(Phase5RouterMode.extrema.isExtrema());

    try testing.expectEqual(Phase5CachePolicy.recency_ring, Phase5CachePolicy.parse("recency_ring").?);
    try testing.expectEqual(Phase5CachePolicy.stratified_coverage, Phase5CachePolicy.parse("stratified_coverage").?);
    try testing.expectEqual(Phase5CachePolicy.causal_salience_coverage, Phase5CachePolicy.parse("causal_salience_coverage").?);
    try testing.expect(Phase5CachePolicy.parse("invalid") == null);

    try testing.expectEqual(router_p5.ScoringPolicy.single_query_extrema, rt.p5RouterScoringPolicy(.extrema));
    try testing.expectEqual(router_p5.ScoringPolicy.pool_max_extrema, rt.p5RouterScoringPolicy(.pool_max_extrema));
    try testing.expectEqual(router_p5.ScoringPolicy.pool_lse_extrema, rt.p5RouterScoringPolicy(.pool_lse_extrema));
    try testing.expectEqual(router_p5.ScoringPolicy.two_stage_rerank, rt.p5RouterScoringPolicy(.two_stage_rerank));
    try testing.expectEqual(cache_p5.RetentionPolicy.stratified_coverage, rt.p5CacheRetentionPolicy(.stratified_coverage));
    try testing.expectEqual(cache_p5.RetentionPolicy.causal_salience_coverage, rt.p5CacheRetentionPolicy(.causal_salience_coverage));

    // Bg summary slot translation across levels 0..3 + fail-closed on unsupported level
    try testing.expectEqual(@as(?u32, 7), rt.p5NodeToBgSlot(0, 7, 100, 110, 115));
    try testing.expectEqual(@as(?u32, 102), rt.p5NodeToBgSlot(1, 2, 100, 110, 115));
    try testing.expectEqual(@as(?u32, 111), rt.p5NodeToBgSlot(2, 1, 100, 110, 115));
    try testing.expectEqual(@as(?u32, 115), rt.p5NodeToBgSlot(3, 0, 100, 110, 115));
    try testing.expectEqual(@as(?u32, null), rt.p5NodeToBgSlot(4, 0, 100, 110, 115));
    try testing.expectEqual(@as(?u32, null), rt.p5NodeToBgSlot(1, 0, 0, 0, 0));
}

test "AWSP-P5-G3-RUNTIME-CPU: extrema tree upper bound, adaptive K stopping, and zero future leakage" {
    const allocator = testing.allocator;
    var rng = reference.DeterministicRng.init(2026_5301);

    const B: usize = 16;
    const n_heads: usize = 4;
    const n_kv_heads: usize = 2;
    const head_dim: usize = 8;
    const kv_dim = n_kv_heads * head_dim;
    const q_dim = n_heads * head_dim;
    const elig_blks: usize = 20;

    var tree = try router_p5.ExtremaSummaryTree.init(allocator, rt.BG_TREE_FANOUT, B, n_kv_heads, head_dim);
    defer tree.deinit();
    var pool = try router_p5.CausalQueryPool.init(allocator, 8, n_heads, head_dim);
    defer pool.deinit();

    // Synthesize 20 post-RoPE blocks with a strong needle embedded in block 5!
    const all_k = try allocator.alloc(f32, elig_blks * B * kv_dim);
    defer allocator.free(all_k);
    const all_v = try allocator.alloc(f32, elig_blks * B * kv_dim);
    defer allocator.free(all_v);
    for (all_k) |*v| v.* = rng.nextNormal(0.35);
    for (all_v) |*v| v.* = rng.nextNormal(0.35);

    var q_needle: [q_dim]f32 = undefined;
    for (&q_needle) |*v| v.* = rng.nextNormal(1.2);
    // Embed needle span in block 5 strongly aligned with head 0 of q_needle so its
    // conservative Jensen lower bound Z_E dominates the remaining frontier upper bound Z_F_ub.
    for (4..10) |slot| {
        const needle_tok = 5 * B + slot;
        for (0..head_dim) |c| {
            all_k[needle_tok * kv_dim + c] = q_needle[c] * 8.0;
        }
    }

    for (0..elig_blks) |b| {
        const off = b * B * kv_dim;
        _ = try tree.appendBlock(all_k[off .. off + B * kv_dim], all_v[off .. off + B * kv_dim], B);
    }
    try pool.push(320, &q_needle);

    try testing.expect(rt.p5ExtremaTreeMemoryBytes(&tree) > 0);
    try testing.expect(rt.p5QueryPoolMemoryBytes(&pool) > 0);

    // 1. Strict upper-bound check across EVERY node at EVERY level of the tree!
    const scale = router_p5.attentionScale(head_dim);
    const gsize = n_heads / n_kv_heads;
    for (0..tree.height()) |lvl| {
        for (0..tree.levelCount(lvl)) |ni| {
            const view = tree.nodeView(.{ .level = @intCast(lvl), .index = @intCast(ni) });
            const nb = router_p5.scoreNodeGqa(view, &q_needle, n_heads, n_kv_heads, head_dim, .max_head, 1.0, .{});
            var exact_max: f64 = -std.math.inf(f64);
            for (view.tok_start..view.tok_end) |t| {
                for (0..n_heads) |hi| {
                    const kh = hi / gsize;
                    var dot: f64 = 0.0;
                    for (0..head_dim) |c| {
                        dot += @as(f64, q_needle[hi * head_dim + c]) * @as(f64, all_k[(t * n_kv_heads + kh) * head_dim + c]);
                    }
                    exact_max = @max(exact_max, dot * scale);
                }
            }
            try testing.expect(nb.upper_logit + 1e-6 >= exact_max);
        }
    }

    // 2. Adaptive K stopping: strong needle in block 5 makes Z_E dominate Z_F_ub after K=1 -> early stop!
    var out_exact_adapt: [8]u32 = @splat(0);
    var out_bg_adapt: [64]router_p5.BgFrontierNode = undefined;
    const pinned = [_]u32{0};
    const res_adapt = try router_p5.refineDisjointFrontier(
        allocator,
        &tree,
        &pool,
        elig_blks,
        &pinned,
        .{
            .policy = .single_query_extrema,
            .v_max = 256,
            .k_min = 1,
            .k_max = 8,
            .m_max = 64,
            .adaptive_mass_threshold = 0.25,
            .max_query_step = 320,
        },
        &out_exact_adapt,
        &out_bg_adapt,
    );
    try testing.expect(res_adapt.selected_exact_blocks >= 1);
    try testing.expect(res_adapt.selected_exact_blocks < 8);
    try testing.expectEqual(router_p5.BudgetHitReason.adaptive_threshold, res_adapt.budget_hit_reason);
    // Needle block 5 MUST be selected!
    var found_needle = false;
    for (out_exact_adapt[0..res_adapt.selected_exact_blocks]) |b| {
        if (b == 5) found_needle = true;
    }
    try testing.expect(found_needle);

    // 3. Zero future leakage: append 12 future blocks AND push a future query at step 999 ->
    //    re-running refineDisjointFrontier(elig_blks=20, max_query_step=320) MUST be 100% BIT-IDENTICAL!
    for (0..12) |_| {
        var fk: [B * kv_dim]f32 = undefined;
        var fv: [B * kv_dim]f32 = undefined;
        for (&fk) |*v| v.* = rng.nextNormal(25.0);
        for (&fv) |*v| v.* = rng.nextNormal(25.0);
        _ = try tree.appendBlock(&fk, &fv, B);
    }
    var q_future: [q_dim]f32 = undefined;
    for (&q_future) |*v| v.* = -q_needle[0] * 100.0;
    try pool.push(999, &q_future);

    var out_exact_after: [8]u32 = @splat(0);
    var out_bg_after: [64]router_p5.BgFrontierNode = undefined;
    const res_after = try router_p5.refineDisjointFrontier(
        allocator,
        &tree,
        &pool,
        elig_blks,
        &pinned,
        .{
            .policy = .single_query_extrema,
            .v_max = 256,
            .k_min = 1,
            .k_max = 8,
            .m_max = 64,
            .adaptive_mass_threshold = 0.25,
            .max_query_step = 320,
        },
        &out_exact_after,
        &out_bg_after,
    );
    try testing.expectEqual(res_adapt.selected_exact_blocks, res_after.selected_exact_blocks);
    try testing.expectEqual(res_adapt.emitted_bg_nodes, res_after.emitted_bg_nodes);
    try testing.expectEqualSlices(u32, out_exact_adapt[0..res_adapt.selected_exact_blocks], out_exact_after[0..res_after.selected_exact_blocks]);
    for (0..res_adapt.emitted_bg_nodes) |i| {
        try testing.expectEqual(out_bg_adapt[i].level, out_bg_after[i].level);
        try testing.expectEqual(out_bg_adapt[i].node_index, out_bg_after[i].node_index);
        try testing.expectEqual(out_bg_adapt[i].log_weight, out_bg_after[i].log_weight);
    }
}

test "AWSP-P5-G3-RUNTIME-CPU: stratified and causal_salience cache policies preserve distant blocks vs recency_ring" {
    const allocator = testing.allocator;
    const total_slots: usize = 12;
    const total_blks: usize = 64;
    const bytes_per_slot: u64 = 532_480;

    var dir_rec = try cache_p5.HistoricalCacheDirectory.init(allocator, .{
        .policy = .recency_ring,
        .budget = cache_p5.CacheBudget.autoPartition(.recency_ring, total_slots, 1, 8, bytes_per_slot),
    });
    defer dir_rec.deinit();

    var dir_strat = try cache_p5.HistoricalCacheDirectory.init(allocator, .{
        .policy = .stratified_coverage,
        .budget = cache_p5.CacheBudget.autoPartition(.stratified_coverage, total_slots, 1, 8, bytes_per_slot),
    });
    defer dir_strat.deinit();

    var dir_sal = try cache_p5.HistoricalCacheDirectory.init(allocator, .{
        .policy = .causal_salience_coverage,
        .budget = cache_p5.CacheBudget.autoPartition(.causal_salience_coverage, total_slots, 1, 8, bytes_per_slot),
    });
    defer dir_sal.deinit();

    // All three policies operate under identical slot and byte caps!
    try testing.expectEqual(try dir_rec.config.budget.historicalPayloadBytes(), try dir_strat.config.budget.historicalPayloadBytes());
    try testing.expectEqual(try dir_rec.config.budget.historicalPayloadBytes(), try dir_sal.config.budget.historicalPayloadBytes());

    // Stream 64 blocks, with causal salience accesses on distant block 3 at steps 6, 24, and 48.
    for (0..total_blks) |b| {
        const step: u64 = @intCast(b);
        _ = try dir_rec.ingestBlock(b, step);
        _ = try dir_strat.ingestBlock(b, step);
        _ = try dir_sal.ingestBlock(b, step);
        if (b == 6 or b == 24 or b == 48) {
            _ = try dir_sal.recordCausalSalience(step, 3, 2.5, true);
        }
    }

    // Count distant non-sink resident blocks `b in [1 .. 45)` (far older than recent ring window [57..64)!).
    var dist_rec: usize = 0;
    var dist_strat: usize = 0;
    var dist_sal: usize = 0;
    for (1..45) |b| {
        if (dir_rec.lookup(b).hit) dist_rec += 1;
        if (dir_strat.lookup(b).hit) dist_strat += 1;
        if (dir_sal.lookup(b).hit) dist_sal += 1;
    }
    try testing.expectEqual(@as(usize, 0), dist_rec);
    try testing.expect(dist_strat >= 2);
    try testing.expect(dist_sal >= 2);
    try testing.expect(dir_sal.lookup(3).hit);
    // Sink block 0 is pinned in all three policies.
    try testing.expect(dir_rec.lookup(0).hit);
    try testing.expect(dir_strat.lookup(0).hit);
    try testing.expect(dir_sal.lookup(0).hit);

    // Compile-time semantic type-check of all GPU tests (zero GPU execution in CPU test!).
    _ = &gpuTestExtremaTreeUpperBoundOnGpuKeys;
    _ = &gpuTestAdaptiveKAndQueryPoolOnMetalSession;
    _ = &gpuTestCacheRetentionPoliciesOnMetalSession;
    _ = &gpuTestMissDemotionOnMetalSession;
    _ = &gpuTestFinalTokenExactRoutingQ64;
}

fn verifyDisjointCoverStrictOnce(
    elig_blocks: usize,
    resident_exact: []const u32,
    frontier_ids: []const u32,
    l1_base: usize,
    l2_base: usize,
    allocator: std.mem.Allocator,
) !void {
    const cover = try allocator.alloc(u32, elig_blocks);
    defer allocator.free(cover);
    @memset(cover, 0);

    for (resident_exact) |b| {
        try testing.expect(b < elig_blocks);
        cover[b] += 1;
    }
    for (frontier_ids) |nid| {
        if (nid < l1_base) {
            try testing.expect(nid < elig_blocks);
            cover[nid] += 1;
        } else if (nid < l2_base) {
            const p = nid - l1_base;
            const lo = p * rt.BG_TREE_FANOUT;
            const hi = lo + rt.BG_TREE_FANOUT;
            try testing.expect(hi <= elig_blocks);
            for (lo..hi) |b| cover[b] += 1;
        } else {
            const gp = nid - l2_base;
            const span = rt.BG_TREE_FANOUT * rt.BG_TREE_FANOUT;
            const lo = gp * span;
            const hi = lo + span;
            try testing.expect(hi <= elig_blocks);
            for (lo..hi) |b| cover[b] += 1;
        }
    }
    for (cover) |cnt| {
        try testing.expectEqual(@as(u32, 1), cnt);
    }
}

test "AWSP-P5-G3-MISS-DEMOTE-CPU: filterResidentForBgDemotion, strictly-once disjoint bg cover & cache policy contrast" {
    const allocator = testing.allocator;

    // 1. Enum parsing & SessionConfig auto-default policy rules (P5 -> demote_to_bg_summary, legacy P4/G0 -> stateless_halo_fallback).
    try testing.expectEqual(CompressedKvMissPolicy.demote_to_bg_summary, CompressedKvMissPolicy.parse("demote_to_bg").?);
    try testing.expectEqual(CompressedKvMissPolicy.demote_to_bg_summary, CompressedKvMissPolicy.parse("demote_to_bg_summary").?);
    try testing.expectEqual(CompressedKvMissPolicy.stateless_halo_fallback, CompressedKvMissPolicy.parse("stateless_halo").?);
    try testing.expectEqual(CompressedKvMissPolicy.stateless_halo_fallback, CompressedKvMissPolicy.parse("stateless_halo_fallback").?);
    try testing.expect(CompressedKvMissPolicy.parse("unknown") == null);

    const legacy_cfg = generation.SessionConfig{
        .recall_repr_mode = .compressed_kv_int8,
        .one_softmax_bg_mode = .mean,
    };
    try testing.expectEqual(CompressedKvMissPolicy.stateless_halo_fallback, legacy_cfg.effectiveCompressedKvMissPolicy());

    const p5_prefill_cfg = generation.SessionConfig{
        .recall_repr_mode = .compressed_kv_int8,
        .one_softmax_bg_mode = .hier_adaptive,
        .phase5_prefill_mode = .causal_group_frontier,
    };
    try testing.expectEqual(CompressedKvMissPolicy.demote_to_bg_summary, p5_prefill_cfg.effectiveCompressedKvMissPolicy());

    const p5_router_cfg = generation.SessionConfig{
        .recall_repr_mode = .compressed_kv_int8,
        .p5_router_mode = .extrema,
    };
    try testing.expectEqual(CompressedKvMissPolicy.demote_to_bg_summary, p5_router_cfg.effectiveCompressedKvMissPolicy());

    const p5_cache_cfg = generation.SessionConfig{
        .recall_repr_mode = .compressed_kv_int8,
        .p5_cache_policy = .stratified_coverage,
    };
    try testing.expectEqual(CompressedKvMissPolicy.demote_to_bg_summary, p5_cache_cfg.effectiveCompressedKvMissPolicy());

    const explicit_override_cfg = generation.SessionConfig{
        .recall_repr_mode = .compressed_kv_int8,
        .phase5_prefill_mode = .causal_group_frontier,
        .compressed_kv_miss_policy = .stateless_halo_fallback,
    };
    try testing.expectEqual(CompressedKvMissPolicy.stateless_halo_fallback, explicit_override_cfg.effectiveCompressedKvMissPolicy());

    // 2. Tight caps (C=2, C=4) with 36 ingested blocks: verify filterResidentForBgDemotion + strictly-once cover across all bg modes.
    const elig_blocks: usize = 36;
    const B: usize = 16;
    const l1_base: usize = 64;
    const l2_base: usize = 80;
    var router_scores: [elig_blocks]f32 = undefined;
    for (0..elig_blocks) |b| {
        router_scores[b] = @as(f32, @floatFromInt((b * 13 + 7) % elig_blocks));
    }

    for ([_]usize{ 2, 4 }) |cap_c| {
        var idx = try rt.CompressedKvBlockIndex.init(allocator, cap_c);
        defer idx.deinit();
        for (0..elig_blocks) |b| {
            _ = idx.tryAssignSlot(b);
        }

        // Routed candidates mix pinned sink (0), evicted middle blocks (3, 10, 20), and recent resident block (35).
        const cands = [_]u32{ 0, 3, 10, 20, 35 };
        var res_blks: [8]u32 = @splat(0);
        var res_slots: [8]u32 = @splat(0);
        var missed_blks: [8]u32 = @splat(0);
        var stats = rt.MetalGpuStats{};

        const fres = rt.filterResidentForBgDemotion(
            &cands,
            null,
            &idx,
            elig_blocks,
            &res_blks,
            &res_slots,
            &missed_blks,
            &stats,
        );
        try testing.expectEqual(@as(usize, 2), fres.resident_count);
        try testing.expectEqual(@as(usize, 3), fres.missed_count);
        try testing.expectEqualSlices(u32, &.{ 0, 35 }, res_blks[0..fres.resident_count]);
        try testing.expectEqualSlices(u32, &.{ 3, 10, 20 }, missed_blks[0..fres.missed_count]);
        try testing.expectEqual(@as(u64, 3), stats.compressed_kv_misses);
        try testing.expectEqual(@as(u64, 3), stats.compressed_kv_bg_demoted_misses);
        try testing.expectEqual(@as(u64, 0), stats.compressed_kv_fallback_blocks);
        for (0..fres.resident_count) |ri| {
            try testing.expectEqual(idx.lookupSlot(res_blks[ri]).?, res_slots[ri]);
        }

        // Verify strictly-once token partition `[0, elig_blocks * B) = resident_exact U bg_frontier` across ALL bg modes!
        var out_ids: [128]u32 = undefined;
        var out_lw: [128]f32 = undefined;
        for ([_]generation.OneSoftmaxBgMode{ .mean, .hier_l1, .hier_l2, .hier_adaptive }) |bg_mode| {
            const fsum = try rt.buildDisjointBgFrontierChecked(
                bg_mode,
                elig_blocks,
                res_blks[0..fres.resident_count],
                &router_scores,
                8,
                l1_base,
                l2_base,
                B,
                0.0,
                &out_ids,
                &out_lw,
            );
            try testing.expectEqual((elig_blocks - fres.resident_count) * B, fsum.covered_tokens);
            try verifyDisjointCoverStrictOnce(
                elig_blocks,
                res_blks[0..fres.resident_count],
                out_ids[0..fsum.frontier_len],
                l1_base,
                l2_base,
                allocator,
            );
        }

        // 3. Edge case: `resident_exact.len == 0` (all routed candidates evicted, plus disabled C=0 cache!).
        const all_evicted = [_]u32{ 3, 10, 20 };
        var zero_stats = rt.MetalGpuStats{};
        const fres_zero = rt.filterResidentForBgDemotion(
            &all_evicted,
            null,
            &idx,
            elig_blocks,
            &res_blks,
            &res_slots,
            &missed_blks,
            &zero_stats,
        );
        try testing.expectEqual(@as(usize, 0), fres_zero.resident_count);
        try testing.expectEqual(@as(usize, 3), fres_zero.missed_count);
        try testing.expectEqual(@as(u64, 3), zero_stats.compressed_kv_misses);
        try testing.expectEqual(@as(u64, 3), zero_stats.compressed_kv_bg_demoted_misses);
        try testing.expectEqual(@as(u64, 0), zero_stats.compressed_kv_fallback_blocks);

        // Disabled cache (both directories null) also yields resident_count == 0 cleanly.
        var null_stats = rt.MetalGpuStats{};
        const fres_null = rt.filterResidentForBgDemotion(
            &cands,
            null,
            null,
            elig_blocks,
            &res_blks,
            null,
            &missed_blks,
            &null_stats,
        );
        try testing.expectEqual(@as(usize, 0), fres_null.resident_count);
        try testing.expectEqual(cands.len, fres_null.missed_count);
        try testing.expectEqual(@as(u64, cands.len), null_stats.compressed_kv_bg_demoted_misses);

        for ([_]generation.OneSoftmaxBgMode{ .mean, .hier_l1, .hier_l2, .hier_adaptive }) |bg_mode| {
            const fsum_zero = try rt.buildDisjointBgFrontierChecked(
                bg_mode,
                elig_blocks,
                &.{},
                &router_scores,
                8,
                l1_base,
                l2_base,
                B,
                0.0,
                &out_ids,
                &out_lw,
            );
            try testing.expectEqual(elig_blocks * B, fsum_zero.covered_tokens);
            try verifyDisjointCoverStrictOnce(
                elig_blocks,
                &.{},
                out_ids[0..fsum_zero.frontier_len],
                l1_base,
                l2_base,
                allocator,
            );
        }
    }

    // 4. Policy contrast under matched cap: distant blocks stay hits under `stratified_coverage`
    //    while the exact same distant blocks are demoted misses under `recency_ring`!
    const total_slots: usize = 12;
    const total_blks: usize = 64;
    const bytes_per_slot: u64 = 532_480;

    var dir_rec = try cache_p5.HistoricalCacheDirectory.init(allocator, .{
        .policy = .recency_ring,
        .budget = cache_p5.CacheBudget.autoPartition(.recency_ring, total_slots, 1, 8, bytes_per_slot),
    });
    defer dir_rec.deinit();

    var dir_strat = try cache_p5.HistoricalCacheDirectory.init(allocator, .{
        .policy = .stratified_coverage,
        .budget = cache_p5.CacheBudget.autoPartition(.stratified_coverage, total_slots, 1, 8, bytes_per_slot),
    });
    defer dir_strat.deinit();

    for (0..total_blks) |b| {
        const step: u64 = @intCast(b);
        _ = try dir_rec.ingestBlock(b, step);
        _ = try dir_strat.ingestBlock(b, step);
    }

    // Collect distant blocks `[1..45)` that `stratified_coverage` kept resident.
    var distant_probe: [16]u32 = @splat(0);
    var n_probe: usize = 0;
    for (1..45) |b| {
        if (dir_strat.lookup(b).hit and n_probe < distant_probe.len) {
            distant_probe[n_probe] = @intCast(b);
            n_probe += 1;
        }
    }
    try testing.expect(n_probe >= 2);

    var out_rec_res: [16]u32 = @splat(0);
    var out_strat_res: [16]u32 = @splat(0);
    var stats_rec = rt.MetalGpuStats{};
    var stats_strat = rt.MetalGpuStats{};

    const f_rec = rt.filterResidentForBgDemotion(
        distant_probe[0..n_probe],
        &dir_rec,
        null,
        total_blks,
        &out_rec_res,
        null,
        null,
        &stats_rec,
    );
    const f_strat = rt.filterResidentForBgDemotion(
        distant_probe[0..n_probe],
        &dir_strat,
        null,
        total_blks,
        &out_strat_res,
        null,
        null,
        &stats_strat,
    );

    try testing.expectEqual(@as(usize, 0), f_rec.resident_count);
    try testing.expectEqual(n_probe, f_rec.missed_count);
    try testing.expectEqual(@as(u64, n_probe), stats_rec.compressed_kv_bg_demoted_misses);

    try testing.expectEqual(n_probe, f_strat.resident_count);
    try testing.expectEqual(@as(usize, 0), f_strat.missed_count);
    try testing.expectEqual(@as(u64, 0), stats_strat.compressed_kv_bg_demoted_misses);
}

test "AWSP-P5-G3-FINAL-ROUTE-CPU: T-1 exact bounds match decode & multi-layer consensus overrides single-layer dissent" {
    // 1. At T=2048 (T-1=2047, Q=64, W=512, B=16), group start a=1984 has elig=92,
    //    while 1-token exact step at T-1=2047 has elig=95 == eligibleRecallBlockCount(2047/16, 16, 512)!
    const grp_b = rt.computeCausalGroupBounds(2047, 2048, 64, 512, 16);
    const tok_b = rt.computeCausalGroupBounds(2047, 2048, 1, 512, 16);
    const dec_elig = photon.ops.eligibleRecallBlockCount(2047 / 16, 16, 512);
    try testing.expectEqual(@as(usize, 92), grp_b.elig_blocks);
    try testing.expectEqual(@as(usize, 95), tok_b.elig_blocks);
    try testing.expectEqual(dec_elig, tok_b.elig_blocks);
    try testing.expectEqual(@as(usize, 1520), tok_b.hist_boundary);

    // 2. Multi-layer consensus by summed scores: 15 layers strongly prefer needle block 17,
    //    while final layer 15 alone prefers distractor block 5 -> consensus MUST select 17!
    var layer_sum: [32]f32 = @splat(0.0);
    for (0..15) |_| {
        layer_sum[17] += 2.0;
        layer_sum[9] += 1.2;
        layer_sum[5] += 0.1;
    }
    // Single dissenting final layer strongly favors block 5
    layer_sum[5] += 10.0;
    var score_sel: [4]u32 = @splat(0);
    const n_sc = rt.selectCausalGroupExactBlocks(32, 3, 1, &layer_sum, &score_sel);
    try testing.expectEqual(@as(usize, 3), n_sc);
    try testing.expectEqualSlices(u32, &.{ 0, 9, 17 }, score_sel[0..n_sc]);

    // 3. Multi-layer consensus by votes: 15 layers vote for block 17 & 9, final layer alone votes for 5 & 22!
    var votes: [32]u32 = @splat(0);
    votes[0] = 16;
    votes[17] = 15;
    votes[9] = 12;
    votes[5] = 1;
    votes[22] = 1;
    var vote_sel: [4]u32 = @splat(0);
    const n_vt = rt.selectConsensusBlocksByVotes(&votes, 32, 3, 1, &vote_sel);
    try testing.expectEqual(@as(usize, 3), n_vt);
    try testing.expectEqualSlices(u32, &.{ 0, 9, 17 }, vote_sel[0..n_vt]);

    // Tie-break by smaller blk_id + empty edge cases
    var tie_votes: [8]u32 = @splat(0);
    tie_votes[4] = 5;
    tie_votes[2] = 5;
    tie_votes[6] = 5;
    const n_tie = rt.selectConsensusBlocksByVotes(&tie_votes, 8, 2, 1, &vote_sel);
    try testing.expectEqual(@as(usize, 2), n_tie);
    try testing.expectEqualSlices(u32, &.{ 0, 2 }, vote_sel[0..n_tie]);
    try testing.expectEqual(@as(usize, 0), rt.selectConsensusBlocksByVotes(&tie_votes, 0, 2, 1, &vote_sel));
    try testing.expectEqual(@as(usize, 0), rt.selectConsensusBlocksByVotes(&tie_votes, 8, 0, 1, &vote_sel));
}

// ============================================================================
// GPU Acceptance Tests (AWSP-P5-G3-RUNTIME-GPU)
// ============================================================================

fn gpuTestExtremaTreeUpperBoundOnGpuKeys() !void {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG3(allocator, 2026_5302, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    var prompt: [80]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast((i * 11 + 5) % 64);

    var sess = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .one_softmax_bg_mode = .hier_adaptive,
        .recall_repr_mode = .compressed_kv_int8,
        .phase5_prefill_mode = .causal_group_frontier,
        .prefill_group_q = 32,
        .p5_router_mode = .extrema,
        .p5_max_visited_nodes = 128,
        .capture_exact_kv_diagnostic = true,
    });
    defer sess.deinit();
    try sess.prefill(&prompt);

    try testing.expect(sess.p5RouterActive());
    try testing.expect(sess.gpu_stats.p5_router_calls > 0);
    try testing.expect(sess.gpu_stats.p5_router_visited_nodes > 0);
    const mem = sess.memoryReport();
    try testing.expect(mem.p5_extrema_tree_bytes > 0);
    try testing.expect(mem.p5_query_pool_bytes > 0);

    // Verify extrema tree upper bound holds strictly against real GPU-produced post-RoPE keys!
    const n_heads = pw.config.n_heads;
    const n_kv_heads = pw.config.n_kv_heads;
    const head_dim = pw.config.head_dim;
    const gsize = n_heads / n_kv_heads;
    const scale = router_p5.attentionScale(head_dim);
    var rng = reference.DeterministicRng.init(9991);
    const q_probe = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(q_probe);
    for (q_probe) |*v| v.* = rng.nextNormal(1.0);

    for (0..4) |li| {
        const tree = sess.p5ExtremaTree(li) orelse continue;
        try testing.expectEqual(@as(usize, 5), tree.leafCount()); // 80 / 16 = 5 blocks
        var exact_kv = try sess.readOracleExactKvLayer(allocator, li, 0, prompt.len);
        defer exact_kv.deinit();

        for (0..tree.height()) |lvl| {
            for (0..tree.levelCount(lvl)) |ni| {
                const view = tree.nodeView(.{ .level = @intCast(lvl), .index = @intCast(ni) });
                const nb = router_p5.scoreNodeGqa(view, q_probe, n_heads, n_kv_heads, head_dim, .max_head, 1.0, .{});
                var exact_max: f64 = -std.math.inf(f64);
                for (view.tok_start..view.tok_end) |t| {
                    for (0..n_heads) |hi| {
                        const kh = hi / gsize;
                        var dot: f64 = 0.0;
                        for (0..head_dim) |c| {
                            dot += @as(f64, q_probe[hi * head_dim + c]) * @as(f64, exact_kv.k[(t * n_kv_heads + kh) * head_dim + c]);
                        }
                        exact_max = @max(exact_max, dot * scale);
                    }
                }
                try testing.expect(nb.upper_logit + 1e-5 >= exact_max);
            }
        }
    }
}

fn gpuTestAdaptiveKAndQueryPoolOnMetalSession() !void {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG3(allocator, 2026_5303, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    var prompt: [80]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast((i * 17 + 3) % 64);

    for ([_]Phase5RouterMode{ .pool_max_extrema, .pool_lse_extrema, .two_stage_rerank }) |rmode| {
        var sess = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .sampling = .{ .mode = .greedy },
            .sparse_recall_top_k_override = 4,
            .one_softmax_bg_mode = .hier_adaptive,
            .recall_repr_mode = .compressed_kv_int8,
            .phase5_oracle_mode = .hs,
            .prefill_group_q = 32,
            .p5_router_mode = rmode,
            .p5_max_visited_nodes = 128,
            .p5_adaptive_k_min = 1,
            .p5_adaptive_k_max = 4,
            .p5_adaptive_mass_thresh = 0.5,
            .p5_query_pool_len = 4,
        });
        defer sess.deinit();
        try sess.prefill(&prompt);
        for (0..8) |si| {
            _ = try sess.stepForcedToken(@intCast((si * 3 + 2) % 64));
        }
        try testing.expectEqual(@as(u64, 0), sess.gpu_stats.lower_encoder_decode_dispatches);
        try testing.expect(sess.gpu_stats.p5_router_calls > 0);
        for (try sess.nextLogits()) |lv| {
            try testing.expect(std.math.isFinite(lv));
        }
    }
}

fn gpuTestCacheRetentionPoliciesOnMetalSession() !void {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG3(allocator, 2026_5304, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    // 160 tokens = 10 blocks of B=16; cap compressed KV to ~64 KiB so only ~4-6 slots fit (forced evictions!).
    var prompt: [160]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast((i * 13 + 7) % 64);
    const tight_cap_bytes: u64 = 128 * 1024;

    for ([_]Phase5CachePolicy{ .recency_ring, .stratified_coverage, .causal_salience_coverage }) |pol| {
        var sess = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &device, &kernels, &gpu_w, .{
            .mode = .hier_gen,
            .max_context_tokens = 256,
            .sampling = .{ .mode = .greedy },
            .sparse_recall_top_k_override = 2,
            .one_softmax_bg_mode = .hier_adaptive,
            .recall_repr_mode = .compressed_kv_int8,
            .phase5_prefill_mode = .causal_group_frontier,
            .prefill_group_q = 32,
            .p5_router_mode = .extrema,
            .p5_cache_policy = pol,
        }, tight_cap_bytes);
        defer sess.deinit();
        try sess.prefill(&prompt);
        for (0..8) |si| {
            _ = try sess.stepForcedToken(@intCast((si * 7 + 1) % 64));
        }
        for (try sess.nextLogits()) |lv| {
            try testing.expect(std.math.isFinite(lv));
        }
        if (pol != .recency_ring) {
            try testing.expect(sess.p5CacheDirectory() != null);
            try testing.expect(sess.memoryReport().p5_cache_directory_bytes > 0);
        }
    }
}

fn gpuTestMissDemotionOnMetalSession() !void {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG3(allocator, 2026_5305, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    const B: usize = 16;
    const cap_spec = rt.CompressedKvCapSpec{
        .active_layers = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .block_size = B,
        .max_ctx_blks = (256 / B) + 2,
        .max_k_slots = 4,
        .max_write_slots = @max((rt.SWA_PREFILL_TILE_TOKENS / B) + 16, 32),
        .cap_bytes = 0,
        .max_buffer_length = device.info.max_buffer_length,
    };
    const p2 = try rt.planCompressedKvForSlots(cap_spec, 2);

    // 160 tokens = 10 blocks > C=2 cap -> forces evictions during both prefill and decode!
    var prompt: [160]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast((i * 19 + 5) % 64);

    for ([_]Phase5RouterMode{ .legacy, .extrema }) |p5_rmode| {
        var sess = try metal.MetalSession.initWithCompressedKvByteCap(allocator, &device, &kernels, &gpu_w, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .sampling = .{ .mode = .greedy },
            .sparse_recall_top_k_override = 4,
            .sparse_router_mode = .mean_key_q,
            .one_softmax_bg_mode = .hier_adaptive,
            .recall_repr_mode = .compressed_kv_int8,
            .phase5_prefill_mode = .causal_group_frontier,
            .prefill_group_q = 32,
            .p5_router_mode = p5_rmode,
            .p5_cache_policy = .recency_ring,
            .compressed_kv_miss_policy = .demote_to_bg_summary,
        }, p2.subsystem_allocated_bytes);
        defer sess.deinit();

        try testing.expect(sess.shouldDemoteCompressedKvMisses());
        try sess.prefill(&prompt);
        _ = sess.releaseLowerEncoders();
        const low_before = sess.gpu_stats.lower_encoder_decode_dispatches;
        for (0..8) |si| {
            _ = try sess.stepForcedToken(@intCast((si * 5 + 3) % 64));
        }

        try testing.expect(sess.gpu_stats.compressed_kv_bg_demoted_misses > 0);
        try testing.expectEqual(sess.gpu_stats.compressed_kv_misses, sess.gpu_stats.compressed_kv_bg_demoted_misses);
        try testing.expectEqual(@as(u64, 0), sess.gpu_stats.compressed_kv_fallback_blocks);
        try testing.expectEqual(@as(u64, 0), sess.gpu_stats.lower_encoder_decode_dispatches -| low_before);
        for (try sess.nextLogits()) |lv| {
            try testing.expect(std.math.isFinite(lv));
        }
    }
}

test "AWSP-P5-G3-RUNTIME-GPU: extrema tree upper bound on real GPU post-RoPE keys" {
    try gpuTestExtremaTreeUpperBoundOnGpuKeys();
}

test "AWSP-P5-G3-RUNTIME-GPU: adaptive K and causal query pool modes on MetalSession" {
    try gpuTestAdaptiveKAndQueryPoolOnMetalSession();
}

test "AWSP-P5-G3-RUNTIME-GPU: stratified and causal_salience cache retention policies under tight byte cap" {
    try gpuTestCacheRetentionPoliciesOnMetalSession();
}

fn gpuTestFinalTokenExactRoutingQ64() !void {
    const allocator = testing.allocator;
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var pw = try buildSyntheticHybridPhotonG3(allocator, 2026_5306, 16, 4);
    defer pw.deinit();
    var gpu_w = try metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, &device, &pw, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    // T=120 with Q=64, W=16, B=16:
    // - Final group starts at a=64 (elig=3), while T-1=119 has elig=6!
    // - Tokens 0..104 are identical filler (including a=64!), and 104..120 differ as two distinct queries.
    const split_pos: usize = 104;
    var prompt_a: [120]u32 = undefined;
    var prompt_b: [120]u32 = undefined;
    for (0..split_pos) |i| {
        const tok: u32 = @intCast((i * 11 + 3) % 64);
        prompt_a[i] = tok;
        prompt_b[i] = tok;
    }
    for (split_pos..prompt_a.len) |i| {
        prompt_a[i] = @intCast((i * 5 + 7) % 64);
        prompt_b[i] = @intCast((63 - (i * 13) % 64));
    }

    const cfg_q64 = generation.SessionConfig{
        .mode = .hier_gen,
        .max_context_tokens = 256,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = 2,
        .one_softmax_bg_mode = .hier_adaptive,
        .sparse_router_mode = .mean_key_q,
        .recall_repr_mode = .compressed_kv_int8,
        .phase5_prefill_mode = .causal_group_frontier_boundary_exact,
        .prefill_group_q = 64,
        .capture_exact_kv_diagnostic = true,
    };

    var sess_a = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_q64);
    defer sess_a.deinit();
    try sess_a.prefill(&prompt_a);

    var sess_b = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_q64);
    defer sess_b.deinit();
    try sess_b.prefill(&prompt_b);

    // 1. T-1=119 routed with exact T-1 eligibility (6 blocks == eligibleRecallBlockCount(119/16, 16, 16)), NOT a=64's 3!
    const expected_elig = photon.ops.eligibleRecallBlockCount(119 / 16, 16, 16);
    try testing.expectEqual(expected_elig, sess_a.last_eligible_blocks);
    try testing.expectEqual(expected_elig, sess_b.last_eligible_blocks);

    // 2. Changing the question at 104..119 changes nextLogits() while preserving strict prefix invariance on 0..104
    //    between same-length prompts AND prefix invariance over [0..split_pos - 1) vs prefix-only prefill
    //    (in boundary_exact mode, token `prefix_len - 1` is boundary-dependent by design).
    const lg_a = try sess_a.nextLogits();
    const lg_b = try sess_b.nextLogits();
    var max_logit_diff: f32 = 0.0;
    for (lg_a, lg_b) |va, vb| {
        try testing.expect(std.math.isFinite(va) and std.math.isFinite(vb));
        max_logit_diff = @max(max_logit_diff, @abs(va - vb));
    }
    try testing.expect(max_logit_diff > 1e-3);

    var sess_prefix = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_q64);
    defer sess_prefix.deinit();
    try sess_prefix.prefill(prompt_a[0..split_pos]);

    for (0..4) |li| {
        const is_gdn = (pw.config.dec_gdn_mask[0] & (@as(u64, 1) << @intCast(li))) != 0;
        if (is_gdn) continue;
        var kv_p = try sess_prefix.readOracleExactKvLayer(allocator, li, 0, split_pos - 1);
        defer kv_p.deinit();
        var kv_a_pre = try sess_a.readOracleExactKvLayer(allocator, li, 0, split_pos - 1);
        defer kv_a_pre.deinit();
        var kv_a = try sess_a.readOracleExactKvLayer(allocator, li, 0, split_pos);
        defer kv_a.deinit();
        var kv_b = try sess_b.readOracleExactKvLayer(allocator, li, 0, split_pos);
        defer kv_b.deinit();
        const k_pa = try p5.computeTensorFidelity(kv_p.k, kv_a_pre.k);
        const v_pa = try p5.computeTensorFidelity(kv_p.v, kv_a_pre.v);
        const kf = try p5.computeTensorFidelity(kv_a.k, kv_b.k);
        const vf = try p5.computeTensorFidelity(kv_a.v, kv_b.v);
        try testing.expect(k_pa.max_abs_err < 1e-4);
        try testing.expect(v_pa.max_abs_err < 1e-4);
        try testing.expect(kf.max_abs_err < 1e-5);
        try testing.expect(vf.max_abs_err < 1e-5);
    }

    // 3. Chunked prefill matches monolithic prefill on logits AND activeRecallBlocks()!
    var sess_chunk = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_q64);
    defer sess_chunk.deinit();
    try sess_chunk.beginChunkedPrefill(&prompt_a, null, 0, null);
    while (!(try sess_chunk.stepPrefillChunk(16))) {}
    const cf = try p5.computeLogitFidelity(lg_a, try sess_chunk.nextLogits(), prompt_a[119]);
    try testing.expect(cf.logits.max_abs_err < 3e-4);
    try testing.expect(cf.argmax_match);
    try testing.expectEqualSlices(u32, sess_a.activeRecallBlocks(), sess_chunk.activeRecallBlocks());

    // 4. Explicit comparison against strict `.causal_group_frontier`:
    //    - Strict mode routes T-1=119 on group-start a=64 (elig=3), NOT exact T-1 (elig=6).
    //    - All interior tokens [0..119) match identically between strict and boundary_exact modes!
    //    - Profiler counters confirm boundary_exact adds exactly L_full=2 routing syncs + 1 group sync.
    var cfg_strict = cfg_q64;
    cfg_strict.phase5_prefill_mode = .causal_group_frontier;
    var sess_strict = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_strict);
    defer sess_strict.deinit();
    try sess_strict.prefill(&prompt_a);

    const strict_expected_elig = rt.computeCausalGroupBounds(119, 120, 64, 16, 16).elig_blocks;
    try testing.expectEqual(@as(usize, 3), strict_expected_elig);
    try testing.expectEqual(strict_expected_elig, sess_strict.last_eligible_blocks);
    try testing.expect(sess_a.last_eligible_blocks > sess_strict.last_eligible_blocks);

    for (0..4) |li| {
        const is_gdn = (pw.config.dec_gdn_mask[0] & (@as(u64, 1) << @intCast(li))) != 0;
        if (is_gdn) continue;
        var kv_be = try sess_a.readOracleExactKvLayer(allocator, li, 0, prompt_a.len - 1);
        defer kv_be.deinit();
        var kv_st = try sess_strict.readOracleExactKvLayer(allocator, li, 0, prompt_a.len - 1);
        defer kv_st.deinit();
        const k_bs = try p5.computeTensorFidelity(kv_be.k, kv_st.k);
        const v_bs = try p5.computeTensorFidelity(kv_be.v, kv_st.v);
        try testing.expect(k_bs.max_abs_err < 1e-4);
        try testing.expect(v_bs.max_abs_err < 1e-4);
    }

    const prof_be = sess_a.prefillProfile();
    const prof_st = sess_strict.prefillProfile();
    try testing.expectEqual(
        prof_be.gpu_sync_waits,
        prof_be.encoder_rollover_syncs + prof_be.routing_readback_syncs + prof_be.other_syncs,
    );
    try testing.expectEqual(
        prof_st.gpu_sync_waits,
        prof_st.encoder_rollover_syncs + prof_st.routing_readback_syncs + prof_st.other_syncs,
    );
    try testing.expectEqual(prof_st.routing_readback_syncs + 2, prof_be.routing_readback_syncs);
    try testing.expectEqual(prof_st.gpu_sync_waits + 3, prof_be.gpu_sync_waits);

    // 5. Edge cases: prompt.len == 1 and Q=1 (.causal_row_reference) both succeed cleanly!
    var sess_one = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_q64);
    defer sess_one.deinit();
    try sess_one.prefill(prompt_a[0..1]);
    for (try sess_one.nextLogits()) |lv| try testing.expect(std.math.isFinite(lv));

    var cfg_q1 = cfg_q64;
    cfg_q1.phase5_prefill_mode = .causal_row_reference;
    cfg_q1.prefill_group_q = 1;
    var sess_q1 = try metal.MetalSession.init(allocator, &device, &kernels, &gpu_w, cfg_q1);
    defer sess_q1.deinit();
    try sess_q1.prefill(prompt_a[0..40]);
    for (try sess_q1.nextLogits()) |lv| try testing.expect(std.math.isFinite(lv));
}

test "AWSP-P5-G3-MISS-DEMOTE-GPU: tight C=2 cap causal_group_frontier demotes misses with zero stateless-halo fallbacks" {
    try gpuTestMissDemotionOnMetalSession();
}

test "AWSP-P5-G3-FINAL-ROUTE-GPU: Q=64 causal_group_frontier_boundary_exact routes T-1 on q_{T-1} vs strict causal_group_frontier" {
    try gpuTestFinalTokenExactRoutingQ64();
}
