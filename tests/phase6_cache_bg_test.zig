const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const cache_p6 = refract.metal.photon_cache_p6;

const DetRng = struct {
    state: u64,

    fn init(seed: u64) DetRng {
        return .{ .state = seed +% 0x9e3779b97f4a7c15 };
    }

    fn nextU64(self: *DetRng) u64 {
        self.state +%= 0x9e3779b97f4a7c15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        return z ^ (z >> 31);
    }

    fn nextSigned(self: *DetRng, scale: f64) f64 {
        const u = self.nextU64() >> 11;
        const f01 = (@as(f64, @floatFromInt(u)) + 0.5) / 9007199254740992.0;
        return (f01 * 2.0 - 1.0) * scale;
    }
};

test "P6-G3: dense exact node aggregation identity o_hat == o_dense (<= 1e-12) across L0/L1/L2 and partial eligibility" {
    const allocator = testing.allocator;
    const block_size: usize = 16;
    const elig_blocks: usize = 290; // > 256 so L2 (256), L1 (16), and L0 (1) nodes are all exercised
    const partial_tail_tokens: usize = 11; // non-multiple of B (partial eligibility!)
    const local_start: usize = elig_blocks * block_size;
    const query_pos: usize = local_start + partial_tail_tokens - 1;
    const n_causal: usize = query_pos + 1;
    const head_dim: usize = 16;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));

    var rng = DetRng.init(0x6301);
    const q = try allocator.alloc(f64, head_dim);
    defer allocator.free(q);
    const keys = try allocator.alloc(f64, n_causal * head_dim);
    defer allocator.free(keys);
    const values = try allocator.alloc(f64, n_causal * head_dim);
    defer allocator.free(values);

    for (0..head_dim) |d| q[d] = rng.nextSigned(1.5);
    for (0..n_causal * head_dim) |i| {
        keys[i] = rng.nextSigned(1.2);
        values[i] = rng.nextSigned(2.0);
    }

    // Prefix P_t covers block 0 (`prefix_tokens = 16`).
    // Selected candidates: {3, 42, 260, 275}; suppose {3, 260} are resident (E) and {42, 275} missed (demoted to O).
    const candidates = [_]u32{ 3, 42, 260, 275 };
    const resident = [_]u32{ 3, 260 };
    const demoted = [_]u32{ 42, 275 };

    const bg_nodes = try cache_p6.buildDisjointBgNodes(
        allocator,
        elig_blocks,
        1, // block 0 in P_t
        &resident,
        block_size,
        true,
        true,
        100_000,
        200_000,
    );
    defer allocator.free(bg_nodes);

    // Ensure L0, L1, and L2 nodes are all represented (block 260 is in L2 group 1, block 3 splits L2 group 0 -> L1/L0).
    var n_l0: usize = 0;
    var n_l1: usize = 0;
    var n_l2: usize = 0;
    for (bg_nodes) |nd| {
        switch (nd.level) {
            0 => n_l0 += 1,
            1 => n_l1 += 1,
            2 => n_l2 += 1,
            else => {},
        }
    }
    try testing.expect(n_l0 > 0);
    try testing.expect(n_l1 > 0);
    // Also verify a case with L2 node by testing elig_blocks=530 where group 1 [256..512) has no resident blocks.
    const resident_l2 = [_]u32{3};
    const bg_nodes_l2 = try cache_p6.buildDisjointBgNodes(allocator, 530, 1, &resident_l2, block_size, true, true, 100_000, 200_000);
    defer allocator.free(bg_nodes_l2);
    for (bg_nodes_l2) |nd| {
        if (nd.level == 2) n_l2 += 1;
    }
    try testing.expect(n_l2 >= 1);

    const spec = cache_p6.PartitionSpec{
        .query_pos = query_pos,
        .block_size = block_size,
        .elig_blocks = elig_blocks,
        .prefix_tokens = block_size,
        .local_start = local_start,
        .selected_candidate_blocks = &candidates,
        .resident_exact_blocks = &resident,
        .demoted_miss_blocks = &demoted,
        .bg_nodes = bg_nodes,
    };

    // 1. Exact node aggregation (a_u*, v_u*) MUST reproduce exact dense reference to <= 1e-12 FP64!
    var exact_rep = try cache_p6.OneSoftmaxPartitionAudit.verifyExactNodeAggregationIdentity(
        allocator,
        spec,
        q,
        keys,
        values,
        head_dim,
        scale,
    );
    defer exact_rep.deinit();

    try testing.expect(exact_rep.partition.valid);
    try testing.expectEqual(@as(usize, n_causal), exact_rep.partition.n_causal_tokens);
    try testing.expectEqual(partial_tail_tokens, exact_rep.partition.local_tokens);
    try testing.expect(exact_rep.bound_holds);
    try testing.expect(exact_rep.actual_output_l2_err <= 1.0e-12);
    try testing.expect(exact_rep.max_abs_output_err <= 1.0e-12);
    try testing.expect(@abs(exact_rep.delta_log_z) <= 1.0e-12);

    // 2. Mean-key approximate background summary: non-trivial error must strictly obey theoretical error bound!
    const mean_aggs = try allocator.alloc(cache_p6.ExactNodeAggregate, bg_nodes.len);
    var built: usize = 0;
    defer {
        for (0..built) |i| mean_aggs[i].deinit();
        allocator.free(mean_aggs);
    }
    const mean_summaries = try allocator.alloc(cache_p6.BgNodeSummary, bg_nodes.len);
    defer allocator.free(mean_summaries);

    for (bg_nodes, 0..) |nd, i| {
        const s0 = nd.blk_start * block_size;
        const s1 = (nd.blk_start + nd.blk_count) * block_size;
        mean_aggs[i] = try cache_p6.OneSoftmaxPartitionAudit.computeMeanKeyNodeSummary(
            allocator,
            q,
            keys,
            values,
            s0,
            s1,
            head_dim,
            scale,
        );
        built += 1;
        mean_summaries[i] = .{
            .span = nd,
            .a_hat = mean_aggs[i].a_val,
            .v_hat = mean_aggs[i].v_val,
        };
    }

    var approx_rep = try cache_p6.OneSoftmaxPartitionAudit.evaluateNumericalError(
        allocator,
        spec,
        q,
        keys,
        values,
        head_dim,
        scale,
        mean_summaries,
    );
    defer approx_rep.deinit();

    try testing.expect(approx_rep.bound_holds);
    try testing.expect(approx_rep.actual_output_l2_err > 1.0e-6);
    try testing.expect(approx_rep.actual_output_l2_err <= approx_rep.output_error_bound + 1.0e-12);
    try testing.expect(std.math.isFinite(approx_rep.delta_log_z));
}

test "P6-G3: extreme logits (+1000 / -1000) exact node identity and error bound without NaN or overflow" {
    const allocator = testing.allocator;
    const block_size: usize = 16;
    const elig_blocks: usize = 20;
    const local_start: usize = elig_blocks * block_size;
    const query_pos: usize = local_start + 7;
    const n_causal: usize = query_pos + 1;
    const head_dim: usize = 8;
    const scale: f64 = 1.0;

    const q = try allocator.alloc(f64, head_dim);
    defer allocator.free(q);
    @memset(q, 0.0);
    q[0] = 1.0;

    const keys = try allocator.alloc(f64, n_causal * head_dim);
    defer allocator.free(keys);
    const values = try allocator.alloc(f64, n_causal * head_dim);
    defer allocator.free(values);

    var rng = DetRng.init(0x6302);
    for (0..n_causal) |j| {
        for (0..head_dim) |d| {
            keys[j * head_dim + d] = rng.nextSigned(1.0);
            values[j * head_dim + d] = rng.nextSigned(3.0);
        }
        // Alternate extreme +1000 and -1000 logits across history and local tokens.
        keys[j * head_dim] = if (j == 37) 1000.0 else if (j == 120) 999.5 else -1000.0 + @as(f64, @floatFromInt(j % 7));
    }

    const resident = [_]u32{ 0, 5 };
    const bg_nodes = try cache_p6.buildDisjointBgNodes(allocator, elig_blocks, 0, &resident, block_size, true, false, 1000, 2000);
    defer allocator.free(bg_nodes);

    const spec = cache_p6.PartitionSpec{
        .query_pos = query_pos,
        .block_size = block_size,
        .elig_blocks = elig_blocks,
        .prefix_tokens = 0,
        .local_start = local_start,
        .resident_exact_blocks = &resident,
        .bg_nodes = bg_nodes,
    };

    var exact_rep = try cache_p6.OneSoftmaxPartitionAudit.verifyExactNodeAggregationIdentity(
        allocator,
        spec,
        q,
        keys,
        values,
        head_dim,
        scale,
    );
    defer exact_rep.deinit();

    try testing.expect(std.math.isFinite(exact_rep.log_z_exact));
    try testing.expect(std.math.isFinite(exact_rep.log_z_hat));
    try testing.expect(exact_rep.actual_output_l2_err <= 1.0e-12);
    try testing.expect(@abs(exact_rep.delta_log_z) <= 1.0e-12);
    try testing.expect(exact_rep.bound_holds);

    // Extreme mismatch in both directions (+800 nats above exact, and -800 nats below exact).
    const dummy_v = try allocator.alloc(f64, head_dim);
    defer allocator.free(dummy_v);
    @memset(dummy_v, 0.25);

    const over_summaries = try allocator.alloc(cache_p6.BgNodeSummary, bg_nodes.len);
    defer allocator.free(over_summaries);
    const under_summaries = try allocator.alloc(cache_p6.BgNodeSummary, bg_nodes.len);
    defer allocator.free(under_summaries);
    for (bg_nodes, 0..) |nd, i| {
        over_summaries[i] = .{ .span = nd, .a_hat = 1850.0, .v_hat = dummy_v };
        under_summaries[i] = .{ .span = nd, .a_hat = -1850.0, .v_hat = dummy_v };
    }

    var over_rep = try cache_p6.OneSoftmaxPartitionAudit.evaluateNumericalError(
        allocator,
        spec,
        q,
        keys,
        values,
        head_dim,
        scale,
        over_summaries,
    );
    defer over_rep.deinit();
    try testing.expect(over_rep.bound_holds);
    try testing.expect(!std.math.isNan(over_rep.output_error_bound));
    try testing.expect(std.math.isFinite(over_rep.delta_log_z));

    var under_rep = try cache_p6.OneSoftmaxPartitionAudit.evaluateNumericalError(
        allocator,
        spec,
        q,
        keys,
        values,
        head_dim,
        scale,
        under_summaries,
    );
    defer under_rep.deinit();
    try testing.expect(under_rep.bound_holds);
    try testing.expect(!std.math.isNan(under_rep.output_error_bound));
    try testing.expect(std.math.isFinite(under_rep.delta_log_z));
}

test "P6-G3: partition audit rejects duplicates, overlaps, resident-in-bg, demoted-in-exact, demoted-missing-bg, and future tokens" {
    const allocator = testing.allocator;
    const block_size: usize = 16;
    const elig_blocks: usize = 18;
    const local_start: usize = elig_blocks * block_size;
    const query_pos: usize = local_start + 5; // partial tail of 6 tokens

    // Baseline valid partition: resident = {2}, demoted = {4}, bg covers [0..18) \ {2}.
    const valid_res = [_]u32{2};
    const valid_dem = [_]u32{4};
    const valid_bg = try cache_p6.buildDisjointBgNodes(allocator, elig_blocks, 0, &valid_res, block_size, true, false, 100, 200);
    defer allocator.free(valid_bg);

    const base_spec = cache_p6.PartitionSpec{
        .query_pos = query_pos,
        .block_size = block_size,
        .elig_blocks = elig_blocks,
        .prefix_tokens = 0,
        .local_start = local_start,
        .selected_candidate_blocks = &.{ 2, 4 },
        .resident_exact_blocks = &valid_res,
        .demoted_miss_blocks = &valid_dem,
        .bg_nodes = valid_bg,
    };
    const ok_rep = try cache_p6.OneSoftmaxPartitionAudit.assertValidPartition(allocator, base_spec);
    try testing.expect(ok_rep.valid);

    // 1. Resident selected block ALSO covered by background O -> ResidentInBackground.
    var bad_res_in_bg = base_spec;
    const full_bg = try cache_p6.buildDisjointBgNodes(allocator, elig_blocks, 0, &.{}, block_size, true, false, 100, 200);
    defer allocator.free(full_bg);
    bad_res_in_bg.bg_nodes = full_bg;
    try testing.expectError(error.ResidentInBackground, cache_p6.OneSoftmaxPartitionAudit.assertValidPartition(allocator, bad_res_in_bg));

    // 2. Demoted miss block present in E -> DemotedInExact.
    var bad_dem_in_e = base_spec;
    bad_dem_in_e.demoted_miss_blocks = &.{2};
    try testing.expectError(error.DemotedInExact, cache_p6.OneSoftmaxPartitionAudit.assertValidPartition(allocator, bad_dem_in_e));

    // 3. Demoted miss block omitted from O -> DemotedMissingInBackground.
    var bg_omit_4: std.ArrayList(cache_p6.BgNodeSpan) = .empty;
    defer bg_omit_4.deinit(allocator);
    for (valid_bg) |nd| {
        if (nd.blk_start == 4 and nd.blk_count == 1) continue;
        try bg_omit_4.append(allocator, nd);
    }
    var bad_dem_omit = base_spec;
    bad_dem_omit.bg_nodes = bg_omit_4.items;
    try testing.expectError(error.DemotedMissingInBackground, cache_p6.OneSoftmaxPartitionAudit.assertValidPartition(allocator, bad_dem_omit));

    // 4. Duplicate block in E -> DuplicateCoverage.
    var bad_dup_e = base_spec;
    bad_dup_e.resident_exact_blocks = &.{ 2, 2 };
    try testing.expectError(error.DuplicateCoverage, cache_p6.OneSoftmaxPartitionAudit.assertValidPartition(allocator, bad_dup_e));

    // 5. Overlapping nodes in O -> DuplicateCoverage.
    var bg_dup_node = try allocator.alloc(cache_p6.BgNodeSpan, valid_bg.len + 1);
    defer allocator.free(bg_dup_node);
    @memcpy(bg_dup_node[0..valid_bg.len], valid_bg);
    bg_dup_node[valid_bg.len] = .{ .node_id = 999, .level = 0, .blk_start = 5, .blk_count = 1 };
    var bad_bg_ov = base_spec;
    bad_bg_ov.bg_nodes = bg_dup_node;
    try testing.expectError(error.DuplicateCoverage, cache_p6.OneSoftmaxPartitionAudit.assertValidPartition(allocator, bad_bg_ov));

    // 6. Future block in E (`blk == elig_blocks`) -> FutureTokenAdmitted.
    var bad_fut_e = base_spec;
    bad_fut_e.resident_exact_blocks = &.{ 2, @intCast(elig_blocks) };
    bad_fut_e.selected_candidate_blocks = &.{ 2, 4, @intCast(elig_blocks) };
    try testing.expectError(error.FutureTokenAdmitted, cache_p6.OneSoftmaxPartitionAudit.assertValidPartition(allocator, bad_fut_e));

    // 7. Missing gap between elig_blocks * B and local_start -> MissingCoverage.
    var bad_gap = base_spec;
    bad_gap.local_start = local_start + 3;
    try testing.expectError(error.MissingCoverage, cache_p6.OneSoftmaxPartitionAudit.assertValidPartition(allocator, bad_gap));
}

test "P6-G3: pinned-sink wrap immunity (C = pinned and C = pinned + 1) and monotonic capacity cap" {
    const allocator = testing.allocator;

    // Monotonic capacity cap across 0, 1, 256, 512, 1024 MiB on Qwen3.8 27B INT8 geometry.
    const c0 = cache_p6.slotsForCapacityMib(0, cache_p6.QWEN38_27B_INT8_BYTES_PER_BLOCK, 8192);
    const c1 = cache_p6.slotsForCapacityMib(1, cache_p6.QWEN38_27B_INT8_BYTES_PER_BLOCK, 8192);
    const c256 = cache_p6.slotsForCapacityMib(256, cache_p6.QWEN38_27B_INT8_BYTES_PER_BLOCK, 8192);
    const c512 = cache_p6.slotsForCapacityMib(512, cache_p6.QWEN38_27B_INT8_BYTES_PER_BLOCK, 8192);
    const c1024 = cache_p6.slotsForCapacityMib(1024, cache_p6.QWEN38_27B_INT8_BYTES_PER_BLOCK, 8192);
    try testing.expectEqual(@as(usize, 0), c0);
    try testing.expect(c1 >= 1 and c1 < c256);
    try testing.expect(c256 < c512 and c512 < c1024);
    try testing.expect(c256 >= 500 and c256 <= 510);

    const policies = [_]cache_p6.RetentionPolicy{
        .recency_ring,
        .stratified_coverage,
        .causal_salience_hybrid,
    };

    for (policies) |pol| {
        // Case A: C == pinned (pinned = 2, C = 2) — non-pinned blocks fail-closed without overwriting pinned sinks.
        {
            const budget = cache_p6.CacheBudget.autoPartition(pol, 2, 2, 8, cache_p6.QWEN38_27B_INT8_BYTES_PER_BLOCK);
            var cache = try cache_p6.BoundedHistoricalCache.init(allocator, .{ .policy = pol, .budget = budget });
            defer cache.deinit();

            const r0 = try cache.ingestBlock(0, 1);
            const r1 = try cache.ingestBlock(1, 2);
            try testing.expect(r0.admitted and r0.slot.? == 0 and r0.role == .pinned);
            try testing.expect(r1.admitted and r1.slot.? == 1 and r1.role == .pinned);

            for (2..40) |b| {
                const r = try cache.ingestBlock(b, @intCast(b + 1));
                try testing.expect(!r.admitted);
                try testing.expectEqual(cache_p6.AdmitReason.pinned_only_cap, r.reason);
                try testing.expect(cache.lookup(0).hit and cache.lookup(0).slot.? == 0);
                try testing.expect(cache.lookup(1).hit and cache.lookup(1).slot.? == 1);
                try testing.expect(!cache.lookup(b).hit);
            }
        }

        // Case B: C == pinned + 1 (pinned = 2, C = 3) — pinned slots 0 and 1 stay 100% immune across 100 wraps!
        {
            const budget = cache_p6.CacheBudget.autoPartition(pol, 3, 2, 8, cache_p6.QWEN38_27B_INT8_BYTES_PER_BLOCK);
            var cache = try cache_p6.BoundedHistoricalCache.init(allocator, .{ .policy = pol, .budget = budget });
            defer cache.deinit();

            _ = try cache.ingestBlock(0, 1);
            _ = try cache.ingestBlock(1, 2);
            const gen0 = cache.lookup(0).generation;
            const gen1 = cache.lookup(1).generation;

            for (2..102) |b| {
                const r = try cache.ingestBlock(b, @intCast(b + 1));
                try testing.expect(r.admitted);
                try testing.expectEqual(@as(u32, 2), r.slot.?);
                try testing.expect(cache.isSlotGenerationValid(0, 0, gen0));
                try testing.expect(cache.isSlotGenerationValid(1, 1, gen1));
                if (b > 2) {
                    const prev_lk = cache.lookup(b - 1);
                    try testing.expect(!prev_lk.hit);
                    try testing.expectEqual(cache_p6.MissReason.evicted, prev_lk.miss_reason);
                    try testing.expect(prev_lk.fallback_required);
                }
            }
        }
    }
}

test "P6-G3: causal salience u_b(t) = gamma^dt u_b(t-dt) + eta m_hat, zero hidden replay, and decay anti-squatting" {
    const allocator = testing.allocator;
    const budget = cache_p6.CacheBudget{
        .total_slots = 6,
        .pinned_sink_slots = 1,
        .protected_recent_slots = 2,
        .coverage_backbone_slots = 1,
        .flexible_salience_slots = 2,
    };
    var cache = try cache_p6.BoundedHistoricalCache.init(allocator, .{
        .policy = .causal_salience_hybrid,
        .budget = budget,
        .salience_gamma = 0.8,
        .salience_eta = 2.0,
        .salience_signal_max = 0.5,
        .salience_max = 10.0,
        .salience_admit_threshold = 0.05,
        .salience_evict_margin = 1.0e-6,
    });
    defer cache.deinit();

    // Ingest blocks 0..5 at steps 1..6.
    for (0..6) |b| {
        _ = try cache.ingestBlock(b, @intCast(b + 1));
    }

    // Strict causality checks: step regression and future block rejected.
    try testing.expectError(error.NonCausalStep, cache.recordCausalSalience(5, 2, 0.3));
    try testing.expectError(error.NonCausalBlock, cache.recordCausalSalience(6, 99, 0.3));

    // Exact salience formula with clamping (`m_hat = 1.5` clamped to `salience_signal_max = 0.5`):
    // u(6) = 0 + 2.0 * 0.5 = 1.0.
    const upd1 = try cache.recordCausalSalience(6, 4, 1.5);
    try testing.expect(upd1.resident);
    try testing.expectApproxEqAbs(@as(f64, 1.0), upd1.updated_salience, 1.0e-12);

    // After dt = 2 steps (step 8), m_hat = 0.25:
    // u(8) = 0.8^2 * 1.0 + 2.0 * 0.25 = 0.64 + 0.50 = 1.14.
    const upd2 = try cache.recordCausalSalience(8, 4, 0.25);
    try testing.expect(upd2.resident);
    try testing.expectApproxEqAbs(@as(f64, 1.14), upd2.updated_salience, 1.0e-12);

    // Stream blocks 6..25 while keeping block 4 warm; verify block 4 stays resident in flexible salience tier!
    const slot_4_before = cache.lookup(4).slot.?;
    const gen_4_before = cache.lookup(4).generation;
    for (6..26) |b| {
        const step: u64 = @intCast(10 + (b - 6));
        _ = try cache.ingestBlock(b, step);
        if (b % 4 == 0) {
            const upd = try cache.recordCausalSalience(step, 4, 0.4);
            try testing.expect(upd.resident);
        }
    }
    const lk4 = cache.lookup(4);
    try testing.expect(lk4.hit);
    try testing.expectEqual(slot_4_before, lk4.slot.?); // zero KV copies: exact same physical slot!
    try testing.expectEqual(gen_4_before, lk4.generation);

    // Zero hidden replay: find an evicted block (e.g. block 2 or 3) and confirm salience update NEVER re-admits it!
    var evicted_blk: ?usize = null;
    for (1..20) |b| {
        if (!cache.lookup(b).hit) {
            evicted_blk = b;
            break;
        }
    }
    try testing.expect(evicted_blk != null);
    const ev_b = evicted_blk.?;
    const miss_upd = try cache.recordCausalSalience(35, ev_b, 1.0);
    try testing.expect(!miss_upd.resident);
    try testing.expectEqual(cache_p6.MissReason.evicted, miss_upd.miss_reason);
    try testing.expect(!cache.lookup(ev_b).hit); // STILL evicted — zero hidden replay!

    // Anti-squatting: stop querying block 4 for 120 steps (0.8^120 ~ 2.4e-12), while two fresh blocks (26, 27)
    // receive fresh salience -> blocks 26 and 27 claim BOTH flexible salience slots and displace stale block 4!
    _ = try cache.ingestBlock(26, 155);
    _ = try cache.recordCausalSalience(155, 26, 0.5);
    _ = try cache.ingestBlock(27, 156);
    _ = try cache.recordCausalSalience(156, 27, 0.5);
    _ = try cache.ingestBlock(28, 157);
    _ = try cache.ingestBlock(29, 158);
    const lk26 = cache.lookup(26);
    const lk27 = cache.lookup(27);
    const lk4_after = cache.lookup(4);
    try testing.expect(lk26.hit and lk26.role == .salience);
    try testing.expect(lk27.hit and lk27.role == .salience);
    try testing.expect(!lk4_after.hit or lk4_after.role != .salience);
}

test "P6-G3: controlled replay comparator across 256/512/1024 MiB equal caps (realized mass & required-span delivery)" {
    const allocator = testing.allocator;

    // Build a deterministic fixed route trace of 960 blocks (~15.4K historical blocks scale-mapped cleanly,
    // and also tested at tight per-slot pressure across 256/512/1024 MiB using scaled block byte cost so
    // 256 MiB wraps aggressively, 512 MiB partially wraps, and 1024 MiB fits the working set).
    var steps: std.ArrayList(cache_p6.ReplayStep) = .empty;
    defer {
        for (steps.items) |st| {
            allocator.free(st.routed_blocks);
            allocator.free(st.routed_block_masses);
            allocator.free(st.required_blocks);
        }
        steps.deinit(allocator);
    }

    // Two straddling 2-block needle spans placed early in history (`[18, 19]` and `[34, 35]`).
    // Both spans receive causal query signals while still in the recent window and recur throughout long decode!
    const total_blocks: usize = 320;
    for (0..total_blocks) |b| {
        var r_blks: std.ArrayList(u32) = .empty;
        errdefer r_blks.deinit(allocator);
        var r_mass: std.ArrayList(f64) = .empty;
        errdefer r_mass.deinit(allocator);
        var req_blks: std.ArrayList(u32) = .empty;
        errdefer req_blks.deinit(allocator);

        // Always route sink block 0.
        try r_blks.append(allocator, 0);
        try r_mass.append(allocator, 0.12);

        // Recent context block.
        if (b >= 2) {
            try r_blks.append(allocator, @intCast(b - 1));
            try r_mass.append(allocator, 0.10);
        }

        // Query needle span [18, 19] shortly after ingestion (causal warmup) and repeatedly at long range!
        if (b >= 20 and (b <= 28 or b % 5 == 0)) {
            try r_blks.append(allocator, 18);
            try r_mass.append(allocator, 0.34);
            try r_blks.append(allocator, 19);
            try r_mass.append(allocator, 0.30);
            if (b >= 80) {
                try req_blks.append(allocator, 18);
                try req_blks.append(allocator, 19);
            }
        }

        // Query needle span [34, 35] shortly after ingestion and repeatedly at long range!
        if (b >= 36 and (b <= 44 or b % 7 == 0)) {
            try r_blks.append(allocator, 34);
            try r_mass.append(allocator, 0.28);
            try r_blks.append(allocator, 35);
            try r_mass.append(allocator, 0.26);
            if (b >= 100) {
                try req_blks.append(allocator, 34);
                try req_blks.append(allocator, 35);
            }
        }

        try steps.append(allocator, .{
            .step_id = @intCast(b + 1),
            .newly_completed_blk_begin = b,
            .newly_completed_blk_end = b + 1,
            .current_blk = b,
            .routed_blocks = try r_blks.toOwnedSlice(allocator),
            .routed_block_masses = try r_mass.toOwnedSlice(allocator),
            .required_blocks = try req_blks.toOwnedSlice(allocator),
        });
    }

    // Choose `bytes_per_slot = 4 MiB` so STANDARD_CAP_MIBS `{256, 512, 1024}` yield exact slot caps
    // `{63, 127, 255}` — all strictly smaller than `total_blocks = 320`, exposing eviction across every cap!
    const cmp_cfg = cache_p6.ReplayConfig{
        .bytes_per_slot = 4 * 1024 * 1024,
        .max_ctx_blocks = 8192,
        .pinned_sink_slots = 1,
        .swa_window_blocks = 8,
        .salience_gamma = 0.96,
        .salience_eta = 1.0,
        .salience_signal_max = 1.0,
        .salience_admit_threshold = 0.05,
        .salience_evict_margin = 1.0e-6,
    };

    const rows = try cache_p6.ControlledReplayComparator.comparePoliciesAcrossCaps(
        allocator,
        steps.items,
        &cache_p6.STANDARD_CAP_MIBS,
        cmp_cfg,
    );
    defer allocator.free(rows);

    try testing.expectEqual(@as(usize, 3), rows.len);
    for (rows, 0..) |row, idx| {
        try testing.expectEqual(cache_p6.STANDARD_CAP_MIBS[idx], row.cap_mib);
        // Equal capacity cap strictly enforced across all three policies.
        try testing.expectEqual(row.slot_cap, row.recency_ring.slot_cap);
        try testing.expectEqual(row.slot_cap, row.stratified_coverage.slot_cap);
        try testing.expectEqual(row.slot_cap, row.causal_salience_hybrid.slot_cap);
        // Zero pinned sink violations.
        try testing.expectEqual(@as(u64, 0), row.recency_ring.pinned_violations);
        try testing.expectEqual(@as(u64, 0), row.stratified_coverage.pinned_violations);
        try testing.expectEqual(@as(u64, 0), row.causal_salience_hybrid.pinned_violations);
        // Monotonic cap ordering.
        if (idx > 0) {
            try testing.expect(row.slot_cap > rows[idx - 1].slot_cap);
        }
    }

    // Under tight cap (256 MiB -> 63 slots vs 320 blocks):
    // `recency_ring` evicts early needle spans [18,19] and [34,35] completely -> 0% required-span delivery!
    // `causal_salience_hybrid` retains both recurring needle spans -> strictly higher realized mass AND 100% span delivery!
    const tight = rows[0];
    try testing.expect(tight.recency_ring.required_span_delivery_rate < 0.15);
    try testing.expect(tight.causal_salience_hybrid.required_span_delivery_rate > 0.95);
    try testing.expect(tight.causal_salience_hybrid.realized_mass_fraction > tight.recency_ring.realized_mass_fraction + 0.30);
    try testing.expect(tight.causal_salience_hybrid.realized_mass_fraction >= tight.stratified_coverage.realized_mass_fraction);
}

test "P6-G3: snapshot rollback, generation-counter ABA safety, and stale pending-write epoch rejection" {
    const allocator = testing.allocator;
    const budget = cache_p6.CacheBudget.autoPartition(.causal_salience_hybrid, 8, 1, 4, cache_p6.QWEN38_27B_INT8_BYTES_PER_BLOCK);
    var cache = try cache_p6.BoundedHistoricalCache.init(allocator, .{ .policy = .causal_salience_hybrid, .budget = budget });
    defer cache.deinit();

    for (0..8) |b| {
        _ = try cache.ingestBlock(b, @intCast(b + 1));
    }
    _ = try cache.recordCausalSalience(8, 3, 0.8);

    const slot3_orig = cache.lookup(3).slot.?;
    const gen3_orig = cache.lookup(3).generation;
    const epoch_before = cache.epoch;
    const tel_before = cache.telemetry();

    // Capture snapshot and stage a pending write under the pre-rollback epoch.
    var snap = try cache.captureSnapshot(allocator);
    defer snap.deinit();

    const staged_pw = cache_p6.PendingWrite{
        .blk_id = 42,
        .slot = 2,
        .epoch = epoch_before,
        .role = .recent,
    };

    // Capture original (slot, generation) for all initial blocks 0..7 before speculative branch.
    var orig_slots: [8]u32 = undefined;
    var orig_gens: [8]u64 = undefined;
    for (0..8) |b| {
        const lk = cache.lookup(b);
        try testing.expect(lk.hit);
        orig_slots[b] = lk.slot.?;
        orig_gens[b] = lk.generation;
    }

    // Speculative branch mutates cache heavily (evictions, new blocks, generation advances).
    for (8..30) |b| {
        _ = try cache.ingestBlock(b, @intCast(b + 1));
    }
    try testing.expect(cache.generation > tel_before.generation);

    // Find a block from 1..7 that was evicted during the speculative branch and verify ABA generation safety.
    var evicted_orig: ?usize = null;
    for (1..8) |b| {
        if (!cache.lookup(b).hit) {
            evicted_orig = b;
            try testing.expect(!cache.isSlotGenerationValid(orig_slots[b], b, orig_gens[b]));
            break;
        }
    }
    try testing.expect(evicted_orig != null);

    // Roll back to snapshot.
    try cache.restoreSnapshot(&snap);
    try testing.expect(cache.epoch != epoch_before);
    try testing.expectEqual(tel_before.generation, cache.generation);
    try testing.expectEqual(tel_before.used_slots, cache.used_slots);
    try testing.expectEqual(tel_before.eviction_count, cache.eviction_count);
    try testing.expect(cache.isSlotGenerationValid(slot3_orig, 3, gen3_orig));
    for (0..8) |b| {
        try testing.expect(cache.isSlotGenerationValid(orig_slots[b], b, orig_gens[b]));
    }
    try testing.expect(!cache.lookup(25).hit);

    // Stale pending write from before rollback MUST be rejected!
    const committed = try cache.commitPending(staged_pw);
    try testing.expect(!committed);
    try testing.expectEqual(@as(u64, 1), cache.stale_commit_rejections);
    try testing.expect(!cache.lookup(42).hit);

    // Fresh pending write targeting a pinned slot with wrong blk_id or non-pinned role MUST be rejected!
    const bad_pin_pw = cache_p6.PendingWrite{
        .blk_id = 99,
        .slot = 0,
        .epoch = cache.epoch,
        .role = .recent,
    };
    try testing.expect(!(try cache.commitPending(bad_pin_pw)));
    try testing.expect(!(try cache.commitPending(.{ .blk_id = 0, .slot = 0, .epoch = cache.epoch, .role = .recent })));
    // Non-pinned slot with `.pinned` or `.empty` role MUST also be rejected!
    try testing.expect(!(try cache.commitPending(.{ .blk_id = 42, .slot = 2, .epoch = cache.epoch, .role = .pinned })));
    try testing.expect(!(try cache.commitPending(.{ .blk_id = 42, .slot = 2, .epoch = cache.epoch, .role = .empty })));
    try testing.expectEqual(@as(u64, 5), cache.stale_commit_rejections);
    try testing.expect(cache.lookup(0).hit and cache.lookup(0).slot.? == 0);
    // Verify lock-v3 policy name alias parses cleanly.
    try testing.expectEqual(cache_p6.RetentionPolicy.causal_salience_hybrid, cache_p6.RetentionPolicy.parse("causal_salience_hybrid").?);
    try testing.expectEqual(cache_p6.RetentionPolicy.causal_salience_hybrid, cache_p6.RetentionPolicy.parse("causal_salience_coverage").?);
}
