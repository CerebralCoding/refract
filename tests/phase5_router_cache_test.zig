const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const router = refract.metal.photon_router_p5;
const cache_pol = refract.metal.photon_cache_policy_p5;

const TestRng = struct {
    state: u64,

    fn init(seed: u64) TestRng {
        return .{ .state = seed };
    }

    fn nextU64(self: *TestRng) u64 {
        self.state +%= 0x9e3779b97f4a7c15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        return z ^ (z >> 31);
    }

    fn nextUniform01(self: *TestRng) f64 {
        const u = self.nextU64() >> 11;
        return (@as(f64, @floatFromInt(u)) + 0.5) / 9007199254740992.0;
    }

    fn nextNormal(self: *TestRng, stddev: f32) f32 {
        const ua = self.nextUniform01();
        const ub = self.nextUniform01();
        const mag = @sqrt(-2.0 * @log(ua));
        return @floatCast(mag * @cos(2.0 * std.math.pi * ub) * @as(f64, stddev));
    }
};

fn applyRope(vec: []f32, pos: usize, n_heads: usize, head_dim: usize, theta: f64) void {
    const half = head_dim / 2;
    const p_f: f64 = @floatFromInt(pos);
    for (0..n_heads) |h| {
        const base = h * head_dim;
        for (0..half) |i| {
            const exp = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(head_dim));
            const inv_freq = 1.0 / std.math.pow(f64, theta, exp);
            const ang = p_f * inv_freq;
            const c: f32 = @floatCast(@cos(ang));
            const s: f32 = @floatCast(@sin(ang));
            const x0 = vec[base + i];
            const x1 = vec[base + half + i];
            vec[base + i] = x0 * c - x1 * s;
            vec[base + half + i] = x0 * s + x1 * c;
        }
    }
}

fn exactDotScaled(q: []const f32, k: []const f32, scale: f64) f64 {
    var acc: f64 = 0.0;
    for (q, k) |qv, kv| {
        acc += @as(f64, qv) * @as(f64, kv);
    }
    return acc * scale;
}

fn verifyDisjointCoverage(
    allocator: std.mem.Allocator,
    tree: *const router.ExtremaSummaryTree,
    elig_blocks: usize,
    excluded_exact: []const u32,
    selected_exact: []const u32,
    bg_nodes: []const router.BgFrontierNode,
) !usize {
    var elig_tok_end: usize = 0;
    if (elig_blocks > 0) {
        const last_leaf = tree.nodeView(.{ .level = 0, .index = @intCast(elig_blocks - 1) });
        elig_tok_end = last_leaf.tok_end;
    }

    const cov = try allocator.alloc(u32, elig_tok_end);
    defer allocator.free(cov);
    @memset(cov, 0);

    // Mark excluded exact blocks (within `[0, elig_blocks)`).
    var seen_excl = std.AutoHashMap(u32, void).init(allocator);
    defer seen_excl.deinit();
    for (excluded_exact) |eb| {
        if (eb >= elig_blocks) continue;
        if (seen_excl.contains(eb)) continue;
        try seen_excl.put(eb, {});
        const lv = tree.nodeView(.{ .level = 0, .index = eb });
        for (lv.tok_start..lv.tok_end) |t| cov[t] += 1;
    }

    // Mark selected exact blocks.
    for (selected_exact) |sb| {
        try testing.expect(sb < elig_blocks);
        const lv = tree.nodeView(.{ .level = 0, .index = sb });
        for (lv.tok_start..lv.tok_end) |t| cov[t] += 1;
    }

    // Mark emitted background summary nodes.
    for (bg_nodes) |bn| {
        try testing.expect(bn.blk_start < bn.blk_end);
        try testing.expect(bn.blk_end <= elig_blocks);
        try testing.expect(bn.tok_start < bn.tok_end);
        try testing.expect(bn.tok_end <= elig_tok_end);
        try testing.expectEqual(@as(usize, bn.token_count), @as(usize, bn.tok_end - bn.tok_start));
        for (bn.tok_start..bn.tok_end) |t| cov[t] += 1;
    }

    // Every single eligible token in `[0, h)` MUST be covered STRICTLY ONCE!
    for (cov) |c| {
        try testing.expectEqual(@as(u32, 1), c);
    }
    return elig_tok_end;
}

test "AWSP-P5-G3-ROUTER-CACHE-1: Mathematical upper-bound, Jensen lower-bound, partial-tail weighted merge, and quantized eps_q proof" {
    const allocator = testing.allocator;
    var rng = TestRng.init(0x5055_0101);

    const configs = [_]struct { fanout: usize, block_size: usize, n_kv_heads: usize, n_heads: usize, head_dim: usize, n_tokens: usize }{
        .{ .fanout = 4, .block_size = 16, .n_kv_heads = 2, .n_heads = 8, .head_dim = 16, .n_tokens = 133 },
        .{ .fanout = 8, .block_size = 16, .n_kv_heads = 2, .n_heads = 4, .head_dim = 64, .n_tokens = 267 },
        .{ .fanout = 16, .block_size = 16, .n_kv_heads = 1, .n_heads = 4, .head_dim = 256, .n_tokens = 291 },
    };

    for (configs) |cfg| {
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const keys = try allocator.alloc(f32, cfg.n_tokens * kv_dim);
        defer allocator.free(keys);
        const vals = try allocator.alloc(f32, cfg.n_tokens * kv_dim);
        defer allocator.free(vals);

        for (0..cfg.n_tokens) |t| {
            const s = t * kv_dim;
            for (0..kv_dim) |d| {
                keys[s + d] = rng.nextNormal(0.9);
                vals[s + d] = rng.nextNormal(0.7);
            }
            applyRope(keys[s .. s + kv_dim], t, cfg.n_kv_heads, cfg.head_dim, 10000.0);
        }

        var tree = try router.ExtremaSummaryTree.init(allocator, cfg.fanout, cfg.block_size, cfg.n_kv_heads, cfg.head_dim);
        defer tree.deinit();
        const added_blks = try tree.appendTokens(keys, vals, cfg.n_tokens);
        try testing.expectEqual((cfg.n_tokens + cfg.block_size - 1) / cfg.block_size, added_blks);
        try testing.expectEqual(cfg.n_tokens, tree.total_tokens);
        try testing.expect(tree.height() >= 2);

        // Verify partial tail never receives full B token count.
        const rem_tail = cfg.n_tokens % cfg.block_size;
        if (rem_tail > 0) {
            const tail_leaf = tree.nodeView(.{ .level = 0, .index = @intCast(added_blks - 1) });
            try testing.expectEqual(@as(u32, @intCast(rem_tail)), tail_leaf.token_count);
            try testing.expect(tail_leaf.token_count < cfg.block_size);
        }

        // Verify root exact weighted merge of mu_k and mu_v across all tokens including partial tail.
        const root = tree.nodeView(.{ .level = @intCast(tree.height() - 1), .index = 0 });
        try testing.expectEqual(@as(u32, @intCast(cfg.n_tokens)), root.token_count);
        for (0..kv_dim) |d| {
            var sum_k: f64 = 0.0;
            var sum_v: f64 = 0.0;
            for (0..cfg.n_tokens) |t| {
                sum_k += @as(f64, keys[t * kv_dim + d]);
                sum_v += @as(f64, vals[t * kv_dim + d]);
            }
            const exp_k = sum_k / @as(f64, @floatFromInt(cfg.n_tokens));
            const exp_v = sum_v / @as(f64, @floatFromInt(cfg.n_tokens));
            try testing.expect(@abs(@as(f64, root.mu_k[d]) - exp_k) < 1.0e-5);
            try testing.expect(@abs(@as(f64, root.mu_v[d]) - exp_v) < 1.0e-5);
        }

        // Test 100% of nodes at ALL levels against random post-RoPE queries.
        const scale = router.attentionScale(cfg.head_dim);
        const q = try allocator.alloc(f32, cfg.n_heads * cfg.head_dim);
        defer allocator.free(q);
        const group_size = cfg.n_heads / cfg.n_kv_heads;

        for (0..6) |q_iter| {
            for (q) |*v| v.* = rng.nextNormal(1.0);
            applyRope(q, cfg.n_tokens + q_iter, cfg.n_heads, cfg.head_dim, 10000.0);

            for (0..tree.height()) |lvl| {
                const n_nodes = tree.levelCount(lvl);
                for (0..n_nodes) |idx| {
                    const nv = tree.nodeView(.{ .level = @intCast(lvl), .index = @intCast(idx) });
                    const n_u: usize = nv.token_count;
                    try testing.expectEqual(n_u, @as(usize, nv.tok_end - nv.tok_start));

                    for (0..cfg.n_heads) |h| {
                        const kh = h / group_size;
                        const q_h = q[h * cfg.head_dim .. (h + 1) * cfg.head_dim];
                        const b = router.scoreNodeHead(nv, q_h, kh, cfg.head_dim, .{});
                        try testing.expect(b.is_strict_upper_bound);

                        var max_logit: f64 = -std.math.inf(f64);
                        var exact_lse: f64 = -std.math.inf(f64);
                        for (nv.tok_start..nv.tok_end) |t| {
                            const k_off = t * kv_dim + kh * cfg.head_dim;
                            const l = exactDotScaled(q_h, keys[k_off .. k_off + cfg.head_dim], scale);
                            if (l > max_logit) max_logit = l;
                            exact_lse = router.logAddExp(exact_lse, l);
                        }
                        const log_n = @log(@as(f64, @floatFromInt(n_u)));
                        // Proof 1: Upper bound U_u(q) >= max_{i in u} (q^T k_i / sqrt(d_h)) - 1e-5
                        try testing.expect(b.upper_logit >= max_logit - 1.0e-5);
                        // Proof 2: Jensen lower bound L_u(q) <= logsumexp(...) - log(n_u) + 1e-5
                        try testing.expect(b.lower_logit <= (exact_lse - log_n) + 1.0e-5);
                        // Proof 3: Log-mass sandwich log(n_u) + L_u <= exact_lse <= log(n_u) + U_u
                        try testing.expect(b.log_mass_lower <= exact_lse + 1.0e-5);
                        try testing.expect(b.log_mass_upper >= exact_lse - 1.0e-5);
                    }
                }
            }
        }

        // Verify quantized extrema + strict_coord_margin stays a 100% valid upper bound,
        // while heuristic_quantized clearly flags `is_strict_upper_bound == false`.
        const eps_q: f64 = 0.05;
        tree.quantizeExtremaInPlace(eps_q);
        for (q) |*v| v.* = rng.nextNormal(1.0);
        for (0..tree.height()) |lvl| {
            for (0..tree.levelCount(lvl)) |idx| {
                const nv = tree.nodeView(.{ .level = @intCast(lvl), .index = @intCast(idx) });
                const q_h = q[0..cfg.head_dim];
                const b_strict = router.scoreNodeHead(nv, q_h, 0, cfg.head_dim, .{
                    .mode = .strict_coord_margin,
                    .eps_q = eps_q,
                });
                const b_heur = router.scoreNodeHead(nv, q_h, 0, cfg.head_dim, .{
                    .mode = .heuristic_quantized,
                    .eps_q = eps_q,
                });
                try testing.expect(b_strict.is_strict_upper_bound);
                try testing.expect(!b_heur.is_strict_upper_bound);

                var max_logit: f64 = -std.math.inf(f64);
                for (nv.tok_start..nv.tok_end) |t| {
                    const k_off = t * kv_dim;
                    const l = exactDotScaled(q_h, keys[k_off .. k_off + cfg.head_dim], scale);
                    if (l > max_logit) max_logit = l;
                }
                try testing.expect(b_strict.upper_logit >= max_logit - 1.0e-5);
            }
        }
    }

    // Direct test of exactWeightedMerge with asymmetric partial token counts (n_a = 16, n_b = 5).
    const ka_min = [_]f32{ -1.0, 2.0 };
    const ka_max = [_]f32{ 3.0, 4.0 };
    const ka_mu = [_]f32{ 1.0, 3.0 };
    const va_mu = [_]f32{ 0.5, -1.0 };
    const kb_min = [_]f32{ -2.0, 2.5 };
    const kb_max = [_]f32{ 1.5, 6.0 };
    const kb_mu = [_]f32{ -1.0, 5.0 };
    const vb_mu = [_]f32{ 2.0, 3.0 };
    var om_min: [2]f32 = undefined;
    var om_max: [2]f32 = undefined;
    var om_k: [2]f32 = undefined;
    var om_v: [2]f32 = undefined;
    const n_tot = try router.exactWeightedMerge(
        16,
        &ka_min,
        &ka_max,
        &ka_mu,
        &va_mu,
        5,
        &kb_min,
        &kb_max,
        &kb_mu,
        &vb_mu,
        &om_min,
        &om_max,
        &om_k,
        &om_v,
    );
    try testing.expectEqual(@as(u32, 21), n_tot);
    try testing.expectApproxEqAbs(@as(f32, -2.0), om_min[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 2.0), om_min[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 3.0), om_max[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 6.0), om_max[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, (16.0 * 1.0 + 5.0 * -1.0) / 21.0), om_k[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, (16.0 * 3.0 + 5.0 * 5.0) / 21.0), om_k[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, (16.0 * 0.5 + 5.0 * 2.0) / 21.0), om_v[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, (16.0 * -1.0 + 5.0 * 3.0) / 21.0), om_v[1], 1e-6);
}

test "AWSP-P5-G3-ROUTER-CACHE-2: Exhaustive disjoint partition coverage, fail-closed buffer check, and adaptive-K bounds" {
    const allocator = testing.allocator;
    var rng = TestRng.init(0x5055_0202);

    const n_kv_heads: usize = 2;
    const n_heads: usize = 4;
    const head_dim: usize = 16;
    const kv_dim = n_kv_heads * head_dim;
    const block_size: usize = 16;

    const token_lengths = [_]usize{ 1, 7, 16, 17, 37, 100, 129, 275, 513 };
    const fanouts = [_]usize{ 4, 8, 16 };
    const excl_sets = [_][]const u32{
        &.{},
        &.{0},
        &.{ 0, 1, 2 },
        &.{ 0, 5, 17 },
    };
    const policies = [_]router.ScoringPolicy{
        .single_query_extrema,
        .mean_key_centroid,
        .pool_max_extrema,
        .pool_lse_extrema,
        .mass_upper_bound,
        .peak_needle_bound,
        .two_stage_rerank,
    };
    const metrics = [_]router.PriorityMetric{
        .score,
        .mass_upper_bound,
        .upper_lower_mass_gap,
        .logit_uncertainty,
    };

    var pool = try router.CausalQueryPool.init(allocator, 4, n_heads, head_dim);
    defer pool.deinit();
    var q_buf: [n_heads * head_dim]f32 = undefined;
    for (0..4) |s| {
        for (&q_buf) |*v| v.* = rng.nextNormal(1.0);
        try pool.push(@intCast(s + 1), &q_buf);
    }

    var exact_out: [64]u32 = undefined;
    var bg_out: [1024]router.BgFrontierNode = undefined;

    for (fanouts) |fanout| {
        for (token_lengths) |n_toks| {
            const keys = try allocator.alloc(f32, n_toks * kv_dim);
            defer allocator.free(keys);
            const vals = try allocator.alloc(f32, n_toks * kv_dim);
            defer allocator.free(vals);
            for (keys) |*v| v.* = rng.nextNormal(0.6);
            for (vals) |*v| v.* = rng.nextNormal(0.6);

            var tree = try router.ExtremaSummaryTree.init(allocator, fanout, block_size, n_kv_heads, head_dim);
            defer tree.deinit();
            _ = try tree.appendTokens(keys, vals, n_toks);
            const elig_blocks = tree.leafCount();

            for (excl_sets) |excl| {
                const min_cov = try router.minDisjointCoverSize(allocator, &tree, elig_blocks, excl);
                const budgets = [_]struct { v: usize, k: usize, m: usize }{
                    .{ .v = 0, .k = 4, .m = 8 },
                    .{ .v = 1, .k = 2, .m = 4 },
                    .{ .v = 5, .k = 2, .m = 6 },
                    .{ .v = 20, .k = 4, .m = 12 },
                    .{ .v = 64, .k = 0, .m = 16 },
                    .{ .v = 256, .k = 8, .m = 32 },
                    .{ .v = 1024, .k = 16, .m = 64 },
                };

                for (budgets, 0..) |b, bi| {
                    const pol = policies[(bi + fanout) % policies.len];
                    const met = metrics[(bi + n_toks) % metrics.len];
                    const res = try router.refineDisjointFrontier(
                        allocator,
                        &tree,
                        &pool,
                        elig_blocks,
                        excl,
                        .{
                            .policy = pol,
                            .priority_metric = met,
                            .v_max = b.v,
                            .k_max = b.k,
                            .m_max = b.m,
                        },
                        &exact_out,
                        &bg_out,
                    );

                    try testing.expect(res.visited_nodes <= b.v);
                    try testing.expect(res.selected_exact_blocks <= b.k);
                    if (b.m >= min_cov) {
                        try testing.expect(res.emitted_bg_nodes <= b.m);
                    }
                    const total_toks = try verifyDisjointCoverage(
                        allocator,
                        &tree,
                        elig_blocks,
                        excl,
                        exact_out[0..res.selected_exact_blocks],
                        bg_out[0..res.emitted_bg_nodes],
                    );
                    const expected_non_excl = tree.eligibleTokenCount(elig_blocks, excl);
                    try testing.expectEqual(expected_non_excl, res.covered_eligible_tokens);
                    try testing.expectEqual(n_toks, total_toks);

                    // Fail-closed output buffer check (zero silent truncation!).
                    if (res.emitted_bg_nodes > 0) {
                        const err_bg = router.refineDisjointFrontier(
                            allocator,
                            &tree,
                            &pool,
                            elig_blocks,
                            excl,
                            .{ .policy = pol, .priority_metric = met, .v_max = b.v, .k_max = b.k, .m_max = b.m },
                            &exact_out,
                            bg_out[0 .. res.emitted_bg_nodes - 1],
                        );
                        try testing.expectError(error.OutputBufferTooSmall, err_bg);
                    }
                    if (res.selected_exact_blocks > 0) {
                        const err_ex = router.refineDisjointFrontier(
                            allocator,
                            &tree,
                            &pool,
                            elig_blocks,
                            excl,
                            .{ .policy = pol, .priority_metric = met, .v_max = b.v, .k_max = b.k, .m_max = b.m },
                            exact_out[0 .. res.selected_exact_blocks - 1],
                            &bg_out,
                        );
                        try testing.expectError(error.OutputBufferTooSmall, err_ex);
                    }
                }
            }
        }
    }

    // Adaptive-K early stopping proof: 1 dominant needle block + 63 low-logit blocks -> stops at K_min <= K < K_max!
    var adapt_tree = try router.ExtremaSummaryTree.init(allocator, 8, 16, 1, 16);
    defer adapt_tree.deinit();
    var blk_k: [16 * 16]f32 = undefined;
    var blk_v: [16 * 16]f32 = @splat(0.1);
    for (0..64) |b| {
        if (b == 19) {
            // All 16 tokens strongly aligned with q -> huge mass!
            for (0..16) |t| {
                for (0..16) |d| blk_k[t * 16 + d] = if (d == 0) 32.0 else 0.0;
            }
        } else {
            @memset(&blk_k, 0.0);
        }
        _ = try adapt_tree.appendBlock(&blk_k, &blk_v, 16);
    }
    var adapt_pool = try router.CausalQueryPool.init(allocator, 2, 1, 16);
    defer adapt_pool.deinit();
    var q_needle: [16]f32 = @splat(0.0);
    q_needle[0] = 4.0;
    try adapt_pool.push(1, &q_needle);

    const res_adapt = try router.refineDisjointFrontier(
        allocator,
        &adapt_tree,
        &adapt_pool,
        64,
        &.{},
        .{
            .policy = .single_query_extrema,
            .v_max = 256,
            .k_min = 1,
            .k_max = 16,
            .m_max = 64,
            .adaptive_mass_threshold = 0.05,
        },
        &exact_out,
        &bg_out,
    );
    try testing.expectEqual(router.BudgetHitReason.adaptive_threshold, res_adapt.budget_hit_reason);
    try testing.expect(res_adapt.selected_exact_blocks >= 1 and res_adapt.selected_exact_blocks < 16);
    try testing.expectEqual(@as(u32, 19), exact_out[0]);
    try testing.expect(res_adapt.upper_mass_fraction <= 0.05);
    _ = try verifyDisjointCoverage(allocator, &adapt_tree, 64, &.{}, exact_out[0..res_adapt.selected_exact_blocks], bg_out[0..res_adapt.emitted_bg_nodes]);

    // Verify K_min floor is respected even when threshold is already met at K=1.
    const res_kmin = try router.refineDisjointFrontier(
        allocator,
        &adapt_tree,
        &adapt_pool,
        64,
        &.{},
        .{
            .policy = .single_query_extrema,
            .v_max = 256,
            .k_min = 3,
            .k_max = 16,
            .m_max = 64,
            .adaptive_mass_threshold = 0.05,
        },
        &exact_out,
        &bg_out,
    );
    try testing.expectEqual(@as(usize, 3), res_kmin.selected_exact_blocks);
    try testing.expectEqual(router.BudgetHitReason.adaptive_threshold, res_kmin.budget_hit_reason);
}

test "AWSP-P5-G3-ROUTER-CACHE-3: Strict causality (future blocks & queries), deterministic blk_id tie-breaking, and V_max cap" {
    const allocator = testing.allocator;
    var rng = TestRng.init(0x5055_0303);

    const n_kv_heads: usize = 2;
    const n_heads: usize = 4;
    const head_dim: usize = 32;
    const kv_dim = n_kv_heads * head_dim;
    const block_size: usize = 16;
    const elig_blocks: usize = 37; // non-power-of-F!

    var tree_a = try router.ExtremaSummaryTree.init(allocator, 8, block_size, n_kv_heads, head_dim);
    defer tree_a.deinit();
    var tree_b = try router.ExtremaSummaryTree.init(allocator, 8, block_size, n_kv_heads, head_dim);
    defer tree_b.deinit();

    const blk_k = try allocator.alloc(f32, block_size * kv_dim);
    defer allocator.free(blk_k);
    const blk_v = try allocator.alloc(f32, block_size * kv_dim);
    defer allocator.free(blk_v);

    for (0..elig_blocks) |_| {
        for (blk_k) |*v| v.* = rng.nextNormal(0.8);
        for (blk_v) |*v| v.* = rng.nextNormal(0.5);
        _ = try tree_a.appendBlock(blk_k, blk_v, block_size);
        _ = try tree_b.appendBlock(blk_k, blk_v, block_size);
    }
    // Append 50 adversarial extreme future blocks ONLY to tree_b!
    for (0..50) |fb| {
        const sign: f32 = if (fb % 2 == 0) 1.0e4 else -1.0e4;
        @memset(blk_k, sign);
        @memset(blk_v, sign);
        _ = try tree_b.appendBlock(blk_k, blk_v, block_size);
    }

    var pool = try router.CausalQueryPool.init(allocator, 16, n_heads, head_dim);
    defer pool.deinit();
    const q = try allocator.alloc(f32, n_heads * head_dim);
    defer allocator.free(q);
    for (1..6) |s| {
        for (q) |*v| v.* = rng.nextNormal(1.0);
        try pool.push(@intCast(s), q);
    }

    // Verify non-causal step regression is rejected.
    try testing.expectError(error.NonCausalStep, pool.push(4, q));

    var ex_a: [32]u32 = undefined;
    var bg_a: [256]router.BgFrontierNode = undefined;
    var ex_b: [32]u32 = undefined;
    var bg_b: [256]router.BgFrontierNode = undefined;

    const cfg = router.RefinementConfig{
        .policy = .pool_max_extrema,
        .v_max = 128,
        .k_max = 6,
        .m_max = 40,
        .max_query_step = 5,
    };

    const res_a = try router.refineDisjointFrontier(allocator, &tree_a, &pool, elig_blocks, &.{0}, cfg, &ex_a, &bg_a);

    // Now push adversarial future queries at steps 6..10 into `pool` and run on `tree_b` with `max_query_step = 5`!
    for (6..11) |s| {
        @memset(q, @as(f32, @floatFromInt(s)) * 1.0e3);
        try pool.push(@intCast(s), q);
    }
    const res_b = try router.refineDisjointFrontier(allocator, &tree_b, &pool, elig_blocks, &.{0}, cfg, &ex_b, &bg_b);

    // 100% bit-identical routing decisions despite adversarial future blocks & future queries!
    try testing.expectEqual(res_a.visited_nodes, res_b.visited_nodes);
    try testing.expectEqual(res_a.selected_exact_blocks, res_b.selected_exact_blocks);
    try testing.expectEqual(res_a.emitted_bg_nodes, res_b.emitted_bg_nodes);
    try testing.expectEqual(res_a.budget_hit_reason, res_b.budget_hit_reason);
    try testing.expectEqualSlices(u32, ex_a[0..res_a.selected_exact_blocks], ex_b[0..res_b.selected_exact_blocks]);
    for (bg_a[0..res_a.emitted_bg_nodes], bg_b[0..res_b.emitted_bg_nodes]) |na, nb| {
        try testing.expectEqual(na.level, nb.level);
        try testing.expectEqual(na.node_index, nb.node_index);
        try testing.expectEqual(na.blk_start, nb.blk_start);
        try testing.expectEqual(na.blk_end, nb.blk_end);
        try testing.expectEqual(na.token_count, nb.token_count);
        try testing.expectEqual(na.score, nb.score);
    }

    // Deterministic tie-breaking strictly by absolute `blk_id`: identical blocks -> lowest blk_ids win!
    var tie_tree = try router.ExtremaSummaryTree.init(allocator, 4, 8, 1, 8);
    defer tie_tree.deinit();
    const tie_k: [8 * 8]f32 = @splat(1.0);
    const tie_v: [8 * 8]f32 = @splat(0.5);
    for (0..32) |_| _ = try tie_tree.appendBlock(&tie_k, &tie_v, 8);

    var tie_pool = try router.CausalQueryPool.init(allocator, 2, 1, 8);
    defer tie_pool.deinit();
    const tie_q: [8]f32 = @splat(1.0);
    try tie_pool.push(1, &tie_q);

    const res_tie = try router.refineDisjointFrontier(
        allocator,
        &tie_tree,
        &tie_pool,
        32,
        &.{},
        .{ .policy = .single_query_extrema, .v_max = 128, .k_max = 5, .m_max = 64 },
        &ex_a,
        &bg_a,
    );
    try testing.expectEqual(@as(usize, 5), res_tie.selected_exact_blocks);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4 }, ex_a[0..5]);

    // Strict V_max cap verification across sweep.
    for ([_]usize{ 0, 1, 2, 5, 10, 20, 40 }) |v_cap| {
        const res_v = try router.refineDisjointFrontier(
            allocator,
            &tree_a,
            &pool,
            elig_blocks,
            &.{},
            .{ .policy = .single_query_extrema, .v_max = v_cap, .k_max = 8, .m_max = 64, .max_query_step = 5 },
            &ex_a,
            &bg_a,
        );
        try testing.expect(res_v.visited_nodes <= v_cap);
        if (v_cap < 10) {
            try testing.expectEqual(router.BudgetHitReason.v_max, res_v.budget_hit_reason);
        }
        _ = try verifyDisjointCoverage(allocator, &tree_a, elig_blocks, &.{}, ex_a[0..res_v.selected_exact_blocks], bg_a[0..res_v.emitted_bg_nodes]);
    }
}

test "AWSP-P5-G3-ROUTER-CACHE-4: Synthetic distant-needle retrieval — extrema and pool_max_extrema outperform mean_key_centroid" {
    const allocator = testing.allocator;
    var rng = TestRng.init(0x5055_0404);

    const n_blocks: usize = 128; // 2,048 tokens far beyond SWA!
    const block_size: usize = 16;
    const head_dim: usize = 64;
    const n_trials: usize = 24;
    const top_k: usize = 4;

    var hits_centroid: usize = 0;
    var hits_single_extrema: usize = 0;
    var hits_pool_max: usize = 0;
    var hits_pool_lse: usize = 0;
    var hits_two_stage: usize = 0;

    var exact_out: [16]u32 = undefined;
    var bg_out: [256]router.BgFrontierNode = undefined;

    for (0..n_trials) |trial| {
        const needle_blk: u32 = @intCast(2 + (trial * 7) % 40); // Distant history far beyond local SWA!

        // Build unit-norm needle direction.
        var needle_dir: [head_dim]f32 = undefined;
        var norm2: f64 = 0.0;
        for (&needle_dir) |*v| {
            const x = rng.nextNormal(1.0);
            v.* = x;
            norm2 += @as(f64, x) * @as(f64, x);
        }
        const inv_norm: f32 = @floatCast(1.0 / @sqrt(norm2));
        for (&needle_dir) |*v| v.* *= inv_norm;

        var tree = try router.ExtremaSummaryTree.init(allocator, 8, block_size, 1, head_dim);
        defer tree.deinit();

        var blk_k: [block_size * head_dim]f32 = undefined;
        var blk_v: [block_size * head_dim]f32 = @splat(0.1);

        for (0..n_blocks) |b| {
            for (0..block_size) |t| {
                for (0..head_dim) |d| {
                    blk_k[t * head_dim + d] = rng.nextNormal(0.35);
                }
            }
            if (b == needle_blk) {
                // Plant a sharp needle at token 0 and an anti-aligned canceler at token 1 inside this diffuse block:
                // mean key `mu_k` cancels out the needle signal (~0), while coordinate extrema `[k_min, k_max]` preserve it!
                for (0..head_dim) |d| {
                    blk_k[0 * head_dim + d] = needle_dir[d] * 6.5;
                    blk_k[1 * head_dim + d] = -needle_dir[d] * 6.5;
                }
            }
            _ = try tree.appendBlock(&blk_k, &blk_v, block_size);
        }

        // Build causal query pool:
        // - Step 1 (`q_{t-1}`): strong needle retrieval cue
        // - Step 2 (`q_t`): slightly attenuated/noisy current query
        var pool = try router.CausalQueryPool.init(allocator, 4, 1, head_dim);
        defer pool.deinit();
        var q_prev: [head_dim]f32 = undefined;
        var q_cur: [head_dim]f32 = undefined;
        for (0..head_dim) |d| {
            q_prev[d] = needle_dir[d] * 5.0 + rng.nextNormal(0.15);
            q_cur[d] = needle_dir[d] * 3.5 + rng.nextNormal(0.25);
        }
        try pool.push(1, &q_prev);
        try pool.push(2, &q_cur);

        const base_cfg = router.RefinementConfig{
            .v_max = 256,
            .k_max = top_k,
            .m_max = 128,
            .pool_lse_tau = 0.5,
            .rerank_alpha = 0.75,
        };

        // 1. Phase IV baseline: mean_key_centroid
        {
            var c = base_cfg;
            c.policy = .mean_key_centroid;
            const r = try router.refineDisjointFrontier(allocator, &tree, &pool, n_blocks, &.{0}, c, &exact_out, &bg_out);
            for (exact_out[0..r.selected_exact_blocks]) |sb| {
                if (sb == needle_blk) hits_centroid += 1;
            }
        }
        // 2. single_query_extrema
        {
            var c = base_cfg;
            c.policy = .single_query_extrema;
            const r = try router.refineDisjointFrontier(allocator, &tree, &pool, n_blocks, &.{0}, c, &exact_out, &bg_out);
            for (exact_out[0..r.selected_exact_blocks]) |sb| {
                if (sb == needle_blk) hits_single_extrema += 1;
            }
        }
        // 3. pool_max_extrema
        {
            var c = base_cfg;
            c.policy = .pool_max_extrema;
            const r = try router.refineDisjointFrontier(allocator, &tree, &pool, n_blocks, &.{0}, c, &exact_out, &bg_out);
            for (exact_out[0..r.selected_exact_blocks]) |sb| {
                if (sb == needle_blk) hits_pool_max += 1;
            }
        }
        // 4. pool_lse_extrema
        {
            var c = base_cfg;
            c.policy = .pool_lse_extrema;
            const r = try router.refineDisjointFrontier(allocator, &tree, &pool, n_blocks, &.{0}, c, &exact_out, &bg_out);
            for (exact_out[0..r.selected_exact_blocks]) |sb| {
                if (sb == needle_blk) hits_pool_lse += 1;
            }
        }
        // 5. two_stage_rerank
        {
            var c = base_cfg;
            c.policy = .two_stage_rerank;
            const r = try router.refineDisjointFrontier(allocator, &tree, &pool, n_blocks, &.{0}, c, &exact_out, &bg_out);
            for (exact_out[0..r.selected_exact_blocks]) |sb| {
                if (sb == needle_blk) hits_two_stage += 1;
            }
        }
    }

    const rec_centroid = @as(f64, @floatFromInt(hits_centroid)) / @as(f64, @floatFromInt(n_trials));
    const rec_single = @as(f64, @floatFromInt(hits_single_extrema)) / @as(f64, @floatFromInt(n_trials));
    const rec_pool_max = @as(f64, @floatFromInt(hits_pool_max)) / @as(f64, @floatFromInt(n_trials));
    const rec_pool_lse = @as(f64, @floatFromInt(hits_pool_lse)) / @as(f64, @floatFromInt(n_trials));
    const rec_two_stage = @as(f64, @floatFromInt(hits_two_stage)) / @as(f64, @floatFromInt(n_trials));

    // Prove extrema / pool_max_extrema / pool_lse_extrema / two_stage_rerank crush mean_key_centroid on diffuse distant needles!
    try testing.expect(rec_centroid <= 0.25);
    try testing.expect(rec_single >= 0.90);
    try testing.expect(rec_pool_max >= 0.95);
    try testing.expect(rec_pool_lse >= 0.95);
    try testing.expect(rec_two_stage >= 0.90);
    try testing.expect(rec_pool_max >= rec_centroid + 0.70);

    // Sub-test B: Causal query pool advantage — needle cue appeared in recent causal query `q_{t-1}` in Q_t
    // while current query `q_t` points elsewhere; `pool_max_extrema` & `pool_lse_extrema` recover the needle
    // whereas `single_query_extrema` and `mean_key_centroid` miss it!
    {
        var tree = try router.ExtremaSummaryTree.init(allocator, 8, block_size, 1, head_dim);
        defer tree.deinit();
        var blk_k: [block_size * head_dim]f32 = undefined;
        var blk_v: [block_size * head_dim]f32 = @splat(0.1);
        const target_blk: u32 = 13;
        for (0..64) |b| {
            for (0..block_size * head_dim) |i| blk_k[i] = rng.nextNormal(0.2);
            if (b == target_blk) {
                for (0..head_dim) |d| {
                    blk_k[d] = if (d == 0) 12.0 else 0.0;
                    blk_k[head_dim + d] = if (d == 0) -12.0 else 0.0;
                }
            }
            _ = try tree.appendBlock(&blk_k, &blk_v, block_size);
        }
        var pool = try router.CausalQueryPool.init(allocator, 4, 1, head_dim);
        defer pool.deinit();
        var q_past: [head_dim]f32 = @splat(0.0);
        q_past[0] = 6.0;
        var q_now: [head_dim]f32 = @splat(0.0);
        q_now[1] = 1.0; // orthogonal to dim 0!
        try pool.push(1, &q_past);
        try pool.push(2, &q_now);

        const r_single = try router.refineDisjointFrontier(allocator, &tree, &pool, 64, &.{0}, .{
            .policy = .single_query_extrema,
            .v_max = 128,
            .k_max = 1,
            .m_max = 64,
        }, &exact_out, &bg_out);
        const single_found = (r_single.selected_exact_blocks == 1 and exact_out[0] == target_blk);

        const r_pmax = try router.refineDisjointFrontier(allocator, &tree, &pool, 64, &.{0}, .{
            .policy = .pool_max_extrema,
            .v_max = 128,
            .k_max = 1,
            .m_max = 64,
        }, &exact_out, &bg_out);
        try testing.expectEqual(@as(usize, 1), r_pmax.selected_exact_blocks);
        try testing.expectEqual(target_blk, exact_out[0]);

        const r_plse = try router.refineDisjointFrontier(allocator, &tree, &pool, 64, &.{0}, .{
            .policy = .pool_lse_extrema,
            .pool_lse_tau = 0.5,
            .v_max = 128,
            .k_max = 1,
            .m_max = 64,
        }, &exact_out, &bg_out);
        try testing.expectEqual(@as(usize, 1), r_plse.selected_exact_blocks);
        try testing.expectEqual(target_blk, exact_out[0]);
        try testing.expect(!single_found);
    }

    // Sub-test C: `mass_upper_bound` (`log(n_u) + U_u(q)`) vs `peak_needle_bound` (`U_u(q)`):
    // Full block 0 (`n=16`, logit=4.0 -> mass_ub = log(16)+4.0 = 6.77) vs partial tail block 1 (`n=1`, logit=5.0 -> mass_ub = 5.0).
    {
        var tree = try router.ExtremaSummaryTree.init(allocator, 4, 16, 1, 16);
        defer tree.deinit();
        var full_k: [16 * 16]f32 = @splat(0.0);
        const full_v: [16 * 16]f32 = @splat(0.0);
        for (0..16) |t| full_k[t * 16] = 16.0; // scale = 1/4 -> logit = 4.0
        _ = try tree.appendBlock(&full_k, &full_v, 16);

        var tail_k: [16]f32 = @splat(0.0);
        const tail_v: [16]f32 = @splat(0.0);
        tail_k[0] = 20.0; // scale = 1/4 -> logit = 5.0
        _ = try tree.appendBlock(&tail_k, &tail_v, 1);

        var pool = try router.CausalQueryPool.init(allocator, 2, 1, 16);
        defer pool.deinit();
        var q_one: [16]f32 = @splat(0.0);
        q_one[0] = 1.0;
        try pool.push(1, &q_one);

        const r_mass = try router.refineDisjointFrontier(allocator, &tree, &pool, 2, &.{}, .{
            .policy = .mass_upper_bound,
            .v_max = 32,
            .k_max = 1,
            .m_max = 16,
        }, &exact_out, &bg_out);
        try testing.expectEqual(@as(usize, 1), r_mass.selected_exact_blocks);
        try testing.expectEqual(@as(u32, 0), exact_out[0]); // larger mass wins

        const r_peak = try router.refineDisjointFrontier(allocator, &tree, &pool, 2, &.{}, .{
            .policy = .peak_needle_bound,
            .v_max = 32,
            .k_max = 1,
            .m_max = 16,
        }, &exact_out, &bg_out);
        try testing.expectEqual(@as(usize, 1), r_peak.selected_exact_blocks);
        try testing.expectEqual(@as(u32, 1), exact_out[0]); // sharper peak needle wins
    }
}

test "AWSP-P5-G3-ROUTER-CACHE-5: Bounded cache retention at matched slot caps C=0,1,2,8,32,64 — distant recall, anti-squatting decay, zero stale hits, snapshot/rollback" {
    const allocator = testing.allocator;
    const swa_window_blocks: usize = 8;
    const bytes_per_slot: u64 = 532_480; // 27B INT8 KV bytes per block slot
    const policies = [_]cache_pol.RetentionPolicy{
        .recency_ring,
        .stratified_coverage,
        .causal_salience_coverage,
    };

    // 1. Fail-closed C = 0 across ALL policies.
    for (policies) |pol| {
        const b = cache_pol.CacheBudget.autoPartition(pol, 0, 1, swa_window_blocks, bytes_per_slot);
        try testing.expectEqual(@as(u64, 0), try b.historicalPayloadBytes());
        var dir = try cache_pol.HistoricalCacheDirectory.init(allocator, .{ .policy = pol, .budget = b });
        defer dir.deinit();

        for (0..16) |blk| {
            const ing = try dir.ingestBlock(blk, @intCast(blk + 1));
            try testing.expect(!ing.admitted);
            try testing.expectEqual(cache_pol.AdmitReason.cache_disabled, ing.reason);
            const lk = dir.recordLookup(blk, blk, true);
            try testing.expect(!lk.hit);
            try testing.expect(lk.fallback_required);
            try testing.expectEqual(cache_pol.MissReason.cache_disabled, lk.miss_reason);
        }
        try testing.expectEqual(@as(usize, 0), dir.telemetry().used_slots);
    }

    // 2. Pinned-sink-only C = 1 across ALL policies: block 0 stays pinned in slot 0 forever; blocks > 0 never overwrite slot 0!
    for (policies) |pol| {
        const b = cache_pol.CacheBudget.autoPartition(pol, 1, 1, swa_window_blocks, bytes_per_slot);
        try testing.expectEqual(bytes_per_slot, try b.historicalPayloadBytes());
        var dir = try cache_pol.HistoricalCacheDirectory.init(allocator, .{ .policy = pol, .budget = b });
        defer dir.deinit();

        const ing0 = try dir.ingestBlock(0, 1);
        try testing.expect(ing0.admitted);
        try testing.expectEqual(@as(?u32, 0), ing0.slot);
        try testing.expectEqual(cache_pol.SlotTier.pinned, ing0.tier);

        for (1..64) |blk| {
            const ing = try dir.ingestBlock(blk, @intCast(blk + 1));
            try testing.expect(!ing.admitted);
            try testing.expectEqual(cache_pol.AdmitReason.pinned_only_cap, ing.reason);
            const lk_other = dir.lookup(blk);
            try testing.expect(!lk_other.hit);
            try testing.expect(lk_other.fallback_required);
        }
        const lk0 = dir.lookup(0);
        try testing.expect(lk0.hit);
        try testing.expectEqual(@as(?u32, 0), lk0.slot);
        try testing.expectEqual(cache_pol.SlotTier.pinned, lk0.tier);
    }

    // 3. C = 2: pinned sink 0 + 1 non-pinned slot; zero stale hits on evicted blocks.
    for (policies) |pol| {
        const b = cache_pol.CacheBudget.autoPartition(pol, 2, 1, swa_window_blocks, bytes_per_slot);
        var dir = try cache_pol.HistoricalCacheDirectory.init(allocator, .{ .policy = pol, .budget = b });
        defer dir.deinit();

        for (0..20) |blk| _ = try dir.ingestBlock(blk, @intCast(blk + 1));
        try testing.expect(dir.lookup(0).hit);
        try testing.expect(dir.lookup(19).hit);
        for (1..19) |ev| {
            const lk = dir.lookup(ev);
            try testing.expect(!lk.hit);
            try testing.expect(lk.fallback_required);
            try testing.expectEqual(cache_pol.MissReason.evicted, lk.miss_reason);
        }
    }

    // 4. Matched-budget ablation at C = 8, 32, 64 over 256 historical blocks:
    //    Prove `stratified_coverage` keeps every distant distance stratum populated, and
    //    `causal_salience_coverage` retains distant relevant needles (0% recency_ring -> high distant recall!).
    const stream_blocks: usize = 256;
    const distant_needles = [_]usize{ 12, 37, 68 };

    for ([_]usize{ 8, 32, 64 }) |cap_c| {
        const b_ring = cache_pol.CacheBudget.autoPartition(.recency_ring, cap_c, 1, swa_window_blocks, bytes_per_slot);
        const b_strat = cache_pol.CacheBudget.autoPartition(.stratified_coverage, cap_c, 1, swa_window_blocks, bytes_per_slot);
        const b_sal = cache_pol.CacheBudget.autoPartition(.causal_salience_coverage, cap_c, 1, swa_window_blocks, bytes_per_slot);

        // Matched slot and byte budgets across all 3 policies!
        try testing.expectEqual(try b_ring.historicalPayloadBytes(), try b_strat.historicalPayloadBytes());
        try testing.expectEqual(try b_ring.historicalPayloadBytes(), try b_sal.historicalPayloadBytes());

        var d_ring = try cache_pol.HistoricalCacheDirectory.init(allocator, .{ .policy = .recency_ring, .budget = b_ring });
        defer d_ring.deinit();
        var d_strat = try cache_pol.HistoricalCacheDirectory.init(allocator, .{ .policy = .stratified_coverage, .budget = b_strat });
        defer d_strat.deinit();
        var d_sal = try cache_pol.HistoricalCacheDirectory.init(allocator, .{
            .policy = .causal_salience_coverage,
            .budget = b_sal,
            .salience_decay = 0.96,
            .salience_admit_threshold = 0.1,
        });
        defer d_sal.deinit();

        for (0..stream_blocks) |blk| {
            const step: u64 = @intCast(blk + 1);
            _ = try d_ring.ingestBlock(blk, step);
            _ = try d_strat.ingestBlock(blk, step);
            _ = try d_sal.ingestBlock(blk, step);

            // Causal past queries periodically attend to already-ingested distant needle blocks!
            if (blk >= 12 and (blk % 8 == 0)) {
                for (distant_needles) |nb| {
                    if (nb <= blk) {
                        _ = try d_sal.recordCausalSalience(step, nb, 1.0, true);
                    }
                }
            }
            // Also inject one-off irrelevant distractor hits early on (`blk == 20, 25, 30`).
            if (blk == 20 or blk == 25 or blk == 30) {
                _ = try d_sal.recordCausalSalience(step, blk, 0.5, true);
            }
        }

        // Verify distant distance strata histogram at `current_blk = stream_blocks - 1`:
        const h_ring = d_ring.residentDistanceHistogram(stream_blocks - 1);
        const h_strat = d_strat.residentDistanceHistogram(stream_blocks - 1);
        const h_sal = d_sal.residentDistanceHistogram(stream_blocks - 1);

        // Outside pinned sink block 0 (which is in bucket 4 at dist=255), recency_ring holds ONLY
        // blocks in `[256 - (C - 1) .. 255]`: ZERO non-sink blocks with dist >= C!
        var ring_non_sink_far: usize = 0;
        var strat_non_sink_far: usize = 0;
        for (1..stream_blocks - cap_c) |b| {
            if (d_ring.lookup(b).hit) ring_non_sink_far += 1;
            if (d_strat.lookup(b).hit) strat_non_sink_far += 1;
        }
        try testing.expectEqual(@as(usize, 0), ring_non_sink_far);
        try testing.expect(strat_non_sink_far >= 2);
        // Stratified coverage populates distant history buckets (dist >= 64 -> bucket 4; and at C>=32 also bucket 3)!
        try testing.expect(h_strat[4] >= 2); // sink + at least 1 distant stratified block
        if (cap_c >= 32) {
            try testing.expect(h_strat[3] >= 1);
            try testing.expect(strat_non_sink_far >= 8);
        }
        try testing.expect(h_sal[4] >= 2); // sink + reserved coverage + salient needles
        _ = h_ring;

        // Evaluate distant recall across ALL historical blocks outside the recency window `[1 .. 256 - C)`:
        var strat_distant_hits: usize = 0;
        var ring_distant_hits: usize = 0;
        for (1..stream_blocks - cap_c) |b| {
            if (d_ring.lookup(b).hit) ring_distant_hits += 1;
            if (d_strat.lookup(b).hit) strat_distant_hits += 1;
        }
        try testing.expectEqual(@as(usize, 0), ring_distant_hits);
        try testing.expect(strat_distant_hits > 0);

        // Reserved coarse coverage slots are NEVER stolen by salience tier!
        const t_sal = d_sal.telemetry();
        try testing.expectEqual(b_sal.reserved_coverage_slots, t_sal.coverage_resident);
        try testing.expectEqual(@as(usize, 1), t_sal.pinned_resident);
        try testing.expect(t_sal.used_slots <= cap_c);

        // Query distant relevant needles at `current_blk = stream_blocks - 1`:
        for (distant_needles) |nb| {
            _ = d_ring.recordLookup(nb, stream_blocks - 1, true);
            _ = d_strat.recordLookup(nb, stream_blocks - 1, true);
            _ = d_sal.recordLookup(nb, stream_blocks - 1, true);
        }
        // `recency_ring` evicted ALL 3 distant needles (0% distant relevant hit rate)!
        try testing.expectApproxEqAbs(@as(f64, 0.0), d_ring.telemetry().relevantHitRate(), 1e-9);
        // `causal_salience_coverage` retained ALL 3 distant needles (100% distant relevant hit rate)!
        try testing.expect(d_sal.telemetry().relevantHitRate() >= 0.99);

        // Anti-squatting decay check: one-off early irrelevant hits (blk 20, 25, 30) decayed and were NOT permanently retained in salience!
        if (cap_c == 8) {
            for ([_]usize{ 20, 25, 30 }) |junk| {
                const lk = d_sal.lookup(junk);
                if (lk.hit) {
                    try testing.expect(lk.tier != .salience);
                }
            }
        }
    }

    // 5. Anti-squatting explicit decay test + strict causality rejection + exact snapshot/rollback + stale epoch rejection!
    const b_decay = cache_pol.CacheBudget{
        .total_slots = 6,
        .swa_window_blocks = 8,
        .bytes_per_slot = bytes_per_slot,
        .pinned_sink_slots = 1,
        .recent_slots = 2,
        .salience_coverage_slots = 3,
        .reserved_coverage_slots = 1, // 2 salience slots
    };
    var d_dec = try cache_pol.HistoricalCacheDirectory.init(allocator, .{
        .policy = .causal_salience_coverage,
        .budget = b_decay,
        .salience_decay = 0.80,
        .salience_admit_threshold = 0.1,
    });
    defer d_dec.deinit();

    for (0..10) |blk| _ = try d_dec.ingestBlock(blk, @intCast(blk + 1));
    // Causality guards: cannot score future block or backward step!
    try testing.expectError(error.NonCausalBlock, d_dec.recordCausalSalience(10, 10, 1.0, true));
    try testing.expectError(error.NonCausalStep, d_dec.recordCausalSalience(5, 2, 1.0, true));

    // Admit single irrelevant hit on block 2 with large initial salience 1.0.
    _ = try d_dec.recordCausalSalience(10, 2, 1.0, true);
    try testing.expect(d_dec.lookup(2).hit);
    try testing.expectEqual(cache_pol.SlotTier.salience, d_dec.lookup(2).tier);

    // Recent-to-salience graduation path: give block 9 (currently in `.recent`) a causal hit,
    // then push it out of `.recent` by ingesting blocks 10..12 -> graduates directly to `.salience` without missing!
    try testing.expectEqual(cache_pol.SlotTier.recent, d_dec.lookup(9).tier);
    _ = try d_dec.recordCausalSalience(10, 9, 2.0, false);
    for (10..13) |blk| _ = try d_dec.ingestBlock(blk, @intCast(blk + 1));
    const lk9_grad = d_dec.lookup(9);
    try testing.expect(lk9_grad.hit);
    try testing.expectEqual(cache_pol.SlotTier.salience, lk9_grad.tier);

    // Advance 27 more steps -> 0.8^30 = 0.00124 -> both old blocks decay near zero!
    for (13..40) |blk| _ = try d_dec.ingestBlock(blk, @intCast(blk + 1));
    // Now admit 2 fresh moderately salient blocks (5 and 6 with signal 0.5) -> must evict decayed block 2!
    _ = try d_dec.recordCausalSalience(40, 5, 0.5, true);
    _ = try d_dec.recordCausalSalience(40, 6, 0.5, true);
    try testing.expect(d_dec.lookup(5).hit);
    try testing.expect(d_dec.lookup(6).hit);
    const lk2 = d_dec.lookup(2);
    try testing.expect(!lk2.hit);
    try testing.expect(lk2.fallback_required);
    try testing.expectEqual(cache_pol.MissReason.evicted, lk2.miss_reason);

    // Snapshot & rollback + stale PendingWrite epoch rejection.
    var snap = try d_dec.captureSnapshot(allocator);
    defer snap.deinit();
    const epoch_before = d_dec.epoch;
    const gen_before = d_dec.generation;
    const lk5_before = d_dec.lookup(5);

    // Mutate timeline after snapshot and stage a PendingWrite tagged with `epoch_before`.
    const stale_pw = cache_pol.PendingWrite{
        .blk_id = 45,
        .slot = 1,
        .epoch = epoch_before,
        .tier = .recent,
    };
    for (40..60) |blk| _ = try d_dec.ingestBlock(blk, @intCast(blk + 1));
    _ = try d_dec.recordCausalSalience(60, 42, 5.0, true);
    _ = try d_dec.recordCausalSalience(60, 43, 5.0, true);
    try testing.expect(!d_dec.lookup(5).hit); // evicted in discarded branch

    // Rollback to snapshot!
    try d_dec.restoreSnapshot(&snap);
    try testing.expect(d_dec.epoch != epoch_before);
    try testing.expectEqual(gen_before, d_dec.generation);
    const lk5_after = d_dec.lookup(5);
    try testing.expect(lk5_after.hit);
    try testing.expectEqual(lk5_before.slot, lk5_after.slot);
    try testing.expectEqual(lk5_before.generation, lk5_after.generation);
    try testing.expect(!d_dec.lookup(42).hit);
    try testing.expectEqual(cache_pol.MissReason.never_ingested, d_dec.lookup(42).miss_reason);

    // Stale PendingWrite from pre-rollback epoch MUST be rejected!
    try testing.expect(!(try d_dec.commitPending(stale_pw)));
    try testing.expectEqual(@as(u64, 1), d_dec.telemetry().stale_commit_rejections);

    // Pinned-slot protection on commitPending: trying to write blk 9 into pinned slot 0 with current epoch is rejected!
    const bad_pin_pw = cache_pol.PendingWrite{
        .blk_id = 9,
        .slot = 0,
        .epoch = d_dec.epoch,
        .tier = .recent,
    };
    try testing.expect(!(try d_dec.commitPending(bad_pin_pw)));
    try testing.expectEqual(@as(u64, 2), d_dec.telemetry().stale_commit_rejections);
    try testing.expect(d_dec.lookup(0).hit);
}
