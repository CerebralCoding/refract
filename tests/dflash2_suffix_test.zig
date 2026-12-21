const std = @import("std");
const testing = std.testing;
const Io = std.Io;
const refract = @import("refract");

const metal = refract.metal;
const generation = refract.generation;
const qwen38 = refract.qwen38;
const dflash2 = qwen38.dflash2;

const AdaptiveSuffixDrafter = generation.AdaptiveSuffixDrafter;
const SplitMix64 = generation.SplitMix64;

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var worst: f64 = 0.0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return std.math.inf(f64);
        const d: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (d > worst) worst = d;
    }
    return worst;
}

fn cosineSim(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const fx: f64 = x;
        const fy: f64 = y;
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn makeTiledSyntheticI8Weight(
    device: *metal.Device,
    rows: usize,
    cols: usize,
    seed: u64,
) !qwen38.gdn_metal.MetalLinearWeight {
    const total_w_bytes: usize = rows * cols;
    const tile_rows: usize = @min(rows, @max(@as(usize, 1), (4 * 1024 * 1024) / @max(cols, @as(usize, 1))));
    const tile_bytes: usize = tile_rows * cols;

    var w_stage = try device.allocShared(tile_bytes);
    defer w_stage.deinit();
    const w_tile = try w_stage.asSliceMut(i8);
    var rng = SplitMix64.init(seed);
    // Fill first 64 rows (or tile_rows) with pseudo-random i8, then tile via memcpy for fast Debug startup.
    const seed_rows: usize = @min(tile_rows, 64);
    for (0..seed_rows * cols) |i| {
        const v: i32 = @intCast(@as(u32, @truncate(rng.nextU64() % 255)));
        w_tile[i] = @intCast(v - 127);
    }
    var filled_rows: usize = seed_rows;
    while (filled_rows < tile_rows) {
        const take = @min(filled_rows, tile_rows - filled_rows);
        @memcpy(w_tile[filled_rows * cols .. (filled_rows + take) * cols], w_tile[0 .. take * cols]);
        filled_rows += take;
    }

    var s_stage = try device.allocShared(rows * @sizeOf(f32));
    defer s_stage.deinit();
    const scales = try s_stage.asSliceMut(f32);
    const inv_scale: f64 = 0.015 / @sqrt(@as(f64, @floatFromInt(cols)));
    for (scales, 0..) |*s, r| {
        const jitter: f64 = 0.75 + 0.50 * (@as(f64, @floatFromInt((r * 2654435761) & 0xFF)) / 255.0);
        s.* = @floatCast(inv_scale * jitter);
    }

    var w_priv = try device.allocPrivate(total_w_bytes);
    errdefer w_priv.deinit();
    var s_priv = try device.allocPrivate(rows * @sizeOf(f32));
    errdefer s_priv.deinit();

    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    var offset: usize = 0;
    while (offset < total_w_bytes) {
        const take = @min(tile_bytes, total_w_bytes - offset);
        try cmd.encodeBlitCopy(&w_stage, 0, &w_priv, @intCast(offset), @intCast(take));
        offset += take;
    }
    try cmd.encodeBlitCopy(&s_stage, 0, &s_priv, 0, @intCast(rows * @sizeOf(f32)));
    _ = try cmd.commitAndWait(null, "dflash2_synth_i8_upload");

    return .{ .i8 = .{
        .weights = w_priv,
        .scales = s_priv,
        .rows = rows,
        .cols = cols,
        .scheme = .per_row,
        .group_size = cols,
        .num_groups_per_row = 1,
    } };
}

// ============================================================================
// DFLASH2-1: AdaptiveSuffixDrafter (Metal-free, 0 MB, < 0.2 ms CPU)
// ============================================================================

test "DFLASH2-1: AdaptiveSuffixDrafter prompt-lookup, code/JSON loops, gating fallback, < 0.2 ms latency, 0 leaks" {
    const allocator = testing.allocator;

    // 1. Exact prompt-lookup match & rollback verification
    {
        var drafter = try AdaptiveSuffixDrafter.init(allocator, .{
            .min_match = 3,
            .min_draft = 2,
            .max_draft = 12,
            .min_confidence = 0.55,
            .enable_cross_turn = true,
        });
        defer drafter.deinit();

        const prompt = [_]u32{
            100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
            200, 201, 202, 203, 204, 205, 206, 207, 208, 209,
        };
        try drafter.appendTokens(&prompt);

        // Model starts echoing the prompt span [100, 101, 102, 103]
        try drafter.appendTokens(&.{ 100, 101, 102, 103 });

        const prop = drafter.propose(null);
        try testing.expect(prop.shouldUse());
        try testing.expectEqual(@as(usize, 4), prop.match_len);
        try testing.expectEqual(generation.MatchSource.current_turn, prop.source);
        try testing.expect(prop.confidence >= 0.55);
        try testing.expect(prop.len >= 4 and prop.len <= 12);
        try testing.expectEqualSlices(u32, &.{ 104, 105, 106, 107 }, prop.slice()[0..4]);

        // Truncate rollback restores index cleanly without leaking stale links
        const saved_len = drafter.currentTurnLen();
        try drafter.appendTokens(&.{ 901, 902, 903, 904, 905 });
        drafter.truncateCurrentTurn(saved_len);
        try testing.expectEqual(saved_len, drafter.currentTurnLen());

        const prop_after = drafter.propose(null);
        try testing.expect(prop_after.shouldUse());
        try testing.expectEqualSlices(u32, prop.slice(), prop_after.slice());
    }

    // 2. Repeated code / JSON pattern match (periodic loop & cross-turn recall)
    {
        var drafter = try AdaptiveSuffixDrafter.init(allocator, .{
            .min_match = 3,
            .min_draft = 2,
            .max_draft = 12,
            .min_confidence = 0.55,
            .enable_cross_turn = true,
        });
        defer drafter.deinit();

        const json_block = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
        try drafter.appendTokens(&json_block);
        try drafter.appendTokens(&json_block);
        try drafter.appendTokens(&.{ 10, 11, 12, 13 });

        const prop = drafter.propose(10);
        try testing.expect(prop.shouldUse());
        try testing.expect(prop.match_len >= 4);
        try testing.expect(prop.match_count >= 2);
        try testing.expect(prop.len >= 4);
        try testing.expectEqualSlices(u32, &.{ 14, 15, 16, 17 }, prop.slice()[0..4]);

        // Cross-turn retention across `startNewTurn`: turn 2 recalls turn 1 JSON skeleton
        try drafter.startNewTurn();
        try testing.expectEqual(@as(usize, 0), drafter.currentTurnLen());
        try drafter.appendTokens(&.{ 10, 11, 12, 13 });

        const cross_prop = drafter.propose(null);
        try testing.expect(cross_prop.shouldUse());
        try testing.expectEqual(generation.MatchSource.cross_turn, cross_prop.source);
        try testing.expectEqualSlices(u32, &.{ 14, 15, 16, 17 }, cross_prop.slice()[0..4]);
    }

    // 3. Confidence & hit-rate gating fallback on novel text
    {
        var drafter = try AdaptiveSuffixDrafter.init(allocator, .{
            .min_match = 3,
            .min_draft = 2,
            .max_draft = 12,
            .min_confidence = 0.55,
            .min_hit_rate = 0.25,
            .enable_cross_turn = false,
        });
        defer drafter.deinit();

        var novel: [128]u32 = undefined;
        for (&novel, 0..) |*slot, i| slot.* = @intCast(1000 + i);
        try drafter.appendTokens(&novel);

        const defer_prop = drafter.propose(null);
        try testing.expect(!defer_prop.shouldUse());
        try testing.expectEqual(@as(usize, 0), defer_prop.len);

        // Repeated failed short 3-gram collisions -> adaptive gating tightens min_match
        drafter.recordOutcome(4, 0);
        drafter.recordOutcome(4, 0);
        drafter.recordOutcome(4, 0);
        try testing.expect(drafter.stats.consecutive_zero_accepts == 3);

        try drafter.appendTokens(&.{ 1000, 1001, 1002 });
        const gated_short = drafter.propose(null);
        try testing.expect(!gated_short.shouldUse());

        // Genuine long 8-token exact copy breaks through gating cleanly
        try drafter.appendTokens(&.{ 1003, 1004, 1005, 1006, 1007 });
        const long_prop = drafter.propose(null);
        try testing.expect(long_prop.shouldUse());
        try testing.expect(long_prop.match_len >= 8);
        try testing.expectEqualSlices(u32, &.{ 1008, 1009, 1010 }, long_prop.slice()[0..3]);
    }

    // 4. Latency bound on realistic 4096-token context (< 0.2 ms = 200 us per query)
    {
        var drafter = try AdaptiveSuffixDrafter.init(allocator, .{
            .min_match = 3,
            .min_draft = 2,
            .max_draft = 16,
            .max_candidates = 64,
        });
        defer drafter.deinit();

        var i: u32 = 0;
        while (i < 4096) : (i += 1) {
            const tok: u32 = if ((i & 63) < 16) (5000 + (i & 15)) else (10_000 + i);
            try drafter.appendToken(tok);
        }
        try drafter.appendTokens(&.{ 5000, 5001, 5002, 5003, 5004 });

        const iters: usize = 200;
        var total_ns: u64 = 0;
        for (0..iters) |_| {
            const p = drafter.propose(12);
            try testing.expect(p.shouldUse());
            total_ns += p.query_ns;
        }
        const mean_us: f64 = (@as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(iters))) / 1_000.0;
        try testing.expect(mean_us < 200.0);

        // Regression guards: overflow-safe `truncateCurrentTurn` & huge `draft_length_multiplier` clamp
        const len_before = drafter.currentTurnLen();
        drafter.truncateCurrentTurn(std.math.maxInt(usize));
        try testing.expectEqual(len_before, drafter.currentTurnLen());

        var huge_mult = try AdaptiveSuffixDrafter.init(allocator, .{
            .min_match = 3,
            .min_draft = 2,
            .max_draft = 8,
            .draft_length_multiplier = 1.0e20,
        });
        defer huge_mult.deinit();
        try huge_mult.appendTokens(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4 });
        const clamped_prop = huge_mult.propose(null);
        try testing.expect(clamped_prop.shouldUse());
        try testing.expect(clamped_prop.len <= 8);
    }
}

test "suffix SAM: longest-suffix match immune to thousands of 3-gram distractors and hub spills" {
    const allocator = testing.allocator;

    var drafter = try AdaptiveSuffixDrafter.init(allocator, .{
        .min_match = 3,
        .min_draft = 2,
        .max_draft = 12,
        .min_confidence = 0.55,
    });
    defer drafter.deinit();

    // Unique 14-token Zig-like signature followed by a distinct 8-token body.
    const target_sig = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 42, 43, 44 };
    const target_body = [_]u32{ 700, 701, 702, 703, 704, 705, 706, 707 };
    try drafter.appendTokens(&target_sig);
    try drafter.appendTokens(&target_body);

    // Flood the corpus with 2,500 distractor occurrences sharing the exact same trailing
    // 3-gram [42, 43, 44] (and high-degree hub transitions after 44) that would completely
    // evict a 64-entry 3-gram hash chain.
    var d: u32 = 0;
    while (d < 2500) : (d += 1) {
        const distractor = [_]u32{
            10_000 + d,
            42,
            43,
            44,
            20_000 + (d % 32), // 32 distinct outgoing transitions -> exercises spill + clone
            30_000 + d,
        };
        try drafter.appendTokens(&distractor);
    }

    // Re-emit the full 14-token signature: SAM must jump straight to the exact 14-token match!
    try drafter.appendTokens(&target_sig);

    const queries_before = drafter.stats.queries;
    const info = drafter.longestSuffixMatch();
    try testing.expectEqual(queries_before, drafter.stats.queries);
    try testing.expectEqual(@as(usize, target_sig.len), info.match_len);
    try testing.expect(info.endpos != null);

    const prop = drafter.propose(7);
    try testing.expect(prop.shouldUse());
    try testing.expectEqual(@as(usize, target_sig.len), prop.match_len);
    try testing.expectEqual(@as(usize, 7), prop.len);
    try testing.expectEqualSlices(u32, target_body[0..7], prop.slice());
    try testing.expect(prop.confidence >= 0.75);

    // Verify SAM state count bound (<= 2*N + 1) and that spillover edges were actively used.
    try testing.expect(drafter.samStateCount() <= 2 * drafter.totalIndexedTokens() + 1);
    try testing.expect(drafter.samSpillEdgeCount() > 0);
}

test "suffix SAM: high-confidence K=7 scaling vs conservative short matches and EMA backoff" {
    const allocator = testing.allocator;

    var drafter = try AdaptiveSuffixDrafter.init(allocator, .{
        .min_match = 3,
        .min_draft = 2,
        .max_draft = 12,
        .min_confidence = 0.55,
        .min_hit_rate = 0.25,
    });
    defer drafter.deinit();

    // Seed three disjoint patterns with >= 8 continuation tokens each.
    const short_pat = [_]u32{ 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111 };
    const med_pat = [_]u32{ 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212 };
    const long_pat = [_]u32{ 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315 };
    try drafter.appendTokens(&short_pat);
    try drafter.appendTokens(&.{9901});
    try drafter.appendTokens(&med_pat);
    try drafter.appendTokens(&.{9902});
    try drafter.appendTokens(&long_pat);
    try drafter.appendTokens(&.{9903});

    // 1. Short 3-token match -> conservative draft length (2..3 tokens) even when max_k=7.
    try drafter.appendTokens(&.{ 101, 102, 103 });
    const p_short = drafter.propose(7);
    try testing.expect(p_short.shouldUse());
    try testing.expectEqual(@as(usize, 3), p_short.match_len);
    try testing.expect(p_short.len >= 2 and p_short.len <= 3);
    try testing.expectEqualSlices(u32, short_pat[3 .. 3 + p_short.len], p_short.slice());

    // 2. Medium 4-token match under moderate acceptance (confidence < 0.65) -> conservative <= 4 tokens.
    drafter.recordOutcome(4, 0); // drops EMA from 0.75 -> 0.60 (confidence ~ 0.607 < 0.65)
    try drafter.appendTokens(&.{ 9904, 201, 202, 203, 204 });
    const p_med = drafter.propose(7);
    try testing.expect(p_med.shouldUse());
    try testing.expectEqual(@as(usize, 4), p_med.match_len);
    try testing.expect(p_med.len >= 3 and p_med.len <= 4);
    try testing.expectEqualSlices(u32, med_pat[4 .. 4 + p_med.len], p_med.slice());

    // 3. Long 6-token match -> full high-confidence K=7 emission even at moderate EMA.
    try drafter.appendTokens(&.{ 9905, 301, 302, 303, 304, 305, 306 });
    const p_long = drafter.propose(7);
    try testing.expect(p_long.shouldUse());
    try testing.expectEqual(@as(usize, 6), p_long.match_len);
    try testing.expectEqual(@as(usize, 7), p_long.len);
    try testing.expectEqualSlices(u32, long_pat[6..13], p_long.slice());
    try testing.expect(p_long.confidence > p_med.confidence);

    // 4. Low-confidence EMA backoff: repeated 0-accepts tighten effective_min_match and gate short matches.
    for (0..4) |_| {
        drafter.recordOutcome(7, 0);
    }
    try drafter.appendTokens(&.{ 9906, 201, 202, 203, 204 });
    const p_backed_off = drafter.propose(7);
    try testing.expect(!p_backed_off.shouldUse());

    // 5. Recovery after high acceptance restores full K=7 emission.
    for (0..5) |_| {
        drafter.recordOutcome(7, 7);
    }
    try drafter.appendTokens(&.{ 9907, 301, 302, 303, 304, 305, 306, 307 });
    const p_recovered = drafter.propose(7);
    try testing.expect(p_recovered.shouldUse());
    try testing.expectEqual(@as(usize, 7), p_recovered.len);
    try testing.expectEqualSlices(u32, long_pat[7..14], p_recovered.slice());
}

test "suffix SAM: multi-turn sentinel isolation, prev_endpos fallback, resetAll, and sliding compaction" {
    const allocator = testing.allocator;

    // 1. Multi-turn recall, sentinel boundary isolation, and prev_endpos fallback.
    {
        var drafter = try AdaptiveSuffixDrafter.init(allocator, .{
            .min_match = 3,
            .min_draft = 2,
            .max_draft = 8,
            .enable_cross_turn = true,
        });
        defer drafter.deinit();

        // Turn 1: pattern [10..15] has valid continuation [20..25] and ends with [30, 31, 32].
        try drafter.appendTokens(&.{ 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 30, 31, 32 });
        try drafter.startNewTurn();

        // Turn 2 starts with [40, 41, 42] then ends with [10..15] followed by only 1 token (999) before sentinel.
        try drafter.appendTokens(&.{ 40, 41, 42, 10, 11, 12, 13, 14, 15, 999 });
        try drafter.startNewTurn();

        // Verify cross-sentinel concatenation [30, 31, 32, 40, 41] does NOT bridge the turn boundary:
        // only [40, 41] (len 2 < min_match 3) exists in Turn 2, so it must defer.
        try drafter.appendTokens(&.{ 30, 31, 32, 40, 41 });
        const cross_boundary_short = drafter.propose(7);
        try testing.expect(!cross_boundary_short.shouldUse());

        // Appending 42 completes Turn 2's [40, 41, 42] (len 3), still strictly NOT bridging [30, 31, 32]!
        try drafter.appendToken(42);
        const cross_boundary_exact = drafter.propose(7);
        try testing.expect(cross_boundary_exact.shouldUse());
        try testing.expectEqual(@as(usize, 3), cross_boundary_exact.match_len);

        // Turn 3 emits [10..15]: Turn 2's endpos only has 1 token (999 < min_draft=2), so SAM falls back
        // to `prev_endpos` in Turn 1 and drafts [20, 21, 22, 23, 24, 25]!
        try drafter.startNewTurn();
        try drafter.appendTokens(&.{ 10, 11, 12, 13, 14, 15 });
        const p_fallback = drafter.propose(6);
        try testing.expect(p_fallback.shouldUse());
        try testing.expectEqual(generation.MatchSource.cross_turn, p_fallback.source);
        try testing.expectEqual(@as(usize, 6), p_fallback.match_len);
        try testing.expectEqualSlices(u32, &.{ 20, 21, 22, 23, 24, 25 }, p_fallback.slice());

        // resetAll clears everything cleanly and allows reuse without stale matches.
        drafter.resetAll();
        try testing.expectEqual(@as(usize, 0), drafter.totalIndexedTokens());
        try testing.expectEqual(@as(usize, 0), drafter.currentTurnLen());
        try testing.expectEqual(@as(usize, 0), drafter.samStateCount());
        try testing.expectEqual(@as(usize, 0), drafter.samSpillEdgeCount());
        try testing.expectEqual(@as(usize, 0), drafter.stats.queries);

        try drafter.appendTokens(&.{ 10, 11, 12, 13, 14, 15 });
        try testing.expect(!drafter.propose(6).shouldUse());

        try drafter.appendTokens(&.{ 500, 501, 502, 503, 504, 505, 506, 10, 11, 12, 13, 14, 15 });
        const p_reused = drafter.propose(7);
        try testing.expect(p_reused.shouldUse());
        try testing.expectEqual(@as(usize, 7), p_reused.len);
        try testing.expectEqualSlices(u32, &.{ 500, 501, 502, 503, 504, 505, 506 }, p_reused.slice());
    }

    // 2. Bounded sliding compaction (multi-turn AND single-turn > max_total_tokens).
    {
        var drafter = try AdaptiveSuffixDrafter.init(allocator, .{
            .min_match = 3,
            .min_draft = 2,
            .max_draft = 8,
            .max_total_tokens = 256,
            .enable_cross_turn = true,
        });
        defer drafter.deinit();

        // Feed 1,200 tokens in a single turn (simulating 1M-context single-turn overflow).
        for (0..1200) |i| {
            try drafter.appendToken(@intCast(1000 + i));
            try testing.expect(drafter.totalIndexedTokens() <= 256);
            try testing.expect(drafter.samStateCount() <= 2 * 256 + 1);
        }

        // Insert a fresh 6-token + 7-token block inside the retained window and verify recall.
        const fresh = [_]u32{ 50, 51, 52, 53, 54, 55, 60, 61, 62, 63, 64, 65, 66 };
        try drafter.appendTokens(&fresh);
        try drafter.appendTokens(&.{ 7777, 50, 51, 52, 53, 54, 55 });

        const p = drafter.propose(7);
        try testing.expect(p.shouldUse());
        try testing.expectEqual(@as(usize, 6), p.match_len);
        try testing.expectEqual(@as(usize, 7), p.len);
        try testing.expectEqualSlices(u32, &.{ 60, 61, 62, 63, 64, 65, 66 }, p.slice());

        // Truncate rollback after sliding compaction must remain exact and infallible.
        const saved = drafter.currentTurnLen();
        try drafter.appendTokens(&.{ 8881, 8882, 8883 });
        drafter.truncateCurrentTurn(saved);
        try testing.expectEqual(saved, drafter.currentTurnLen());
        const p2 = drafter.propose(7);
        try testing.expect(p2.shouldUse());
        try testing.expectEqualSlices(u32, p.slice(), p2.slice());
    }
}

test "suffix SAM: 16384-token ingest speed sanity check and zero memory leaks" {
    const builtin = @import("builtin");
    const allocator = testing.allocator;

    const n_tokens: usize = 16_384;
    const corpus = try allocator.alloc(u32, n_tokens);
    defer allocator.free(corpus);

    // Realistic code-like distribution: common keywords/indent tokens + unique identifiers + repeated blocks.
    const common_block = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    for (corpus, 0..) |*slot, i| {
        if ((i & 127) < common_block.len) {
            slot.* = common_block[i & 127];
        } else if ((i & 7) == 0) {
            slot.* = @intCast(20 + (i % 64));
        } else {
            slot.* = @intCast(1000 + (i % 4096));
        }
    }
    // Embed a unique 12-token signature + 7-token continuation early in the 16K stream.
    const sig = [_]u32{ 90_001, 90_002, 90_003, 90_004, 90_005, 90_006, 90_007, 90_008, 90_009, 90_010, 90_011, 90_012 };
    const cont = [_]u32{ 91_001, 91_002, 91_003, 91_004, 91_005, 91_006, 91_007 };
    @memcpy(corpus[128 .. 128 + sig.len], &sig);
    @memcpy(corpus[128 + sig.len .. 128 + sig.len + cont.len], &cont);

    var drafter = try AdaptiveSuffixDrafter.init(allocator, .{
        .min_match = 3,
        .min_draft = 2,
        .max_draft = 12,
        .max_total_tokens = 131_072,
    });
    defer drafter.deinit();

    const t0 = metal.profiler.hostTimeNs();
    try drafter.appendTokens(corpus);
    const t1 = metal.profiler.hostTimeNs();
    const ingest_ms: f64 = @as(f64, @floatFromInt(if (t1 >= t0) t1 - t0 else 0)) / 1_000_000.0;

    try testing.expectEqual(n_tokens, drafter.totalIndexedTokens());
    try testing.expect(drafter.samStateCount() <= 2 * n_tokens + 1);

    // Query the embedded 12-token signature and check both exactness and latency.
    try drafter.appendTokens(&sig);
    var total_query_ns: u64 = 0;
    const iters: usize = 100;
    for (0..iters) |_| {
        const prop = drafter.propose(7);
        try testing.expect(prop.shouldUse());
        try testing.expectEqual(@as(usize, sig.len), prop.match_len);
        try testing.expectEqual(@as(usize, 7), prop.len);
        try testing.expectEqualSlices(u32, &cont, prop.slice());
        total_query_ns += prop.query_ns;
    }
    const mean_query_us: f64 = (@as(f64, @floatFromInt(total_query_ns)) / @as(f64, @floatFromInt(iters))) / 1_000.0;

    std.debug.print(
        "\n[SAM 16K bench ({s})] ingest={d:.3}ms states={d} spill_edges={d} mean_query={d:.2}us\n",
        .{ @tagName(builtin.mode), ingest_ms, drafter.samStateCount(), drafter.samSpillEdgeCount(), mean_query_us },
    );

    const max_ingest_ms: f64 = if (builtin.mode == .debug) 150.0 else 5.0;
    try testing.expect(ingest_ms < max_ingest_ms);
    try testing.expect(mean_query_us < 200.0);
}

// ============================================================================
// DFLASH2-2: Synthetic DFlash-2 Exact FP32 CPU-vs-Metal Parity (<= 1e-4, 0 leaks)
//            (fc(5D->D)+hidden_norm, 5L SWA non-causal [ctx, noise], 2-tap grouped
//             dynamic causal conv k=2 g=16, low-rank pairwise selector, KV ring
//             wraparound commit/rollback, & SuffixThenDFlash2 cascade)
// ============================================================================

test "DFLASH2-2: Synthetic DFlash-2 FP32 CPU-vs-Metal parity (<= 1e-4), KV ring rollback, cascade, and 0 leaks" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_live = device.accounting.live_buffer_count;
    const base_alloc = device.accounting.totalAllocatedBytes();

    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();
    var dflash2_kernels = try dflash2.DFlash2KernelLib.init(&device);
    defer dflash2_kernels.deinit();

    {

        // Mirrors incoai/Qwen3.8-27B-DFlash2 exact structure (5L, 5 taps, B=8, k=2, g=16, top_k=16)
        // with small sliding_window=8 (= block_size) to actively test KV ring wraparound,
        // count > ring_cap ingestion, & exact rollback!
        const cfg = dflash2.DFlash2Config{
            .vocab_size = 64,
            .hidden_size = 32,
            .intermediate_size = 64,
            .num_hidden_layers = 5,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 16,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .sliding_window = 8,
            .num_target_layers = 64,
            .block_size = 8,
            .conv_group_size = 16,
            .conv_kernel_size = 2,
            .mask_token_id = 63,
            .selector_rank = 16,
            .selector_top_k = 16,
            .num_target_taps = 5,
            .target_layer_ids = .{ 5, 19, 33, 47, 61, 0, 0, 0 },
        };
        try cfg.validate();

        // Regression guards: sliding_window < block_size & mask_token_id > u32_max rejected cleanly
        var bad_cfg = cfg;
        bad_cfg.sliding_window = 6;
        try testing.expectError(error.InvalidConfig, bad_cfg.validate());
        try testing.expectError(
            error.InvalidConfig,
            dflash2.DFlash2Config.parseFromConfigJson(
                allocator,
                "{\"dflash_config\":{\"mask_token_id\":5000000000}}",
            ),
        );

        var host = try dflash2.DFlash2HostWeights.initSynthetic(allocator, cfg, 0xDF12_0001);
        defer host.deinit();

        // Shared target embed_tokens [vocab, D] & lm_head [vocab, D]
        var rng = SplitMix64.init(0xDF12_0002);
        const target_embed = try allocator.alloc(f32, cfg.vocab_size * cfg.hidden_size);
        defer allocator.free(target_embed);
        const target_lm_head = try allocator.alloc(f32, cfg.vocab_size * cfg.hidden_size);
        defer allocator.free(target_lm_head);
        for (target_embed) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.25);
        for (target_lm_head) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.20);

        var target_embed_gpu = try qwen38.gdn_metal.uploadF32Buffer(&device, target_embed, .private);
        defer target_embed_gpu.deinit();
        var target_lm_head_gpu = try qwen38.gdn_metal.MetalLinearWeight.upload(
            allocator,
            &device,
            target_lm_head,
            cfg.vocab_size,
            cfg.hidden_size,
            .f32,
            .private,
        );
        defer target_lm_head_gpu.deinit();
        const target_shared = dflash2.TargetSharedRef{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
            .lm_head = &target_lm_head_gpu,
        };

        var mw_f32 = try dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &host, .f32, .private);
        defer mw_f32.deinit();

        // Reject ring_cap_override < block_size
        try testing.expectError(
            error.InvalidConfig,
            dflash2.DFlash2MetalSession.init(
                allocator,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &dflash2_kernels,
                &mw_f32,
                .{ .ring_cap_override = 6 },
            ),
        );

        var cpu_sess = try dflash2.DFlash2CpuSession.init(allocator, &host);
        defer cpu_sess.deinit();
        var gpu_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &dflash2_kernels,
            &mw_f32,
            .{},
        );
        defer gpu_sess.deinit();

        // Generate deterministic target tap vectors [count, 5*D] across multiple steps
        const fc_in = cfg.fcInDim();
        const prefill_taps = try allocator.alloc(f32, 4 * fc_in);
        defer allocator.free(prefill_taps);
        for (prefill_taps) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.3);

        const step1_taps = try allocator.alloc(f32, 6 * fc_in); // pushes ctx_len 4 -> 10 (wraps sliding_window=8!)
        defer allocator.free(step1_taps);
        for (step1_taps) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.3);

        const step2_taps = try allocator.alloc(f32, 12 * fc_in); // count=12 > ring_cap=8 (tests race-free chunking!)
        defer allocator.free(step2_taps);
        for (step2_taps) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.3);

        // Step 0: Prefill 4 context tokens -> draft B=8 -> verify <= 1e-4 FP32 parity!
        try cpu_sess.ingestTargetContext(prefill_taps, 4, false);
        try gpu_sess.ingestTargetContextHost(prefill_taps, 4, false);

        const cpu_d0 = try cpu_sess.draftStep(5, target_embed, target_lm_head, null, null);
        const gpu_d0 = try gpu_sess.draftStep(5, target_shared, null, null);

        try testing.expect(maxAbsDiff(cpu_sess.final_hidden, try gpu_sess.finalHiddenConst()) <= 1e-4);
        try testing.expect(maxAbsDiff(cpu_sess.unary_logits, (try gpu_sess.unaryLogitsConst()).?) <= 1e-4);
        try testing.expect(maxAbsDiff(cpu_sess.sel_h, try gpu_sess.selectorHiddenConst()) <= 1e-4);
        try testing.expect(maxAbsDiff(cpu_sess.topk_vals, try gpu_sess.topkValsConst()) <= 1e-4);
        try testing.expectEqualSlices(u32, cpu_sess.topk_ids, try gpu_sess.topkIdsConst());
        try testing.expectEqualSlices(u32, cpu_d0.slice(), gpu_d0.slice());

        // Step 1: Speculative ingest of 6 tokens across ring wraparound (4 -> 10 > sliding_window=8),
        // then rollback to keep_count=2 (committed ctx_len=6) and compare against a fresh reference
        // that ONLY ever ingested [prefill_taps(4), step1_taps(2)]!
        try cpu_sess.ingestTargetContext(step1_taps, 6, true);
        try gpu_sess.ingestTargetContextHost(step1_taps, 6, true);
        try testing.expectEqual(@as(usize, 10), cpu_sess.ctx_len);
        try testing.expectEqual(@as(usize, 10), gpu_sess.ctx_len);

        try cpu_sess.rollbackToAccepted(2);
        try gpu_sess.rollbackToAccepted(2);
        try testing.expectEqual(@as(usize, 6), cpu_sess.ctx_len);
        try testing.expectEqual(@as(usize, 6), gpu_sess.ctx_len);

        // Reference CPU session that never saw rejected tokens 2..5
        var ref_cpu = try dflash2.DFlash2CpuSession.init(allocator, &host);
        defer ref_cpu.deinit();
        try ref_cpu.ingestTargetContext(prefill_taps, 4, false);
        try ref_cpu.ingestTargetContext(step1_taps[0 .. 2 * fc_in], 2, false);

        const ref_d1 = try ref_cpu.draftStep(17, target_embed, target_lm_head, null, null);
        const cpu_d1 = try cpu_sess.draftStep(17, target_embed, target_lm_head, null, null);
        const gpu_d1 = try gpu_sess.draftStep(17, target_shared, null, null);

        // Rollback across wraparound MUST be bit-exact on CPU and <= 1e-4 on GPU!
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(ref_cpu.final_hidden, cpu_sess.final_hidden));
        try testing.expectEqualSlices(u32, ref_d1.slice(), cpu_d1.slice());
        try testing.expect(maxAbsDiff(ref_cpu.final_hidden, try gpu_sess.finalHiddenConst()) <= 1e-4);
        try testing.expect(maxAbsDiff(ref_cpu.unary_logits, (try gpu_sess.unaryLogitsConst()).?) <= 1e-4);
        try testing.expectEqualSlices(u32, ref_d1.slice(), gpu_d1.slice());

        // Step 2: Ingest count=12 > ring_cap=8 (save_undo=false) & verify race-free CPU-vs-Metal parity,
        // and verify save_undo=true rejects count > block_size/ring_cap cleanly!
        try testing.expectError(error.InvalidBlockSize, cpu_sess.ingestTargetContext(step2_taps, 12, true));
        try testing.expectError(error.InvalidBlockSize, gpu_sess.ingestTargetContextHost(step2_taps, 12, true));

        try ref_cpu.ingestTargetContext(step2_taps, 12, false);
        try gpu_sess.ingestTargetContextHost(step2_taps, 12, false);
        try testing.expectEqual(@as(usize, 18), ref_cpu.ctx_len);
        try testing.expectEqual(@as(usize, 18), gpu_sess.ctx_len);
        const ref_d2 = try ref_cpu.draftStep(29, target_embed, target_lm_head, null, null);
        const gpu_d2 = try gpu_sess.draftStep(29, target_shared, null, null);
        try testing.expect(maxAbsDiff(ref_cpu.final_hidden, try gpu_sess.finalHiddenConst()) <= 1e-4);
        try testing.expect(maxAbsDiff(ref_cpu.unary_logits, (try gpu_sess.unaryLogitsConst()).?) <= 1e-4);
        try testing.expectEqualSlices(u32, ref_d2.slice(), gpu_d2.slice());

        // Regression guards on `runPairwisePathSelector`: OOB tokens, NaN logits, bad temperature, bad codebook rank
        {
            var bad_ids = try allocator.dupe(u32, cpu_sess.topk_ids);
            defer allocator.free(bad_ids);
            bad_ids[0] = std.math.maxInt(u32);
            try testing.expectError(
                error.InvalidTokenId,
                dflash2.runPairwisePathSelector(
                    allocator,
                    5,
                    cfg.draftLen(),
                    cfg.selector_top_k,
                    cfg.selector_rank,
                    bad_ids,
                    cpu_sess.topk_vals,
                    cpu_sess.sel_h,
                    &mw_f32.predecessor_codebook,
                    &mw_f32.successor_codebook,
                    null,
                    null,
                ),
            );
            try testing.expectError(
                error.InvalidTokenId,
                dflash2.runPairwisePathSelector(
                    allocator,
                    @intCast(cfg.vocab_size),
                    cfg.draftLen(),
                    cfg.selector_top_k,
                    cfg.selector_rank,
                    cpu_sess.topk_ids,
                    cpu_sess.topk_vals,
                    cpu_sess.sel_h,
                    &mw_f32.predecessor_codebook,
                    &mw_f32.successor_codebook,
                    null,
                    null,
                ),
            );
            var nan_vals = try allocator.dupe(f32, cpu_sess.topk_vals);
            defer allocator.free(nan_vals);
            nan_vals[0] = std.math.nan(f32);
            try testing.expectError(
                error.NonFiniteLogits,
                dflash2.runPairwisePathSelector(
                    allocator,
                    5,
                    cfg.draftLen(),
                    cfg.selector_top_k,
                    cfg.selector_rank,
                    cpu_sess.topk_ids,
                    nan_vals,
                    cpu_sess.sel_h,
                    &mw_f32.predecessor_codebook,
                    &mw_f32.successor_codebook,
                    null,
                    null,
                ),
            );
            var sel_rng = SplitMix64.init(1);
            try testing.expectError(
                error.InvalidTemperature,
                dflash2.runPairwisePathSelector(
                    allocator,
                    5,
                    cfg.draftLen(),
                    cfg.selector_top_k,
                    cfg.selector_rank,
                    cpu_sess.topk_ids,
                    cpu_sess.topk_vals,
                    cpu_sess.sel_h,
                    &mw_f32.predecessor_codebook,
                    &mw_f32.successor_codebook,
                    .{ .mode = .stochastic, .temperature = 0.0 },
                    &sel_rng,
                ),
            );
            const wrong_cb = dflash2.CodebookTable{ .f32 = .{
                .data = host.predecessor_codebook,
                .rows = cfg.vocab_size,
                .cols = cfg.selector_rank - 1,
            } };
            try testing.expectError(
                error.InvalidShape,
                dflash2.runPairwisePathSelector(
                    allocator,
                    5,
                    cfg.draftLen(),
                    cfg.selector_top_k,
                    cfg.selector_rank,
                    cpu_sess.topk_ids,
                    cpu_sess.topk_vals,
                    cpu_sess.sel_h,
                    &wrong_cb,
                    &mw_f32.successor_codebook,
                    null,
                    null,
                ),
            );
        }

        // Verify SuffixThenDFlash2 cascade routing (fires suffix on match, defers to DFlash-2 on novel text)
        {
            var suffix = try AdaptiveSuffixDrafter.init(allocator, .{ .min_match = 3, .min_draft = 2, .max_draft = 8 });
            defer suffix.deinit();
            var cascade = dflash2.SuffixThenDFlash2{
                .suffix = &suffix,
                .dflash2 = &gpu_sess,
                .min_suffix_draft = 2,
                .max_suffix_draft = 8,
            };

            // Novel tokens -> defers to DFlash-2
            try suffix.appendTokens(&.{ 1, 2, 3, 4, 5, 6, 7 });
            const p_novel = try cascade.propose(29, target_shared, null, null);
            try testing.expectEqual(dflash2.CascadeSource.dflash2, p_novel.source);
            try testing.expectEqualSlices(u32, gpu_d2.slice(), p_novel.slice());

            // Repeated pattern -> fires Suffix instantly without calling DFlash-2
            try suffix.appendTokens(&.{ 1, 2, 3, 4 });
            const p_hit = try cascade.propose(4, target_shared, null, null);
            try testing.expectEqual(dflash2.CascadeSource.suffix, p_hit.source);
            try testing.expectEqualSlices(u32, &.{ 5, 6, 7, 1, 2, 3, 4 }, p_hit.slice());
            try testing.expectEqual(@as(usize, 1), cascade.stats.suffix_hits);
            try testing.expectEqual(@as(usize, 1), cascade.stats.dflash2_calls);
        }

        // Verify i8-nax16 precision path also runs cleanly with finite outputs and 0 leaks
        {
            var mw_i8 = try dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
            defer mw_i8.deinit();
            var target_lm_i8 = try qwen38.gdn_metal.MetalLinearWeight.upload(
                allocator,
                &device,
                target_lm_head,
                cfg.vocab_size,
                cfg.hidden_size,
                .i8,
                .private,
            );
            defer target_lm_i8.deinit();

            var i8_sess = try dflash2.DFlash2MetalSession.init(
                allocator,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &dflash2_kernels,
                &mw_i8,
                .{},
            );
            defer i8_sess.deinit();
            try i8_sess.ingestTargetContextHost(prefill_taps, 4, false);
            const i8_res = try i8_sess.draftStep(5, .{
                .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
                .lm_head = &target_lm_i8,
            }, null, null);
            try testing.expectEqual(@as(usize, 7), i8_res.len);
            for (try i8_sess.finalHiddenConst()) |v| try testing.expect(std.math.isFinite(v));
        }
    }

    try testing.expectEqual(base_live, device.accounting.live_buffer_count);
    try testing.expectEqual(base_alloc, device.accounting.totalAllocatedBytes());
}

// ============================================================================
// DFLASH2-3: Live Apache-2.0 `incoai/Qwen3.8-27B-DFlash2` Loader & Forward Smoke
//            (skips gracefully if cache directory is absent; zero hardcoded paths!)
// ============================================================================

test "DFLASH2-3: Live Apache-2.0 incoai/Qwen3.8-27B-DFlash2 i8-nax16 loader, exact 81-tensor check, B=8 timing, 0 leaks" {
    const allocator = testing.allocator;
    const io = testing.io;

    const dir_path: []const u8 = if (std.c.getenv("REFRACT_DFLASH2_DIR")) |p|
        std.mem.span(p)
    else
        "zig-out/hf-cache/Qwen3.8-27B-DFlash2";

    // Skip gracefully if the local HF cache directory is absent
    var probe_dir = Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.SkipZigTest;
    probe_dir.close(io);

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_buffers = device.accounting.live_buffer_count;
    const base_alloc = device.accounting.totalAllocatedBytes();

    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();
    var dflash2_kernels = try dflash2.DFlash2KernelLib.init(&device);
    defer dflash2_kernels.deinit();

    {
        const t0_load = metal.profiler.hostTimeNs();
        var mw = try dflash2.DFlash2MetalWeights.loadFromSafetensorsDir(
            allocator,
            io,
            &device,
            dir_path,
            .i8,
            .private,
        );
        defer mw.deinit();
        const t1_load = metal.profiler.hostTimeNs();
        const load_s = @as(f64, @floatFromInt(t1_load - t0_load)) / 1_000_000_000.0;

        // Verify exact incoai/Qwen3.8-27B-DFlash2 architecture & 81-tensor inventory
        try testing.expectEqual(@as(usize, 81), mw.loaded_tensor_count);
        try testing.expectEqual(@as(usize, 1_924_404_480), mw.total_params);
        try testing.expectEqual(@as(usize, 248_320), mw.config.vocab_size);
        try testing.expectEqual(@as(usize, 5120), mw.config.hidden_size);
        try testing.expectEqual(@as(usize, 17_408), mw.config.intermediate_size);
        try testing.expectEqual(@as(usize, 5), mw.config.num_hidden_layers);
        try testing.expectEqual(@as(usize, 32), mw.config.num_attention_heads);
        try testing.expectEqual(@as(usize, 8), mw.config.num_key_value_heads);
        try testing.expectEqual(@as(usize, 128), mw.config.head_dim);
        try testing.expectEqual(@as(usize, 2048), mw.config.sliding_window);
        try testing.expectEqual(@as(usize, 8), mw.config.block_size);
        try testing.expectEqual(@as(usize, 16), mw.config.conv_group_size);
        try testing.expectEqual(@as(usize, 2), mw.config.conv_kernel_size);
        try testing.expectEqual(@as(u32, 248_070), mw.config.mask_token_id);
        try testing.expectEqual(@as(usize, 256), mw.config.selector_rank);
        try testing.expectEqual(@as(usize, 16), mw.config.selector_top_k);
        try testing.expectEqualSlices(usize, &.{ 5, 19, 33, 47, 61 }, mw.config.targetLayers());

        // Verify compact i8-nax16 memory footprint (~1.92 GB total)
        const total_gb = @as(f64, @floatFromInt(mw.totalMemoryBytes())) / (1024.0 * 1024.0 * 1024.0);
        try testing.expect(total_gb > 1.70 and total_gb < 2.05);

        var sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &dflash2_kernels,
            &mw,
            .{
                .max_ctx_chunk = 8,
                .allocate_logits_buffer = false,
            },
        );
        defer sess.deinit();

        // 1. Live fc(25600->5120) + hidden_norm + 5-layer KV ring ingest (count=8)
        const taps = try allocator.alloc(f32, 8 * mw.config.fcInDim());
        defer allocator.free(taps);
        for (taps, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.02;

        const t0_ctx = metal.profiler.hostTimeNs();
        try sess.ingestTargetContextHost(taps, 8, false);
        const t1_ctx = metal.profiler.hostTimeNs();
        const ctx_ms = @as(f64, @floatFromInt(t1_ctx - t0_ctx)) / 1_000_000.0;

        // 2. Live B=8 single-pass forward (1 warmup + 5 timed iterations)
        const block_emb = try allocator.alloc(f32, mw.config.block_size * mw.config.hidden_size);
        defer allocator.free(block_emb);
        for (block_emb, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.03;

        _ = try sess.forwardBlockEmbeddingsOnly(block_emb); // warmup

        var times_ms: [5]f64 = undefined;
        for (&times_ms) |*slot| {
            const ns = try sess.forwardBlockEmbeddingsOnly(block_emb);
            slot.* = @as(f64, @floatFromInt(ns)) / 1_000_000.0;
        }
        std.mem.sort(f64, &times_ms, {}, std.sort.asc(f64));
        const median_ms = times_ms[2];

        // Confirm all output activations are finite
        for (try sess.finalHiddenConst()) |v| try testing.expect(std.math.isFinite(v));
        const sel_h = try sess.selectorHiddenConst();
        for (sel_h) |v| try testing.expect(std.math.isFinite(v));

        // 3. Live pairwise path selector walk over real 248,320 x 256 i8 codebooks
        var synth_ids: [7 * 16]u32 = undefined;
        var synth_vals: [7 * 16]f32 = undefined;
        for (0..7) |j| {
            for (0..16) |k| {
                synth_ids[j * 16 + k] = @intCast((j * 1024 + k * 37 + 128) % mw.config.vocab_size);
                synth_vals[j * 16 + k] = 5.0 - @as(f32, @floatFromInt(k)) * 0.25;
            }
        }
        const t0_sel = metal.profiler.hostTimeNs();
        const sel_res = try dflash2.runPairwisePathSelector(
            allocator,
            42,
            7,
            16,
            mw.config.selector_rank,
            &synth_ids,
            &synth_vals,
            sel_h,
            &mw.predecessor_codebook,
            &mw.successor_codebook,
            null,
            null,
        );
        const t1_sel = metal.profiler.hostTimeNs();
        const sel_ms = @as(f64, @floatFromInt(t1_sel - t0_sel)) / 1_000_000.0;
        try testing.expectEqual(@as(usize, 7), sel_res.len);
        for (sel_res.scores[0..sel_res.len]) |s| try testing.expect(std.math.isFinite(s));

        std.debug.print(
            "\n[DFLASH2-3 LIVE] incoai/Qwen3.8-27B-DFlash2 i8-nax16: {d} tensors, {d:.3} GiB, load={d:.2}s, ctx8={d:.2}ms, B=8 core={d:.2}ms (min={d:.2}ms), selector7={d:.3}ms\n",
            .{ mw.loaded_tensor_count, total_gb, load_s, ctx_ms, median_ms, times_ms[0], sel_ms },
        );
    }

    // Zero GPU buffer leaks verified after weights & session deinit!
    try testing.expectEqual(base_buffers, device.accounting.live_buffer_count);
    try testing.expectEqual(base_alloc, device.accounting.totalAllocatedBytes());
}

// ============================================================================
// DFLASH2-4: End-to-End Lossless Greedy Exact Parity across none / suffix /
//            dflash2 / cascade on BOTH Vanilla & Hybrid PHOTON (crossing B=16
//            coarse chunk boundaries & sliding_window wraparound, 0 leaks!)
// ============================================================================

test "DFLASH2-4: End-to-end lossless greedy parity across none/suffix/dflash2/cascade on Vanilla & Hybrid PHOTON (crossing B=16 chunks, 0 leaks)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_buffers = device.accounting.live_buffer_count;
    const base_alloc = device.accounting.totalAllocatedBytes();

    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();
    var dflash2_kernels = try dflash2.DFlash2KernelLib.init(&device);
    defer dflash2_kernels.deinit();

    {
        // 8-layer Qwen3.8 target (6 GDN + 2 full_attention) matching 5-layer tap structure
        const layer_types = try allocator.alloc(qwen38.LayerType, 8);
        layer_types[0] = .linear_attention;
        layer_types[1] = .linear_attention;
        layer_types[2] = .linear_attention;
        layer_types[3] = .full_attention;
        layer_types[4] = .linear_attention;
        layer_types[5] = .linear_attention;
        layer_types[6] = .linear_attention;
        layer_types[7] = .full_attention;

        const target_cfg = qwen38.Qwen38Config{
            .allocator = allocator,
            .vocab_size = 96,
            .hidden_size = 64,
            .intermediate_size = 128,
            .num_hidden_layers = 8,
            .rms_norm_eps = 1e-6,
            .max_position_embeddings = 512,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 16,
            .attn_output_gate = true,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 16,
            .linear_value_head_dim = 16,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 4,
            .mtp_num_hidden_layers = 0,
            .tie_word_embeddings = false,
            .layer_types = layer_types,
        };

        var target_host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, target_cfg, 0xDF14_0001);
        defer target_host.deinit();

        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .swa_window = 32,
            .coarse_chunk_size = 16,
            .prefix_len = 2,
            .coarse_enc_layers = 2,
            .sparse_recall_top_k = 2,
            .indexer_dim = 16,
            .indexer_heads = 2,
            .coarse_kv_precision = .i8,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, target_cfg.hidden_size, hcfg, 0xDF14_0002);
        defer coarse_host.deinit();

        var target_metal = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &target_host, .f32, .private);
        defer target_metal.deinit();
        var coarse_metal = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer coarse_metal.deinit();

        // Matching 5-tap DFlash-2 drafter with small sliding_window=16 to exercise prefill skip & KV ring wraparound!
        const df_cfg = dflash2.DFlash2Config{
            .vocab_size = 96,
            .hidden_size = 64,
            .intermediate_size = 128,
            .num_hidden_layers = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 16,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .sliding_window = 16,
            .num_target_layers = 8,
            .block_size = 8,
            .conv_group_size = 16,
            .conv_kernel_size = 2,
            .mask_token_id = 95,
            .selector_rank = 16,
            .selector_top_k = 16,
            .num_target_taps = 5,
            .target_layer_ids = .{ 0, 2, 4, 6, 7, 0, 0, 0 },
        };
        var df_host = try dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, 0xDF14_0003);
        defer df_host.deinit();
        var df_metal = try dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &df_host, .f32, .private);
        defer df_metal.deinit();
        var df_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &dflash2_kernels,
            &df_metal,
            .{ .max_ctx_chunk = 16 },
        );
        defer df_sess.deinit();

        // Prompt of 25 tokens (> B=16 and > sliding_window=16), generating 36 tokens (pos 25 -> 61,
        // crossing B=16 coarse chunk boundaries at 32 and 48 multiple times!).
        const prompt = [_]u32{
            3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51,
            3, 7, 11, 15, 19, 23, 27, 31, 4,  8,  12, 16,
        };
        const gen_tokens: usize = 36;
        const max_seq: usize = 128;

        // Test BOTH Vanilla and Hybrid PHOTON targets!
        inline for (.{ false, true }) |use_hybrid| {
            var v_sess: ?qwen38.Qwen38MetalSession = null;
            defer if (v_sess) |*s| s.deinit();
            var h_sess: ?qwen38.Qwen38HybridPhotonSession = null;
            defer if (h_sess) |*s| s.deinit();

            const target: qwen38.Qwen38TargetSession = if (use_hybrid) blk: {
                h_sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
                    allocator,
                    &device,
                    &photon_kernels,
                    &qwen38_kernels,
                    &int8_kernels,
                    &target_metal,
                    &coarse_metal,
                    hcfg,
                    max_seq,
                    16,
                    16,
                );
                break :blk .{ .hybrid = &h_sess.? };
            } else blk: {
                v_sess = try qwen38.Qwen38MetalSession.init(
                    allocator,
                    &device,
                    &photon_kernels,
                    &qwen38_kernels,
                    &int8_kernels,
                    &target_metal,
                    .{
                        .max_seq = max_seq,
                        .max_prefill_chunk = 16,
                        .kv_precision = .f32,
                        .use_wy_prefill = true,
                        .max_verify_tokens = 16,
                    },
                );
                break :blk .{ .vanilla = &v_sess.? };
            };

            // 1. Reference target-only (`none`)
            var ref_res = try qwen38.generateQwen38(allocator, target, .none, &prompt, .{
                .max_new_tokens = gen_tokens,
                .ignore_eos = true,
            });
            defer ref_res.deinit();
            try testing.expectEqual(gen_tokens, ref_res.tokens.len);

            // 2. Adaptive SuffixDecoding (`suffix`)
            switch (target) {
                .vanilla => |s| s.reset(),
                .hybrid => |s| try s.reset(),
            }
            var suf1 = try AdaptiveSuffixDrafter.init(allocator, .{ .min_match = 2, .min_draft = 2, .max_draft = 12 });
            defer suf1.deinit();
            var suf_res = try qwen38.generateQwen38(allocator, target, .{ .suffix = &suf1 }, &prompt, .{
                .max_new_tokens = gen_tokens,
                .ignore_eos = true,
            });
            defer suf_res.deinit();
            try testing.expectEqualSlices(u32, ref_res.tokens, suf_res.tokens);

            // 3. DFlash-2 (`dflash2`, crossing B=16 chunk boundaries & ring wraparound!)
            switch (target) {
                .vanilla => |s| s.reset(),
                .hybrid => |s| try s.reset(),
            }
            var df_res = try qwen38.generateQwen38(allocator, target, .{ .dflash2 = &df_sess }, &prompt, .{
                .max_new_tokens = gen_tokens,
                .ignore_eos = true,
            });
            defer df_res.deinit();
            try testing.expectEqualSlices(u32, ref_res.tokens, df_res.tokens);
            try testing.expect(df_res.stats.dflash2_calls > 0);
            try testing.expectEqual(target.pos(), df_sess.ctx_len);

            // 4. Cascade (`suffix -> dflash2`) via options ergonomics (`opts.draft_mode = .cascade`)
            switch (target) {
                .vanilla => |s| s.reset(),
                .hybrid => |s| try s.reset(),
            }
            var suf2 = try AdaptiveSuffixDrafter.init(allocator, .{ .min_match = 2, .min_draft = 2, .max_draft = 12 });
            defer suf2.deinit();
            // Pre-seed cross-turn archive with a snippet from ref_res so suffix fires on cascade too!
            try suf2.appendTokens(ref_res.tokens[0..@min(ref_res.tokens.len, 16)]);
            var cas_res = try qwen38.generateQwen38(allocator, target, .none, &prompt, .{
                .max_new_tokens = gen_tokens,
                .ignore_eos = true,
                .draft_mode = .cascade,
                .suffix_drafter = &suf2,
                .dflash2_session = &df_sess,
            });
            defer cas_res.deinit();
            try testing.expectEqualSlices(u32, ref_res.tokens, cas_res.tokens);
            try testing.expect(cas_res.stats.suffix_hits > 0);
            try testing.expect(cas_res.stats.dflash2_calls > 0);
            try testing.expectEqual(target.pos(), df_sess.ctx_len);
        }
    }

    // Zero GPU buffer leaks across all Vanilla & Hybrid PHOTON modes!
    try testing.expectEqual(base_buffers, device.accounting.live_buffer_count);
    try testing.expectEqual(base_alloc, device.accounting.totalAllocatedBytes());
}

// ============================================================================
// DFLASH2-5: NAX FP16 Parity (`ingestTargetContextGpu` count=64/256, `B=8` core,
//            `dl=7` per-row & HINT8 `lm_head`) + 27B-Shaped M5 Max Timing Benchmark
// ============================================================================

test "DFLASH2-5: NAX FP16 ingest (count=64/256), B=8 core, dl=7 lm_head parity (cos >= 0.9999) and 27B-shaped M5 Max timing (0 leaks)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_buffers = device.accounting.live_buffer_count;
    const base_alloc = device.accounting.totalAllocatedBytes();

    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();
    var dflash2_kernels = try dflash2.DFlash2KernelLib.init(&device);
    defer dflash2_kernels.deinit();

    // Part 1: End-to-end DFlash2MetalSession NAX FP16 parity at count=64 & count=256, B=8, dl=7
    {
        const cfg = dflash2.DFlash2Config{
            .vocab_size = 256,
            .hidden_size = 256,
            .intermediate_size = 512,
            .num_hidden_layers = 5,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .sliding_window = 512,
            .num_target_layers = 64,
            .block_size = 8,
            .conv_group_size = 16,
            .conv_kernel_size = 2,
            .mask_token_id = 255,
            .selector_rank = 32,
            .selector_top_k = 16,
            .num_target_taps = 5,
            .target_layer_ids = .{ 5, 19, 33, 47, 61, 0, 0, 0 },
        };
        try cfg.validate();

        var host = try dflash2.DFlash2HostWeights.initSynthetic(allocator, cfg, 0xDF15_0001);
        defer host.deinit();

        var rng = SplitMix64.init(0xDF15_0002);
        const target_embed = try allocator.alloc(f32, cfg.vocab_size * cfg.hidden_size);
        defer allocator.free(target_embed);
        const target_lm_head = try allocator.alloc(f32, cfg.vocab_size * cfg.hidden_size);
        defer allocator.free(target_lm_head);
        for (target_embed) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.25);
        for (target_lm_head) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.15);
        // Add clear row margins on distinct vocab tokens so deterministic argmax/selector paths are well-separated.
        for (0..8) |k| {
            const row = (k * 29 + 7) % (cfg.vocab_size - 1);
            for (0..cfg.hidden_size) |c| {
                const sgn: f32 = if (((row + c) & 1) == 0) 0.35 else -0.35;
                target_lm_head[row * cfg.hidden_size + c] += sgn;
            }
        }

        var target_embed_gpu = try qwen38.gdn_metal.uploadF32Buffer(&device, target_embed, .private);
        defer target_embed_gpu.deinit();
        var target_lm_f32 = try qwen38.gdn_metal.MetalLinearWeight.upload(
            allocator,
            &device,
            target_lm_head,
            cfg.vocab_size,
            cfg.hidden_size,
            .f32,
            .private,
        );
        defer target_lm_f32.deinit();
        var target_lm_i8 = try qwen38.gdn_metal.MetalLinearWeight.upload(
            allocator,
            &device,
            target_lm_head,
            cfg.vocab_size,
            cfg.hidden_size,
            .i8,
            .private,
        );
        defer target_lm_i8.deinit();

        // Also build a HINT8 target lm_head to verify the `is_hint8` dispatch path with `core_f16`.
        var lm_hint8_host = try metal.int8_kernels.packWeightsW8A8HadamardB256(
            allocator,
            target_lm_head,
            cfg.vocab_size,
            cfg.hidden_size,
            metal.int8_kernels.default_hadamard_seed,
        );
        defer lm_hint8_host.deinit();
        var lm_hint8_dev = try metal.int8_kernels.MetalW8A8HadamardMatrix.upload(&device, &lm_hint8_host, .private);
        defer lm_hint8_dev.deinit();
        const target_lm_hint8 = qwen38.gdn_metal.MetalLinearWeight{ .i8 = lm_hint8_dev.asHint8QuantizedView() };

        var mw_f32 = try dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &host, .f32, .private);
        defer mw_f32.deinit();
        var mw_i8 = try dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
        defer mw_i8.deinit();

        var ref_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &dflash2_kernels,
            &mw_f32,
            .{},
        );
        defer ref_sess.deinit();
        var non_nax_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &dflash2_kernels,
            &mw_i8,
            .{},
        );
        defer non_nax_sess.deinit();
        if (non_nax_sess.ctx_taps_f16) |*buf| {
            buf.deinit();
            non_nax_sess.ctx_taps_f16 = null;
        }
        if (non_nax_sess.ctx_norm_f16) |*buf| {
            buf.deinit();
            non_nax_sess.ctx_norm_f16 = null;
        }
        if (non_nax_sess.core_f16) |*buf| {
            buf.deinit();
            non_nax_sess.core_f16 = null;
        }
        var nax_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &dflash2_kernels,
            &mw_i8,
            .{},
        );
        defer nax_sess.deinit();

        // Default max_ctx_chunk >= 256 so 256-token prefill chunks ingest in ONE GPU call without splitting.
        try testing.expectEqual(@as(usize, 256), nax_sess.max_ctx_chunk);
        try testing.expect(ref_sess.ctx_taps_f16 == null and ref_sess.ctx_norm_f16 == null and ref_sess.core_f16 == null);
        if (int8_kernels.hasNaxF16()) {
            try testing.expect(nax_sess.ctx_taps_f16 != null and nax_sess.ctx_norm_f16 != null and nax_sess.core_f16 != null);
        }

        const fc_in = cfg.fcInDim();
        const taps64 = try allocator.alloc(f32, 64 * fc_in);
        defer allocator.free(taps64);
        for (taps64) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.25);
        var taps64_gpu = try qwen38.gdn_metal.uploadF32Buffer(&device, taps64, .private);
        defer taps64_gpu.deinit();

        const taps256 = try allocator.alloc(f32, 256 * fc_in);
        defer allocator.free(taps256);
        for (taps256) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.25);
        var taps256_gpu = try qwen38.gdn_metal.uploadF32Buffer(&device, taps256, .private);
        defer taps256_gpu.deinit();

        // Ingest count=64 via zero-copy GPU path and verify B=8 + dl=7 parity!
        try ref_sess.ingestTargetContextGpu(metal.BufferSlice.whole(&taps64_gpu), 64, false);
        try non_nax_sess.ingestTargetContextGpu(metal.BufferSlice.whole(&taps64_gpu), 64, false);
        try nax_sess.ingestTargetContextGpu(metal.BufferSlice.whole(&taps64_gpu), 64, false);

        const ref_d64 = try ref_sess.draftStep(11, .{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
            .lm_head = &target_lm_f32,
        }, null, null);
        const non_nax_d64 = try non_nax_sess.draftStep(11, .{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
            .lm_head = &target_lm_i8,
        }, null, null);
        const nax_d64 = try nax_sess.draftStep(11, .{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
            .lm_head = &target_lm_i8,
        }, null, null);

        const cos_h64 = cosineSim(try non_nax_sess.finalHiddenConst(), try nax_sess.finalHiddenConst());
        const cos_l64 = cosineSim((try non_nax_sess.unaryLogitsConst()).?, (try nax_sess.unaryLogitsConst()).?);
        const cos_s64 = cosineSim(try non_nax_sess.selectorHiddenConst(), try nax_sess.selectorHiddenConst());
        const cos_f32_h64 = cosineSim(try ref_sess.finalHiddenConst(), try nax_sess.finalHiddenConst());

        // Ingest count=256 in ONE single chunk via zero-copy GPU path and verify B=8 + dl=7 parity!
        try ref_sess.ingestTargetContextGpu(metal.BufferSlice.whole(&taps256_gpu), 256, false);
        try non_nax_sess.ingestTargetContextGpu(metal.BufferSlice.whole(&taps256_gpu), 256, false);
        try nax_sess.ingestTargetContextGpu(metal.BufferSlice.whole(&taps256_gpu), 256, false);
        try testing.expectEqual(@as(usize, 320), ref_sess.ctx_len);
        try testing.expectEqual(@as(usize, 320), non_nax_sess.ctx_len);
        try testing.expectEqual(@as(usize, 320), nax_sess.ctx_len);

        const ref_d256 = try ref_sess.draftStep(23, .{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
            .lm_head = &target_lm_f32,
        }, null, null);
        const non_nax_d256 = try non_nax_sess.draftStep(23, .{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
            .lm_head = &target_lm_i8,
        }, null, null);
        const nax_d256 = try nax_sess.draftStep(23, .{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
            .lm_head = &target_lm_i8,
        }, null, null);

        const cos_h256 = cosineSim(try non_nax_sess.finalHiddenConst(), try nax_sess.finalHiddenConst());
        const cos_l256 = cosineSim((try non_nax_sess.unaryLogitsConst()).?, (try nax_sess.unaryLogitsConst()).?);
        const cos_s256 = cosineSim(try non_nax_sess.selectorHiddenConst(), try nax_sess.selectorHiddenConst());
        const cos_f32_h256 = cosineSim(try ref_sess.finalHiddenConst(), try nax_sess.finalHiddenConst());

        // Also verify HINT8 target lm_head with `core_f16` at dl=7!
        const non_nax_hint8_d = try non_nax_sess.draftStep(23, .{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
            .lm_head = &target_lm_hint8,
        }, null, null);
        const nax_hint8_d = try nax_sess.draftStep(23, .{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
            .lm_head = &target_lm_hint8,
        }, null, null);
        const cos_l_hint8 = cosineSim((try non_nax_sess.unaryLogitsConst()).?, (try nax_sess.unaryLogitsConst()).?);

        std.debug.print(
            "\n[DFLASH2-5 PARITY] count=64: cos_h={d:.6} (vs_f32={d:.6}) cos_l={d:.6} cos_sel={d:.6} | count=256: cos_h={d:.6} (vs_f32={d:.6}) cos_l={d:.6} cos_sel={d:.6} hint8_l={d:.6}\n",
            .{ cos_h64, cos_f32_h64, cos_l64, cos_s64, cos_h256, cos_f32_h256, cos_l256, cos_s256, cos_l_hint8 },
        );

        try testing.expect(cos_h64 >= 0.9999);
        try testing.expect(cos_l64 >= 0.9999);
        try testing.expect(cos_s64 >= 0.9999);
        try testing.expect(cos_f32_h64 >= 0.995);
        try testing.expectEqualSlices(u32, non_nax_d64.slice(), nax_d64.slice());
        _ = ref_d64;

        try testing.expect(cos_h256 >= 0.9999);
        try testing.expect(cos_l256 >= 0.9999);
        try testing.expect(cos_s256 >= 0.9999);
        try testing.expect(cos_f32_h256 >= 0.995);
        try testing.expectEqualSlices(u32, non_nax_d256.slice(), nax_d256.slice());
        _ = ref_d256;

        try testing.expect(cos_l_hint8 >= 0.9999);
        try testing.expectEqualSlices(u32, non_nax_hint8_d.slice(), nax_hint8_d.slice());
    }

    // Part 2: Exact 27B-shaped M5 Max GPU NAX FP16 vs non-NAX parity & timing benchmark
    //         (ingest count=256: fc [5120,25600] + 5L k/v [1024,5120];
    //          core B=8: 5L [1280,5120]+[4096,5120]+2x[1024,5120]+[5120,4096]+[1280,5120]+2x[17408,5120]+[5120,17408]+[256,5120];
    //          lm_head dl=7: [248320,5120])
    if (int8_kernels.hasNaxF16()) {
        const d: usize = 5120;
        const fc_in: usize = 25600;
        const q_dim: usize = 4096;
        const kv_dim: usize = 1024;
        const ff: usize = 17408;
        const cproj: usize = 1280;
        const sel_r: usize = 256;
        const vocab: usize = 248_320;
        const n_layers: usize = 5;
        const count: usize = 256;
        const b: usize = 8;
        const dl: usize = 7;

        var rng = SplitMix64.init(0xDF15_27B0);

        // 2a. 27B Ingest benchmark (count=256): fc [5120,25600] + hidden_norm + 5L (k_proj + v_proj [1024,5120])
        var w_fc = try makeTiledSyntheticI8Weight(&device, d, fc_in, 0xDF15_0101);
        defer w_fc.deinit();
        var w_kv = try makeTiledSyntheticI8Weight(&device, kv_dim, d, 0xDF15_0102);
        defer w_kv.deinit();

        var taps_buf = try device.allocShared(count * fc_in * @sizeOf(f32));
        defer taps_buf.deinit();
        {
            const s = try taps_buf.asSliceMut(f32);
            const seed_n: usize = @min(s.len, 8 * fc_in);
            for (0..seed_n) |i| s[i] = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.5);
            var off: usize = seed_n;
            while (off < s.len) {
                const take = @min(off, s.len - off);
                @memcpy(s[off .. off + take], s[0..take]);
                off += take;
            }
        }
        var hnorm_w = try device.allocShared(d * @sizeOf(f32));
        defer hnorm_w.deinit();
        for (try hnorm_w.asSliceMut(f32)) |*v| v.* = 1.0;

        var taps_f16 = try device.allocPrivate(count * fc_in * @sizeOf(u16));
        defer taps_f16.deinit();
        var ctx_proj_ref = try device.allocShared(count * d * @sizeOf(f32));
        defer ctx_proj_ref.deinit();
        var ctx_proj_nax = try device.allocShared(count * d * @sizeOf(f32));
        defer ctx_proj_nax.deinit();
        var ctx_norm_f32 = try device.allocPrivate(count * d * @sizeOf(f32));
        defer ctx_norm_f32.deinit();
        var ctx_norm_f16 = try device.allocPrivate(count * d * @sizeOf(u16));
        defer ctx_norm_f16.deinit();
        var ctx_k_ref = try device.allocShared(count * kv_dim * @sizeOf(f32));
        defer ctx_k_ref.deinit();
        var ctx_k_nax = try device.allocShared(count * kv_dim * @sizeOf(f32));
        defer ctx_k_nax.deinit();
        var ctx_v_buf = try device.allocPrivate(count * kv_dim * @sizeOf(f32));
        defer ctx_v_buf.deinit();

        // Warmup + timed BEFORE (x_f16 = null) vs AFTER (NAX FP16) for count=256 ingest
        var ingest_before_ms: f64 = 0.0;
        var ingest_after_ms: f64 = 0.0;
        inline for (.{ false, true }) |use_f16| {
            const out_proj = if (use_f16) &ctx_proj_nax else &ctx_proj_ref;
            const out_k = if (use_f16) &ctx_k_nax else &ctx_k_ref;
            var times: [3]f64 = undefined;
            for (0..4) |iter| {
                const t0 = metal.profiler.hostTimeNs();
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();

                if (use_f16) {
                    try int8_kernels.encodeCastF32ToF16(&enc, metal.BufferSlice.whole(&taps_buf), metal.BufferSlice.whole(&taps_f16), count * fc_in);
                    enc.memoryBarrier();
                }
                try qwen38.gdn_metal.encodeLinearDispatch(
                    &photon_kernels,
                    &qwen38_kernels,
                    &int8_kernels,
                    &enc,
                    metal.BufferSlice.whole(&taps_buf),
                    if (use_f16) metal.BufferSlice.whole(&taps_f16) else null,
                    &w_fc,
                    metal.BufferSlice.whole(out_proj),
                    count,
                    d,
                    fc_in,
                );
                enc.memoryBarrier();
                if (use_f16) {
                    try photon_kernels.encodeRmsNormToF16(&enc, metal.BufferSlice.whole(out_proj), metal.BufferSlice.whole(&hnorm_w), metal.BufferSlice.whole(&ctx_norm_f16), count, d, 1e-6);
                } else {
                    try photon_kernels.encodeRmsNorm(&enc, metal.BufferSlice.whole(out_proj), metal.BufferSlice.whole(&hnorm_w), metal.BufferSlice.whole(&ctx_norm_f32), count, d, 1e-6);
                }
                enc.memoryBarrier();
                for (0..n_layers) |_| {
                    try qwen38.gdn_metal.encodeLinearDispatch(
                        &photon_kernels,
                        &qwen38_kernels,
                        &int8_kernels,
                        &enc,
                        metal.BufferSlice.whole(&ctx_norm_f32),
                        if (use_f16) metal.BufferSlice.whole(&ctx_norm_f16) else null,
                        &w_kv,
                        metal.BufferSlice.whole(out_k),
                        count,
                        kv_dim,
                        d,
                    );
                    try qwen38.gdn_metal.encodeLinearDispatch(
                        &photon_kernels,
                        &qwen38_kernels,
                        &int8_kernels,
                        &enc,
                        metal.BufferSlice.whole(&ctx_norm_f32),
                        if (use_f16) metal.BufferSlice.whole(&ctx_norm_f16) else null,
                        &w_kv,
                        metal.BufferSlice.whole(&ctx_v_buf),
                        count,
                        kv_dim,
                        d,
                    );
                    enc.memoryBarrier();
                }
                enc.end();
                _ = try cmd.commitAndWait(null, if (use_f16) "dflash2_bench_ingest_nax" else "dflash2_bench_ingest_ref");
                const t1 = metal.profiler.hostTimeNs();
                if (iter > 0) times[iter - 1] = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
            }
            std.mem.sort(f64, &times, {}, std.sort.asc(f64));
            if (use_f16) ingest_after_ms = times[1] else ingest_before_ms = times[1];
        }
        const fc_diff = maxAbsDiff(try ctx_proj_ref.asSliceConst(f32), try ctx_proj_nax.asSliceConst(f32));
        const fc_cos = cosineSim(try ctx_proj_ref.asSliceConst(f32), try ctx_proj_nax.asSliceConst(f32));
        const kv_diff = maxAbsDiff(try ctx_k_ref.asSliceConst(f32), try ctx_k_nax.asSliceConst(f32));
        const kv_cos = cosineSim(try ctx_k_ref.asSliceConst(f32), try ctx_k_nax.asSliceConst(f32));
        try testing.expect(fc_diff <= 2e-3 and fc_cos >= 0.99999);
        try testing.expect(kv_diff <= 2e-3 and kv_cos >= 0.99999);

        // 2b. 27B Core B=8 benchmark (all 5 layers' linear projections + selector_hidden_proj at dl=7)
        var w_cproj = try makeTiledSyntheticI8Weight(&device, cproj, d, 0xDF15_0201);
        defer w_cproj.deinit();
        var w_q = try makeTiledSyntheticI8Weight(&device, q_dim, d, 0xDF15_0202);
        defer w_q.deinit();
        var w_o = try makeTiledSyntheticI8Weight(&device, d, q_dim, 0xDF15_0203);
        defer w_o.deinit();
        var w_gate = try makeTiledSyntheticI8Weight(&device, ff, d, 0xDF15_0204);
        defer w_gate.deinit();
        var w_up = try makeTiledSyntheticI8Weight(&device, ff, d, 0xDF15_0205);
        defer w_up.deinit();
        var w_down = try makeTiledSyntheticI8Weight(&device, d, ff, 0xDF15_0206);
        defer w_down.deinit();
        var w_sel = try makeTiledSyntheticI8Weight(&device, sel_r, d, 0xDF15_0207);
        defer w_sel.deinit();

        var x_b_d = try device.allocShared(b * d * @sizeOf(f32));
        defer x_b_d.deinit();
        for (try x_b_d.asSliceMut(f32)) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.5);
        var x_b_q = try device.allocShared(b * q_dim * @sizeOf(f32));
        defer x_b_q.deinit();
        for (try x_b_q.asSliceMut(f32)) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.5);
        var core_f16 = try device.allocPrivate(b * ff * @sizeOf(u16));
        defer core_f16.deinit();
        var out_cproj = try device.allocPrivate(b * cproj * @sizeOf(f32));
        defer out_cproj.deinit();
        var out_q = try device.allocPrivate(b * q_dim * @sizeOf(f32));
        defer out_q.deinit();
        var out_k = try device.allocPrivate(b * kv_dim * @sizeOf(f32));
        defer out_k.deinit();
        var out_v = try device.allocPrivate(b * kv_dim * @sizeOf(f32));
        defer out_v.deinit();
        var out_gate = try device.allocPrivate(b * ff * @sizeOf(f32));
        defer out_gate.deinit();
        var out_up = try device.allocPrivate(b * ff * @sizeOf(f32));
        defer out_up.deinit();
        var out_down_ref = try device.allocShared(b * d * @sizeOf(f32));
        defer out_down_ref.deinit();
        var out_down_nax = try device.allocShared(b * d * @sizeOf(f32));
        defer out_down_nax.deinit();
        var out_sel = try device.allocPrivate(dl * sel_r * @sizeOf(f32));
        defer out_sel.deinit();

        var core_before_ms: f64 = 0.0;
        var core_after_ms: f64 = 0.0;
        inline for (.{ false, true }) |use_f16| {
            const out_d = if (use_f16) &out_down_nax else &out_down_ref;
            const cf16: ?metal.BufferSlice = if (use_f16) metal.BufferSlice.whole(&core_f16) else null;
            var times: [3]f64 = undefined;
            for (0..4) |iter| {
                const t0 = metal.profiler.hostTimeNs();
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();

                for (0..n_layers) |_| {
                    if (use_f16) {
                        try int8_kernels.encodeCastF32ToF16(&enc, metal.BufferSlice.whole(&x_b_d), cf16.?, b * d);
                        enc.memoryBarrier();
                    }
                    try qwen38.gdn_metal.encodeLinearDispatch(&photon_kernels, &qwen38_kernels, &int8_kernels, &enc, metal.BufferSlice.whole(&x_b_d), cf16, &w_cproj, metal.BufferSlice.whole(&out_cproj), b, cproj, d);
                    try qwen38.gdn_metal.encodeLinearDispatch(&photon_kernels, &qwen38_kernels, &int8_kernels, &enc, metal.BufferSlice.whole(&x_b_d), cf16, &w_q, metal.BufferSlice.whole(&out_q), b, q_dim, d);
                    try qwen38.gdn_metal.encodeLinearDispatch(&photon_kernels, &qwen38_kernels, &int8_kernels, &enc, metal.BufferSlice.whole(&x_b_d), cf16, &w_kv, metal.BufferSlice.whole(&out_k), b, kv_dim, d);
                    try qwen38.gdn_metal.encodeLinearDispatch(&photon_kernels, &qwen38_kernels, &int8_kernels, &enc, metal.BufferSlice.whole(&x_b_d), cf16, &w_kv, metal.BufferSlice.whole(&out_v), b, kv_dim, d);
                    enc.memoryBarrier();

                    if (use_f16) {
                        try int8_kernels.encodeCastF32ToF16(&enc, metal.BufferSlice.whole(&x_b_q), cf16.?, b * q_dim);
                        enc.memoryBarrier();
                    }
                    try qwen38.gdn_metal.encodeLinearDispatch(&photon_kernels, &qwen38_kernels, &int8_kernels, &enc, metal.BufferSlice.whole(&x_b_q), cf16, &w_o, metal.BufferSlice.whole(out_d), b, d, q_dim);
                    enc.memoryBarrier();

                    if (use_f16) {
                        try int8_kernels.encodeCastF32ToF16(&enc, metal.BufferSlice.whole(&x_b_d), cf16.?, b * d);
                        enc.memoryBarrier();
                    }
                    try qwen38.gdn_metal.encodeLinearDispatch(&photon_kernels, &qwen38_kernels, &int8_kernels, &enc, metal.BufferSlice.whole(&x_b_d), cf16, &w_cproj, metal.BufferSlice.whole(&out_cproj), b, cproj, d);
                    try qwen38.gdn_metal.encodeLinearDispatch(&photon_kernels, &qwen38_kernels, &int8_kernels, &enc, metal.BufferSlice.whole(&x_b_d), cf16, &w_gate, metal.BufferSlice.whole(&out_gate), b, ff, d);
                    try qwen38.gdn_metal.encodeLinearDispatch(&photon_kernels, &qwen38_kernels, &int8_kernels, &enc, metal.BufferSlice.whole(&x_b_d), cf16, &w_up, metal.BufferSlice.whole(&out_up), b, ff, d);
                    enc.memoryBarrier();

                    if (use_f16) {
                        try photon_kernels.encodeSiluMulToF16(&enc, metal.BufferSlice.whole(&out_gate), metal.BufferSlice.whole(&out_up), cf16.?, b * ff);
                    } else {
                        try photon_kernels.encodeSiluMul(&enc, metal.BufferSlice.whole(&out_gate), metal.BufferSlice.whole(&out_up), metal.BufferSlice.whole(&out_gate), b * ff);
                    }
                    enc.memoryBarrier();
                    try qwen38.gdn_metal.encodeLinearDispatch(&photon_kernels, &qwen38_kernels, &int8_kernels, &enc, metal.BufferSlice.whole(&out_gate), cf16, &w_down, metal.BufferSlice.whole(out_d), b, d, ff);
                    enc.memoryBarrier();
                }

                if (use_f16) {
                    try int8_kernels.encodeCastF32ToF16(&enc, metal.BufferSlice.at(&x_b_d, d * @sizeOf(f32)), cf16.?, dl * d);
                    enc.memoryBarrier();
                }
                try qwen38.gdn_metal.encodeLinearDispatch(&photon_kernels, &qwen38_kernels, &int8_kernels, &enc, metal.BufferSlice.at(&x_b_d, d * @sizeOf(f32)), cf16, &w_sel, metal.BufferSlice.whole(&out_sel), dl, sel_r, d);

                enc.end();
                _ = try cmd.commitAndWait(null, if (use_f16) "dflash2_bench_core_nax" else "dflash2_bench_core_ref");
                const t1 = metal.profiler.hostTimeNs();
                if (iter > 0) times[iter - 1] = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
            }
            std.mem.sort(f64, &times, {}, std.sort.asc(f64));
            if (use_f16) core_after_ms = times[1] else core_before_ms = times[1];
        }
        const down_diff = maxAbsDiff(try out_down_ref.asSliceConst(f32), try out_down_nax.asSliceConst(f32));
        const down_cos = cosineSim(try out_down_ref.asSliceConst(f32), try out_down_nax.asSliceConst(f32));
        try testing.expect(down_diff <= 2e-3 and down_cos >= 0.99999);

        // 2c. 27B lm_head dl=7 benchmark ([248320, 5120] = 1.18 GiB i8): small_m8 vs NAX FP16 16x64 split-K
        var w_lm = try makeTiledSyntheticI8Weight(&device, vocab, d, 0xDF15_0301);
        defer w_lm.deinit();
        var logits_ref = try device.allocShared(dl * vocab * @sizeOf(f32));
        defer logits_ref.deinit();
        var logits_nax = try device.allocShared(dl * vocab * @sizeOf(f32));
        defer logits_nax.deinit();

        var lm_before_ms: f64 = 0.0;
        var lm_after_ms: f64 = 0.0;
        inline for (.{ false, true }) |use_f16| {
            const out_l = if (use_f16) &logits_nax else &logits_ref;
            var times: [3]f64 = undefined;
            for (0..4) |iter| {
                const t0 = metal.profiler.hostTimeNs();
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();

                if (use_f16) {
                    try int8_kernels.encodeCastF32ToF16(&enc, metal.BufferSlice.at(&x_b_d, d * @sizeOf(f32)), metal.BufferSlice.whole(&core_f16), dl * d);
                    enc.memoryBarrier();
                    try int8_kernels.encodeMatmulNaxPerRowF16(
                        &enc,
                        metal.BufferSlice.whole(&core_f16),
                        w_lm.i8.weightsSlice(),
                        w_lm.i8.scalesSlice(),
                        null,
                        metal.BufferSlice.whole(out_l),
                        dl,
                        vocab,
                        d,
                    );
                } else {
                    try qwen38_kernels.encodeMatvecI8SmallM8(
                        &enc,
                        metal.BufferSlice.at(&x_b_d, d * @sizeOf(f32)),
                        w_lm.i8.weightsSlice(),
                        w_lm.i8.scalesSlice(),
                        metal.BufferSlice.whole(out_l),
                        dl,
                        vocab,
                        d,
                    );
                }
                enc.end();
                _ = try cmd.commitAndWait(null, if (use_f16) "dflash2_bench_lm_nax" else "dflash2_bench_lm_ref");
                const t1 = metal.profiler.hostTimeNs();
                if (iter > 0) times[iter - 1] = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
            }
            std.mem.sort(f64, &times, {}, std.sort.asc(f64));
            if (use_f16) lm_after_ms = times[1] else lm_before_ms = times[1];
        }
        const lm_diff = maxAbsDiff(try logits_ref.asSliceConst(f32), try logits_nax.asSliceConst(f32));
        const lm_cos = cosineSim(try logits_ref.asSliceConst(f32), try logits_nax.asSliceConst(f32));
        try testing.expect(lm_diff <= 2e-3 and lm_cos >= 0.99999);

        std.debug.print(
            "[DFLASH2-5 27B TIMING] ingest256: {d:.2}ms -> {d:.2}ms ({d:.2}x, fc_diff={e:.2}, kv_diff={e:.2}) | core5L(B=8): {d:.2}ms -> {d:.2}ms ({d:.2}x, down_diff={e:.2}) | lm_head(dl=7,248320x5120): {d:.2}ms -> {d:.2}ms ({d:.2}x, diff={e:.2}, cos={d:.6}) | total draft: {d:.2}ms -> {d:.2}ms ({d:.2}x)\n",
            .{
                ingest_before_ms,
                ingest_after_ms,
                ingest_before_ms / @max(ingest_after_ms, 1e-6),
                fc_diff,
                kv_diff,
                core_before_ms,
                core_after_ms,
                core_before_ms / @max(core_after_ms, 1e-6),
                down_diff,
                lm_before_ms,
                lm_after_ms,
                lm_before_ms / @max(lm_after_ms, 1e-6),
                lm_diff,
                lm_cos,
                core_before_ms + lm_before_ms,
                core_after_ms + lm_after_ms,
                (core_before_ms + lm_before_ms) / @max(core_after_ms + lm_after_ms, 1e-6),
            },
        );
    }

    // Zero GPU buffer leaks verified!
    try testing.expectEqual(base_buffers, device.accounting.live_buffer_count);
    try testing.expectEqual(base_alloc, device.accounting.totalAllocatedBytes());
}

// ============================================================================
// DFLASH2-6: FP16 KV Ring Wraparound + Rollback, DFlash2PrefixCheckpoint,
//            NAX Split-KV hd=128 SDPA Parity & Timing, and Fused ingestAndDraftStep
// ============================================================================

test "DFLASH2-6: FP16 KV ring wraparound/rollback, DFlash2PrefixCheckpoint, NAX hd=128 Split-KV SDPA parity/bench, and ingestAndDraftStep equivalence (0 leaks)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const base_buffers = device.accounting.live_buffer_count;
    const base_alloc = device.accounting.totalAllocatedBytes();

    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();
    var dflash2_kernels = try dflash2.DFlash2KernelLib.init(&device);
    defer dflash2_kernels.deinit();

    // Part 1: Exact hd=128, gqa=4, B=8 (q_len * gqa = 32) end-to-end parity against DFlash2CpuSession
    //         across wraparound, rollback, DFlash2PrefixCheckpoint save/restore, and ingestAndDraftStep!
    {
        const cfg = dflash2.DFlash2Config{
            .vocab_size = 64,
            .hidden_size = 128,
            .intermediate_size = 256,
            .num_hidden_layers = 2,
            .num_attention_heads = 8,
            .num_key_value_heads = 2,
            .head_dim = 128,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .sliding_window = 64,
            .num_target_layers = 64,
            .block_size = 8,
            .conv_group_size = 16,
            .conv_kernel_size = 2,
            .mask_token_id = 63,
            .selector_rank = 16,
            .selector_top_k = 16,
            .num_target_taps = 5,
            .target_layer_ids = .{ 5, 19, 33, 47, 61, 0, 0, 0 },
        };
        try cfg.validate();

        var host = try dflash2.DFlash2HostWeights.initSynthetic(allocator, cfg, 0xDF16_0001);
        defer host.deinit();

        var rng = SplitMix64.init(0xDF16_0002);
        const target_embed = try allocator.alloc(f32, cfg.vocab_size * cfg.hidden_size);
        defer allocator.free(target_embed);
        const target_lm_head = try allocator.alloc(f32, cfg.vocab_size * cfg.hidden_size);
        defer allocator.free(target_lm_head);
        for (target_embed) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.25);
        for (target_lm_head) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.20);

        var target_embed_gpu = try qwen38.gdn_metal.uploadF32Buffer(&device, target_embed, .private);
        defer target_embed_gpu.deinit();
        var target_lm_f32 = try qwen38.gdn_metal.MetalLinearWeight.upload(
            allocator,
            &device,
            target_lm_head,
            cfg.vocab_size,
            cfg.hidden_size,
            .f32,
            .private,
        );
        defer target_lm_f32.deinit();
        var target_lm_i8 = try qwen38.gdn_metal.MetalLinearWeight.upload(
            allocator,
            &device,
            target_lm_head,
            cfg.vocab_size,
            cfg.hidden_size,
            .i8,
            .private,
        );
        defer target_lm_i8.deinit();
        const shared_f32 = dflash2.TargetSharedRef{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
            .lm_head = &target_lm_f32,
        };
        const shared_i8 = dflash2.TargetSharedRef{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&target_embed_gpu) },
            .lm_head = &target_lm_i8,
        };

        var mw_f32 = try dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &host, .f32, .private);
        defer mw_f32.deinit();
        var mw_i8 = try dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &host, .i8, .private);
        defer mw_i8.deinit();

        var cpu_sess = try dflash2.DFlash2CpuSession.init(allocator, &host);
        defer cpu_sess.deinit();
        var gpu_sess = try dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &dflash2_kernels,
            &mw_f32,
            .{ .kv_f16 = true },
        );
        defer gpu_sess.deinit();

        const fc_in = cfg.fcInDim();
        const taps_a = try allocator.alloc(f32, 48 * fc_in);
        defer allocator.free(taps_a);
        for (taps_a) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.3);

        const taps_b = try allocator.alloc(f32, 40 * fc_in);
        defer allocator.free(taps_b);
        for (taps_b) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.3);

        const taps_overwrite = try allocator.alloc(f32, 80 * fc_in);
        defer allocator.free(taps_overwrite);
        for (taps_overwrite) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.4);

        // 1a. Prefill 48 tokens (< ring_cap=64) -> NAX hd=128 SDPA parity vs CPU FP64 oracle
        try cpu_sess.ingestTargetContext(taps_a, 48, false);
        try gpu_sess.ingestTargetContextHost(taps_a, 48, false);
        const cpu_d0 = try cpu_sess.draftStep(3, target_embed, target_lm_head, null, null);
        const gpu_d0 = try gpu_sess.draftStep(3, shared_f32, null, null);
        try testing.expect(maxAbsDiff(cpu_sess.final_hidden, try gpu_sess.finalHiddenConst()) <= 3e-3);
        try testing.expect(cosineSim(cpu_sess.final_hidden, try gpu_sess.finalHiddenConst()) >= 0.99999);
        try testing.expectEqualSlices(u32, cpu_d0.slice(), gpu_d0.slice());

        // 1b. Wrap around ring_cap=64 (48 + 40 = 88) -> parity vs CPU FP64 oracle
        try cpu_sess.ingestTargetContext(taps_b, 40, false);
        try gpu_sess.ingestTargetContextHost(taps_b, 40, false);
        try testing.expectEqual(@as(usize, 88), gpu_sess.ctx_len);
        const cpu_d1 = try cpu_sess.draftStep(11, target_embed, target_lm_head, null, null);
        const gpu_d1 = try gpu_sess.draftStep(11, shared_f32, null, null);
        const saved_hidden = try allocator.dupe(f32, try gpu_sess.finalHiddenConst());
        defer allocator.free(saved_hidden);
        const saved_logits = try allocator.dupe(f32, (try gpu_sess.unaryLogitsConst()).?);
        defer allocator.free(saved_logits);
        try testing.expect(maxAbsDiff(cpu_sess.final_hidden, saved_hidden) <= 3e-3);
        try testing.expect(cosineSim(cpu_sess.final_hidden, saved_hidden) >= 0.99999);
        try testing.expectEqualSlices(u32, cpu_d1.slice(), gpu_d1.slice());

        // 1c. DFlash2PrefixCheckpoint save -> completely overwrite ring (80 > 64) -> restore -> 0.0 bit-exact!
        try testing.expectEqual(@as(?usize, null), gpu_sess.prefixCheckpointPos());
        try testing.expect(try gpu_sess.savePrefixCheckpoint());
        try testing.expectEqual(@as(?usize, 88), gpu_sess.prefixCheckpointPos());

        try gpu_sess.ingestTargetContextHost(taps_overwrite, 80, false);
        try testing.expectEqual(@as(usize, 168), gpu_sess.ctx_len);

        try gpu_sess.restorePrefixCheckpoint();
        try testing.expectEqual(@as(usize, 88), gpu_sess.ctx_len);
        try testing.expectEqual(@as(?usize, 88), gpu_sess.prefixCheckpointPos());
        const gpu_d1_restored = try gpu_sess.draftStep(11, shared_f32, null, null);
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(saved_hidden, try gpu_sess.finalHiddenConst()));
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(saved_logits, (try gpu_sess.unaryLogitsConst()).?));
        try testing.expectEqualSlices(u32, gpu_d1.slice(), gpu_d1_restored.slice());

        // 1d. Speculative rollback across wraparound on FP16 KV ring (pure half backup/restore -> 0.0 bit-exact!)
        try gpu_sess.ingestTargetContextHost(taps_overwrite[0 .. 6 * fc_in], 6, true);
        try testing.expectEqual(@as(usize, 94), gpu_sess.ctx_len);
        try gpu_sess.rollbackToAccepted(0);
        try testing.expectEqual(@as(usize, 88), gpu_sess.ctx_len);
        const gpu_d1_rollback = try gpu_sess.draftStep(11, shared_f32, null, null);
        try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(saved_hidden, try gpu_sess.finalHiddenConst()));
        try testing.expectEqualSlices(u32, gpu_d1.slice(), gpu_d1_rollback.slice());

        // 1e. Fused `ingestAndDraftStep` exact equivalence vs separate `ingestTargetContextGpu` + `draftStep`
        //     for BOTH .f32 and .i8 weights across count = 1, 2, 3, 4 (covering small_m and nax_f16)!
        inline for (.{ false, true }) |use_i8| {
            const mw_ptr = if (use_i8) &mw_i8 else &mw_f32;
            const t_shared = if (use_i8) shared_i8 else shared_f32;

            var sep_sess = try dflash2.DFlash2MetalSession.init(
                allocator,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &dflash2_kernels,
                mw_ptr,
                .{ .kv_f16 = true },
            );
            defer sep_sess.deinit();
            var fused_sess = try dflash2.DFlash2MetalSession.init(
                allocator,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &dflash2_kernels,
                mw_ptr,
                .{ .kv_f16 = true },
            );
            defer fused_sess.deinit();

            try sep_sess.ingestTargetContextHost(taps_a, 48, false);
            try fused_sess.ingestTargetContextHost(taps_a, 48, false);

            var taps_gpu = try qwen38.gdn_metal.uploadF32Buffer(&device, taps_b[0 .. 10 * fc_in], .private);
            defer taps_gpu.deinit();

            const counts = [_]usize{ 1, 2, 3, 4 };
            var row_off: usize = 0;
            for (counts, 0..) |cnt, ci| {
                const slice = metal.BufferSlice.at(&taps_gpu, @intCast(row_off * fc_in * @sizeOf(f32)));
                const anchor: u32 = @intCast(5 + ci * 7);

                try sep_sess.ingestTargetContextGpu(slice, cnt, false);
                const r_sep = try sep_sess.draftStep(anchor, t_shared, null, null);

                const r_fused = try fused_sess.ingestAndDraftStep(slice, cnt, anchor, t_shared, null, null);

                try testing.expectEqual(sep_sess.ctx_len, fused_sess.ctx_len);
                try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(try sep_sess.finalHiddenConst(), try fused_sess.finalHiddenConst()));
                try testing.expectEqual(@as(f64, 0.0), maxAbsDiff((try sep_sess.unaryLogitsConst()).?, (try fused_sess.unaryLogitsConst()).?));
                try testing.expectEqual(@as(f64, 0.0), maxAbsDiff(try sep_sess.selectorHiddenConst(), try fused_sess.selectorHiddenConst()));
                try testing.expectEqualSlices(u32, try sep_sess.topkIdsConst(), try fused_sess.topkIdsConst());
                try testing.expectEqualSlices(u32, r_sep.slice(), r_fused.slice());
                row_off += cnt;
            }
        }

        // Verify reset() clears prefix checkpoint!
        gpu_sess.reset();
        try testing.expectEqual(@as(?usize, null), gpu_sess.prefixCheckpointPos());
    }

    // Part 2: 27B-shaped SDPA benchmark at ctx=2048 (5L, q_len=8, n_heads=32, n_kv_heads=8, head_dim=128)
    //         comparing non-tiled FP16-KV vs NAX Query/GQA-Tiled across S = 1, 4, 8, 16 splits!
    if (dflash2_kernels.hasNaxSdpa()) {
        const q_len: usize = 8;
        const n_heads: usize = 32;
        const n_kv: usize = 8;
        const hd: usize = 128;
        const ring_cap: usize = 2048;
        const ctx_len: usize = 2636; // wrapped ring (win_len = 2048, win_start = 588)
        const n_layers: usize = 5;

        var rng = SplitMix64.init(0xDF16_2048);

        var q_buf = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
        defer q_buf.deinit();
        for (try q_buf.asSliceMut(f32)) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.8);

        var k_noise = try device.allocShared(q_len * n_kv * hd * @sizeOf(f32));
        defer k_noise.deinit();
        for (try k_noise.asSliceMut(f32)) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.8);

        var v_noise = try device.allocShared(q_len * n_kv * hd * @sizeOf(f32));
        defer v_noise.deinit();
        for (try v_noise.asSliceMut(f32)) |*v| v.* = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.8);

        // Allocate 5 distinct layer FP16 K/V rings (40 MiB total) so L2 cache behavior matches real 27B!
        var k_rings: [n_layers]metal.Buffer = undefined;
        var v_rings: [n_layers]metal.Buffer = undefined;
        var built: usize = 0;
        defer {
            for (0..built) |i| {
                v_rings[i].deinit();
                k_rings[i].deinit();
            }
        }
        const ring_elems = ring_cap * n_kv * hd;
        var seed_f16 = try device.allocShared(ring_elems * @sizeOf(u16));
        defer seed_f16.deinit();
        {
            const s16 = try seed_f16.asSliceMut(f16);
            const seed_n: usize = @min(s16.len, 64 * n_kv * hd);
            for (0..seed_n) |i| s16[i] = @floatCast((rng.nextUnitF64() * 2.0 - 1.0) * 0.8);
            var off: usize = seed_n;
            while (off < s16.len) {
                const take = @min(off, s16.len - off);
                @memcpy(s16[off .. off + take], s16[0..take]);
                off += take;
            }
        }
        for (0..n_layers) |li| {
            k_rings[li] = try device.allocPrivate(ring_elems * @sizeOf(u16));
            errdefer k_rings[li].deinit();
            v_rings[li] = try device.allocPrivate(ring_elems * @sizeOf(u16));
            built += 1;
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            try cmd.encodeBlitCopy(&seed_f16, 0, &k_rings[li], 0, @intCast(ring_elems * @sizeOf(u16)));
            try cmd.encodeBlitCopy(&seed_f16, 0, &v_rings[li], 0, @intCast(ring_elems * @sizeOf(u16)));
            _ = try cmd.commitAndWait(null, "dflash2_sdpa_bench_init");
        }

        var out_ref = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
        defer out_ref.deinit();
        var out_nax = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
        defer out_nax.deinit();
        var partial_o = try device.allocPrivate(dflash2.MAX_DFLASH2_SWA_SPLITS * q_len * n_heads * hd * @sizeOf(f32));
        defer partial_o.deinit();
        var partial_ml = try device.allocPrivate(dflash2.MAX_DFLASH2_SWA_SPLITS * q_len * n_heads * 2 * @sizeOf(f32));
        defer partial_ml.deinit();

        // Measure non-tiled FP16-KV baseline (5 layers)
        var base_times: [5]f64 = undefined;
        for (0..6) |iter| {
            const t0 = metal.profiler.hostTimeNs();
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            for (0..n_layers) |li| {
                try dflash2_kernels.encodeNonCausalSwaSdpa(
                    &enc,
                    metal.BufferSlice.whole(&q_buf),
                    metal.BufferSlice.whole(&k_rings[li]),
                    metal.BufferSlice.whole(&v_rings[li]),
                    metal.BufferSlice.whole(&k_noise),
                    metal.BufferSlice.whole(&v_noise),
                    metal.BufferSlice.whole(&out_ref),
                    q_len,
                    ctx_len,
                    ring_cap,
                    n_heads,
                    n_kv,
                    hd,
                );
                enc.memoryBarrier();
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_sdpa_bench_base");
            const t1 = metal.profiler.hostTimeNs();
            if (iter > 0) base_times[iter - 1] = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
        }
        std.mem.sort(f64, &base_times, {}, std.sort.asc(f64));
        const base_ms = base_times[2];

        const split_opts = [_]usize{ 1, 4, 8, 16 };
        var split_ms: [4]f64 = undefined;
        for (split_opts, 0..) |s_cnt, si| {
            var times: [5]f64 = undefined;
            for (0..6) |iter| {
                const t0 = metal.profiler.hostTimeNs();
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoder();
                errdefer enc.end();
                for (0..n_layers) |li| {
                    try dflash2_kernels.encodeNonCausalSwaSdpaNaxHd128(
                        &enc,
                        metal.BufferSlice.whole(&q_buf),
                        metal.BufferSlice.whole(&k_rings[li]),
                        metal.BufferSlice.whole(&v_rings[li]),
                        metal.BufferSlice.whole(&k_noise),
                        metal.BufferSlice.whole(&v_noise),
                        metal.BufferSlice.whole(&out_nax),
                        metal.BufferSlice.whole(&partial_o),
                        metal.BufferSlice.whole(&partial_ml),
                        q_len,
                        ctx_len,
                        ring_cap,
                        n_heads,
                        n_kv,
                        s_cnt,
                    );
                    enc.memoryBarrier();
                }
                enc.end();
                _ = try cmd.commitAndWait(null, "dflash2_sdpa_bench_nax");
                const t1 = metal.profiler.hostTimeNs();
                if (iter > 0) times[iter - 1] = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
            }
            std.mem.sort(f64, &times, {}, std.sort.asc(f64));
            split_ms[si] = times[2];

            const diff = maxAbsDiff(try out_ref.asSliceConst(f32), try out_nax.asSliceConst(f32));
            const cos = cosineSim(try out_ref.asSliceConst(f32), try out_nax.asSliceConst(f32));
            try testing.expect(diff <= 3e-3 and cos >= 0.99999);
        }

        std.debug.print(
            "\n[DFLASH2-6 5L SDPA ctx=2048] non_tiled_f16kv={d:.3}ms | nax_hd128 S=1:{d:.3}ms S=4:{d:.3}ms S=8:{d:.3}ms S=16:{d:.3}ms\n",
            .{ base_ms, split_ms[0], split_ms[1], split_ms[2], split_ms[3] },
        );
    }

    try testing.expectEqual(base_buffers, device.accounting.live_buffer_count);
    try testing.expectEqual(base_alloc, device.accounting.totalAllocatedBytes());
}

test "DFLASH2-7: Muse K=6656 W8A8 PC sg4_k128 NAX parity, resetLiveContext/batch ckpt, MuseDFlash2VerifyKController & CLI q4/1M" {
    const allocator = testing.allocator;
    const serve = refract.serve;
    const muse = refract.muse;
    const cli = refract.cli;

    // 1. Muse special-token adaptive vocab window + MuseDFlash2VerifyKController
    {
        const lts = try allocator.alloc(muse.LayerType, 4);
        defer allocator.free(lts);
        @memset(lts, .sliding_attention);
        lts[3] = .full_attention;
        const thetas = try allocator.alloc(f32, 4);
        defer allocator.free(thetas);
        @memset(thetas, 500_000.0);
        thetas[3] = 0.0;

        const mc = muse.MuseConfig{
            .allocator = allocator,
            .layer_types = lts,
            .layer_rope_theta = thetas,
        };
        var spec_buf: [8]u32 = undefined;
        const specials = serve.muse_backend.buildMuseSpecialTokens(&mc, 200_008, 201_818, &spec_buf);
        var vctrl = dflash2.AdaptiveDraftVocabController.init(mc.vocab_size, specials);
        try testing.expectEqual(@as(usize, 65_536), vctrl.compact_prefix);
        try testing.expectEqual(@as(usize, 199_936), vctrl.tail_start);
        const prompt_tail = [_]u32{ 200_000, 120, 450, 9000, 200_008, 200_018, 201_818 };
        vctrl.observePromptTail(&prompt_tail);
        try testing.expectEqual(dflash2.AdaptiveDraftVocabController.Tier.compact, vctrl.tier);

        var kctrl = serve.muse_backend.MuseDFlash2VerifyKController{};
        try testing.expectEqual(@as(usize, 15), kctrl.draftLimit(15));
        try testing.expectEqual(@as(usize, 4), kctrl.adaptiveCascadeMinSuffix(3));
        for (0..6) |_| kctrl.recordVerifiedStep(15, 15, 11, 15);
        try testing.expectEqual(@as(usize, 15), kctrl.draftLimit(15));
        try testing.expectEqual(@as(usize, 6), kctrl.adaptiveCascadeMinSuffix(3));
        for (0..10) |_| kctrl.recordVerifiedStep(kctrl.draftLimit(15), 4, 0, 15);
        try testing.expectEqual(@as(usize, 4), kctrl.draftLimit(15));
        try testing.expectEqual(@as(usize, 3), kctrl.adaptiveCascadeMinSuffix(3));
        try testing.expect(kctrl.shouldSkipDraft());
        kctrl.recordVerifiedStep(4, 4, 4, 15);
        try testing.expect(!kctrl.shouldSkipDraft());
        try testing.expect(kctrl.cur_k >= 10);
    }

    // 2. CLI parsing for `--kv-quant q4|i8|f32` and `--max-context 1048576` on serve & generate-muse
    {
        const serve_args = [_][]const u8{
            "serve",
            "--model",
            "muse.rfrt",
            "--max-context",
            "1048576",
            "--kv-quant",
            "q4",
        };
        const cmd_s = try cli.parseArgs(&serve_args);
        try testing.expectEqual(@as(usize, 1_048_576), cmd_s.serve.max_context_tokens);
        try testing.expectEqual(serve.muse_backend.MuseKvFormat.q4, cmd_s.serve.muse_kv_format.?);

        const gen_args = [_][]const u8{
            "generate-muse",
            "--model",
            "muse.rfrt",
            "--tokenizer",
            "tok.json",
            "--prompt",
            "hi",
            "--max-context",
            "1048576",
            "--kv-quant",
            "q4",
        };
        const cmd_g = try cli.parseArgs(&gen_args);
        try testing.expectEqual(@as(usize, 1_048_576), cmd_g.generate_muse.max_context);
        try testing.expectEqual(serve.muse_backend.MuseKvFormat.q4, cmd_g.generate_muse.kv_format);
    }

    // 3. GPU parity: `dflash2_nax_i8_w8a8_pc_16x32_sg4_k128_f32` vs `Int8KernelLib.encodeMatmulI8W8A8Pc`
    //    at Muse's exact `K = 6656` (26 blocks of 256 -> 52 blocks of 128) for both M=15 and M=31!
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_k.deinit();
    var df_k = try dflash2.DFlash2KernelLib.init(&device);
    defer df_k.deinit();

    const base_buffers = device.accounting.live_buffer_count;
    const base_alloc = device.accounting.totalAllocatedBytes();

    if (df_k.hasNaxW8A8PcSg4K128() and int8_k.hasW8A8PcNax()) {
        const k_dim: usize = 6656;
        const n_dim: usize = 256;
        for ([_]usize{ 15, 31 }) |m_dim| {
            const m_pad = std.mem.alignForward(usize, m_dim, 16);
            var x_buf = try device.allocShared(m_pad * k_dim);
            defer x_buf.deinit();
            var xs_buf = try device.allocShared(m_pad * @sizeOf(f32));
            defer xs_buf.deinit();
            var w_buf = try device.allocShared(n_dim * k_dim);
            defer w_buf.deinit();
            var ws_buf = try device.allocShared(n_dim * @sizeOf(f32));
            defer ws_buf.deinit();
            var out_ref = try device.allocShared(m_dim * n_dim * @sizeOf(f32));
            defer out_ref.deinit();
            var out_sg4 = try device.allocShared(m_dim * n_dim * @sizeOf(f32));
            defer out_sg4.deinit();

            var rng = SplitMix64.init(0x5512_6656 + m_dim);
            const x_s = try x_buf.asSliceMut(i8);
            for (x_s) |*v| v.* = @intCast(@as(i32, @intCast(rng.nextU64() % 255)) - 127);
            const xs_s = try xs_buf.asSliceMut(f32);
            for (xs_s, 0..) |*v, i| v.* = 0.004 + 0.001 * @as(f32, @floatFromInt(i % 7));
            const w_s = try w_buf.asSliceMut(i8);
            for (w_s) |*v| v.* = @intCast(@as(i32, @intCast(rng.nextU64() % 255)) - 127);
            const ws_s = try ws_buf.asSliceMut(f32);
            for (ws_s, 0..) |*v, i| v.* = 0.003 + 0.0005 * @as(f32, @floatFromInt(i % 11));

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();
            try int8_k.encodeMatmulI8W8A8Pc(
                &enc,
                metal.BufferSlice.whole(&x_buf),
                metal.BufferSlice.whole(&xs_buf),
                metal.BufferSlice.whole(&w_buf),
                metal.BufferSlice.whole(&ws_buf),
                null,
                metal.BufferSlice.whole(&out_ref),
                m_dim,
                n_dim,
                k_dim,
            );
            try df_k.encodeNaxW8A8PcSg4K128(
                &enc,
                metal.BufferSlice.whole(&x_buf),
                metal.BufferSlice.whole(&xs_buf),
                metal.BufferSlice.whole(&w_buf),
                metal.BufferSlice.whole(&ws_buf),
                metal.BufferSlice.whole(&out_sg4),
                m_dim,
                n_dim,
                k_dim,
            );
            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_sg4_k128_parity");

            const diff = maxAbsDiff(try out_ref.asSliceConst(f32), try out_sg4.asSliceConst(f32));
            const cos = cosineSim(try out_ref.asSliceConst(f32), try out_sg4.asSliceConst(f32));
            try testing.expect(diff <= 1e-4 and cos >= 0.999999);
        }
    }

    // 4. Verify `resetLiveContext()` preserves saved prefix checkpoints AND `restorePrefixCheckpointToBatchSlot()` works
    {
        var photon_k = try metal.PhotonKernelLib.init(&device);
        defer photon_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        const tiny_cfg = dflash2.DFlash2Config{
            .vocab_size = 64,
            .hidden_size = 64,
            .intermediate_size = 128,
            .num_hidden_layers = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 16,
            .sliding_window = 32,
            .num_target_layers = 8,
            .block_size = 4,
            .conv_group_size = 16,
            .conv_kernel_size = 2,
            .mask_token_id = 63,
            .selector_rank = 16,
            .selector_top_k = 4,
            .num_target_taps = 2,
            .target_layer_ids = .{ 1, 5, 0, 0, 0, 0, 0, 0 },
        };
        var host_w = try dflash2.DFlash2HostWeights.initSynthetic(allocator, tiny_cfg, 0xCAFE_1234);
        defer host_w.deinit();
        var metal_w = try dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &host_w, .i8, .private);
        defer metal_w.deinit();
        var sess = try dflash2.DFlash2MetalSession.init(allocator, &device, &photon_k, &q38_k, &int8_k, &df_k, &metal_w, .{
            .max_ctx_chunk = 16,
            .allocate_logits_buffer = false,
        });
        defer sess.deinit();

        const taps = try allocator.alloc(f32, 6 * tiny_cfg.fcInDim());
        defer allocator.free(taps);
        for (taps, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.05;

        try sess.ingestTargetContextHost(taps, 6, false);
        try testing.expect(try sess.savePrefixCheckpointAt(1));
        try testing.expectEqual(@as(?usize, 6), sess.prefixCheckpointPosAt(1));

        // resetLiveContext clears live ctx_len WITHOUT wiping prefix_checkpoints[1]!
        sess.resetLiveContext();
        try testing.expectEqual(@as(usize, 0), sess.ctx_len);
        try testing.expectEqual(@as(?usize, 6), sess.prefixCheckpointPosAt(1));

        // Restore checkpoint into live session AND into batch slot 2 cleanly
        try sess.restorePrefixCheckpointAt(1);
        try testing.expectEqual(@as(usize, 6), sess.ctx_len);
        try sess.restorePrefixCheckpointToBatchSlot(1, 2);
        try testing.expectEqual(@as(usize, 6), sess.batchSlotCtxLen(2));
    }

    try testing.expectEqual(base_buffers, device.accounting.live_buffer_count);
    try testing.expectEqual(base_alloc, device.accounting.totalAllocatedBytes());
}

test "DFLASH2-8: Muse turbo kernels (sg8_k64, 32x32 batch, hd128, smallm GEMV), tight vocab tier, and single-CB ingestAndDraftBatchStep (0 leaks)" {
    const allocator = testing.allocator;

    // 1. AdaptiveDraftVocabController `.tight` (32,768 + special tail) hysteresis
    {
        const specials = [_]u32{ 200_000, 200_008, 200_019 };
        var ctrl = dflash2.AdaptiveDraftVocabController.init(202_048, &specials);
        try testing.expectEqual(@as(usize, 32_768), ctrl.tight_prefix);
        try testing.expectEqual(@as(usize, 65_536), ctrl.compact_prefix);
        try testing.expectEqual(dflash2.AdaptiveDraftVocabController.Tier.compact, ctrl.tier);

        // Clean streak of TIGHT_SHRINK_STREAK tokens (< 32K or in special tail) shrinks compact -> tight
        for (0..dflash2.AdaptiveDraftVocabController.TIGHT_SHRINK_STREAK - 1) |i| {
            ctrl.observeToken(if (i == 4) 200_008 else @intCast(100 + i));
            try testing.expectEqual(dflash2.AdaptiveDraftVocabController.Tier.compact, ctrl.tier);
        }
        ctrl.observeToken(500);
        try testing.expectEqual(dflash2.AdaptiveDraftVocabController.Tier.tight, ctrl.tier);
        try testing.expectEqual(@as(usize, 32_768), ctrl.currentWindow().prefix_len);
        try testing.expectEqual(@as(usize, 199_936), ctrl.currentWindow().tail_start);

        // Single token in [32K, 65K) widens tight -> compact immediately
        ctrl.observeToken(40_000);
        try testing.expectEqual(dflash2.AdaptiveDraftVocabController.Tier.compact, ctrl.tier);
        try testing.expectEqual(@as(usize, 65_536), ctrl.currentWindow().prefix_len);

        // Shrink back to tight, then escalate directly tight -> medium and tight -> full
        for (0..dflash2.AdaptiveDraftVocabController.TIGHT_SHRINK_STREAK) |i| ctrl.observeToken(@intCast(200 + i));
        try testing.expectEqual(dflash2.AdaptiveDraftVocabController.Tier.tight, ctrl.tier);
        ctrl.observeToken(90_000);
        try testing.expectEqual(dflash2.AdaptiveDraftVocabController.Tier.medium, ctrl.tier);
        ctrl.observeToken(160_000);
        try testing.expectEqual(dflash2.AdaptiveDraftVocabController.Tier.full, ctrl.tier);
    }

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_k = try metal.PhotonKernelLib.init(&device);
    defer photon_k.deinit();
    var q38_k = try qwen38.Qwen38KernelLib.init(&device);
    defer q38_k.deinit();
    var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_k.deinit();
    var df_k = try dflash2.DFlash2KernelLib.init(&device);
    defer df_k.deinit();

    const base_buffers = device.accounting.live_buffer_count;
    const base_alloc = device.accounting.totalAllocatedBytes();

    // 2. dflash2_gemv_i8_smallm_f32 parity for M=1..4 and both K=256 (8-aligned) & K=260 (4-aligned)
    {
        for ([_]usize{ 256, 260 }) |k_dim| {
            const n_dim: usize = 128;
            var x_buf = try device.allocShared(4 * k_dim * @sizeOf(f32));
            defer x_buf.deinit();
            var w_buf = try device.allocShared(n_dim * k_dim);
            defer w_buf.deinit();
            var s_buf = try device.allocShared(n_dim * @sizeOf(f32));
            defer s_buf.deinit();
            var out_buf = try device.allocShared(4 * n_dim * @sizeOf(f32));
            defer out_buf.deinit();

            const xs = try x_buf.asSliceMut(f32);
            const ws = try w_buf.asSliceMut(i8);
            const ss = try s_buf.asSliceMut(f32);
            for (xs, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.03;
            for (ws, 0..) |*v, i| v.* = @as(i8, @intCast(@as(i32, @intCast((i * 17 + 3) % 241)) - 120));
            for (ss, 0..) |*v, i| v.* = 0.005 + @as(f32, @floatFromInt(i % 9)) * 0.001;

            for ([_]usize{ 1, 2, 3, 4 }) |m_dim| {
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();
                try df_k.encodeGemvI8SmallM(
                    &enc,
                    metal.BufferSlice.whole(&x_buf),
                    metal.BufferSlice.whole(&w_buf),
                    metal.BufferSlice.whole(&s_buf),
                    metal.BufferSlice.whole(&out_buf),
                    m_dim,
                    n_dim,
                    k_dim,
                );
                enc.end();
                _ = try cmd.commitAndWait(null, "dflash2_gemv_smallm_parity");

                const got = (try out_buf.asSliceConst(f32))[0 .. m_dim * n_dim];
                var max_err: f32 = 0.0;
                for (0..m_dim) |mi| {
                    for (0..n_dim) |ni| {
                        var acc: f64 = 0.0;
                        for (0..k_dim) |ki| {
                            acc += @as(f64, xs[mi * k_dim + ki]) * @as(f64, @floatFromInt(ws[ni * k_dim + ki]));
                        }
                        const ref: f32 = @floatCast(acc * @as(f64, ss[ni]));
                        max_err = @max(max_err, @abs(got[mi * n_dim + ni] - ref));
                    }
                }
                try testing.expect(max_err <= 2e-4);
            }
        }
    }

    // 3. Zero-SMEM 1-SG hd=128 QK-RMSNorm+RoPE & Ingest K-norm+RoPE+Append parity vs generic paths
    {
        const seq_len: usize = 6;
        const n_h: usize = 8;
        const n_kv: usize = 4;
        const hd: usize = 128;
        const ring_cap: usize = 16;

        var q_fast = try device.allocShared(seq_len * n_h * hd * @sizeOf(f32));
        defer q_fast.deinit();
        var k_fast = try device.allocShared(seq_len * n_kv * hd * @sizeOf(f32));
        defer k_fast.deinit();
        var q_ref = try device.allocShared(seq_len * n_h * hd * @sizeOf(f32));
        defer q_ref.deinit();
        var k_ref = try device.allocShared(seq_len * n_kv * hd * @sizeOf(f32));
        defer k_ref.deinit();
        var qn_buf = try device.allocShared(hd * @sizeOf(f32));
        defer qn_buf.deinit();
        var kn_buf = try device.allocShared(hd * @sizeOf(f32));
        defer kn_buf.deinit();

        for (try q_fast.asSliceMut(f32), 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 41)) - 20)) * 0.07;
        for (try k_fast.asSliceMut(f32), 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 37)) - 18)) * 0.06;
        @memcpy(try q_ref.asSliceMut(f32), try q_fast.asSliceConst(f32));
        @memcpy(try k_ref.asSliceMut(f32), try k_fast.asSliceConst(f32));
        for (try qn_buf.asSliceMut(f32), 0..) |*v, i| v.* = 0.8 + @as(f32, @floatFromInt(i % 13)) * 0.04;
        for (try kn_buf.asSliceMut(f32), 0..) |*v, i| v.* = 0.9 + @as(f32, @floatFromInt(i % 11)) * 0.03;

        const qk_params = dflash2.DFlash2QkNormRopeParams{
            .seq_len = seq_len,
            .n_heads = n_h,
            .n_kv_heads = n_kv,
            .head_dim = hd,
            .pos_offset = 17,
            .eps = 1e-5,
            .rope_theta = 500_000.0,
        };
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            try df_k.encodeQkRmsNormRope(&enc, metal.BufferSlice.whole(&q_fast), metal.BufferSlice.whole(&k_fast), metal.BufferSlice.whole(&qn_buf), metal.BufferSlice.whole(&kn_buf), seq_len, n_h, n_kv, hd, 17, 1e-5, 500_000.0);
            try enc.dispatchThreadgroups(&df_k.qk_rmsnorm_rope_f32, .{ n_h + n_kv, seq_len, 1 }, .{ 128, 1, 1 }, &.{
                metal.BufferSlice.whole(&q_ref).binding(0),
                metal.BufferSlice.whole(&k_ref).binding(1),
                metal.BufferSlice.whole(&qn_buf).binding(2),
                metal.BufferSlice.whole(&kn_buf).binding(3),
            }, &.{metal.BytesBinding.fromValue(dflash2.DFlash2QkNormRopeParams, &qk_params, 4)});
            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_qk_hd128_parity");
        }
        try testing.expect(maxAbsDiff(try q_ref.asSliceConst(f32), try q_fast.asSliceConst(f32)) <= 1e-4);
        try testing.expect(maxAbsDiff(try k_ref.asSliceConst(f32), try k_fast.asSliceConst(f32)) <= 1e-4);

        var v_aux = try device.allocShared(seq_len * n_kv * hd * @sizeOf(f32));
        defer v_aux.deinit();
        for (try v_aux.asSliceMut(f32), 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.05;
        var kr_fast = try device.allocShared(ring_cap * n_kv * hd * @sizeOf(u16));
        defer kr_fast.deinit();
        var vr_fast = try device.allocShared(ring_cap * n_kv * hd * @sizeOf(u16));
        defer vr_fast.deinit();
        var kr_ref = try device.allocShared(ring_cap * n_kv * hd * @sizeOf(u16));
        defer kr_ref.deinit();
        var vr_ref = try device.allocShared(ring_cap * n_kv * hd * @sizeOf(u16));
        defer vr_ref.deinit();
        @memset(try kr_fast.asSliceMut(u16), 0);
        @memset(try vr_fast.asSliceMut(u16), 0);
        @memset(try kr_ref.asSliceMut(u16), 0);
        @memset(try vr_ref.asSliceMut(u16), 0);

        const ing_params = dflash2.DFlash2IngestKvAppendParams{
            .count = seq_len,
            .n_kv_heads = n_kv,
            .head_dim = hd,
            .start_pos = 13,
            .ring_cap = ring_cap,
            .eps = 1e-5,
            .rope_theta = 500_000.0,
        };
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            try df_k.encodeIngestKnormRopeAppendF16(&enc, metal.BufferSlice.whole(&k_ref), metal.BufferSlice.whole(&v_aux), metal.BufferSlice.whole(&kn_buf), metal.BufferSlice.whole(&kr_fast), metal.BufferSlice.whole(&vr_fast), seq_len, n_kv, hd, 13, ring_cap, 1e-5, 500_000.0);
            try enc.dispatchThreadgroups(&df_k.ingest_knorm_rope_append_f16, .{ n_kv, seq_len, 1 }, .{ 128, 1, 1 }, &.{
                metal.BufferSlice.whole(&k_ref).binding(0),
                metal.BufferSlice.whole(&v_aux).binding(1),
                metal.BufferSlice.whole(&kn_buf).binding(2),
                metal.BufferSlice.whole(&kr_ref).binding(3),
                metal.BufferSlice.whole(&vr_ref).binding(4),
            }, &.{metal.BytesBinding.fromValue(dflash2.DFlash2IngestKvAppendParams, &ing_params, 5)});
            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_ing_hd128_parity");
        }
        const krf_u16 = try kr_fast.asSliceConst(u16);
        const krr_u16 = try kr_ref.asSliceConst(u16);
        const vrf_u16 = try vr_fast.asSliceConst(u16);
        const vrr_u16 = try vr_ref.asSliceConst(u16);
        try testing.expectEqualSlices(u16, vrr_u16, vrf_u16);
        var max_kv_diff: f32 = 0.0;
        for (krf_u16, krr_u16) |a, b| {
            const af: f32 = @floatCast(@as(f16, @bitCast(a)));
            const bf: f32 = @floatCast(@as(f16, @bitCast(b)));
            max_kv_diff = @max(max_kv_diff, @abs(af - bf));
        }
        try testing.expect(max_kv_diff <= 2e-3);
    }

    // 4. NAX parity: 32x32 linear, 32x32 QKV, 16x32_sg8 & 32x32_sg4_k128 SwiGLU, W8A8 PC sg8_k64 (M=15 & M=45)
    if (df_k.hasNaxM32() and df_k.hasNaxW8A8PcSg8K64() and int8_k.hasW8A8PcNax()) {
        // 4a. W8A8 PC sg8_k64 (16x32 for M=15, 32x32 for M=45) at Muse's K=6656
        const k_muse: usize = 6656;
        const n_muse: usize = 256;
        for ([_]usize{ 15, 45 }) |m_dim| {
            const m_pad = std.mem.alignForward(usize, m_dim, 32);
            var x_buf = try device.allocShared(m_pad * k_muse);
            defer x_buf.deinit();
            var xs_buf = try device.allocShared(m_pad * @sizeOf(f32));
            defer xs_buf.deinit();
            var w_buf = try device.allocShared(n_muse * k_muse);
            defer w_buf.deinit();
            var ws_buf = try device.allocShared(n_muse * @sizeOf(f32));
            defer ws_buf.deinit();
            var out_ref = try device.allocShared(m_dim * n_muse * @sizeOf(f32));
            defer out_ref.deinit();
            var out_sg8 = try device.allocShared(m_dim * n_muse * @sizeOf(f32));
            defer out_sg8.deinit();

            const x_s = try x_buf.asSliceMut(i8);
            const xs_s = try xs_buf.asSliceMut(f32);
            const w_s = try w_buf.asSliceMut(i8);
            const ws_s = try ws_buf.asSliceMut(f32);
            @memset(x_s, 0);
            @memset(xs_s, 0.0);
            for (0..m_dim) |mi| {
                xs_s[mi] = 0.015 + @as(f32, @floatFromInt(mi % 7)) * 0.002;
                for (0..k_muse) |ki| {
                    x_s[mi * k_muse + ki] = @as(i8, @intCast(@as(i32, @intCast((mi * 37 + ki * 13) % 201)) - 100));
                }
            }
            for (0..n_muse) |ni| {
                ws_s[ni] = 0.01 + @as(f32, @floatFromInt(ni % 11)) * 0.0015;
                for (0..k_muse) |ki| {
                    w_s[ni * k_muse + ki] = @as(i8, @intCast(@as(i32, @intCast((ni * 29 + ki * 7 + 5) % 199)) - 99));
                }
            }

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            try int8_k.encodeMatmulI8W8A8Pc(&enc, metal.BufferSlice.whole(&x_buf), metal.BufferSlice.whole(&xs_buf), metal.BufferSlice.whole(&w_buf), metal.BufferSlice.whole(&ws_buf), null, metal.BufferSlice.whole(&out_ref), m_dim, n_muse, k_muse);
            try df_k.encodeNaxW8A8PcSg8K64(&enc, metal.BufferSlice.whole(&x_buf), metal.BufferSlice.whole(&xs_buf), metal.BufferSlice.whole(&w_buf), metal.BufferSlice.whole(&ws_buf), metal.BufferSlice.whole(&out_sg8), m_dim, n_muse, k_muse);
            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_w8a8_sg8_k64_parity");

            const diff = maxAbsDiff(try out_ref.asSliceConst(f32), try out_sg8.asSliceConst(f32));
            const cos = cosineSim(try out_ref.asSliceConst(f32), try out_sg8.asSliceConst(f32));
            try testing.expect(diff <= 1e-4 and cos >= 0.999999);
        }

        // 4b. 32x32 linear, 32x32 QKV, and 16x32_sg8 + 32x32_sg4_k128 SwiGLU vs FP32 reference
        const m_batch: usize = 35;
        const m_pad: usize = 64;
        const k_dim: usize = 256;
        const n_q: usize = 128;
        const n_kv: usize = 64;
        var xf16 = try device.allocShared(m_pad * k_dim * @sizeOf(u16));
        defer xf16.deinit();
        var w_q = try device.allocShared(n_q * k_dim);
        defer w_q.deinit();
        var s_q = try device.allocShared(n_q * @sizeOf(f32));
        defer s_q.deinit();
        var w_k = try device.allocShared(n_kv * k_dim);
        defer w_k.deinit();
        var s_k = try device.allocShared(n_kv * @sizeOf(f32));
        defer s_k.deinit();
        var w_v = try device.allocShared(n_kv * k_dim);
        defer w_v.deinit();
        var s_v = try device.allocShared(n_kv * @sizeOf(f32));
        defer s_v.deinit();
        var w_up = try device.allocShared(n_q * k_dim);
        defer w_up.deinit();
        var s_up = try device.allocShared(n_q * @sizeOf(f32));
        defer s_up.deinit();

        const xf_s = try xf16.asSliceMut(u16);
        @memset(xf_s, 0);
        for (0..m_batch * k_dim) |i| {
            const v: f16 = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(i % 27)) - 13)) * 0.05);
            xf_s[i] = @bitCast(v);
        }
        for (try w_q.asSliceMut(i8), 0..) |*v, i| v.* = @as(i8, @intCast(@as(i32, @intCast((i * 11 + 3) % 181)) - 90));
        for (try s_q.asSliceMut(f32), 0..) |*v, i| v.* = 0.004 + @as(f32, @floatFromInt(i % 7)) * 0.001;
        for (try w_k.asSliceMut(i8), 0..) |*v, i| v.* = @as(i8, @intCast(@as(i32, @intCast((i * 13 + 7) % 181)) - 90));
        for (try s_k.asSliceMut(f32), 0..) |*v, i| v.* = 0.005 + @as(f32, @floatFromInt(i % 5)) * 0.001;
        for (try w_v.asSliceMut(i8), 0..) |*v, i| v.* = @as(i8, @intCast(@as(i32, @intCast((i * 17 + 1) % 181)) - 90));
        for (try s_v.asSliceMut(f32), 0..) |*v, i| v.* = 0.003 + @as(f32, @floatFromInt(i % 9)) * 0.001;
        for (try w_up.asSliceMut(i8), 0..) |*v, i| v.* = @as(i8, @intCast(@as(i32, @intCast((i * 19 + 5) % 181)) - 90));
        for (try s_up.asSliceMut(f32), 0..) |*v, i| v.* = 0.004 + @as(f32, @floatFromInt(i % 6)) * 0.001;

        var o_lin32 = try device.allocShared(m_batch * n_q * @sizeOf(f32));
        defer o_lin32.deinit();
        var o_q32 = try device.allocShared(m_batch * n_q * @sizeOf(f32));
        defer o_q32.deinit();
        var o_k32 = try device.allocShared(m_batch * n_kv * @sizeOf(f32));
        defer o_k32.deinit();
        var o_v32 = try device.allocShared(m_batch * n_kv * @sizeOf(f32));
        defer o_v32.deinit();
        var o_sw16 = try device.allocShared(15 * n_q * @sizeOf(u16));
        defer o_sw16.deinit();
        var o_sw32 = try device.allocShared(m_batch * n_q * @sizeOf(u16));
        defer o_sw32.deinit();

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            try df_k.encodeNaxM32(&enc, metal.BufferSlice.whole(&xf16), metal.BufferSlice.whole(&w_q), metal.BufferSlice.whole(&s_q), metal.BufferSlice.whole(&o_lin32), m_batch, n_q, k_dim);
            try df_k.encodeNaxQkvM32(&enc, metal.BufferSlice.whole(&xf16), metal.BufferSlice.whole(&w_q), metal.BufferSlice.whole(&s_q), metal.BufferSlice.whole(&w_k), metal.BufferSlice.whole(&s_k), metal.BufferSlice.whole(&w_v), metal.BufferSlice.whole(&s_v), metal.BufferSlice.whole(&o_q32), metal.BufferSlice.whole(&o_k32), metal.BufferSlice.whole(&o_v32), m_batch, n_q, n_kv, k_dim);
            try df_k.encodeNaxSwigluM16F16(&enc, metal.BufferSlice.whole(&xf16), metal.BufferSlice.whole(&w_q), metal.BufferSlice.whole(&s_q), metal.BufferSlice.whole(&w_up), metal.BufferSlice.whole(&s_up), metal.BufferSlice.whole(&o_sw16), 15, n_q, k_dim);
            try df_k.encodeNaxSwigluM32F16(&enc, metal.BufferSlice.whole(&xf16), metal.BufferSlice.whole(&w_q), metal.BufferSlice.whole(&s_q), metal.BufferSlice.whole(&w_up), metal.BufferSlice.whole(&s_up), metal.BufferSlice.whole(&o_sw32), m_batch, n_q, k_dim);
            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_nax32_swiglu_parity");
        }
        try testing.expect(maxAbsDiff(try o_lin32.asSliceConst(f32), try o_q32.asSliceConst(f32)) <= 1e-4);

        // Verify SwiGLU 16x32_sg8 (rows 0..15) matches SwiGLU 32x32_sg4_k128 (rows 0..15) AND CPU reference
        const sw16_u16 = try o_sw16.asSliceConst(u16);
        const sw32_u16 = try o_sw32.asSliceConst(u16);
        const wq_s = try w_q.asSliceConst(i8);
        const sq_s = try s_q.asSliceConst(f32);
        const wu_s = try w_up.asSliceConst(i8);
        const su_s = try s_up.asSliceConst(f32);
        var sw_err: f32 = 0.0;
        for (0..15) |mi| {
            for (0..n_q) |ni| {
                var gd: f64 = 0.0;
                var ud: f64 = 0.0;
                for (0..k_dim) |ki| {
                    const xv: f64 = @floatCast(@as(f16, @bitCast(xf_s[mi * k_dim + ki])));
                    gd += xv * @as(f64, @floatFromInt(wq_s[ni * k_dim + ki]));
                    ud += xv * @as(f64, @floatFromInt(wu_s[ni * k_dim + ki]));
                }
                const g = gd * sq_s[ni];
                const u = ud * su_s[ni];
                const ref: f32 = @floatCast((g / (1.0 + @exp(-g))) * u);
                const g16: f32 = @floatCast(@as(f16, @bitCast(sw16_u16[mi * n_q + ni])));
                const g32: f32 = @floatCast(@as(f16, @bitCast(sw32_u16[mi * n_q + ni])));
                sw_err = @max(sw_err, @max(@abs(g16 - ref), @abs(g32 - ref)));
            }
        }
        try testing.expect(sw_err <= 2e-2);
    }

    // 5. Single-CB `ingestAndDraftBatchStep` + `advanceBatchSlotContextLen` parity vs separate
    //    `ingestBatchTargetContextGpu` + `draftBatchStep` across B=3 slots (`total_b = 24 > 16`,
    //    exercising 32x32 NAX, qkv_32x32, swiglu_32x32, concurrent multi-slot Split-KV NAX SDPA!)
    {
        const cfg = dflash2.DFlash2Config{
            .vocab_size = 256,
            .hidden_size = 256,
            .intermediate_size = 512,
            .num_hidden_layers = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 128,
            .sliding_window = 256,
            .num_target_layers = 8,
            .block_size = 8,
            .conv_group_size = 16,
            .conv_kernel_size = 2,
            .mask_token_id = 255,
            .selector_rank = 32,
            .selector_top_k = 8,
            .num_target_taps = 2,
            .target_layer_ids = .{ 1, 5, 0, 0, 0, 0, 0, 0 },
        };
        var host_w = try dflash2.DFlash2HostWeights.initSynthetic(allocator, cfg, 0xBEEF_5678);
        defer host_w.deinit();
        var metal_w = try dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &host_w, .i8, .private);
        defer metal_w.deinit();

        // Shared target embed + HINT8-PC lm_head
        var rng = generation.SplitMix64.init(0x9988_7766);
        const emb_host = try allocator.alloc(f32, cfg.vocab_size * cfg.hidden_size);
        defer allocator.free(emb_host);
        for (emb_host) |*v| v.* = (@as(f32, @floatFromInt(rng.nextU64() & 0xFFFF)) / 32768.0 - 1.0) * 0.2;
        var emb_buf = try qwen38.gdn_metal.uploadF32Buffer(&device, emb_host, .private);
        defer emb_buf.deinit();
        var lm_w = try qwen38.gdn_metal.MetalLinearWeight.upload(allocator, &device, emb_host, cfg.vocab_size, cfg.hidden_size, .i8, .private);
        defer lm_w.deinit();
        const shared_ref = dflash2.TargetSharedRef{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&emb_buf) },
            .lm_head = &lm_w,
        };

        var sess_sep = try dflash2.DFlash2MetalSession.init(allocator, &device, &photon_k, &q38_k, &int8_k, &df_k, &metal_w, .{
            .max_ctx_chunk = 256,
            .allocate_logits_buffer = true,
            .kv_f16 = true,
        });
        defer sess_sep.deinit();

        var sess_fused = try dflash2.DFlash2MetalSession.init(allocator, &device, &photon_k, &q38_k, &int8_k, &df_k, &metal_w, .{
            .max_ctx_chunk = 256,
            .allocate_logits_buffer = true,
            .kv_f16 = true,
        });
        defer sess_fused.deinit();

        // Test `advanceBatchSlotContextLen`
        try sess_sep.advanceBatchSlotContextLen(0, 12);
        try sess_fused.advanceBatchSlotContextLen(0, 12);
        try testing.expectEqual(@as(usize, 12), sess_sep.batchSlotCtxLen(0));
        try testing.expectEqual(@as(usize, 12), sess_fused.batchSlotCtxLen(0));

        // Seed initial long context (> 130 tokens on slot 0 to force Split-KV NAX SWA SDPA!)
        const seed_rows: usize = 160;
        var tap_buf = try device.allocShared(seed_rows * cfg.fcInDim() * @sizeOf(f32));
        defer tap_buf.deinit();
        for (try tap_buf.asSliceMut(f32), 0..) |*v, i| {
            v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 19 + 5) % 43)) - 21)) * 0.04;
        }
        const slots = [_]usize{ 0, 1, 2 };
        const init_offs = [_]usize{ 0, 10, 20 };
        const init_cnts = [_]usize{ 140, 25, 4 };
        try sess_sep.ingestBatchTargetContextGpu(&slots, &tap_buf, &init_offs, &init_cnts);
        // Empty draft_slots path in ingestAndDraftBatchStep should behave identically to ingestBatchTargetContextGpu
        var empty_res: [0]dflash2.DFlash2DraftResult = .{};
        try sess_fused.ingestAndDraftBatchStep(&slots, &tap_buf, &init_offs, &init_cnts, &.{}, &.{}, 7, shared_ref, &.{}, &.{}, &empty_res);

        // Now run a follow-up step: separate ingest+draft vs fused single-CB ingestAndDraftBatchStep!
        const step_offs = [_]usize{ 5, 15, 25 };
        const step_cnts = [_]usize{ 3, 1, 6 };
        const anchors = [_]u32{ 11, 42, 107 };
        const samps = [_]?generation.SamplingConfig{ null, null, null };
        const rngs = [_]?*generation.SplitMix64{ null, null, null };

        var res_sep: [3]dflash2.DFlash2DraftResult = undefined;
        try sess_sep.ingestBatchTargetContextGpu(&slots, &tap_buf, &step_offs, &step_cnts);
        try sess_sep.draftBatchStep(&slots, &anchors, 7, shared_ref, &samps, &rngs, &res_sep);

        var res_fused: [3]dflash2.DFlash2DraftResult = undefined;
        try sess_fused.ingestAndDraftBatchStep(&slots, &tap_buf, &step_offs, &step_cnts, &slots, &anchors, 7, shared_ref, &samps, &rngs, &res_fused);

        for (0..3) |bi| {
            try testing.expectEqual(sess_sep.batchSlotCtxLen(slots[bi]), sess_fused.batchSlotCtxLen(slots[bi]));
            try testing.expectEqual(res_sep[bi].len, res_fused[bi].len);
            try testing.expectEqualSlices(u32, res_sep[bi].slice(), res_fused[bi].slice());
            try testing.expect(maxAbsDiff(res_sep[bi].slotProbs(), res_fused[bi].slotProbs()) <= 1e-5);
        }

        // Empty ing_slots path should match draftBatchStep exactly
        var res_draft_only: [3]dflash2.DFlash2DraftResult = undefined;
        try sess_fused.ingestAndDraftBatchStep(&.{}, &tap_buf, &.{}, &.{}, &slots, &anchors, 7, shared_ref, &samps, &rngs, &res_draft_only);
        for (0..3) |bi| {
            try testing.expectEqualSlices(u32, res_sep[bi].slice(), res_draft_only[bi].slice());
        }
    }

    try testing.expectEqual(base_buffers, device.accounting.live_buffer_count);
    try testing.expectEqual(base_alloc, device.accounting.totalAllocatedBytes());
}
