const std = @import("std");

pub const Span = struct {
    start: usize,
    end: usize,

    pub fn len(self: Span) usize {
        return self.end - self.start;
    }
};

pub const Policy = enum { off, lexical, random, last };
pub const Candidate = struct {
    span: Span = .{ .start = 0, .end = 0 },
    score: f64 = 0,

    fn before(_: void, a: Candidate, b: Candidate) bool {
        return if (a.score == b.score) a.span.start < b.span.start else a.score > b.score;
    }
};

pub const Selection = struct {
    candidates: [4]Candidate = @splat(.{}),
    candidate_count: usize = 0,
    eligible: usize = 0,
    selected: [4]Span = @splat(.{ .start = 0, .end = 0 }),
    count: usize = 0,
    tokens: usize = 0,
    clipped: usize = 0,
    edge_clipped: usize = 0,
    scratch_bytes: usize = 0,

    pub fn spans(self: *const Selection) []const Span {
        return self.selected[0..self.count];
    }

    fn rank(self: *Selection, item: Candidate, k: usize) void {
        if (item.score <= 1.5) return;
        self.eligible += 1;
        if (self.candidate_count < k) {
            self.candidate_count += 1;
        } else if (!Candidate.before({}, item, self.candidates[k - 1])) return;
        self.candidates[self.candidate_count - 1] = item;
        std.mem.sort(Candidate, self.candidates[0..self.candidate_count], {}, Candidate.before);
    }

    fn append(self: *Selection, span: Span) void {
        const last = if (self.count == 0) null else &self.selected[self.count - 1];
        const start = if (last) |prev| @max(span.start, prev.end) else span.start;
        if (start >= span.end) return;
        const extra = @min(span.end - start, 320 - self.tokens);
        self.clipped += span.end - start - extra;
        if (extra == 0) return;
        if (last != null and last.?.end == start) {
            last.?.end += extra;
        } else {
            self.selected[self.count] = .{ .start = start, .end = start + extra };
            self.count += 1;
        }
        self.tokens += extra;
    }

    fn control(self: *Selection, middle: Span, policy: Policy, seed: u64) void {
        if (self.tokens == 0 or policy == .lexical) return;
        const layout = self.*;
        self.count = 0;
        self.tokens = 0;
        @memset(&self.selected, .{ .start = 0, .end = 0 });
        if (policy == .last) {
            self.append(.{ .start = middle.end - layout.tokens, .end = middle.end });
            return;
        }

        // Sorted cuts partition the slack while keeping random supports disjoint.
        var prng = std.Random.DefaultPrng.init(seed);
        var cuts: [4]usize = undefined;
        for (cuts[0..layout.count]) |*cut| cut.* = prng.random().uintLessThan(usize, middle.len() - layout.tokens + 1);
        std.mem.sort(usize, cuts[0..layout.count], {}, std.sort.asc(usize));
        for (layout.spans(), 0..) |span, i| {
            const start = middle.start + cuts[i] + self.tokens;
            self.append(.{ .start = start, .end = start + span.len() });
        }
    }
};

const Terms = struct {
    ids: [160]u32 = undefined,
    n: usize = 0,
    pairs: [159]u16 = undefined,
    np: usize = 0,

    fn add(self: *Terms, id: u32) u8 {
        if (std.mem.indexOfScalar(u32, self.ids[0..self.n], id)) |i| return @intCast(i);
        self.ids[self.n] = id;
        self.n += 1;
        return @intCast(self.n - 1);
    }

    fn pair(a: u8, b: u8) u16 {
        return (@as(u16, a) << 8) | b;
    }

    fn query(tail: []const u32, tokenizer: anytype) Terms {
        var terms: Terms = .{};
        var previous: ?u8 = null;
        for (tail[tail.len -| 160..]) |id| {
            if (tokenizer.isSpecialId(id)) {
                previous = null;
                continue;
            }
            const i = terms.add(id);
            if (previous) |p| {
                const key = pair(p, i);
                if (std.mem.indexOfScalar(u16, terms.pairs[0..terms.np], key) == null) {
                    terms.pairs[terms.np] = key;
                    terms.np += 1;
                }
            }
            previous = i;
        }
        return terms;
    }

    const Hits = struct {
        unigrams: u160 = 0,
        bigrams: u160 = 0,
    };

    fn match(self: *const Terms, tile: []const u32, df: []usize) Hits {
        var hits = Hits{};
        var previous: ?u8 = null;
        for (tile) |id| {
            // Special IDs never enter the query dictionary. A nonmatch also breaks adjacency.
            const i: u8 = @intCast(std.mem.indexOfScalar(u32, self.ids[0..self.n], id) orelse {
                previous = null;
                continue;
            });
            const bit = @as(u160, 1) << i;
            if (hits.unigrams & bit == 0) df[i] += 1;
            hits.unigrams |= bit;
            if (previous) |p| {
                if (std.mem.indexOfScalar(u16, self.pairs[0..self.np], pair(p, i))) |b| {
                    hits.bigrams |= @as(u160, 1) << @intCast(b);
                }
            }
            previous = i;
        }
        return hits;
    }

    fn score(self: *const Terms, hits: Hits, idf: []const f64) f64 {
        var value: f64 = 0;
        for (idf, 0..) |weight, i| {
            if ((hits.unigrams >> @intCast(i)) & 1 != 0) value += weight;
        }
        for (self.pairs[0..self.np], 0..) |key, b| {
            if ((hits.bigrams >> @intCast(b)) & 1 != 0) value += 2 * (idf[key >> 8] + idf[key & 255]);
        }
        return value;
    }
};

pub fn select(allocator: std.mem.Allocator, prompt: []const u32, middle: Span, tokenizer: anytype, policy: Policy, k: usize, seed: u64) !Selection {
    if (middle.start > middle.end or middle.end > prompt.len) return error.InvalidMiddle;
    if (k != 0 and k != 1 and k != 4) return error.InvalidSpanCount;
    if ((policy == .off) != (k == 0)) return error.InvalidPolicy;
    var out: Selection = .{};
    if (k == 0 or middle.len() == 0) return out;
    const terms = Terms.query(prompt[middle.end..], tokenizer);
    if (terms.n == 0) return out;
    const tiles = try allocator.alloc(Terms.Hits, (middle.len() + 63) / 64);
    defer allocator.free(tiles);
    out.scratch_bytes = tiles.len * @sizeOf(Terms.Hits);
    var df: [160]usize = @splat(0);
    for (tiles, 0..) |*hits, i| {
        const start = middle.start + i * 64;
        hits.* = terms.match(prompt[start..@min(start + 64, middle.end)], &df);
    }
    var idf: [160]f64 = undefined;
    for (0..terms.n) |i| {
        idf[i] = if (df[i] == 0 or df[i] == tiles.len) 0 else @log(@as(f64, @floatFromInt(tiles.len + 1)) / @as(f64, @floatFromInt(df[i] + 1)));
    }
    for (tiles, 0..) |hits, i| {
        const start = middle.start + i * 64;
        out.rank(.{ .span = .{ .start = start, .end = @min(middle.end, start + 64) }, .score = terms.score(hits, idf[0..terms.n]) }, k);
    }

    var expanded: [4]Span = undefined;
    for (out.candidates[0..out.candidate_count], 0..) |item, i| {
        expanded[i] = .{ .start = @max(middle.start, item.span.start -| 16), .end = @min(middle.end, item.span.end + 16) };
        out.edge_clipped += item.span.len() + 32 - expanded[i].len();
    }
    std.mem.sort(Span, expanded[0..out.candidate_count], {}, struct {
        fn earlier(_: void, a: Span, b: Span) bool {
            return a.start < b.start;
        }
    }.earlier);
    for (expanded[0..out.candidate_count]) |span| out.append(span);
    out.control(middle, policy, seed);
    return out;
}

const Fixture = struct {
    pub fn isSpecialId(_: Fixture, id: u32) bool {
        return id == 99;
    }
};

test "P8-B2 per-span IDF counts and special-ID barriers" {
    const t = std.testing;
    const middle = Span{ .start = 0, .end = 256 };
    var ids: [260]u32 = @splat(0);
    @memcpy(ids[0..4], &[_]u32{ 1, 2, 1, 2 });
    ids[64] = 2;
    @memcpy(ids[256..], &[_]u32{ 1, 2, 1, 2 });
    const first = try select(t.allocator, &ids, middle, Fixture{}, .lexical, 4, 17);
    try t.expectEqual(@as(usize, 1), first.eligible);
    try t.expectEqual(@as(usize, 80), first.tokens);
    const idf = @log(5.0 / 2.0) + @log(5.0 / 3.0);
    // Both ordered pairs (1,2) and (2,1) match.
    try t.expectApproxEqAbs(5 * idf, first.candidates[0].score, 1e-10);
    ids[258] = 99;
    const short = try select(t.allocator, &ids, middle, Fixture{}, .lexical, 1, 17);
    try t.expectApproxEqAbs(3 * idf, short.candidates[0].score, 1e-10);
    ids[257] = 99;
    const split = try select(t.allocator, &ids, middle, Fixture{}, .lexical, 1, 17);
    try t.expectEqual(0, split.count);
    ids[257] = 2;
    @memset(ids[0..64], 0);
    ids[63] = 1;
    const cross = try select(t.allocator, &ids, middle, Fixture{}, .lexical, 1, 17);
    try t.expectEqual(0, cross.count);
    const empty = try select(t.allocator, ids[0..256], middle, Fixture{}, .lexical, 4, 17);
    try t.expectEqual(0, empty.count);
    try t.expectError(error.InvalidMiddle, select(t.allocator, ids[0..64], middle, Fixture{}, .lexical, 1, 17));
}

test "P8-B2 chronological clipping, conflicts, deterministic ties and cost controls" {
    const t = std.testing;
    const middle = Span{ .start = 16, .end = 16 + 64 * 32 + 2 };
    var ids: [middle.end + 2]u32 = @splat(0);
    for ([_]usize{ 1, 3, 5, 7, 9, 32 }) |i| {
        @memcpy(ids[16 + i * 64 ..][0..2], &[_]u32{ 1, 2 });
    }
    @memcpy(ids[middle.end..], &[_]u32{ 1, 2 });
    const lex = try select(t.allocator, &ids, middle, Fixture{}, .lexical, 4, 0);
    try t.expectEqual(6, lex.eligible);
    try t.expectEqual(320, lex.tokens);
    try t.expectEqual(64, lex.clipped);
    try t.expectEqual(64, lex.spans()[0].start);
    try t.expectEqual(16 + 7 * 64, lex.candidates[3].span.start);
    for ([_]Policy{ .last, .random }) |p| {
        const ctrl = try select(t.allocator, &ids, middle, Fixture{}, p, 4, 98);
        const repeat = try select(t.allocator, &ids, middle, Fixture{}, p, 4, 98);
        try t.expectEqual(lex.tokens, ctrl.tokens);
        try t.expectEqualDeep(ctrl, repeat);
        var cursor = middle.start;
        for (ctrl.spans()) |s| {
            try t.expect(s.start >= cursor and s.end <= middle.end);
            cursor = s.end;
        }
        if (p == .last) try t.expectEqual(middle.end, cursor);
    }
    const off = try select(t.allocator, &ids, middle, Fixture{}, .off, 0, 0);
    try t.expectEqual(0, off.tokens);
    @memcpy(ids[16 + 2 * 64 ..][0..2], &[_]u32{ 1, 2 });
    const merged = try select(t.allocator, &ids, middle, Fixture{}, .lexical, 4, 0);
    try t.expectEqual(2, merged.count);
    try t.expectEqual(224, merged.spans()[0].len());
}
