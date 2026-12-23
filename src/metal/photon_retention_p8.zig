const std = @import("std");
const now = @import("profiler.zig").hostTimeNs;

pub const Policy = enum { baseline, matched, rarity, all };
pub const neighbors = 8;
pub const regions = 4;
pub const block_size = 16;
const missing = @import("photon_router_p6.zig").INVALID_CKV_SLOT;
pub const Intervention = enum { none, removed, reinstated };

/// Development-only counterfactual. Keep physical KV, slot allocation, the
/// hierarchy and SWA untouched. Only the exact router's device map changes.
pub const Visibility = struct {
    intervention: Intervention,
    boundary: usize,
    first: usize,
    end: usize,
    applied: bool = false,
    before_wyhash: u64 = 0,
    hidden_wyhash: ?u64 = null,
    after_wyhash: u64 = 0,
    elapsed_ns: u64 = 0,

    pub fn apply(self: *Visibility, dir: anytype, map: []u32, eligible: usize) error{InvalidConfig}!void {
        const t = now();
        defer self.elapsed_ns += now() -| t;
        if (self.applied or self.first >= self.end or self.end > map.len) return error.InvalidConfig;
        self.before_wyhash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(map));
        if (self.intervention != .none) {
            if (self.first < dir.pin_end or self.end > eligible or dir.eviction_count != 0 or dir.p8 != null) return error.InvalidConfig;
            for (self.first..self.end) |id| {
                const slot = dir.lookup(id).slot orelse return error.InvalidConfig;
                if (map[id] != slot) return error.InvalidConfig;
            }
            @memset(map[self.first..self.end], missing);
            self.hidden_wyhash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(map));
            if (self.intervention == .reinstated) {
                for (self.first..self.end) |id| map[id] = dir.lookup(id).slot.?;
            }
        }
        self.after_wyhash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(map));
        if ((self.intervention == .removed) == (self.before_wyhash == self.after_wyhash)) return error.InvalidConfig;
        self.applied = true;
    }

    pub fn maintain(self: *const Visibility, map: []u32) void {
        if (self.applied and self.intervention == .removed) @memset(map[self.first..self.end], missing);
    }

    pub fn active(self: *const Visibility, map: []const u32, id: usize) bool {
        _ = self;
        return id < map.len and map[id] != missing;
    }
};

pub fn directoryDigest(dir: anytype) u64 {
    var hash = std.hash.Wyhash.init(0);
    for (dir.slots) |slot| {
        // Avoid hashing struct padding or allocator-dependent hash map order.
        inline for (@typeInfo(@TypeOf(slot)).@"struct".field_names) |name| {
            hash.update(std.mem.asBytes(&@field(slot, name)));
        }
    }
    return hash.final();
}

pub const Boundary = struct {
    position: usize,
    directory_wyhash: u64,
    active_map_wyhash: u64,
};

const Moments = struct {
    n: usize = 0,
    mean: f64 = 0,
    m2: f64 = 0,

    fn priorZ(self: *Moments, x: f64) f64 {
        const delta = x - self.mean;
        const z = if (self.n < 2) 0 else delta / @sqrt(@max(1e-6, self.m2 / @as(f64, @floatFromInt(self.n))));
        self.n += 1;
        self.mean += delta / @as(f64, @floatFromInt(self.n));
        self.m2 += delta * (x - self.mean);
        return z;
    }
};

const Item = struct {
    block: usize,
    slot: u32,
    score: f64,

    fn stronger(_: void, a: Item, b: Item) bool {
        return if (a.score == b.score) a.block < b.block else a.score > b.score;
    }
};

pub const Stats = struct {
    observed: usize = 0,
    unique_terms: usize = 0,
    special_tokens: usize = 0,
    vetoes: usize = 0,
    reserved: usize = 0,
    high_water: usize = 0,
    adjacent: usize = 0,
    ranked_entries: usize = 0,
    readback_bytes: usize = 0,
    df_access_bytes: usize = 0,
    collisions: usize = 0,
    index_ns: u64 = 0,
    lookup_ns: u64 = 0,
};

/// Scores are frozen on block completion. Only live P7 salience changes afterwards.
pub const Protection = struct {
    allocator: std.mem.Allocator,
    policy: Policy,
    percent: u8,
    width: usize,
    df: []u16,
    history: []f32,
    scores: []f64,
    order: []Item,
    marked: []bool,
    moments: [3]Moments = @splat(.{}),
    stats: Stats = .{},

    pub fn init(allocator: std.mem.Allocator, policy: Policy, percent: u8, blocks: usize, max_slots: usize, vocab: usize, width: usize, tokenizer: anytype) !Protection {
        if (policy == .baseline or (policy == .matched and percent != 0) or
            (policy != .matched and percent != 5 and percent != 10) or blocks >= std.math.maxInt(u16) or
            max_slots == 0 or width == 0 or vocab == 0) return error.InvalidConfig;
        const df = try allocator.alloc(u16, vocab);
        errdefer allocator.free(df);
        const history = try allocator.alloc(f32, neighbors * width);
        errdefer allocator.free(history);
        const scores = try allocator.alloc(f64, blocks);
        errdefer allocator.free(scores);
        const order = try allocator.alloc(Item, max_slots);
        errdefer allocator.free(order);
        const marked = try allocator.alloc(bool, max_slots);
        const t0 = now();
        @memset(scores, 0);
        @memset(history, 0);
        for (df, 0..) |*entry, id| entry.* = if (tokenizer.isSpecialId(@intCast(id))) std.math.maxInt(u16) else 0;
        return .{
            .allocator = allocator,
            .policy = policy,
            .percent = percent,
            .width = width,
            .df = df,
            .history = history,
            .scores = scores,
            .order = order,
            .marked = marked,
            .stats = .{ .index_ns = now() -| t0 },
        };
    }

    pub fn deinit(self: *Protection) void {
        self.allocator.free(self.df);
        self.allocator.free(self.history);
        self.allocator.free(self.scores);
        self.allocator.free(self.order);
        self.allocator.free(self.marked);
        self.* = undefined;
    }

    pub fn bytes(self: *const Protection) usize {
        return @sizeOf(Protection) + self.df.len * @sizeOf(u16) + self.history.len * @sizeOf(f32) +
            self.scores.len * @sizeOf(f64) + self.order.len * @sizeOf(Item) + self.marked.len;
    }

    pub fn reset(self: *Protection) void {
        if (self.stats.observed == 0) return;
        @memset(self.scores, 0);
        @memset(self.history, 0);
        for (self.df) |*freq| {
            if (freq.* != std.math.maxInt(u16)) freq.* = 0;
        }
        self.moments = @splat(.{});
        self.stats = .{};
    }

    pub const Snapshot = struct {
        allocator: std.mem.Allocator,
        policy: Policy,
        percent: u8,
        df: []u16,
        scores: []f64,
        history: []f32,
        moments: [3]Moments,
        stats: Stats,

        pub fn deinit(self: *Snapshot) void {
            self.allocator.free(self.df);
            self.allocator.free(self.scores);
            self.allocator.free(self.history);
            self.* = undefined;
        }
    };

    pub fn snapshot(self: *const Protection, allocator: std.mem.Allocator) !Snapshot {
        const df = try allocator.dupe(u16, self.df);
        errdefer allocator.free(df);
        const scores = try allocator.dupe(f64, self.scores);
        errdefer allocator.free(scores);
        return .{
            .allocator = allocator,
            .policy = self.policy,
            .percent = self.percent,
            .df = df,
            .scores = scores,
            .history = try allocator.dupe(f32, self.history),
            .moments = self.moments,
            .stats = self.stats,
        };
    }

    pub fn compatible(self: *const Protection, snap: *const Snapshot) bool {
        if (snap.policy != self.policy or snap.percent != self.percent or snap.df.len != self.df.len or
            snap.scores.len != self.scores.len or snap.history.len != self.history.len or snap.stats.observed > self.scores.len) return false;
        for (snap.df, self.df) |a, b| {
            if ((a == std.math.maxInt(u16)) != (b == std.math.maxInt(u16))) return false;
        }
        return true;
    }

    pub fn restore(self: *Protection, snap: *const Snapshot) void {
        @memcpy(self.df, snap.df);
        @memcpy(self.scores, snap.scores);
        @memcpy(self.history, snap.history);
        self.moments = snap.moments;
        self.stats = snap.stats;
    }

    pub fn observe(self: *Protection, block: usize, ids: []const u32, residual: []const f32, key: []const f32) !void {
        const start = now();
        defer self.stats.index_ns += now() -| start;
        if (block != self.stats.observed or block >= self.scores.len or residual.len != self.width or key.len == 0 or ids.len != block_size) return error.ShapeMismatch;
        var seen: [block_size]u32 = undefined;
        var n: usize = 0;
        var rarity: f64 = 0;
        for (ids) |id| {
            if (id >= self.df.len) return error.InvalidConfig;
            if (std.mem.indexOfScalar(u32, seen[0..n], id) != null) continue;
            const freq = self.df[id];
            self.stats.df_access_bytes += @sizeOf(u16);
            if (freq == std.math.maxInt(u16)) {
                self.stats.special_tokens += 1;
                continue;
            }
            seen[n] = id;
            n += 1;
            rarity += @log(@as(f64, @floatFromInt(1 + block)) / @as(f64, @floatFromInt(1 + freq)));
        }
        rarity /= @floatFromInt(@max(n, 1));
        var key_norm: f64 = 0;
        var norm: f64 = 0;
        for (key) |x| key_norm += @as(f64, x) * x;
        for (residual) |x| norm += @as(f64, x) * x;
        if (!std.math.isFinite(key_norm) or !std.math.isFinite(norm)) return error.NonFiniteValue;
        const inv_norm = 1.0 / @sqrt(@max(1e-12, norm));
        var nearest: f64 = -1;
        for (0..@min(neighbors, block)) |i| {
            var dot: f64 = 0;
            for (residual, self.history[i * self.width ..][0..self.width]) |x, y| dot += @as(f64, x) * y;
            nearest = @max(nearest, dot * inv_norm);
        }
        const novelty: f64 = if (block == 0) 0 else 1 - @min(1.0, nearest);
        const z_r = self.moments[0].priorZ(rarity);
        const z_v = self.moments[1].priorZ(novelty);
        const z_k = self.moments[2].priorZ(@sqrt(key_norm));
        const score = 0.25 * (z_r + (if (self.policy == .all) z_v + z_k else 0));
        if (!std.math.isFinite(score)) return error.NonFiniteValue;
        self.scores[block] = if (n == 0) -std.math.inf(f64) else score;
        for (seen[0..n]) |id| self.df[id] += 1;
        for (residual, self.history[(block % neighbors) * self.width ..][0..self.width]) |x, *y| y.* = @floatCast(x * inv_norm);
        self.stats.observed += 1;
        self.stats.unique_terms += n;
        self.stats.df_access_bytes += n * @sizeOf(u16);
        self.stats.readback_bytes += (residual.len + key.len) * @sizeOf(f32);
    }

    fn region(self: *const Protection, block: usize) usize {
        return block * regions / self.scores.len;
    }

    /// Keep immovable sink and recent entries. The old-slot pool includes the one
    /// aging recent block P7 is about to drop. The loser lends its role to the survivor.
    pub fn chooseVictim(self: *Protection, directory: anytype, proposed: u32, step: u64) !u32 {
        if (self.percent == 0) return proposed;
        const start = now();
        defer self.stats.lookup_ns += now() -| start;
        const slots = directory.slots;
        if (slots.len > self.order.len or proposed >= slots.len) return error.InvalidConfig;
        const cap = slots.len * self.percent / 100;
        self.stats.reserved = cap;
        if (cap == 0) return proposed;
        var n: usize = 0;
        @memset(self.marked[0..slots.len], false);
        for (slots, 0..) |e, i| {
            if (e.blk_id < 0 or e.role == .pinned or (e.role == .recent and i != proposed)) continue;
            const block: usize = @intCast(e.blk_id);
            const score = if (block < self.stats.observed) self.scores[block] else -std.math.inf(f64);
            self.order[n] = .{ .block = block, .slot = @intCast(i), .score = score + directory.effectiveSalience(i, step) };
            n += 1;
        }
        self.stats.ranked_entries += n;
        std.mem.sort(Item, self.order[0..n], {}, Item.stronger);
        var quota: [regions]usize = undefined;
        for (&quota, 0..) |*q, i| q.* = cap / regions + @as(usize, @intFromBool(i < cap % regions));
        var taken: usize = 0;
        for (self.order[0..n]) |e| {
            if (taken == cap or !std.math.isFinite(e.score)) break;
            const r = self.region(e.block);
            if (self.marked[e.slot] or quota[r] == 0) continue;
            self.marked[e.slot] = true;
            quota[r] -= 1;
            taken += 1;
            if (e.block + 1 >= self.stats.observed or !std.math.isFinite(self.scores[e.block + 1])) continue;
            const next_region = self.region(e.block + 1);
            if (quota[next_region] == 0) continue;
            const next = directory.lookup(e.block + 1).slot orelse continue;
            if (self.marked[next] or (slots[next].role == .recent and next != proposed)) continue;
            self.marked[next] = true;
            quota[next_region] -= 1;
            taken += 1;
            self.stats.adjacent += 1;
        }
        self.stats.high_water = @max(self.stats.high_water, taken);
        if (!self.marked[proposed]) return proposed;
        while (n > 0) {
            n -= 1;
            const item = self.order[n];
            if (self.marked[item.slot]) continue;
            self.stats.vetoes += 1;
            return item.slot;
        }
        return error.InvalidBudgetPartition;
    }
};
