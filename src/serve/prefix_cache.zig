const std = @import("std");
const metal = @import("../metal/mod.zig");

pub const PrefixCacheConfig = struct {
    /// Maximum cached coarse prefix snapshots held simultaneously.
    max_entries: usize = 16,
    /// Hard upper bound on total GPU bytes retained across all cached snapshots.
    max_gpu_bytes: u64 = 512 * 1024 * 1024,
};

pub const PrefixCacheStats = struct {
    entries: usize = 0,
    gpu_bytes: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    cached_prompt_tokens: u64 = 0,
};

pub const PrefixMatch = struct {
    snapshot: *const metal.MetalPrefixSnapshot,
    matched_tokens: usize,
};

const CacheEntry = struct {
    snapshot: metal.MetalPrefixSnapshot,
    last_used_tick: u64,
};

/// Bounded LRU cache of aligned `B = C_1 * ... * C_L`-token coarse prefix GPU snapshots
/// (`enc_kv[0..L-1]`, `enc_out[0..L-1]`, and optional `indexer_k`), enabling multi-turn
/// conversations and tool loops to skip re-encoding shared conversation history with
/// exact numerical equivalence (`<= 1e-4` FP32 parity vs uncached prefill).
pub const CoarsePrefixCache = struct {
    allocator: std.mem.Allocator,
    config: PrefixCacheConfig,
    entries: std.ArrayList(CacheEntry) = .empty,
    total_gpu_bytes: u64 = 0,
    tick_counter: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    cached_prompt_tokens: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, config: PrefixCacheConfig) CoarsePrefixCache {
        return .{
            .allocator = allocator,
            .config = config,
        };
    }

    pub fn deinit(self: *CoarsePrefixCache) void {
        self.clear();
        self.entries.deinit(self.allocator);
    }

    pub fn clear(self: *CoarsePrefixCache) void {
        for (self.entries.items) |*entry| {
            entry.snapshot.deinit();
        }
        self.entries.clearRetainingCapacity();
        self.total_gpu_bytes = 0;
    }

    pub fn stats(self: *const CoarsePrefixCache) PrefixCacheStats {
        return .{
            .entries = self.entries.items.len,
            .gpu_bytes = self.total_gpu_bytes,
            .hits = self.hits,
            .misses = self.misses,
            .evictions = self.evictions,
            .cached_prompt_tokens = self.cached_prompt_tokens,
        };
    }

    /// Finds the cached snapshot sharing the longest `meta_stride`-aligned prefix
    /// (`>= meta_stride`) with `prompt`. Because all PHOTON encoder levels are strictly
    /// causal, any cached snapshot of length `L >= aligned` can restore the exact
    /// `[0..aligned)` prefix state cleanly.
    pub fn matchLongestAligned(
        self: *CoarsePrefixCache,
        prompt: []const u32,
        meta_stride: usize,
        kv_precision: metal.KvPrecision,
        need_indexer_k: bool,
    ) ?PrefixMatch {
        if (meta_stride == 0 or prompt.len < meta_stride or self.entries.items.len == 0) {
            self.misses += 1;
            return null;
        }

        var best_idx: ?usize = null;
        var best_aligned: usize = 0;
        var best_tick: u64 = 0;

        for (self.entries.items, 0..) |*entry, idx| {
            const snap = &entry.snapshot;
            if (snap.meta_stride != meta_stride) continue;
            if (snap.kv_precision != kv_precision) continue;
            if (need_indexer_k and snap.indexer_k_buf == null) continue;

            const lcp = commonPrefixLen(prompt, snap.prefix_tokens);
            const aligned = (lcp / meta_stride) * meta_stride;
            if (aligned < meta_stride) continue;

            if (best_idx == null or aligned > best_aligned or (aligned == best_aligned and entry.last_used_tick > best_tick)) {
                best_idx = idx;
                best_aligned = aligned;
                best_tick = entry.last_used_tick;
            }
        }

        if (best_idx) |idx| {
            self.tick_counter += 1;
            self.entries.items[idx].last_used_tick = self.tick_counter;
            self.hits += 1;
            self.cached_prompt_tokens += @intCast(best_aligned);
            return .{
                .snapshot = &self.entries.items[idx].snapshot,
                .matched_tokens = best_aligned,
            };
        }

        self.misses += 1;
        return null;
    }

    /// Inserts `snapshot` into the bounded LRU cache, taking ownership of its GPU buffers.
    /// Evicts least-recently-used entries as needed to respect `max_entries` and `max_gpu_bytes`.
    pub fn insert(self: *CoarsePrefixCache, snapshot: metal.MetalPrefixSnapshot) std.mem.Allocator.Error!void {
        var snap = snapshot;
        if (self.config.max_entries == 0 or snap.prefix_tokens.len == 0 or snap.total_gpu_bytes > self.config.max_gpu_bytes) {
            snap.deinit();
            return;
        }

        self.tick_counter += 1;
        const now_tick = self.tick_counter;

        // Deduplicate exact prefix matches or upgrade a strictly shorter prefix of this conversation
        // in-place (the longer snapshot subsumes all shorter aligned prefixes via partial restore!).
        for (self.entries.items) |*entry| {
            if (entry.snapshot.kv_precision == snap.kv_precision and
                entry.snapshot.meta_stride == snap.meta_stride)
            {
                if (std.mem.eql(u32, entry.snapshot.prefix_tokens, snap.prefix_tokens)) {
                    self.total_gpu_bytes -|= entry.snapshot.total_gpu_bytes;
                    entry.snapshot.deinit();
                    entry.snapshot = snap;
                    entry.last_used_tick = now_tick;
                    self.total_gpu_bytes += entry.snapshot.total_gpu_bytes;
                    self.enforceByteBudget();
                    return;
                }
                if (entry.snapshot.prefix_tokens.len < snap.prefix_tokens.len and
                    std.mem.eql(u32, entry.snapshot.prefix_tokens, snap.prefix_tokens[0..entry.snapshot.prefix_tokens.len]))
                {
                    self.total_gpu_bytes -|= entry.snapshot.total_gpu_bytes;
                    entry.snapshot.deinit();
                    entry.snapshot = snap;
                    entry.last_used_tick = now_tick;
                    self.total_gpu_bytes += entry.snapshot.total_gpu_bytes;
                    self.enforceByteBudget();
                    return;
                }
            }
        }

        while (self.entries.items.len >= self.config.max_entries or
            (self.entries.items.len > 0 and self.total_gpu_bytes + snap.total_gpu_bytes > self.config.max_gpu_bytes))
        {
            self.evictLruOne();
        }

        errdefer snap.deinit();
        try self.entries.append(self.allocator, .{
            .snapshot = snap,
            .last_used_tick = now_tick,
        });
        self.total_gpu_bytes += snap.total_gpu_bytes;
    }

    fn enforceByteBudget(self: *CoarsePrefixCache) void {
        while (self.entries.items.len > 1 and self.total_gpu_bytes > self.config.max_gpu_bytes) {
            self.evictLruOne();
        }
    }

    fn evictLruOne(self: *CoarsePrefixCache) void {
        if (self.entries.items.len == 0) return;
        var oldest_idx: usize = 0;
        var oldest_tick: u64 = self.entries.items[0].last_used_tick;
        for (self.entries.items[1..], 1..) |entry, idx| {
            if (entry.last_used_tick < oldest_tick) {
                oldest_tick = entry.last_used_tick;
                oldest_idx = idx;
            }
        }
        var removed = self.entries.swapRemove(oldest_idx);
        self.total_gpu_bytes -|= removed.snapshot.total_gpu_bytes;
        removed.snapshot.deinit();
        self.evictions += 1;
    }
};

fn commonPrefixLen(a: []const u32, b: []const u32) usize {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i < n and a[i] == b[i]) : (i += 1) {}
    return i;
}
