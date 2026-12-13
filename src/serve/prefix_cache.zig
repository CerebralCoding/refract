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
    entry_id: u64,
    snapshot: *const metal.MetalPrefixSnapshot,
    matched_tokens: usize,
};

const CacheEntry = struct {
    id: u64,
    snapshot: metal.MetalPrefixSnapshot,
    last_used_tick: u64,
    pin_count: u32 = 0,
};

/// Bounded LRU cache of aligned `B = C_1 * ... * C_L`-token coarse prefix GPU snapshots
/// (`enc_kv[0..L-1]`, `enc_out[0..L-1]`, and optional `indexer_k`), enabling multi-turn
/// conversations and tool loops to skip re-encoding shared conversation history with
/// exact numerical equivalence (`<= 1e-4` FP32 parity vs uncached prefill).
pub const CoarsePrefixCache = struct {
    allocator: std.mem.Allocator,
    config: PrefixCacheConfig,
    entries: std.ArrayList(*CacheEntry) = .empty,
    next_entry_id: u64 = 1,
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
        for (self.entries.items) |entry| {
            entry.snapshot.deinit();
            self.allocator.destroy(entry);
        }
        self.entries.clearRetainingCapacity();
        self.total_gpu_bytes = 0;
    }

    pub fn pin(self: *CoarsePrefixCache, entry_id: u64) void {
        for (self.entries.items) |entry| {
            if (entry.id == entry_id) {
                entry.pin_count +|= 1;
                return;
            }
        }
    }

    pub fn unpin(self: *CoarsePrefixCache, entry_id: u64) void {
        for (self.entries.items) |entry| {
            if (entry.id == entry_id) {
                entry.pin_count -|= 1;
                return;
            }
        }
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

        for (self.entries.items, 0..) |entry, idx| {
            const snap = &entry.snapshot;
            if (snap.meta_stride != meta_stride) continue;
            if (snap.kv_precision != kv_precision) continue;
            if (need_indexer_k and snap.indexer_k_buf == null) continue;
            if (snap.prefix_tokens.len < meta_stride) continue;

            // Prune entries that cannot beat (or tie-break ahead of) the current best match.
            if (best_idx != null) {
                if (snap.prefix_tokens.len < best_aligned) continue;
                if (snap.prefix_tokens.len == best_aligned and entry.last_used_tick <= best_tick) continue;
                if (snap.prefix_tokens[best_aligned - 1] != prompt[best_aligned - 1]) continue;
            }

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
            const hit_entry = self.entries.items[idx];
            hit_entry.last_used_tick = self.tick_counter;
            self.hits += 1;
            self.cached_prompt_tokens += @intCast(best_aligned);
            return .{
                .entry_id = hit_entry.id,
                .snapshot = &hit_entry.snapshot,
                .matched_tokens = best_aligned,
            };
        }

        self.misses += 1;
        return null;
    }

    /// Inserts `snapshot` into the bounded LRU cache, taking ownership of its GPU buffers.
    /// Evicts least-recently-used unpinned entries as needed to respect `max_entries` and `max_gpu_bytes`.
    pub fn insert(self: *CoarsePrefixCache, snapshot: metal.MetalPrefixSnapshot) std.mem.Allocator.Error!void {
        var snap = snapshot;
        if (self.config.max_entries == 0 or snap.prefix_tokens.len == 0 or snap.total_gpu_bytes > self.config.max_gpu_bytes) {
            snap.deinit();
            return;
        }

        self.tick_counter += 1;
        const now_tick = self.tick_counter;

        // Deduplicate exact prefix matches or upgrade a strictly shorter unpinned prefix in-place.
        for (self.entries.items) |entry| {
            if (entry.pin_count > 0) continue;
            if (entry.snapshot.kv_precision == snap.kv_precision and
                entry.snapshot.meta_stride == snap.meta_stride)
            {
                const elen = entry.snapshot.prefix_tokens.len;
                if (elen <= snap.prefix_tokens.len and
                    std.mem.eql(u32, entry.snapshot.prefix_tokens, snap.prefix_tokens[0..elen]))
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
            if (!self.evictOldestExceptSlice(&.{})) break;
        }
        if (self.entries.items.len >= self.config.max_entries or
            self.total_gpu_bytes + snap.total_gpu_bytes > self.config.max_gpu_bytes)
        {
            snap.deinit();
            return;
        }

        errdefer snap.deinit();
        const entry_ptr = try self.allocator.create(CacheEntry);
        errdefer self.allocator.destroy(entry_ptr);
        const entry_id = self.next_entry_id;
        self.next_entry_id += 1;
        entry_ptr.* = .{
            .id = entry_id,
            .snapshot = snap,
            .last_used_tick = now_tick,
            .pin_count = 0,
        };
        try self.entries.append(self.allocator, entry_ptr);
        self.total_gpu_bytes += entry_ptr.snapshot.total_gpu_bytes;
    }

    /// Dynamically evicts the least-recently-used unpinned entry whose `id != exclude_id`,
    /// immediately freeing its private GPU buffers. Returns `true` if an entry was evicted.
    pub fn evictOldestExcept(self: *CoarsePrefixCache, exclude_id: ?u64) bool {
        if (exclude_id) |eid| {
            const ids = [_]u64{eid};
            return self.evictOldestExceptSlice(&ids);
        }
        return self.evictOldestExceptSlice(&.{});
    }

    /// Dynamically evicts the least-recently-used unpinned entry whose `id` is not in `exclude_ids`,
    /// immediately freeing its private GPU buffers. Returns `true` if an entry was evicted.
    pub fn evictOldestExceptSlice(self: *CoarsePrefixCache, exclude_ids: []const u64) bool {
        var oldest_idx: ?usize = null;
        var oldest_tick: u64 = 0;
        for (self.entries.items, 0..) |entry, idx| {
            if (entry.pin_count > 0) continue;
            if (exclude_ids.len > 0) {
                var excluded = false;
                for (exclude_ids) |eid| {
                    if (entry.id == eid) {
                        excluded = true;
                        break;
                    }
                }
                if (excluded) continue;
            }
            if (oldest_idx == null or entry.last_used_tick < oldest_tick) {
                oldest_idx = idx;
                oldest_tick = entry.last_used_tick;
            }
        }
        const idx = oldest_idx orelse return false;
        const removed = self.entries.swapRemove(idx);
        self.total_gpu_bytes -|= removed.snapshot.total_gpu_bytes;
        removed.snapshot.deinit();
        self.allocator.destroy(removed);
        self.evictions += 1;
        return true;
    }

    fn enforceByteBudget(self: *CoarsePrefixCache) void {
        while (self.entries.items.len > 1 and self.total_gpu_bytes > self.config.max_gpu_bytes) {
            if (!self.evictOldestExceptSlice(&.{})) break;
        }
    }
};

fn commonPrefixLen(a: []const u32, b: []const u32) usize {
    const n = @min(a.len, b.len);
    const Vec = @Vector(8, u32);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const va: Vec = a[i..][0..8].*;
        const vb: Vec = b[i..][0..8].*;
        if (@reduce(.Or, va != vb)) {
            while (i < n and a[i] == b[i]) : (i += 1) {}
            return i;
        }
    }
    while (i < n and a[i] == b[i]) : (i += 1) {}
    return i;
}
