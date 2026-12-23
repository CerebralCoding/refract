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

const HASH_BLOCK_TOKENS: usize = 64;
const STACK_HASH_BLOCKS: usize = 512; // 32,768 tokens without heap allocation

const CacheEntry = struct {
    id: u64,
    snapshot: metal.MetalPrefixSnapshot,
    first_stride_hash: u64 = 0,
    block_hashes: []u64 = &.{},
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
            if (entry.block_hashes.len > 0) self.allocator.free(entry.block_hashes);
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

        const prompt_first_hash = hashTokenSlice(prompt[0..meta_stride]);
        const prompt_blocks = prompt.len / HASH_BLOCK_TOKENS;

        // Lazily compute cumulative rolling Wyhash per 64-token block for `prompt` so matching
        // across many cached 10K-16K prefixes runs in O(log(N/64)) per entry instead of rescanning.
        var stack_hashes: [STACK_HASH_BLOCKS]u64 = undefined;
        var heap_hashes: []u64 = &.{};
        defer if (heap_hashes.len > 0) self.allocator.free(heap_hashes);
        const prompt_hash_buf: []u64 = if (prompt_blocks <= STACK_HASH_BLOCKS)
            stack_hashes[0..prompt_blocks]
        else
            self.allocator.alloc(u64, prompt_blocks) catch &.{};
        if (prompt_blocks > STACK_HASH_BLOCKS and prompt_hash_buf.len == prompt_blocks) {
            heap_hashes = prompt_hash_buf;
        }
        var hashed_blocks: usize = 0;
        var running_hash: u64 = 0x9e3779b97f4a7c15;

        var best_idx: ?usize = null;
        var best_aligned: usize = 0;
        var best_tick: u64 = 0;

        for (self.entries.items, 0..) |entry, idx| {
            const snap = &entry.snapshot;
            if (snap.meta_stride != meta_stride) continue;
            if (snap.kv_precision != kv_precision) continue;
            if (need_indexer_k and snap.indexer_k_buf == null) continue;
            if (snap.prefix_tokens.len < meta_stride) continue;
            if (entry.first_stride_hash != prompt_first_hash) continue;

            // Prune entries that cannot beat (or tie-break ahead of) the current best match.
            if (best_idx != null) {
                if (snap.prefix_tokens.len < best_aligned) continue;
                if (snap.prefix_tokens.len == best_aligned and entry.last_used_tick <= best_tick) continue;
                if (snap.prefix_tokens[best_aligned - 1] != prompt[best_aligned - 1]) continue;
            }

            var lcp: usize = 0;
            const common_blocks = @min(prompt_hash_buf.len, entry.block_hashes.len);
            if (common_blocks > 0) {
                // O(1) prefix-hash prune at `best_aligned` before binary searching.
                if (best_idx != null and best_aligned >= HASH_BLOCK_TOKENS) {
                    const req_blk = (best_aligned / HASH_BLOCK_TOKENS) - 1;
                    if (req_blk < common_blocks) {
                        ensurePromptBlockHashes(prompt, prompt_hash_buf, &hashed_blocks, &running_hash, req_blk + 1);
                        if (entry.block_hashes[req_blk] != prompt_hash_buf[req_blk]) continue;
                    }
                }
                ensurePromptBlockHashes(prompt, prompt_hash_buf, &hashed_blocks, &running_hash, common_blocks);
                // Binary search for the longest matching 64-token prefix block.
                var lo: usize = 0;
                var hi: usize = common_blocks;
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if (entry.block_hashes[mid] == prompt_hash_buf[mid]) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                const blk_off = lo * HASH_BLOCK_TOKENS;
                const tail_lcp = commonPrefixLen(prompt[blk_off..], snap.prefix_tokens[blk_off..]);
                lcp = blk_off + tail_lcp;
            } else {
                lcp = commonPrefixLen(prompt, snap.prefix_tokens);
            }

            const aligned = (lcp / meta_stride) * meta_stride;
            if (aligned < meta_stride) continue;

            if (best_idx == null or aligned > best_aligned or (aligned == best_aligned and entry.last_used_tick > best_tick)) {
                // Verify exact token equality on the new winning candidate to guarantee 0% collision error.
                const exact_lcp = if (common_blocks > 0) commonPrefixLen(prompt, snap.prefix_tokens) else lcp;
                const exact_aligned = (exact_lcp / meta_stride) * meta_stride;
                if (exact_aligned < meta_stride) continue;
                if (best_idx == null or exact_aligned > best_aligned or (exact_aligned == best_aligned and entry.last_used_tick > best_tick)) {
                    best_idx = idx;
                    best_aligned = exact_aligned;
                    best_tick = entry.last_used_tick;
                }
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
        const first_len = @min(snap.prefix_tokens.len, snap.meta_stride);
        const new_first_hash = hashTokenSlice(snap.prefix_tokens[0..first_len]);

        // Deduplicate exact prefix matches or upgrade a strictly shorter unpinned prefix in-place.
        for (self.entries.items) |entry| {
            if (entry.pin_count > 0) continue;
            if (entry.snapshot.kv_precision == snap.kv_precision and
                entry.snapshot.meta_stride == snap.meta_stride and
                entry.first_stride_hash == new_first_hash)
            {
                const elen = entry.snapshot.prefix_tokens.len;
                if (elen <= snap.prefix_tokens.len and
                    std.mem.eql(u32, entry.snapshot.prefix_tokens, snap.prefix_tokens[0..elen]))
                {
                    const new_blocks = computeBlockHashes(self.allocator, snap.prefix_tokens) catch |err| {
                        snap.deinit();
                        return err;
                    };
                    self.total_gpu_bytes -|= entry.snapshot.total_gpu_bytes;
                    entry.snapshot.deinit();
                    if (entry.block_hashes.len > 0) self.allocator.free(entry.block_hashes);
                    entry.snapshot = snap;
                    entry.first_stride_hash = new_first_hash;
                    entry.block_hashes = new_blocks;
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
        const block_hashes = try computeBlockHashes(self.allocator, snap.prefix_tokens);
        errdefer if (block_hashes.len > 0) self.allocator.free(block_hashes);
        const entry_ptr = try self.allocator.create(CacheEntry);
        errdefer self.allocator.destroy(entry_ptr);
        const entry_id = self.next_entry_id;
        self.next_entry_id += 1;
        entry_ptr.* = .{
            .id = entry_id,
            .snapshot = snap,
            .first_stride_hash = new_first_hash,
            .block_hashes = block_hashes,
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
        if (removed.block_hashes.len > 0) self.allocator.free(removed.block_hashes);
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

inline fn hashTokenSlice(tokens: []const u32) u64 {
    return std.hash.Wyhash.hash(0x9e3779b97f4a7c15, std.mem.sliceAsBytes(tokens));
}

inline fn stepRollingBlockHash(prev_hash: u64, block_tokens: []const u32) u64 {
    return std.hash.Wyhash.hash(prev_hash, std.mem.sliceAsBytes(block_tokens));
}

fn computeBlockHashes(allocator: std.mem.Allocator, tokens: []const u32) std.mem.Allocator.Error![]u64 {
    const num_blocks = tokens.len / HASH_BLOCK_TOKENS;
    if (num_blocks == 0) return &.{};
    const out = try allocator.alloc(u64, num_blocks);
    var h: u64 = 0x9e3779b97f4a7c15;
    for (0..num_blocks) |bi| {
        const start = bi * HASH_BLOCK_TOKENS;
        h = stepRollingBlockHash(h, tokens[start .. start + HASH_BLOCK_TOKENS]);
        out[bi] = h;
    }
    return out;
}

fn ensurePromptBlockHashes(
    prompt: []const u32,
    out: []u64,
    hashed_blocks: *usize,
    running_hash: *u64,
    needed_blocks: usize,
) void {
    const target = @min(needed_blocks, out.len);
    var bi = hashed_blocks.*;
    var h = running_hash.*;
    while (bi < target) : (bi += 1) {
        const start = bi * HASH_BLOCK_TOKENS;
        h = stepRollingBlockHash(h, prompt[start .. start + HASH_BLOCK_TOKENS]);
        out[bi] = h;
    }
    hashed_blocks.* = bi;
    running_hash.* = h;
}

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
