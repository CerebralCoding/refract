const std = @import("std");
const tokenizer_mod = @import("tokenizer.zig");

pub const TokenizerError = tokenizer_mod.TokenizerError;
pub const SpecialTokens = tokenizer_mod.SpecialTokens;
pub const EncodeOptions = tokenizer_mod.EncodeOptions;
pub const DecodeOptions = tokenizer_mod.DecodeOptions;
pub const PromptOrigin = tokenizer_mod.PromptOrigin;
pub const PromptSpan = tokenizer_mod.PromptSpan;

pub const BpeLoadError = error{
    InvalidJson,
    InvalidFormat,
    UnsupportedTokenizerModel,
    EmptyVocabulary,
    EmptyTokenPiece,
    DuplicateToken,
    InvalidVocabulary,
    InvalidMerge,
    InvalidAddedToken,
    InvalidSpecialTokenId,
};

/// Canonical GPT-2 / LLaMA / SmolLM2 byte-to-Unicode bijection (`bytes_to_unicode`).
/// Maps every byte 0x00..0xFF bijectively to a printable Unicode scalar value in U+0021..U+0143.
pub const BYTE_TO_CP: [256]u21 = blk: {
    @setEvalBranchQuota(10000);
    var table: [256]u21 = undefined;
    var direct: [256]bool = @splat(false);
    for ('!'..('~' + 1)) |b| direct[b] = true;
    for (0xA1..0xAD) |b| direct[b] = true;
    for (0xAE..0x100) |b| direct[b] = true;

    var extra: u21 = 0;
    for (0..256) |b| {
        if (direct[b]) {
            table[b] = @intCast(b);
        } else {
            table[b] = 256 + extra;
            extra += 1;
        }
    }
    break :blk table;
};

pub const MAX_MAPPED_CP: usize = 256 + 68;

/// Inverse of `BYTE_TO_CP`: maps any byte-level Unicode scalar value back to its original byte.
pub const CP_TO_BYTE: [MAX_MAPPED_CP]?u8 = blk: {
    @setEvalBranchQuota(10000);
    var table: [MAX_MAPPED_CP]?u8 = @splat(null);
    for (0..256) |b| {
        table[BYTE_TO_CP[b]] = @intCast(b);
    }
    break :blk table;
};

pub fn byteToUnicodeCodepoint(b: u8) u21 {
    return BYTE_TO_CP[b];
}

pub fn unicodeCodepointToByte(cp: u21) ?u8 {
    if (cp >= MAX_MAPPED_CP) return null;
    return CP_TO_BYTE[cp];
}

pub fn byteToUtf8(b: u8, buf: *[4]u8) []const u8 {
    const len = std.unicode.utf8Encode(BYTE_TO_CP[b], buf) catch unreachable;
    return buf[0..len];
}

pub const PreTokenizerConfig = struct {
    individual_digits: bool = false,
    max_digit_run: usize = 0, // 0 = unlimited (\p{N}+), e.g. 3 for LLaMA-3 (\p{N}{1,3})
    cl100k_regex: bool = false, // CL100K/tiktoken Split regex ([^\r\n\p{L}\p{N}]?...)
    include_marks: bool = false, // Unicode combining marks (\p{M}) in word/punct classes
};

const MergeTarget = struct {
    rank: u32,
    merged_id: u32,
};

const AddedToken = struct {
    id: u32,
    content: []const u8, // slice into owned `pieces[id]`
    special: bool,
};

const AddedBucket = struct {
    start: u32 = 0,
    len: u32 = 0,
};

const MAX_CACHED_WORD_BYTES: usize = 128;
const WORD_CACHE_SHARDS: usize = 64;
const WORD_CACHE_SHARD_MAX_ENTRIES: usize = 2048;
const WORD_CACHE_SHARD_MAX_KEY_BYTES: usize = 64 * 1024;
const WORD_CACHE_SHARD_MAX_TOKENS: usize = 8192;

inline fn hashWord(word: []const u8) u64 {
    const len = word.len;
    if (len <= 8) {
        var v: u64 = 0;
        if (len >= 4) {
            const lo = std.mem.readInt(u32, word[0..4], .little);
            const hi = std.mem.readInt(u32, word[len - 4 ..][0..4], .little);
            v = @as(u64, lo) | (@as(u64, hi) << 32);
        } else if (len >= 2) {
            const lo = std.mem.readInt(u16, word[0..2], .little);
            const hi: u16 = word[len - 1];
            v = @as(u64, lo) | (@as(u64, hi) << 16);
        } else if (len == 1) {
            v = word[0];
        }
        var x = v ^ (@as(u64, len) *% 0x9E3779B97F4A7C15);
        x ^= x >> 30;
        x *%= 0xBF58476D1CE4E5B9;
        x ^= x >> 27;
        x *%= 0x94D049BB133111EB;
        return x ^ (x >> 31);
    }
    return std.hash.Wyhash.hash(0, word);
}

/// Compact 8-byte slot for flat power-of-2 piece->ID lookup table (<=50% load, 4 MB for 200K vocab).
/// `hash_hi` rejects 99.99999998% of collisions without touching `pieces[]` or `piece_slab`.
const PieceSlot = struct {
    hash_hi: u32 = 0,
    id: u32 = EMPTY_ID,

    const EMPTY_ID: u32 = std.math.maxInt(u32);
};

const PieceIndexTable = struct {
    slots: []PieceSlot = &.{},
    mask: usize = 0,

    fn initCapacity(allocator: std.mem.Allocator, expected: usize) std.mem.Allocator.Error!PieceIndexTable {
        if (expected == 0) return .{};
        var cap: usize = 16;
        const target = expected * 2;
        while (cap < target) : (cap *= 2) {}
        const slots = try allocator.alloc(PieceSlot, cap);
        @memset(slots, .{});
        return .{
            .slots = slots,
            .mask = cap - 1,
        };
    }

    fn deinit(self: *PieceIndexTable, allocator: std.mem.Allocator) void {
        if (self.slots.len > 0) allocator.free(self.slots);
        self.* = .{};
    }

    pub inline fn get(self: *const PieceIndexTable, pieces: []const []u8, key: []const u8) ?u32 {
        if (self.slots.len == 0) return null;
        const h = hashWord(key);
        const hi: u32 = @truncate(h >> 32);
        const mask = self.mask;
        var idx: usize = @truncate(h & mask);
        while (true) {
            const slot = self.slots[idx];
            if (slot.id == PieceSlot.EMPTY_ID) return null;
            if (slot.hash_hi == hi and std.mem.eql(u8, pieces[slot.id], key)) return slot.id;
            idx = (idx + 1) & mask;
        }
    }

    inline fn putCheckDuplicate(self: *PieceIndexTable, pieces: []const []u8, piece: []const u8, id: u32) ?u32 {
        const h = hashWord(piece);
        const hi: u32 = @truncate(h >> 32);
        const mask = self.mask;
        var idx: usize = @truncate(h & mask);
        while (true) {
            const slot = &self.slots[idx];
            if (slot.id == PieceSlot.EMPTY_ID) {
                slot.* = .{ .hash_hi = hi, .id = id };
                return null;
            }
            if (slot.hash_hi == hi and std.mem.eql(u8, pieces[slot.id], piece)) return slot.id;
            idx = (idx + 1) & mask;
        }
    }
};

/// Compact 16-byte slot for flat power-of-2 open-addressed BPE merge lookup table.
/// Uses `rank == EMPTY_RANK` as the empty sentinel so all 64-bit `(left_id, right_id)` keys are valid.
const MergeSlot = struct {
    key: u64 = 0,
    rank: u32 = EMPTY_RANK,
    merged_id: u32 = 0,

    const EMPTY_RANK: u32 = std.math.maxInt(u32);
};

/// Power-of-2 open-addressed BPE merge table (<=50% load factor, 8 slots per 128B cache line).
const MergeTable = struct {
    slots: []MergeSlot = &.{},
    mask: usize = 0,
    len: usize = 0,

    fn initCapacity(allocator: std.mem.Allocator, expected: usize) std.mem.Allocator.Error!MergeTable {
        if (expected == 0) return .{};
        var cap: usize = 16;
        const target = expected * 2;
        while (cap < target) : (cap *= 2) {}
        const slots = try allocator.alloc(MergeSlot, cap);
        @memset(slots, .{});
        return .{
            .slots = slots,
            .mask = cap - 1,
            .len = 0,
        };
    }

    fn deinit(self: *MergeTable, allocator: std.mem.Allocator) void {
        if (self.slots.len > 0) allocator.free(self.slots);
        self.* = .{};
    }

    inline fn hashKey(key: u64) usize {
        var x = key;
        x ^= x >> 33;
        x *%= 0xFF51AFD7ED558CCD;
        x ^= x >> 33;
        x *%= 0xC4CEB9FE1A85EC53;
        x ^= x >> 33;
        return @truncate(x);
    }

    pub inline fn count(self: *const MergeTable) usize {
        return self.len;
    }

    pub inline fn get(self: *const MergeTable, key: u64) ?MergeTarget {
        if (self.slots.len == 0) return null;
        const mask = self.mask;
        var idx = hashKey(key) & mask;
        while (true) {
            const slot = self.slots[idx];
            if (slot.rank == MergeSlot.EMPTY_RANK) return null;
            if (slot.key == key) return .{ .rank = slot.rank, .merged_id = slot.merged_id };
            idx = (idx + 1) & mask;
        }
    }

    inline fn putIfAbsentAssumeCapacity(self: *MergeTable, key: u64, rank: u32, merged_id: u32) void {
        std.debug.assert(self.slots.len > 0 and self.len < self.slots.len);
        const mask = self.mask;
        var idx = hashKey(key) & mask;
        while (true) {
            const slot = &self.slots[idx];
            if (slot.rank == MergeSlot.EMPTY_RANK) {
                slot.* = .{ .key = key, .rank = rank, .merged_id = merged_id };
                self.len += 1;
                return;
            }
            if (slot.key == key) return;
            idx = (idx + 1) & mask;
        }
    }
};

const CacheSlot = struct {
    hash: u64,
    key_start: u32,
    /// When `tok_len == 1`, stores the token ID directly inline (zero `tok_pool` indirection).
    /// When `tok_len > 1`, stores the start offset into `WordCacheShard.tok_pool`.
    tok_start_or_id: u32,
    key_len: u16,
    tok_len: u16,
    ref: u8,
};

const KeySpan = struct {
    start: u32,
    len: u16,
};

const KeySpanContext = struct {
    keys: []const u8,

    pub fn hash(self: KeySpanContext, span: KeySpan) u64 {
        return hashWord(self.keys[span.start .. span.start + span.len]);
    }

    pub fn eql(self: KeySpanContext, a: KeySpan, b: KeySpan) bool {
        if (a.len != b.len) return false;
        return std.mem.eql(u8, self.keys[a.start .. a.start + a.len], self.keys[b.start .. b.start + b.len]);
    }
};

const PrehashedSlice = struct {
    bytes: []const u8,
    hash: u64,
};

const PrehashedSliceAdapter = struct {
    keys: []const u8,

    pub inline fn hash(_: PrehashedSliceAdapter, key: PrehashedSlice) u64 {
        return key.hash;
    }

    pub inline fn eql(self: PrehashedSliceAdapter, key: PrehashedSlice, b: KeySpan) bool {
        if (key.bytes.len != b.len) return false;
        return std.mem.eql(u8, key.bytes, self.keys[b.start .. b.start + b.len]);
    }
};

/// Stack-allocated, lock-free per-call L1 direct-mapped word cache (16 bytes/entry).
/// Supports a 256-slot (4 KiB) slice for medium strings (`64..1023 B`) and a 2048-slot
/// (32 KiB) slice for longer inputs (`>= 1024 B`), eliminating shared spinlock traffic.
const LocalWordCache = struct {
    const SMALL_SIZE: usize = 256; // 4 KiB
    const LARGE_SIZE: usize = 2048; // 32 KiB (L1D-resident)

    const Entry = struct {
        hash_hi: u32,
        word_offset: u32,
        tok_start_or_id: u32,
        word_len: u16,
        tok_len: u16,
    };

    base_ptr: [*]const u8,
    entries: []Entry,
    mask: usize,

    inline fn initSlice(base: []const u8, backing: []Entry) LocalWordCache {
        std.debug.assert(backing.len > 0 and std.math.isPowerOfTwo(backing.len));
        @memset(std.mem.sliceAsBytes(backing), 0);
        return .{
            .base_ptr = base.ptr,
            .entries = backing,
            .mask = backing.len - 1,
        };
    }

    inline fn lookupAndAppend(
        self: *const LocalWordCache,
        word: []const u8,
        h: u64,
        out_allocator: std.mem.Allocator,
        out_ids: *std.ArrayList(u32),
    ) std.mem.Allocator.Error!bool {
        const idx: usize = @intCast(h & self.mask);
        const e = self.entries[idx];
        const tlen = e.tok_len;
        if (tlen == 0) return false;
        const hash_hi: u32 = @truncate(h >> 32);
        if (e.hash_hi != hash_hi or e.word_len != word.len) return false;
        const cached_ptr = self.base_ptr + e.word_offset;
        if (!std.mem.eql(u8, cached_ptr[0..e.word_len], word)) return false;

        if (tlen == 1) {
            try out_ids.append(out_allocator, e.tok_start_or_id);
            return true;
        }
        try out_ids.ensureUnusedCapacity(out_allocator, tlen);
        const src_start: usize = e.tok_start_or_id;
        const dst_start = out_ids.items.len;
        out_ids.items.len = dst_start + tlen;
        @memcpy(out_ids.items[dst_start .. dst_start + tlen], out_ids.items[src_start .. src_start + tlen]);
        return true;
    }

    inline fn put(
        self: *LocalWordCache,
        word: []const u8,
        h: u64,
        tok_start: usize,
        tokens: []const u32,
    ) void {
        if (word.len == 0 or word.len > std.math.maxInt(u16) or tokens.len == 0 or tokens.len > std.math.maxInt(u16)) return;
        const off = @intFromPtr(word.ptr) - @intFromPtr(self.base_ptr);
        if (off > std.math.maxInt(u32)) return;
        if (tokens.len > 1 and tok_start > std.math.maxInt(u32)) return;
        const idx: usize = @intCast(h & self.mask);
        self.entries[idx] = .{
            .hash_hi = @truncate(h >> 32),
            .word_offset = @intCast(off),
            .tok_start_or_id = if (tokens.len == 1) tokens[0] else @intCast(tok_start),
            .word_len = @intCast(word.len),
            .tok_len = @intCast(tokens.len),
        };
    }
};

/// Aligned and padded to 128 bytes (Apple Silicon cache-line size) to eliminate cross-core false sharing.
const WordCacheShard = struct {
    lock: std.atomic.Value(u32) align(128) = .init(0),
    map: std.HashMapUnmanaged(KeySpan, u32, KeySpanContext, std.hash_map.default_max_load_percentage) = .empty,
    slots: std.ArrayList(CacheSlot) = .empty,
    key_pool: std.ArrayList(u8) = .empty,
    tok_pool: std.ArrayList(u32) = .empty,

    inline fn acquire(self: *WordCacheShard) void {
        while (self.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    inline fn release(self: *WordCacheShard) void {
        self.lock.store(0, .release);
    }

    fn deinit(self: *WordCacheShard, allocator: std.mem.Allocator) void {
        self.map.deinit(allocator);
        self.slots.deinit(allocator);
        self.key_pool.deinit(allocator);
        self.tok_pool.deinit(allocator);
    }

    /// Bounded second-chance (clock) partial eviction with zero-allocation in-place compaction:
    /// preserves hot referenced entries (`ref == 1`) instead of wiping all 2048 shard entries on cap.
    fn evictClockPartial(self: *WordCacheShard, needed_key_bytes: usize, needed_toks: usize) void {
        const old_len = self.slots.items.len;
        if (old_len == 0) return;

        var cold_count: usize = 0;
        var kept_key_bytes: usize = 0;
        var kept_toks: usize = 0;
        for (self.slots.items) |s| {
            if (s.ref == 0) {
                cold_count += 1;
            } else {
                kept_key_bytes += s.key_len;
                if (s.tok_len > 1) kept_toks += s.tok_len;
            }
        }

        const min_evict: usize = @max(@as(usize, 1), old_len / 4);
        const clock_sufficient = (cold_count >= min_evict) and
            (kept_key_bytes + needed_key_bytes <= WORD_CACHE_SHARD_MAX_KEY_BYTES) and
            (kept_toks + needed_toks <= WORD_CACHE_SHARD_MAX_TOKENS);

        var write_slot: usize = 0;
        var write_key: u32 = 0;
        var write_tok: u32 = 0;

        if (clock_sufficient) {
            for (self.slots.items) |s_in| {
                if (s_in.ref == 0) continue;
                var s = s_in;
                s.ref = 0;
                const klen: usize = s.key_len;
                if (write_key != s.key_start) {
                    std.mem.copyForwards(u8, self.key_pool.items[write_key .. write_key + klen], self.key_pool.items[s.key_start .. s.key_start + klen]);
                }
                s.key_start = write_key;
                write_key += @intCast(klen);
                if (s.tok_len > 1) {
                    const tlen: usize = s.tok_len;
                    if (write_tok != s.tok_start_or_id) {
                        std.mem.copyForwards(u32, self.tok_pool.items[write_tok .. write_tok + tlen], self.tok_pool.items[s.tok_start_or_id .. s.tok_start_or_id + tlen]);
                    }
                    s.tok_start_or_id = write_tok;
                    write_tok += @intCast(tlen);
                }
                self.slots.items[write_slot] = s;
                write_slot += 1;
            }
        } else {
            // Almost all entries were hot since last sweep: clear clock bits and drop oldest
            // prefix entries until at least 25% of entries and required pool headroom are freed.
            var rem_entries = old_len;
            var rem_key_bytes = self.key_pool.items.len;
            var rem_toks = self.tok_pool.items.len;
            var drop_prefix: usize = 0;
            while (drop_prefix < old_len) : (drop_prefix += 1) {
                const enough_slots = (drop_prefix >= min_evict) and (rem_entries < WORD_CACHE_SHARD_MAX_ENTRIES);
                const enough_keys = (rem_key_bytes + needed_key_bytes <= WORD_CACHE_SHARD_MAX_KEY_BYTES);
                const enough_toks = (rem_toks + needed_toks <= WORD_CACHE_SHARD_MAX_TOKENS);
                if (enough_slots and enough_keys and enough_toks) break;
                const d = self.slots.items[drop_prefix];
                rem_entries -= 1;
                rem_key_bytes -|= d.key_len;
                if (d.tok_len > 1) rem_toks -|= d.tok_len;
            }
            for (self.slots.items[drop_prefix..old_len]) |s_in| {
                var s = s_in;
                s.ref = 0;
                const klen: usize = s.key_len;
                if (write_key != s.key_start) {
                    std.mem.copyForwards(u8, self.key_pool.items[write_key .. write_key + klen], self.key_pool.items[s.key_start .. s.key_start + klen]);
                }
                s.key_start = write_key;
                write_key += @intCast(klen);
                if (s.tok_len > 1) {
                    const tlen: usize = s.tok_len;
                    if (write_tok != s.tok_start_or_id) {
                        std.mem.copyForwards(u32, self.tok_pool.items[write_tok .. write_tok + tlen], self.tok_pool.items[s.tok_start_or_id .. s.tok_start_or_id + tlen]);
                    }
                    s.tok_start_or_id = write_tok;
                    write_tok += @intCast(tlen);
                }
                self.slots.items[write_slot] = s;
                write_slot += 1;
            }
        }

        self.slots.items.len = write_slot;
        self.key_pool.items.len = write_key;
        self.tok_pool.items.len = write_tok;
        self.map.clearRetainingCapacity();

        const ctx = KeySpanContext{ .keys = self.key_pool.items };
        for (self.slots.items, 0..) |s, idx| {
            self.map.putAssumeCapacityContext(.{
                .start = s.key_start,
                .len = s.key_len,
            }, @intCast(idx), ctx);
        }
    }
};

/// Persistent, thread-safe, bounded sharded word cache shared across `encode*` calls.
/// Keys are stored by offset in an owned `key_pool` so entries safely outlive caller input buffers.
pub const EncodeWordCache = struct {
    shards: [WORD_CACHE_SHARDS]WordCacheShard align(128) = @splat(.{}),

    pub fn deinit(self: *EncodeWordCache, allocator: std.mem.Allocator) void {
        for (&self.shards) |*shard| {
            shard.deinit(allocator);
        }
    }

    inline fn shardForHash(self: *EncodeWordCache, h: u64) *WordCacheShard {
        return &self.shards[@intCast((h >> 16) & (WORD_CACHE_SHARDS - 1))];
    }

    fn lookupAndAppend(
        self: *EncodeWordCache,
        word: []const u8,
        h: u64,
        out_allocator: std.mem.Allocator,
        out_ids: *std.ArrayList(u32),
    ) std.mem.Allocator.Error!bool {
        if (word.len > MAX_CACHED_WORD_BYTES) return false;
        var stack_toks: [MAX_CACHED_WORD_BYTES]u32 = undefined;
        var found_len: usize = 0;

        {
            const shard = self.shardForHash(h);
            shard.acquire();
            defer shard.release();

            if (shard.map.count() > 0) {
                const adapter = PrehashedSliceAdapter{ .keys = shard.key_pool.items };
                if (shard.map.getAdapted(PrehashedSlice{ .bytes = word, .hash = h }, adapter)) |slot_idx| {
                    const slot = &shard.slots.items[slot_idx];
                    slot.ref = 1;
                    if (slot.tok_len == 1) {
                        stack_toks[0] = slot.tok_start_or_id;
                        found_len = 1;
                    } else if (slot.tok_len <= stack_toks.len) {
                        const tlen: usize = slot.tok_len;
                        @memcpy(stack_toks[0..tlen], shard.tok_pool.items[slot.tok_start_or_id .. slot.tok_start_or_id + tlen]);
                        found_len = tlen;
                    }
                }
            }
        }

        // Never hold shard spinlock across caller `out_ids` malloc/realloc!
        if (found_len == 0) return false;
        if (found_len == 1) {
            try out_ids.append(out_allocator, stack_toks[0]);
        } else {
            try out_ids.appendSlice(out_allocator, stack_toks[0..found_len]);
        }
        return true;
    }

    fn insert(
        self: *EncodeWordCache,
        cache_allocator: std.mem.Allocator,
        word: []const u8,
        h: u64,
        tokens: []const u32,
    ) void {
        if (word.len == 0 or word.len > MAX_CACHED_WORD_BYTES or tokens.len == 0 or tokens.len > MAX_CACHED_WORD_BYTES) return;
        const shard = self.shardForHash(h);
        shard.acquire();
        defer shard.release();

        const adapter = PrehashedSliceAdapter{ .keys = shard.key_pool.items };
        if (shard.map.count() > 0 and shard.map.containsAdapted(PrehashedSlice{ .bytes = word, .hash = h }, adapter)) return;

        const extra_toks: usize = if (tokens.len == 1) 0 else tokens.len;
        if (shard.slots.items.len >= WORD_CACHE_SHARD_MAX_ENTRIES or
            shard.key_pool.items.len + word.len > WORD_CACHE_SHARD_MAX_KEY_BYTES or
            shard.tok_pool.items.len + extra_toks > WORD_CACHE_SHARD_MAX_TOKENS)
        {
            shard.evictClockPartial(word.len, extra_toks);
        }

        const key_start: u32 = @intCast(shard.key_pool.items.len);
        const tok_start: u32 = @intCast(shard.tok_pool.items.len);
        const slot_idx: u32 = @intCast(shard.slots.items.len);

        shard.key_pool.appendSlice(cache_allocator, word) catch return;
        const tok_start_or_id: u32 = if (tokens.len == 1)
            tokens[0]
        else blk: {
            shard.tok_pool.appendSlice(cache_allocator, tokens) catch {
                shard.key_pool.items.len = key_start;
                return;
            };
            break :blk tok_start;
        };
        shard.slots.append(cache_allocator, .{
            .hash = h,
            .key_start = key_start,
            .tok_start_or_id = tok_start_or_id,
            .key_len = @intCast(word.len),
            .tok_len = @intCast(tokens.len),
            .ref = 0,
        }) catch {
            shard.key_pool.items.len = key_start;
            shard.tok_pool.items.len = tok_start;
            return;
        };
        const ctx = KeySpanContext{ .keys = shard.key_pool.items };
        shard.map.putContext(cache_allocator, .{
            .start = key_start,
            .len = @intCast(word.len),
        }, slot_idx, ctx) catch {
            shard.slots.items.len = slot_idx;
            shard.key_pool.items.len = key_start;
            shard.tok_pool.items.len = tok_start;
        };
    }
};

fn packPair(left: u32, right: u32) u64 {
    return (@as(u64, left) << 32) | @as(u64, right);
}

fn addedTokenBucketOrder(_: void, a: AddedToken, b: AddedToken) bool {
    const ab = a.content[0];
    const bb = b.content[0];
    if (ab != bb) return ab < bb;
    if (a.content.len != b.content.len) return a.content.len > b.content.len;
    return a.id < b.id;
}

/// Zero-DOM streaming RFC 8259 JSON cursor used to parse large Hugging Face `tokenizer.json`
/// files directly into flat slabs without building a ~200 MB `std.json.Value` DOM tree.
const JsonCursor = struct {
    src: []const u8,
    pos: usize = 0,

    const ParseError = BpeLoadError || std.mem.Allocator.Error;

    inline fn skipWs(self: *JsonCursor) void {
        const s = self.src;
        var p = self.pos;
        while (p < s.len) : (p += 1) {
            switch (s[p]) {
                ' ', '\t', '\r', '\n' => {},
                else => break,
            }
        }
        self.pos = p;
    }

    inline fn peek(self: *JsonCursor) ?u8 {
        self.skipWs();
        if (self.pos >= self.src.len) return null;
        return self.src[self.pos];
    }

    inline fn expectByte(self: *JsonCursor, ch: u8) BpeLoadError!void {
        self.skipWs();
        if (self.pos >= self.src.len or self.src[self.pos] != ch) return error.InvalidJson;
        self.pos += 1;
    }

    fn parseHex4(self: *JsonCursor) BpeLoadError!u16 {
        if (self.pos + 4 > self.src.len) return error.InvalidJson;
        var val: u16 = 0;
        for (self.src[self.pos .. self.pos + 4]) |ch| {
            const d: u16 = switch (ch) {
                '0'...'9' => ch - '0',
                'a'...'f' => ch - 'a' + 10,
                'A'...'F' => ch - 'A' + 10,
                else => return error.InvalidJson,
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        return val;
    }

    fn appendEscapedTail(
        self: *JsonCursor,
        allocator: std.mem.Allocator,
        out: *std.ArrayList(u8),
    ) ParseError!void {
        const s = self.src;
        var seg_start = self.pos;
        while (self.pos < s.len) {
            const c = s[self.pos];
            if (c == '"') {
                if (self.pos > seg_start) try out.appendSlice(allocator, s[seg_start..self.pos]);
                self.pos += 1;
                return;
            }
            if (c < 0x20) return error.InvalidJson;
            if (c == '\\') {
                if (self.pos > seg_start) try out.appendSlice(allocator, s[seg_start..self.pos]);
                self.pos += 1;
                if (self.pos >= s.len) return error.InvalidJson;
                const esc = s[self.pos];
                self.pos += 1;
                switch (esc) {
                    '"' => try out.append(allocator, '"'),
                    '\\' => try out.append(allocator, '\\'),
                    '/' => try out.append(allocator, '/'),
                    'b' => try out.append(allocator, 0x08),
                    'f' => try out.append(allocator, 0x0C),
                    'n' => try out.append(allocator, '\n'),
                    'r' => try out.append(allocator, '\r'),
                    't' => try out.append(allocator, '\t'),
                    'u' => {
                        const cu1 = try self.parseHex4();
                        var cp: u21 = cu1;
                        if (cu1 >= 0xD800 and cu1 <= 0xDBFF) {
                            if (self.pos + 2 > s.len or s[self.pos] != '\\' or s[self.pos + 1] != 'u') {
                                return error.InvalidJson;
                            }
                            self.pos += 2;
                            const cu2 = try self.parseHex4();
                            if (cu2 < 0xDC00 or cu2 > 0xDFFF) return error.InvalidJson;
                            cp = 0x10000 + ((@as(u21, cu1 - 0xD800) << 10) | @as(u21, cu2 - 0xDC00));
                        } else if (cu1 >= 0xDC00 and cu1 <= 0xDFFF) {
                            return error.InvalidJson;
                        }
                        var ubuf: [4]u8 = undefined;
                        const ulen = std.unicode.utf8Encode(cp, &ubuf) catch return error.InvalidJson;
                        try out.appendSlice(allocator, ubuf[0..ulen]);
                    },
                    else => return error.InvalidJson,
                }
                seg_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        return error.InvalidJson;
    }

    /// Appends the decoded UTF-8 bytes of the next JSON string directly into `out`.
    fn parseStringAppend(
        self: *JsonCursor,
        allocator: std.mem.Allocator,
        out: *std.ArrayList(u8),
    ) ParseError!void {
        self.skipWs();
        if (self.pos >= self.src.len or self.src[self.pos] != '"') return error.InvalidJson;
        self.pos += 1;
        return self.appendEscapedTail(allocator, out);
    }

    /// Returns a zero-copy slice into `self.src` when the string has no escape sequences;
    /// otherwise decodes into `scratch` and returns `scratch.items`.
    fn parseStringSlice(
        self: *JsonCursor,
        allocator: std.mem.Allocator,
        scratch: *std.ArrayList(u8),
    ) ParseError![]const u8 {
        self.skipWs();
        const s = self.src;
        if (self.pos >= s.len or s[self.pos] != '"') return error.InvalidJson;
        self.pos += 1;
        const start = self.pos;
        while (self.pos < s.len) {
            const c = s[self.pos];
            if (c == '"') {
                const slice = s[start..self.pos];
                self.pos += 1;
                return slice;
            }
            if (c < 0x20) return error.InvalidJson;
            if (c == '\\') {
                scratch.clearRetainingCapacity();
                if (self.pos > start) try scratch.appendSlice(allocator, s[start..self.pos]);
                try self.appendEscapedTail(allocator, scratch);
                return scratch.items;
            }
            self.pos += 1;
        }
        return error.InvalidJson;
    }

    /// Parses a JSON value expecting a non-negative `u32` integer; returns `null` if it is a valid
    /// non-u32 JSON number (negative, float, overflow) or non-number, or `error.InvalidJson` if malformed.
    fn parseNonNegU32Value(self: *JsonCursor) BpeLoadError!?u32 {
        self.skipWs();
        const s = self.src;
        if (self.pos >= s.len) return error.InvalidJson;
        const start = self.pos;
        const c0 = s[self.pos];
        if (c0 < '0' or c0 > '9') {
            try self.skipValue();
            return null;
        }
        var val: u64 = 0;
        if (c0 == '0') {
            self.pos += 1;
            if (self.pos < s.len and s[self.pos] >= '0' and s[self.pos] <= '9') return error.InvalidJson;
        } else {
            while (self.pos < s.len and s[self.pos] >= '0' and s[self.pos] <= '9') : (self.pos += 1) {
                if (val <= std.math.maxInt(u32)) {
                    val = val * 10 + (s[self.pos] - '0');
                }
            }
        }
        if (self.pos < s.len and (s[self.pos] == '.' or s[self.pos] == 'e' or s[self.pos] == 'E')) {
            self.pos = start;
            try self.skipNumber();
            return null;
        }
        if (val > std.math.maxInt(u32)) return null;
        return @intCast(val);
    }

    fn skipString(self: *JsonCursor) BpeLoadError!void {
        self.skipWs();
        const s = self.src;
        if (self.pos >= s.len or s[self.pos] != '"') return error.InvalidJson;
        self.pos += 1;
        while (self.pos < s.len) {
            const c = s[self.pos];
            if (c == '"') {
                self.pos += 1;
                return;
            }
            if (c < 0x20) return error.InvalidJson;
            if (c == '\\') {
                self.pos += 1;
                if (self.pos >= s.len) return error.InvalidJson;
                const esc = s[self.pos];
                self.pos += 1;
                switch (esc) {
                    '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {},
                    'u' => {
                        _ = try self.parseHex4();
                    },
                    else => return error.InvalidJson,
                }
            } else {
                self.pos += 1;
            }
        }
        return error.InvalidJson;
    }

    fn skipNumber(self: *JsonCursor) BpeLoadError!void {
        const s = self.src;
        if (self.pos < s.len and s[self.pos] == '-') self.pos += 1;
        if (self.pos >= s.len) return error.InvalidJson;
        if (s[self.pos] == '0') {
            self.pos += 1;
        } else if (s[self.pos] >= '1' and s[self.pos] <= '9') {
            while (self.pos < s.len and s[self.pos] >= '0' and s[self.pos] <= '9') : (self.pos += 1) {}
        } else {
            return error.InvalidJson;
        }
        if (self.pos < s.len and s[self.pos] == '.') {
            self.pos += 1;
            const frac_start = self.pos;
            while (self.pos < s.len and s[self.pos] >= '0' and s[self.pos] <= '9') : (self.pos += 1) {}
            if (self.pos == frac_start) return error.InvalidJson;
        }
        if (self.pos < s.len and (s[self.pos] == 'e' or s[self.pos] == 'E')) {
            self.pos += 1;
            if (self.pos < s.len and (s[self.pos] == '+' or s[self.pos] == '-')) self.pos += 1;
            const exp_start = self.pos;
            while (self.pos < s.len and s[self.pos] >= '0' and s[self.pos] <= '9') : (self.pos += 1) {}
            if (self.pos == exp_start) return error.InvalidJson;
        }
    }

    fn skipValue(self: *JsonCursor) BpeLoadError!void {
        self.skipWs();
        if (self.pos >= self.src.len) return error.InvalidJson;
        switch (self.src[self.pos]) {
            '"' => try self.skipString(),
            '{' => {
                self.pos += 1;
                if (self.peek() == '}') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    try self.skipString();
                    try self.expectByte(':');
                    try self.skipValue();
                    const next = self.peek() orelse return error.InvalidJson;
                    if (next == '}') {
                        self.pos += 1;
                        return;
                    }
                    if (next != ',') return error.InvalidJson;
                    self.pos += 1;
                }
            },
            '[' => {
                self.pos += 1;
                if (self.peek() == ']') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    try self.skipValue();
                    const next = self.peek() orelse return error.InvalidJson;
                    if (next == ']') {
                        self.pos += 1;
                        return;
                    }
                    if (next != ',') return error.InvalidJson;
                    self.pos += 1;
                }
            },
            't' => {
                if (self.pos + 4 > self.src.len or !std.mem.eql(u8, self.src[self.pos .. self.pos + 4], "true")) {
                    return error.InvalidJson;
                }
                self.pos += 4;
            },
            'f' => {
                if (self.pos + 5 > self.src.len or !std.mem.eql(u8, self.src[self.pos .. self.pos + 5], "false")) {
                    return error.InvalidJson;
                }
                self.pos += 5;
            },
            'n' => {
                if (self.pos + 4 > self.src.len or !std.mem.eql(u8, self.src[self.pos .. self.pos + 4], "null")) {
                    return error.InvalidJson;
                }
                self.pos += 4;
            },
            '-', '0'...'9' => try self.skipNumber(),
            else => return error.InvalidJson,
        }
    }

    const MergeSplitMark = struct {
        byte_off: usize, // offset inside `merges_raw[1 .. len - 1]` right after `,`
        rank: u32,
    };

    const MergeCapture = struct {
        raw: []const u8,
        marks: [256]MergeSplitMark = undefined,
        mark_count: usize = 0,
    };

    /// Single-pass 16-byte SIMD scan of a JSON `"merges": [...]` array, capturing exact slice
    /// AND recording top-level element `,` checkpoints every ~128 KiB so parallel workers start
    /// in O(1) without scanning the array a second time.
    fn captureMergesArray(self: *JsonCursor) BpeLoadError!MergeCapture {
        self.skipWs();
        const s = self.src;
        if (self.pos >= s.len or s[self.pos] != '[') return error.InvalidMerge;
        const start = self.pos;
        const inner_start = start + 1;
        var out = MergeCapture{ .raw = &.{} };

        var depth: usize = 0;
        var in_str = false;
        var elem_idx: u32 = 0;
        const MARK_STRIDE: usize = 128 * 1024;
        var next_mark_pos: usize = inner_start + MARK_STRIDE;

        const V16 = @Vector(16, u8);
        const v_quote: V16 = @splat('"');
        const v_bslash: V16 = @splat('\\');
        const v_ctrl: V16 = @splat(0x20);
        const v_comma: V16 = @splat(',');
        const v_lbr: V16 = @splat('[');
        const v_rbr: V16 = @splat(']');
        const v_lbrc: V16 = @splat('{');
        const v_rbrc: V16 = @splat('}');

        var p = self.pos;
        while (p < s.len) {
            if (in_str) {
                while (p + 16 <= s.len) {
                    const chunk: V16 = s[p..][0..16].*;
                    const special = (chunk == v_quote) | (chunk == v_bslash) | (chunk < v_ctrl);
                    const mask: u16 = @bitCast(special);
                    if (mask != 0) {
                        p += @ctz(mask);
                        break;
                    }
                    p += 16;
                }
                if (p >= s.len) return error.InvalidJson;
                const c = s[p];
                if (c == '\\') {
                    p += 2;
                    if (p > s.len) return error.InvalidJson;
                    continue;
                }
                if (c == '"') {
                    in_str = false;
                } else if (c < 0x20) {
                    return error.InvalidJson;
                }
                p += 1;
            } else {
                while (p + 16 <= s.len) {
                    const chunk: V16 = s[p..][0..16].*;
                    const special = (chunk == v_quote) | (chunk == v_comma) |
                        (chunk == v_lbr) | (chunk == v_rbr) | (chunk == v_lbrc) | (chunk == v_rbrc);
                    const mask: u16 = @bitCast(special);
                    if (mask != 0) {
                        p += @ctz(mask);
                        break;
                    }
                    p += 16;
                }
                if (p >= s.len) return error.InvalidJson;
                const c = s[p];
                if (c == '"') {
                    in_str = true;
                } else if (c == ',' and depth == 1) {
                    elem_idx += 1;
                    if (p >= next_mark_pos and out.mark_count < out.marks.len) {
                        out.marks[out.mark_count] = .{
                            .byte_off = (p + 1) - inner_start,
                            .rank = elem_idx,
                        };
                        out.mark_count += 1;
                        next_mark_pos = p + MARK_STRIDE;
                    }
                } else if (c == '[' or c == '{') {
                    depth += 1;
                } else if (c == ']' or c == '}') {
                    if (depth == 0) return error.InvalidJson;
                    depth -= 1;
                    if (depth == 0) {
                        if (c != ']') return error.InvalidJson;
                        p += 1;
                        self.pos = p;
                        out.raw = s[start..p];
                        return out;
                    }
                }
                p += 1;
            }
        }
        return error.InvalidJson;
    }

    /// Scans a JSON array `[...]` quickly and returns the exact raw slice `[start..end]`
    /// (validating quotes/escapes/brackets).
    fn captureArraySlice(self: *JsonCursor) BpeLoadError![]const u8 {
        self.skipWs();
        const s = self.src;
        if (self.pos >= s.len or s[self.pos] != '[') return error.InvalidMerge;
        const start = self.pos;
        var depth: usize = 0;
        var in_str = false;
        var p = self.pos;
        while (p < s.len) {
            const c = s[p];
            if (in_str) {
                if (c == '\\') {
                    p += 2;
                    if (p > s.len) return error.InvalidJson;
                    continue;
                }
                if (c == '"') {
                    in_str = false;
                } else if (c < 0x20) {
                    return error.InvalidJson;
                }
                p += 1;
            } else {
                if (c == '"') {
                    in_str = true;
                } else if (c == '[' or c == '{') {
                    depth += 1;
                } else if (c == ']' or c == '}') {
                    if (depth == 0) return error.InvalidJson;
                    depth -= 1;
                    if (depth == 0) {
                        if (c != ']') return error.InvalidJson;
                        p += 1;
                        self.pos = p;
                        return s[start..p];
                    }
                }
                p += 1;
            }
        }
        return error.InvalidJson;
    }
};

fn streamInspectPreTokenizer(
    cur: *JsonCursor,
    allocator: std.mem.Allocator,
    scratch: *std.ArrayList(u8),
    cfg: *PreTokenizerConfig,
) JsonCursor.ParseError!void {
    const ch = cur.peek() orelse return error.InvalidJson;
    if (ch != '{') {
        try cur.skipValue();
        return;
    }
    cur.pos += 1;
    if (cur.peek() == '}') {
        cur.pos += 1;
        return;
    }

    var is_sequence = false;
    var is_digits = false;
    var is_split = false;
    var saw_ind_digits = false;
    var seq_slice: ?[]const u8 = null;
    var regex_buf: std.ArrayList(u8) = .empty;
    defer regex_buf.deinit(allocator);

    while (true) {
        const key = try cur.parseStringSlice(allocator, scratch);
        try cur.expectByte(':');
        if (std.mem.eql(u8, key, "type")) {
            if (cur.peek() == '"') {
                const ts = try cur.parseStringSlice(allocator, scratch);
                if (std.mem.eql(u8, ts, "Sequence")) is_sequence = true;
                if (std.mem.eql(u8, ts, "Digits")) is_digits = true;
                if (std.mem.eql(u8, ts, "Split")) is_split = true;
            } else {
                try cur.skipValue();
            }
        } else if (std.mem.eql(u8, key, "pretokenizers")) {
            if (cur.peek() == '[') {
                seq_slice = try cur.captureArraySlice();
            } else {
                try cur.skipValue();
            }
        } else if (std.mem.eql(u8, key, "individual_digits")) {
            const vc = cur.peek() orelse return error.InvalidJson;
            if (vc == 't') {
                try cur.skipValue();
                saw_ind_digits = true;
            } else {
                try cur.skipValue();
            }
        } else if (std.mem.eql(u8, key, "pattern")) {
            if (cur.peek() == '{') {
                cur.pos += 1;
                if (cur.peek() != '}') {
                    while (true) {
                        const pk = try cur.parseStringSlice(allocator, scratch);
                        try cur.expectByte(':');
                        if (std.mem.eql(u8, pk, "Regex") and cur.peek() == '"') {
                            regex_buf.clearRetainingCapacity();
                            try cur.parseStringAppend(allocator, &regex_buf);
                        } else {
                            try cur.skipValue();
                        }
                        const nx = cur.peek() orelse return error.InvalidJson;
                        if (nx == '}') {
                            cur.pos += 1;
                            break;
                        }
                        if (nx != ',') return error.InvalidJson;
                        cur.pos += 1;
                    }
                } else {
                    cur.pos += 1;
                }
            } else {
                try cur.skipValue();
            }
        } else {
            try cur.skipValue();
        }

        const next = cur.peek() orelse return error.InvalidJson;
        if (next == '}') {
            cur.pos += 1;
            break;
        }
        if (next != ',') return error.InvalidJson;
        cur.pos += 1;
    }

    if (is_digits and saw_ind_digits) {
        cfg.individual_digits = true;
    }
    if (is_split and regex_buf.items.len > 0) {
        const rx = regex_buf.items;
        if (std.mem.indexOf(u8, rx, "[^\\r\\n\\p{L}\\p{N}]?") != null) {
            cfg.cl100k_regex = true;
        }
        if (std.mem.indexOf(u8, rx, "\\p{M}") != null) {
            cfg.include_marks = true;
        }
        if (std.mem.indexOf(u8, rx, "\\p{N}{1,3}") != null) {
            cfg.max_digit_run = 3;
        } else if (std.mem.indexOf(u8, rx, "\\p{N}") != null and
            std.mem.indexOf(u8, rx, "\\p{N}+") == null and
            std.mem.indexOf(u8, rx, "\\p{N}{") == null)
        {
            cfg.individual_digits = true;
        }
    }
    if (is_sequence) {
        if (seq_slice) |raw_arr| {
            var sub = JsonCursor{ .src = raw_arr[1 .. raw_arr.len - 1] };
            if (sub.peek() != null) {
                while (true) {
                    try streamInspectPreTokenizer(&sub, allocator, scratch, cfg);
                    const nx = sub.peek() orelse break;
                    if (nx != ',') return error.InvalidJson;
                    sub.pos += 1;
                }
            }
        }
    }
}

fn asciiLower(c: u8) u8 {
    return if (c >= 'A' and c <= 'Z') c + ('a' - 'A') else c;
}

fn matchContractionLen(text: []const u8, pos: usize) usize {
    if (pos >= text.len or text[pos] != '\'') return 0;
    if (pos + 2 < text.len) {
        const c1 = asciiLower(text[pos + 1]);
        const c2 = asciiLower(text[pos + 2]);
        if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
            return 3;
        }
    }
    if (pos + 1 < text.len) {
        const c1 = asciiLower(text[pos + 1]);
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') {
            return 2;
        }
    }
    return 0;
}

const DecodedChar = struct {
    cp: u21,
    len: usize,
    valid_utf8: bool,
};

fn decodeCharAt(text: []const u8, pos: usize) DecodedChar {
    const seq_len = std.unicode.utf8ByteSequenceLength(text[pos]) catch {
        return .{ .cp = text[pos], .len = 1, .valid_utf8 = false };
    };
    if (pos + seq_len > text.len) {
        return .{ .cp = text[pos], .len = 1, .valid_utf8 = false };
    }
    const cp = std.unicode.utf8Decode(text[pos .. pos + seq_len]) catch {
        return .{ .cp = text[pos], .len = 1, .valid_utf8 = false };
    };
    return .{ .cp = cp, .len = seq_len, .valid_utf8 = true };
}

fn isWhitespaceCp(cp: u21) bool {
    return switch (cp) {
        ' ', '\t', '\n', '\r', 0x0B, 0x0C, 0x0085, 0x00A0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

fn isDigitCp(cp: u21) bool {
    return cp >= '0' and cp <= '9';
}

fn isMarkCp(cp: u21) bool {
    return switch (cp) {
        0x0300...0x036F, // Combining Diacritical Marks
        0x0483...0x0489, // Cyrillic combining marks
        0x0591...0x05BD,
        0x05BF,
        0x05C1...0x05C2,
        0x05C4...0x05C5,
        0x05C7, // Hebrew marks
        0x0610...0x061A,
        0x064B...0x065F,
        0x0670,
        0x06D6...0x06DC,
        0x06DF...0x06E4,
        0x06E7...0x06E8,
        0x06EA...0x06ED, // Arabic marks
        0x0900...0x0903,
        0x093A...0x093C,
        0x093E...0x094F,
        0x0951...0x0957,
        0x0962...0x0963, // Devanagari marks
        0x1AB0...0x1AFF, // Combining Diacritical Marks Extended
        0x1DC0...0x1DFF, // Combining Diacritical Marks Supplement
        0x20D0...0x20FF, // Combining Diacritical Marks for Symbols
        0x302A...0x302F,
        0x3099...0x309A, // CJK / Kana combining marks
        0xFE00...0xFE0F, // Variation Selectors
        0xFE20...0xFE2F, // Combining Half Marks
        0xE0100...0xE01EF, // Variation Selectors Supplement
        => true,
        else => false,
    };
}

fn isLetterCp(dc: DecodedChar) bool {
    if (!dc.valid_utf8) return false;
    const cp = dc.cp;
    if ((cp >= 'a' and cp <= 'z') or (cp >= 'A' and cp <= 'Z')) return true;
    if (cp < 0x80) return false;
    if (isWhitespaceCp(cp)) return false;
    if (isMarkCp(cp)) return false;
    // Common Unicode punctuation / symbol ranges treated as non-letter.
    return switch (cp) {
        0x00A1...0x00BF,
        0x00D7,
        0x00F7,
        0x2000...0x206F,
        0x2190...0x2BFF,
        0x3000...0x303F,
        0xFE00...0xFE6F,
        0xFF00...0xFF0F,
        0xFF1A...0xFF20,
        0xFF3B...0xFF40,
        0xFF5B...0xFF65,
        0x1F000...0x1FFFF,
        => false,
        else => true,
    };
}

fn isWordChar(dc: DecodedChar, include_marks: bool) bool {
    return isLetterCp(dc) or (include_marks and dc.valid_utf8 and isMarkCp(dc.cp));
}

fn isPunctChar(dc: DecodedChar, include_marks: bool) bool {
    return !isWhitespaceCp(dc.cp) and !isWordChar(dc, include_marks) and !isDigitCp(dc.cp);
}

inline fn isAsciiLetter(b: u8) bool {
    return (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z');
}

inline fn isAsciiDigit(b: u8) bool {
    return b >= '0' and b <= '9';
}

inline fn isAsciiWs(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r' or b == 0x0B or b == 0x0C;
}

inline fn isAsciiPunct(b: u8) bool {
    return !isAsciiWs(b) and !isAsciiLetter(b) and !isAsciiDigit(b);
}

const CLS_LETTER: u8 = 1 << 0;
const CLS_DIGIT: u8 = 1 << 1;
const CLS_WS: u8 = 1 << 2;
const CLS_NL: u8 = 1 << 3;
const CLS_PUNCT: u8 = 1 << 4;
const CLS_NON_ASCII: u8 = 1 << 5;

const ASCII_CLS: [256]u8 = blk: {
    var t: [256]u8 = @splat(0);
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        if (b >= 0x80) {
            t[i] = CLS_NON_ASCII;
        } else if ((b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z')) {
            t[i] = CLS_LETTER;
        } else if (b >= '0' and b <= '9') {
            t[i] = CLS_DIGIT;
        } else if (b == '\r' or b == '\n') {
            t[i] = CLS_WS | CLS_NL;
        } else if (b == ' ' or b == '\t' or b == 0x0B or b == 0x0C) {
            t[i] = CLS_WS;
        } else {
            t[i] = CLS_PUNCT;
        }
    }
    break :blk t;
};

fn scanLettersEnd(text: []const u8, start_end: usize) usize {
    var end = start_end;
    while (end < text.len) {
        const cls = ASCII_CLS[text[end]];
        if ((cls & CLS_LETTER) != 0) {
            end += 1;
        } else if ((cls & CLS_NON_ASCII) != 0) {
            const ch = decodeCharAt(text, end);
            if (!isLetterCp(ch)) break;
            end += ch.len;
        } else {
            break;
        }
    }
    return end;
}

fn scanDigitsEnd(text: []const u8, start_end: usize, max_digit_run: usize) usize {
    var end = start_end;
    var count: usize = 1;
    while (end < text.len and (max_digit_run == 0 or count < max_digit_run)) {
        const cls = ASCII_CLS[text[end]];
        if ((cls & CLS_DIGIT) != 0) {
            end += 1;
        } else if ((cls & CLS_NON_ASCII) != 0) {
            const ch = decodeCharAt(text, end);
            if (!isDigitCp(ch.cp)) break;
            end += ch.len;
        } else {
            break;
        }
        count += 1;
    }
    return end;
}

fn scanPunctEnd(text: []const u8, start_end: usize) usize {
    var end = start_end;
    while (end < text.len) {
        const cls = ASCII_CLS[text[end]];
        if ((cls & CLS_PUNCT) != 0) {
            end += 1;
        } else if ((cls & CLS_NON_ASCII) != 0) {
            const ch = decodeCharAt(text, end);
            if (isWhitespaceCp(ch.cp) or isLetterCp(ch) or isDigitCp(ch.cp)) break;
            end += ch.len;
        } else {
            break;
        }
    }
    return end;
}

fn scanWordEnd(text: []const u8, start_end: usize, include_marks: bool) usize {
    var end = start_end;
    while (end < text.len) {
        const cls = ASCII_CLS[text[end]];
        if ((cls & CLS_LETTER) != 0) {
            end += 1;
        } else if ((cls & CLS_NON_ASCII) != 0) {
            const ch = decodeCharAt(text, end);
            if (!isWordChar(ch, include_marks)) break;
            end += ch.len;
        } else {
            break;
        }
    }
    return end;
}

fn scanCl100kPunctEnd(text: []const u8, start_end: usize, include_marks: bool) usize {
    var end = start_end;
    while (end < text.len) {
        const cls = ASCII_CLS[text[end]];
        if ((cls & CLS_PUNCT) != 0) {
            end += 1;
        } else if ((cls & CLS_NON_ASCII) != 0) {
            const ch = decodeCharAt(text, end);
            if (!isPunctChar(ch, include_marks)) break;
            end += ch.len;
        } else {
            break;
        }
    }
    while (end < text.len and (text[end] == '\r' or text[end] == '\n')) {
        end += 1;
    }
    return end;
}

pub fn nextPreTokenEnd(text: []const u8, start: usize, cfg: PreTokenizerConfig) usize {
    if (cfg.cl100k_regex) return nextPreTokenEndCl100k(text, start, cfg);
    return nextPreTokenEndGpt2(text, start, cfg);
}

fn nextPreTokenEndCl100k(text: []const u8, start: usize, cfg: PreTokenizerConfig) usize {
    std.debug.assert(start < text.len);
    const b0 = text[start];
    const c0 = ASCII_CLS[b0];

    // Fast ASCII path (handles >95% of code/chat/JSON pre-tokens via 1-cycle LUT loads).
    if ((c0 & CLS_NON_ASCII) == 0) {
        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (b0 == '\'') {
            const contr_len = matchContractionLen(text, start);
            if (contr_len > 0) return start + contr_len;
        }

        // 2a. Leading ASCII letter -> [\p{L}\p{M}]+
        if ((c0 & CLS_LETTER) != 0) {
            return scanWordEnd(text, start + 1, cfg.include_marks);
        }

        // 2b. Optional non-newline/non-digit prefix followed by [\p{L}\p{M}]+
        if ((c0 & (CLS_NL | CLS_DIGIT)) == 0) {
            const after_first = start + 1;
            if (after_first < text.len) {
                const c1 = ASCII_CLS[text[after_first]];
                if ((c1 & CLS_LETTER) != 0) {
                    return scanWordEnd(text, after_first + 1, cfg.include_marks);
                }
                if ((c1 & CLS_NON_ASCII) != 0) {
                    const second = decodeCharAt(text, after_first);
                    if (isWordChar(second, cfg.include_marks)) {
                        return scanWordEnd(text, after_first + second.len, cfg.include_marks);
                    }
                }
            }
        }

        // 3. \p{N} | \p{N}{1,max_digit_run} | \p{N}+
        if ((c0 & CLS_DIGIT) != 0) {
            if (cfg.individual_digits) return start + 1;
            return scanDigitsEnd(text, start + 1, cfg.max_digit_run);
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (b0 == ' ') {
            const after_space = start + 1;
            if (after_space < text.len) {
                const c1 = ASCII_CLS[text[after_space]];
                if ((c1 & CLS_PUNCT) != 0) {
                    return scanCl100kPunctEnd(text, after_space + 1, cfg.include_marks);
                }
                if ((c1 & CLS_NON_ASCII) != 0) {
                    const second = decodeCharAt(text, after_space);
                    if (isPunctChar(second, cfg.include_marks)) {
                        return scanCl100kPunctEnd(text, after_space + second.len, cfg.include_marks);
                    }
                }
            }
        } else if ((c0 & CLS_PUNCT) != 0) {
            return scanCl100kPunctEnd(text, start + 1, cfg.include_marks);
        }

        // 5/6/7. \s*[\r\n]+ | \s+(?!\S) | \s+
        var end = start + 1;
        var last_ws_start = start;
        var last_newline_end: usize = if ((c0 & CLS_NL) != 0) end else 0;
        while (end < text.len) {
            const cls = ASCII_CLS[text[end]];
            if ((cls & CLS_WS) != 0) {
                last_ws_start = end;
                end += 1;
                if ((cls & CLS_NL) != 0) last_newline_end = end;
            } else if ((cls & CLS_NON_ASCII) != 0) {
                const ch = decodeCharAt(text, end);
                if (!isWhitespaceCp(ch.cp)) break;
                last_ws_start = end;
                end += ch.len;
            } else {
                break;
            }
        }
        if (last_newline_end > 0) return last_newline_end;
        if (end < text.len and last_ws_start > start) return last_ws_start;
        return end;
    }

    const first = decodeCharAt(text, start);

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ (or \p{L}+ when !cfg.include_marks)
    if (isWordChar(first, cfg.include_marks)) {
        return scanWordEnd(text, start + first.len, cfg.include_marks);
    }
    if (first.cp != '\r' and first.cp != '\n' and !isDigitCp(first.cp)) {
        const after_first = start + first.len;
        if (after_first < text.len) {
            const c1 = ASCII_CLS[text[after_first]];
            if ((c1 & CLS_LETTER) != 0) {
                return scanWordEnd(text, after_first + 1, cfg.include_marks);
            }
            if ((c1 & CLS_NON_ASCII) != 0) {
                const second = decodeCharAt(text, after_first);
                if (isWordChar(second, cfg.include_marks)) {
                    return scanWordEnd(text, after_first + second.len, cfg.include_marks);
                }
            }
        }
    }

    // 3. \p{N} | \p{N}{1,max_digit_run} | \p{N}+
    if (isDigitCp(first.cp)) {
        if (cfg.individual_digits) return start + first.len;
        return scanDigitsEnd(text, start + first.len, cfg.max_digit_run);
    }

    // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    if (isPunctChar(first, cfg.include_marks)) {
        return scanCl100kPunctEnd(text, start + first.len, cfg.include_marks);
    }

    // 5/6/7. \s*[\r\n]+ | \s+(?!\S) | \s+
    var end = start + first.len;
    var last_ws_start = start;
    var last_newline_end: usize = 0;
    while (end < text.len) {
        const cls = ASCII_CLS[text[end]];
        if ((cls & CLS_WS) != 0) {
            last_ws_start = end;
            end += 1;
            if ((cls & CLS_NL) != 0) last_newline_end = end;
        } else if ((cls & CLS_NON_ASCII) != 0) {
            const ch = decodeCharAt(text, end);
            if (!isWhitespaceCp(ch.cp)) break;
            last_ws_start = end;
            end += ch.len;
        } else {
            break;
        }
    }

    if (last_newline_end > 0) return last_newline_end;
    if (end < text.len and last_ws_start > start) return last_ws_start;
    return end;
}

fn nextPreTokenEndGpt2(text: []const u8, start: usize, cfg: PreTokenizerConfig) usize {
    std.debug.assert(start < text.len);

    const b0 = text[start];
    const c0 = ASCII_CLS[b0];
    // 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd
    if (b0 == '\'') {
        const contr_len = matchContractionLen(text, start);
        if (contr_len > 0) return start + contr_len;
    }

    // 2. Single ASCII space optionally attaching to letters, digits, or punctuation.
    if (b0 == ' ') {
        const after_space = start + 1;
        if (after_space < text.len) {
            const c1 = ASCII_CLS[text[after_space]];
            if ((c1 & CLS_NON_ASCII) == 0) {
                if ((c1 & CLS_LETTER) != 0) return scanLettersEnd(text, after_space + 1);
                if ((c1 & CLS_DIGIT) != 0) {
                    if (cfg.individual_digits) return after_space;
                    return scanDigitsEnd(text, after_space + 1, cfg.max_digit_run);
                }
                if ((c1 & CLS_PUNCT) != 0) return scanPunctEnd(text, after_space + 1);
            } else {
                const next = decodeCharAt(text, after_space);
                if (isLetterCp(next)) return scanLettersEnd(text, after_space + next.len);
                if (isDigitCp(next.cp)) {
                    if (cfg.individual_digits) return after_space;
                    return scanDigitsEnd(text, after_space + next.len, cfg.max_digit_run);
                }
                if (!isWhitespaceCp(next.cp)) return scanPunctEnd(text, after_space + next.len);
            }
        } else {
            return after_space;
        }
    }

    if ((c0 & CLS_NON_ASCII) == 0) {
        if ((c0 & CLS_LETTER) != 0) return scanLettersEnd(text, start + 1);
        if ((c0 & CLS_DIGIT) != 0) {
            if (cfg.individual_digits) return start + 1;
            return scanDigitsEnd(text, start + 1, cfg.max_digit_run);
        }
        if ((c0 & CLS_PUNCT) != 0) return scanPunctEnd(text, start + 1);
    } else {
        const first = decodeCharAt(text, start);
        if (isLetterCp(first)) return scanLettersEnd(text, start + first.len);
        if (isDigitCp(first.cp)) {
            if (cfg.individual_digits) return start + first.len;
            return scanDigitsEnd(text, start + first.len, cfg.max_digit_run);
        }
        if (!isWhitespaceCp(first.cp)) return scanPunctEnd(text, start + first.len);
    }

    // 6. Whitespace run: \s+(?!\S)|\s+
    const first_len: usize = if ((c0 & CLS_NON_ASCII) == 0) 1 else decodeCharAt(text, start).len;
    var end = start + first_len;
    var last_ws_start = start;
    while (end < text.len) {
        const cls = ASCII_CLS[text[end]];
        if ((cls & CLS_WS) != 0) {
            last_ws_start = end;
            end += 1;
        } else if ((cls & CLS_NON_ASCII) != 0) {
            const ch = decodeCharAt(text, end);
            if (!isWhitespaceCp(ch.cp)) break;
            last_ws_start = end;
            end += ch.len;
        } else {
            break;
        }
    }
    // Preserve final ASCII space before a non-whitespace token so it attaches to the next pre-token.
    if (end < text.len and last_ws_start > start and text[last_ws_start] == ' ') {
        return last_ws_start;
    }
    return end;
}

/// Pure-Zig Hugging Face `tokenizer.json` byte-level BPE tokenizer.
pub const BpeTokenizer = struct {
    allocator: std.mem.Allocator,
    piece_slab: []u8,
    pieces: [][]u8,
    decoded_slab: []u8,
    decoded_offsets: []u32,
    piece_to_id: PieceIndexTable,
    is_special: []bool,
    is_added: []bool,
    byte_token_ids: [256]?u32,
    merges: MergeTable,
    added_tokens: []AddedToken,
    added_buckets: [256]AddedBucket,
    added_first_byte_lut: [256]u8,
    added_first_bytes: [8]u8,
    added_first_byte_count: u8,
    specials: SpecialTokens,
    pre_tokenizer: PreTokenizerConfig,
    shared_cache: *EncodeWordCache,

    pub const LoadError = BpeLoadError || std.mem.Allocator.Error;

    const PieceSpan = struct {
        start: u32 = 0,
        len: u32 = 0,
    };

    const ParsedAdded = struct {
        id: u32,
        start: u32,
        len: u32,
        special: bool,
    };

    const ParsedSpecialSpec = union(enum) {
        none,
        invalid_id,
        id: u32,
        name: []u8,

        fn deinit(self: *ParsedSpecialSpec, allocator: std.mem.Allocator) void {
            switch (self.*) {
                .name => |s| allocator.free(s),
                else => {},
            }
            self.* = .none;
        }
    };

    const ResolvedMerge = struct {
        key: u64,
        rank: u32,
        merged_id: u32,
    };

    const MergeChunkTask = struct {
        allocator: std.mem.Allocator,
        piece_to_id: *const PieceIndexTable,
        pieces: []const []u8,
        slice: []const u8,
        base_rank: u32,
        out: std.ArrayList(ResolvedMerge) = .empty,
        err: ?LoadError = null,

        fn run(self: *MergeChunkTask) void {
            parseMergeChunk(self.allocator, self.piece_to_id, self.pieces, self.slice, self.base_rank, &self.out) catch |e| {
                self.err = e;
            };
        }
    };

    fn parseMergeChunk(
        allocator: std.mem.Allocator,
        piece_to_id: *const PieceIndexTable,
        pieces: []const []u8,
        slice: []const u8,
        base_rank: u32,
        out: *std.ArrayList(ResolvedMerge),
    ) LoadError!void {
        if (slice.len >= 256) {
            try out.ensureTotalCapacity(allocator, slice.len / 12 + 64);
        }
        var cur = JsonCursor{ .src = slice };
        var left_scratch: std.ArrayList(u8) = .empty;
        defer left_scratch.deinit(allocator);
        var right_scratch: std.ArrayList(u8) = .empty;
        defer right_scratch.deinit(allocator);
        var concat_buf: std.ArrayList(u8) = .empty;
        defer concat_buf.deinit(allocator);
        var stack_concat: [256]u8 = undefined;

        var rank: u32 = base_rank;
        if (cur.peek() == null) return;

        while (true) {
            const c = cur.peek() orelse return error.InvalidJson;
            var left_str: []const u8 = undefined;
            var right_str: []const u8 = undefined;

            if (c == '"') {
                const line = try cur.parseStringSlice(allocator, &left_scratch);
                const sp = std.mem.indexOfScalar(u8, line, ' ') orelse return error.InvalidMerge;
                if (sp == 0 or sp + 1 >= line.len) return error.InvalidMerge;
                if (std.mem.indexOfScalarPos(u8, line, sp + 1, ' ') != null) return error.InvalidMerge;
                left_str = line[0..sp];
                right_str = line[sp + 1 ..];
            } else if (c == '[') {
                cur.pos += 1;
                if (cur.peek() != '"') return error.InvalidMerge;
                left_str = try cur.parseStringSlice(allocator, &left_scratch);
                try cur.expectByte(',');
                if (cur.peek() != '"') return error.InvalidMerge;
                right_str = try cur.parseStringSlice(allocator, &right_scratch);
                const close = cur.peek() orelse return error.InvalidJson;
                if (close != ']') return error.InvalidMerge;
                cur.pos += 1;
                if (left_str.len == 0 or right_str.len == 0) return error.InvalidMerge;
            } else {
                return error.InvalidMerge;
            }

            if (piece_to_id.get(pieces, left_str)) |left_id| {
                if (piece_to_id.get(pieces, right_str)) |right_id| {
                    const total_len = left_str.len + right_str.len;
                    const merged_key: []const u8 = if (total_len <= stack_concat.len) blk: {
                        @memcpy(stack_concat[0..left_str.len], left_str);
                        @memcpy(stack_concat[left_str.len..total_len], right_str);
                        break :blk stack_concat[0..total_len];
                    } else blk: {
                        concat_buf.clearRetainingCapacity();
                        try concat_buf.appendSlice(allocator, left_str);
                        try concat_buf.appendSlice(allocator, right_str);
                        break :blk concat_buf.items;
                    };
                    if (piece_to_id.get(pieces, merged_key)) |merged_id| {
                        try out.append(allocator, .{
                            .key = packPair(left_id, right_id),
                            .rank = rank,
                            .merged_id = merged_id,
                        });
                    }
                }
            }

            rank += 1;
            const next = cur.peek() orelse break;
            if (next != ',') return error.InvalidJson;
            cur.pos += 1;
            if (cur.peek() == null) return error.InvalidJson;
        }
    }

    fn parseMergesParallel(
        allocator: std.mem.Allocator,
        piece_to_id: *const PieceIndexTable,
        pieces: []const []u8,
        capture: *const JsonCursor.MergeCapture,
    ) LoadError!MergeTable {
        const merges_raw = capture.raw;
        std.debug.assert(merges_raw.len >= 2 and merges_raw[0] == '[' and merges_raw[merges_raw.len - 1] == ']');
        const inner = merges_raw[1 .. merges_raw.len - 1];
        var check_cur = JsonCursor{ .src = inner };
        if (check_cur.peek() == null) return .{};

        const MAX_WORKERS: usize = 12;
        const cpu_count = std.Thread.getCpuCount() catch 6;
        const desired_chunks: usize = if (inner.len >= 32 * 1024 and capture.mark_count >= 2)
            @min(MAX_WORKERS, @min(cpu_count, capture.mark_count + 1))
        else
            1;

        if (desired_chunks == 1) {
            var resolved: std.ArrayList(ResolvedMerge) = .empty;
            defer resolved.deinit(allocator);
            try parseMergeChunk(allocator, piece_to_id, pieces, inner, 0, &resolved);
            var table = try MergeTable.initCapacity(allocator, resolved.items.len);
            for (resolved.items) |m| {
                table.putIfAbsentAssumeCapacity(m.key, m.rank, m.merged_id);
            }
            return table;
        }

        // O(1) partitioning using checkpoints captured during the initial SIMD scan (zero second scan!).
        var chunk_starts: [MAX_WORKERS]usize = undefined;
        var chunk_ends: [MAX_WORKERS]usize = undefined;
        var chunk_ranks: [MAX_WORKERS]u32 = undefined;
        var num_chunks: usize = 0;

        var cur_start: usize = 0;
        var cur_base_rank: u32 = 0;
        for (1..desired_chunks) |ci| {
            const mi = (ci * capture.mark_count) / desired_chunks;
            const mark = capture.marks[mi];
            if (mark.byte_off > cur_start + 1 and mark.byte_off < inner.len) {
                chunk_starts[num_chunks] = cur_start;
                chunk_ends[num_chunks] = mark.byte_off - 1; // exclude trailing `,`
                chunk_ranks[num_chunks] = cur_base_rank;
                num_chunks += 1;
                cur_start = mark.byte_off;
                cur_base_rank = mark.rank;
            }
        }
        chunk_starts[num_chunks] = cur_start;
        chunk_ends[num_chunks] = inner.len;
        chunk_ranks[num_chunks] = cur_base_rank;
        num_chunks += 1;

        var tasks: [MAX_WORKERS]MergeChunkTask = undefined;
        var threads: [MAX_WORKERS]?std.Thread = @splat(null);
        for (0..num_chunks) |i| {
            tasks[i] = .{
                .allocator = allocator,
                .piece_to_id = piece_to_id,
                .pieces = pieces,
                .slice = inner[chunk_starts[i]..chunk_ends[i]],
                .base_rank = chunk_ranks[i],
            };
        }
        defer {
            for (0..num_chunks) |i| {
                if (threads[i]) |t| {
                    t.join();
                    threads[i] = null;
                }
            }
            for (0..num_chunks) |i| {
                tasks[i].out.deinit(allocator);
            }
        }

        for (1..num_chunks) |i| {
            threads[i] = std.Thread.spawn(.{}, MergeChunkTask.run, .{&tasks[i]}) catch null;
        }
        tasks[0].run();
        for (1..num_chunks) |i| {
            if (threads[i] == null) tasks[i].run();
        }
        for (1..num_chunks) |i| {
            if (threads[i]) |t| {
                t.join();
                threads[i] = null;
            }
        }

        var total_resolved: usize = 0;
        for (0..num_chunks) |i| {
            if (tasks[i].err) |e| return e;
            total_resolved += tasks[i].out.items.len;
        }

        var table = try MergeTable.initCapacity(allocator, total_resolved);
        const slots = table.slots;
        const mask = table.mask;
        for (0..num_chunks) |i| {
            const items = tasks[i].out.items;
            const n = items.len;
            for (items, 0..) |m, idx| {
                if (idx + 16 < n) {
                    const ahead = items[idx + 16];
                    @prefetch(&slots[MergeTable.hashKey(ahead.key) & mask], .{ .rw = .write, .locality = 1, .cache = .data });
                }
                table.putIfAbsentAssumeCapacity(m.key, m.rank, m.merged_id);
            }
        }
        return table;
    }

    fn parseSpecialFieldStream(
        cur: *JsonCursor,
        allocator: std.mem.Allocator,
        scratch: *std.ArrayList(u8),
        is_id_field: bool,
        dest: *ParsedSpecialSpec,
    ) LoadError!void {
        const ch = cur.peek() orelse return error.InvalidJson;
        if (ch == 'n') {
            try cur.skipValue();
            return;
        }
        if (is_id_field) {
            dest.deinit(allocator);
            const id_opt = try cur.parseNonNegU32Value();
            dest.* = if (id_opt) |id| .{ .id = id } else .invalid_id;
            return;
        }
        if (ch == '"') {
            const s = try cur.parseStringSlice(allocator, scratch);
            dest.deinit(allocator);
            dest.* = .{ .name = try allocator.dupe(u8, s) };
        } else if ((ch >= '0' and ch <= '9') or ch == '-') {
            const id_opt = try cur.parseNonNegU32Value();
            dest.deinit(allocator);
            dest.* = if (id_opt) |id| .{ .id = id } else .invalid_id;
        } else if (ch == '{') {
            cur.pos += 1;
            var content_copy: ?[]u8 = null;
            errdefer if (content_copy) |cc| allocator.free(cc);
            if (cur.peek() != '}') {
                while (true) {
                    const k = try cur.parseStringSlice(allocator, scratch);
                    try cur.expectByte(':');
                    if (std.mem.eql(u8, k, "content") and cur.peek() == '"') {
                        const cs = try cur.parseStringSlice(allocator, scratch);
                        if (content_copy) |old| allocator.free(old);
                        content_copy = try allocator.dupe(u8, cs);
                    } else {
                        try cur.skipValue();
                    }
                    const nx = cur.peek() orelse return error.InvalidJson;
                    if (nx == '}') {
                        cur.pos += 1;
                        break;
                    }
                    if (nx != ',') return error.InvalidJson;
                    cur.pos += 1;
                }
            } else {
                cur.pos += 1;
            }
            if (content_copy) |cc| {
                dest.deinit(allocator);
                dest.* = .{ .name = cc };
            }
        } else {
            try cur.skipValue();
        }
    }

    pub fn initFromJsonBytes(
        allocator: std.mem.Allocator,
        json_bytes: []const u8,
    ) LoadError!BpeTokenizer {
        return initFromJsonBytesWithSpecials(allocator, json_bytes, .{});
    }

    pub fn initFromJsonBytesWithSpecials(
        allocator: std.mem.Allocator,
        json_bytes: []const u8,
        special_override: SpecialTokens,
    ) LoadError!BpeTokenizer {
        var cur = JsonCursor{ .src = json_bytes };
        const root_first = cur.peek() orelse return error.InvalidJson;
        if (root_first != '{') {
            try cur.skipValue();
            cur.skipWs();
            if (cur.pos != json_bytes.len) return error.InvalidJson;
            return error.InvalidFormat;
        }
        cur.pos += 1;

        var scratch: std.ArrayList(u8) = .empty;
        defer scratch.deinit(allocator);

        var slab_list: std.ArrayList(u8) = .empty;
        errdefer slab_list.deinit(allocator);

        var vocab_spans: std.ArrayList(PieceSpan) = .empty;
        defer vocab_spans.deinit(allocator);

        var added_slab: std.ArrayList(u8) = .empty;
        defer added_slab.deinit(allocator);

        var added_raw: std.ArrayList(ParsedAdded) = .empty;
        defer added_raw.deinit(allocator);

        var seen_model = false;
        var seen_model_type = false;
        var model_type_bpe = false;
        var seen_vocab = false;
        var vocab_count: usize = 0;
        var max_id: u32 = 0;
        var has_any_id = false;
        var merges_capture: ?JsonCursor.MergeCapture = null;
        var pre_cfg = PreTokenizerConfig{};

        var bos_id_spec: ParsedSpecialSpec = .none;
        defer bos_id_spec.deinit(allocator);
        var bos_tok_spec: ParsedSpecialSpec = .none;
        defer bos_tok_spec.deinit(allocator);
        var eos_id_spec: ParsedSpecialSpec = .none;
        defer eos_id_spec.deinit(allocator);
        var eos_tok_spec: ParsedSpecialSpec = .none;
        defer eos_tok_spec.deinit(allocator);
        var pad_id_spec: ParsedSpecialSpec = .none;
        defer pad_id_spec.deinit(allocator);
        var pad_tok_spec: ParsedSpecialSpec = .none;
        defer pad_tok_spec.deinit(allocator);

        if (cur.peek() != '}') {
            while (true) {
                const top_key = try cur.parseStringSlice(allocator, &scratch);
                try cur.expectByte(':');

                if (std.mem.eql(u8, top_key, "model")) {
                    seen_model = true;
                    if (cur.peek() != '{') {
                        try cur.skipValue();
                        return error.InvalidFormat;
                    }
                    cur.pos += 1;
                    if (cur.peek() != '}') {
                        while (true) {
                            const mk = try cur.parseStringSlice(allocator, &scratch);
                            try cur.expectByte(':');

                            if (std.mem.eql(u8, mk, "type")) {
                                seen_model_type = true;
                                if (cur.peek() == '"') {
                                    const ts = try cur.parseStringSlice(allocator, &scratch);
                                    model_type_bpe = std.mem.eql(u8, ts, "BPE");
                                } else {
                                    try cur.skipValue();
                                    model_type_bpe = false;
                                }
                            } else if (std.mem.eql(u8, mk, "vocab")) {
                                if (cur.peek() != '{') {
                                    try cur.skipValue();
                                    return error.InvalidVocabulary;
                                }
                                seen_vocab = true;
                                cur.pos += 1;

                                if (json_bytes.len >= 65536) {
                                    try slab_list.ensureTotalCapacity(allocator, @min(json_bytes.len / 3, 4 * 1024 * 1024));
                                    try vocab_spans.ensureTotalCapacity(allocator, @min(json_bytes.len / 64, 262_144));
                                }

                                if (cur.peek() != '}') {
                                    while (true) {
                                        const p_start: u32 = @intCast(slab_list.items.len);
                                        try cur.parseStringAppend(allocator, &slab_list);
                                        const p_len: u32 = @intCast(slab_list.items.len - p_start);
                                        if (p_len == 0) return error.EmptyTokenPiece;

                                        try cur.expectByte(':');
                                        const id = (try cur.parseNonNegU32Value()) orelse return error.InvalidVocabulary;
                                        const id_usize: usize = id;
                                        if (id_usize == vocab_spans.items.len) {
                                            try vocab_spans.append(allocator, .{ .start = p_start, .len = p_len });
                                        } else {
                                            if (id_usize > vocab_spans.items.len) {
                                                const old_len = vocab_spans.items.len;
                                                try vocab_spans.resize(allocator, id_usize + 1);
                                                @memset(vocab_spans.items[old_len..], .{});
                                            }
                                            if (vocab_spans.items[id_usize].len != 0) return error.DuplicateToken;
                                            vocab_spans.items[id_usize] = .{ .start = p_start, .len = p_len };
                                        }
                                        vocab_count += 1;
                                        if (!has_any_id or id > max_id) max_id = id;
                                        has_any_id = true;

                                        const vn = cur.peek() orelse return error.InvalidJson;
                                        if (vn == '}') {
                                            cur.pos += 1;
                                            break;
                                        }
                                        if (vn != ',') return error.InvalidJson;
                                        cur.pos += 1;
                                    }
                                } else {
                                    cur.pos += 1;
                                }
                            } else if (std.mem.eql(u8, mk, "merges")) {
                                const mc = cur.peek() orelse return error.InvalidJson;
                                if (mc == 'n') {
                                    try cur.skipValue();
                                    merges_capture = null;
                                } else if (mc == '[') {
                                    merges_capture = try cur.captureMergesArray();
                                } else {
                                    try cur.skipValue();
                                    return error.InvalidMerge;
                                }
                            } else {
                                try cur.skipValue();
                            }

                            const mn = cur.peek() orelse return error.InvalidJson;
                            if (mn == '}') {
                                cur.pos += 1;
                                break;
                            }
                            if (mn != ',') return error.InvalidJson;
                            cur.pos += 1;
                        }
                    } else {
                        cur.pos += 1;
                    }
                } else if (std.mem.eql(u8, top_key, "added_tokens")) {
                    const ac = cur.peek() orelse return error.InvalidJson;
                    if (ac == 'n') {
                        try cur.skipValue();
                    } else if (ac == '[') {
                        cur.pos += 1;
                        if (cur.peek() != ']') {
                            while (true) {
                                if (cur.peek() != '{') return error.InvalidAddedToken;
                                cur.pos += 1;
                                var a_id: ?u32 = null;
                                var a_start: u32 = 0;
                                var a_len: u32 = 0;
                                var has_content = false;
                                var a_special = false;
                                if (cur.peek() != '}') {
                                    while (true) {
                                        const ak = try cur.parseStringSlice(allocator, &scratch);
                                        try cur.expectByte(':');
                                        if (std.mem.eql(u8, ak, "id")) {
                                            a_id = (try cur.parseNonNegU32Value()) orelse return error.InvalidAddedToken;
                                        } else if (std.mem.eql(u8, ak, "content")) {
                                            if (cur.peek() != '"') return error.InvalidAddedToken;
                                            a_start = @intCast(added_slab.items.len);
                                            try cur.parseStringAppend(allocator, &added_slab);
                                            a_len = @intCast(added_slab.items.len - a_start);
                                            has_content = true;
                                        } else if (std.mem.eql(u8, ak, "special")) {
                                            const sc = cur.peek() orelse return error.InvalidJson;
                                            if (sc == 't') {
                                                try cur.skipValue();
                                                a_special = true;
                                            } else if (sc == 'f') {
                                                try cur.skipValue();
                                                a_special = false;
                                            } else {
                                                try cur.skipValue();
                                                return error.InvalidAddedToken;
                                            }
                                        } else {
                                            try cur.skipValue();
                                        }
                                        const an = cur.peek() orelse return error.InvalidJson;
                                        if (an == '}') {
                                            cur.pos += 1;
                                            break;
                                        }
                                        if (an != ',') return error.InvalidJson;
                                        cur.pos += 1;
                                    }
                                } else {
                                    cur.pos += 1;
                                }
                                const id = a_id orelse return error.InvalidAddedToken;
                                if (!has_content) return error.InvalidAddedToken;
                                if (a_len == 0) return error.EmptyTokenPiece;
                                if (!has_any_id or id > max_id) max_id = id;
                                has_any_id = true;
                                try added_raw.append(allocator, .{
                                    .id = id,
                                    .start = a_start,
                                    .len = a_len,
                                    .special = a_special,
                                });
                                const next_item = cur.peek() orelse return error.InvalidJson;
                                if (next_item == ']') {
                                    cur.pos += 1;
                                    break;
                                }
                                if (next_item != ',') return error.InvalidJson;
                                cur.pos += 1;
                            }
                        } else {
                            cur.pos += 1;
                        }
                    } else {
                        try cur.skipValue();
                        return error.InvalidAddedToken;
                    }
                } else if (std.mem.eql(u8, top_key, "pre_tokenizer")) {
                    try streamInspectPreTokenizer(&cur, allocator, &scratch, &pre_cfg);
                } else if (std.mem.eql(u8, top_key, "bos_token_id")) {
                    try parseSpecialFieldStream(&cur, allocator, &scratch, true, &bos_id_spec);
                } else if (std.mem.eql(u8, top_key, "bos_token")) {
                    try parseSpecialFieldStream(&cur, allocator, &scratch, false, &bos_tok_spec);
                } else if (std.mem.eql(u8, top_key, "eos_token_id")) {
                    try parseSpecialFieldStream(&cur, allocator, &scratch, true, &eos_id_spec);
                } else if (std.mem.eql(u8, top_key, "eos_token")) {
                    try parseSpecialFieldStream(&cur, allocator, &scratch, false, &eos_tok_spec);
                } else if (std.mem.eql(u8, top_key, "pad_token_id")) {
                    try parseSpecialFieldStream(&cur, allocator, &scratch, true, &pad_id_spec);
                } else if (std.mem.eql(u8, top_key, "pad_token")) {
                    try parseSpecialFieldStream(&cur, allocator, &scratch, false, &pad_tok_spec);
                } else {
                    try cur.skipValue();
                }

                const tn = cur.peek() orelse return error.InvalidJson;
                if (tn == '}') {
                    cur.pos += 1;
                    break;
                }
                if (tn != ',') return error.InvalidJson;
                cur.pos += 1;
            }
        } else {
            cur.pos += 1;
        }
        cur.skipWs();
        if (cur.pos != json_bytes.len) return error.InvalidJson;

        if (!seen_model) return error.InvalidFormat;
        if (!seen_model_type or !model_type_bpe) return error.UnsupportedTokenizerModel;
        if (!seen_vocab) return error.InvalidVocabulary;
        if (vocab_count == 0 or !has_any_id) return error.EmptyVocabulary;

        const vocab_size_u64 = @as(u64, max_id) + 1;
        const vocab_size = std.math.cast(usize, vocab_size_u64) orelse return error.InvalidVocabulary;

        // Append any added tokens missing from base vocab directly into `slab_list` before freezing `piece_slab`.
        if (vocab_spans.items.len < vocab_size) {
            const old_len = vocab_spans.items.len;
            try vocab_spans.resize(allocator, vocab_size);
            @memset(vocab_spans.items[old_len..], .{});
        }
        for (added_raw.items) |item| {
            const content = added_slab.items[item.start .. item.start + item.len];
            const existing = vocab_spans.items[item.id];
            if (existing.len != 0) {
                const prev = slab_list.items[existing.start .. existing.start + existing.len];
                if (!std.mem.eql(u8, prev, content)) return error.DuplicateToken;
            } else {
                const new_start: u32 = @intCast(slab_list.items.len);
                try slab_list.appendSlice(allocator, content);
                vocab_spans.items[item.id] = .{ .start = new_start, .len = item.len };
            }
        }

        // Verify contiguous 0..vocab_size-1 vocabulary with no missing IDs.
        for (vocab_spans.items[0..vocab_size]) |sp| {
            if (sp.len == 0) return error.InvalidVocabulary;
        }

        const piece_slab = try slab_list.toOwnedSlice(allocator);
        errdefer allocator.free(piece_slab);

        const pieces = try allocator.alloc([]u8, vocab_size);
        errdefer allocator.free(pieces);

        const is_special = try allocator.alloc(bool, vocab_size);
        errdefer allocator.free(is_special);
        @memset(is_special, false);

        const is_added = try allocator.alloc(bool, vocab_size);
        errdefer allocator.free(is_added);
        @memset(is_added, false);

        var piece_to_id = try PieceIndexTable.initCapacity(allocator, vocab_size);
        errdefer piece_to_id.deinit(allocator);

        for (0..vocab_size) |id| {
            const sp = vocab_spans.items[id];
            const piece = piece_slab[sp.start .. sp.start + sp.len];
            pieces[id] = piece;
            if (piece_to_id.putCheckDuplicate(pieces, piece, @intCast(id))) |prev_id| {
                if (prev_id != @as(u32, @intCast(id))) return error.DuplicateToken;
            }
        }

        var added_list: std.ArrayList(AddedToken) = .empty;
        errdefer added_list.deinit(allocator);
        for (added_raw.items) |item| {
            if (item.special) is_special[item.id] = true;
            if (!is_added[item.id]) {
                is_added[item.id] = true;
                try added_list.append(allocator, .{
                    .id = item.id,
                    .content = pieces[item.id],
                    .special = item.special,
                });
            }
        }

        // Sort added tokens by first byte then longest-first and build 256-entry dispatch buckets.
        const added_tokens = try added_list.toOwnedSlice(allocator);
        errdefer allocator.free(added_tokens);
        std.mem.sort(AddedToken, added_tokens, {}, addedTokenBucketOrder);

        var added_buckets: [256]AddedBucket = @splat(.{});
        var added_first_byte_lut: [256]u8 = @splat(0);
        var added_first_bytes: [8]u8 = @splat(0);
        var added_first_byte_count: u8 = 0;
        var b_idx: usize = 0;
        while (b_idx < added_tokens.len) {
            const fb = added_tokens[b_idx].content[0];
            const start = b_idx;
            while (b_idx < added_tokens.len and added_tokens[b_idx].content[0] == fb) : (b_idx += 1) {}
            added_buckets[fb] = .{
                .start = @intCast(start),
                .len = @intCast(b_idx - start),
            };
            added_first_byte_lut[fb] = 1;
            if (added_first_byte_count < 8) {
                added_first_bytes[added_first_byte_count] = fb;
                added_first_byte_count += 1;
            } else {
                added_first_byte_count = 9;
            }
        }

        // Build fast 256-byte single-byte token lookup table.
        var byte_token_ids: [256]?u32 = @splat(null);
        for (0..256) |b| {
            var utf8_buf: [4]u8 = undefined;
            const s = byteToUtf8(@intCast(b), &utf8_buf);
            byte_token_ids[b] = piece_to_id.get(pieces, s);
        }

        // Parse & resolve BPE merges in parallel into the compact flat power-of-2 MergeTable.
        var merges: MergeTable = if (merges_capture) |*mcap|
            try parseMergesParallel(allocator, &piece_to_id, pieces, mcap)
        else
            .{};
        errdefer merges.deinit(allocator);

        // Resolve bos/eos/pad special tokens and apply explicit overrides.
        var specials = try resolveSpecialsFromSpecs(
            bos_id_spec,
            bos_tok_spec,
            eos_id_spec,
            eos_tok_spec,
            pad_id_spec,
            pad_tok_spec,
            &piece_to_id,
            pieces,
            vocab_size,
        );
        if (special_override.bos_id) |id| {
            if (id >= vocab_size) return error.InvalidSpecialTokenId;
            specials.bos_id = id;
        }
        if (special_override.eos_id) |id| {
            if (id >= vocab_size) return error.InvalidSpecialTokenId;
            specials.eos_id = id;
        }
        if (special_override.pad_id) |id| {
            if (id >= vocab_size) return error.InvalidSpecialTokenId;
            specials.pad_id = id;
        }

        if (specials.bos_id) |id| is_special[id] = true;
        if (specials.eos_id) |id| is_special[id] = true;
        if (specials.pad_id) |id| is_special[id] = true;

        // Pre-decode all token pieces into a compact contiguous byte slab for O(1) zero-alloc detokenization.
        const decoded_offsets = try allocator.alloc(u32, vocab_size + 1);
        errdefer allocator.free(decoded_offsets);
        var decoded_list: std.ArrayList(u8) = .empty;
        errdefer decoded_list.deinit(allocator);
        try decoded_list.ensureTotalCapacity(allocator, piece_slab.len);

        for (0..vocab_size) |id| {
            decoded_offsets[id] = @intCast(decoded_list.items.len);
            const piece = pieces[id];
            if (is_added[id] or is_special[id]) {
                decoded_list.appendSliceAssumeCapacity(piece);
            } else {
                appendDecodedPieceAssumeCapacity(&decoded_list, piece);
            }
        }
        decoded_offsets[vocab_size] = @intCast(decoded_list.items.len);
        const decoded_slab = try decoded_list.toOwnedSlice(allocator);
        errdefer allocator.free(decoded_slab);

        const shared_cache = try allocator.create(EncodeWordCache);
        errdefer allocator.destroy(shared_cache);
        shared_cache.* = .{};

        return .{
            .allocator = allocator,
            .piece_slab = piece_slab,
            .pieces = pieces,
            .decoded_slab = decoded_slab,
            .decoded_offsets = decoded_offsets,
            .piece_to_id = piece_to_id,
            .is_special = is_special,
            .is_added = is_added,
            .byte_token_ids = byte_token_ids,
            .merges = merges,
            .added_tokens = added_tokens,
            .added_buckets = added_buckets,
            .added_first_byte_lut = added_first_byte_lut,
            .added_first_bytes = added_first_bytes,
            .added_first_byte_count = added_first_byte_count,
            .specials = specials,
            .pre_tokenizer = pre_cfg,
            .shared_cache = shared_cache,
        };
    }

    fn resolveSingleSpecialSpec(
        id_spec: ParsedSpecialSpec,
        tok_spec: ParsedSpecialSpec,
        piece_to_id: *const PieceIndexTable,
        pieces: []const []u8,
        vocab_size: usize,
    ) BpeLoadError!?u32 {
        switch (id_spec) {
            .invalid_id => return error.InvalidSpecialTokenId,
            .id => |id| {
                if (id >= vocab_size) return error.InvalidSpecialTokenId;
                return id;
            },
            .none, .name => {},
        }
        return switch (tok_spec) {
            .none => null,
            .invalid_id => error.InvalidSpecialTokenId,
            .id => |id| if (id >= vocab_size) error.InvalidSpecialTokenId else id,
            .name => |s| piece_to_id.get(pieces, s),
        };
    }

    fn resolveSpecialsFromSpecs(
        bos_id_spec: ParsedSpecialSpec,
        bos_tok_spec: ParsedSpecialSpec,
        eos_id_spec: ParsedSpecialSpec,
        eos_tok_spec: ParsedSpecialSpec,
        pad_id_spec: ParsedSpecialSpec,
        pad_tok_spec: ParsedSpecialSpec,
        piece_to_id: *const PieceIndexTable,
        pieces: []const []u8,
        vocab_size: usize,
    ) BpeLoadError!SpecialTokens {
        var specials = SpecialTokens{
            .bos_id = try resolveSingleSpecialSpec(bos_id_spec, bos_tok_spec, piece_to_id, pieces, vocab_size),
            .eos_id = try resolveSingleSpecialSpec(eos_id_spec, eos_tok_spec, piece_to_id, pieces, vocab_size),
            .pad_id = try resolveSingleSpecialSpec(pad_id_spec, pad_tok_spec, piece_to_id, pieces, vocab_size),
        };

        const bos_candidates = [_][]const u8{
            "<|begin_of_text|>",
            "<s>",
            "<bos>",
            "<|bos|>",
            "<|startoftext|>",
            "<|endoftext|>",
            "<|im_start|>",
        };
        const eos_candidates = [_][]const u8{
            "<|end_of_text|>",
            "<|eot_id|>",
            "</s>",
            "<eos>",
            "<|eos|>",
            "<|endoftext|>",
            "<|im_end|>",
        };
        const pad_candidates = [_][]const u8{
            "<|pad|>",
            "<pad>",
            "[PAD]",
            "<|finetune_right_pad_id|>",
        };

        if (specials.bos_id == null) {
            for (bos_candidates) |name| {
                if (piece_to_id.get(pieces, name)) |id| {
                    specials.bos_id = id;
                    break;
                }
            }
        }
        if (specials.eos_id == null) {
            for (eos_candidates) |name| {
                if (piece_to_id.get(pieces, name)) |id| {
                    specials.eos_id = id;
                    break;
                }
            }
        }
        if (specials.pad_id == null) {
            for (pad_candidates) |name| {
                if (piece_to_id.get(pieces, name)) |id| {
                    specials.pad_id = id;
                    break;
                }
            }
        }
        return specials;
    }

    pub fn openFile(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
        sub_path: []const u8,
    ) (LoadError || std.Io.Dir.ReadFileAllocError)!BpeTokenizer {
        return openFileWithSpecials(allocator, dir, io, sub_path, .{});
    }

    pub fn openFileWithSpecials(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
        sub_path: []const u8,
        special_override: SpecialTokens,
    ) (LoadError || std.Io.Dir.ReadFileAllocError)!BpeTokenizer {
        const bytes = try dir.readFileAlloc(io, sub_path, allocator, .unlimited);
        defer allocator.free(bytes);
        return initFromJsonBytesWithSpecials(allocator, bytes, special_override);
    }

    pub fn deinit(self: *BpeTokenizer) void {
        self.shared_cache.deinit(self.allocator);
        self.allocator.destroy(self.shared_cache);
        self.merges.deinit(self.allocator);
        self.piece_to_id.deinit(self.allocator);
        self.allocator.free(self.added_tokens);
        self.allocator.free(self.is_added);
        self.allocator.free(self.is_special);
        self.allocator.free(self.decoded_offsets);
        self.allocator.free(self.decoded_slab);
        self.allocator.free(self.pieces);
        self.allocator.free(self.piece_slab);
        self.piece_slab = &.{};
        self.pieces = &.{};
        self.decoded_slab = &.{};
        self.decoded_offsets = &.{};
        self.is_special = &.{};
        self.is_added = &.{};
        self.added_tokens = &.{};
        self.added_buckets = @splat(.{});
        self.added_first_byte_lut = @splat(0);
        self.added_first_byte_count = 0;
    }

    pub fn vocabSize(self: *const BpeTokenizer) u32 {
        return @intCast(self.pieces.len);
    }

    pub fn mergeCount(self: *const BpeTokenizer) usize {
        return self.merges.count();
    }

    pub fn bosId(self: *const BpeTokenizer) ?u32 {
        return self.specials.bos_id;
    }

    pub fn eosId(self: *const BpeTokenizer) ?u32 {
        return self.specials.eos_id;
    }

    pub fn padId(self: *const BpeTokenizer) ?u32 {
        return self.specials.pad_id;
    }

    pub fn isSpecialId(self: *const BpeTokenizer, id: u32) bool {
        if (id >= self.is_special.len) return false;
        return self.is_special[id];
    }

    /// Looks up the exact token ID for an added token or literal vocabulary piece in O(1).
    pub fn lookupTokenId(self: *const BpeTokenizer, text: []const u8) ?u32 {
        if (text.len == 0) return null;
        const bucket = self.added_buckets[text[0]];
        if (bucket.len > 0) {
            for (self.added_tokens[bucket.start .. bucket.start + bucket.len]) |tok| {
                if (std.mem.eql(u8, tok.content, text)) return tok.id;
            }
        }
        return self.piece_to_id.get(self.pieces, text);
    }

    pub fn tokenPiece(self: *const BpeTokenizer, id: u32) TokenizerError![]const u8 {
        if (id >= self.pieces.len) return error.TokenIdOutOfRange;
        return self.pieces[id];
    }

    pub fn encode(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        return self.encodeWithOptions(allocator, text, .{});
    }

    const LongNode = struct {
        tok: u32,
        prev: u32,
        next: u32,
        alive: bool,
    };

    const EncodeScratch = struct {
        work: std.ArrayList(u32) = .empty,
        nodes: std.ArrayList(LongNode) = .empty,
        heap: std.ArrayList(HeapPair) = .empty,
        batch_merged: std.ArrayList(u32) = .empty,

        fn deinit(self: *EncodeScratch, allocator: std.mem.Allocator) void {
            self.work.deinit(allocator);
            self.nodes.deinit(allocator);
            self.heap.deinit(allocator);
            self.batch_merged.deinit(allocator);
        }
    };

    pub fn encodeWithOptions(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        opts: EncodeOptions,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);
        if (text.len >= 32) {
            try ids.ensureTotalCapacity(allocator, text.len / 4 + 16);
        }

        var scratch: EncodeScratch = .{};
        defer scratch.deinit(allocator);

        var local_entries: [LocalWordCache.LARGE_SIZE]LocalWordCache.Entry = undefined;
        var local_cache_storage: LocalWordCache = undefined;
        const local_cache: ?*LocalWordCache = if (text.len >= 1024) blk: {
            local_cache_storage = LocalWordCache.initSlice(text, &local_entries);
            break :blk &local_cache_storage;
        } else if (text.len >= 64) blk: {
            local_cache_storage = LocalWordCache.initSlice(text, local_entries[0..LocalWordCache.SMALL_SIZE]);
            break :blk &local_cache_storage;
        } else null;

        if (opts.add_bos) {
            const bos = self.specials.bos_id orelse return error.MissingSpecialToken;
            try ids.append(allocator, bos);
        }

        try self.encodeWithAddedTokens(allocator, text, &ids, &scratch, local_cache, self.shared_cache);

        if (opts.add_eos) {
            const eos = self.specials.eos_id orelse return error.MissingSpecialToken;
            try ids.append(allocator, eos);
        }

        return ids.toOwnedSlice(allocator);
    }

    /// Reference uncached encoder bypassing the per-call word cache (used for parity & speedup tests).
    pub fn encodeUncached(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);

        var scratch: EncodeScratch = .{};
        defer scratch.deinit(allocator);

        try self.encodeWithAddedTokens(allocator, text, &ids, &scratch, null, null);
        return ids.toOwnedSlice(allocator);
    }

    /// Encodes `text` strictly through byte-level BPE without matching any special
    /// or added control tokens.
    pub fn encodeNoSpecial(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);
        if (text.len >= 32) {
            try ids.ensureTotalCapacity(allocator, text.len / 4 + 16);
        }

        var scratch: EncodeScratch = .{};
        defer scratch.deinit(allocator);

        var local_entries: [LocalWordCache.LARGE_SIZE]LocalWordCache.Entry = undefined;
        var local_cache_storage: LocalWordCache = undefined;
        const local_cache: ?*LocalWordCache = if (text.len >= 1024) blk: {
            local_cache_storage = LocalWordCache.initSlice(text, &local_entries);
            break :blk &local_cache_storage;
        } else if (text.len >= 64) blk: {
            local_cache_storage = LocalWordCache.initSlice(text, local_entries[0..LocalWordCache.SMALL_SIZE]);
            break :blk &local_cache_storage;
        } else null;

        try self.encodePlainSegment(allocator, text, &ids, &scratch, local_cache, self.shared_cache);
        return ids.toOwnedSlice(allocator);
    }

    /// Encodes `text` using byte-origin provenance `spans`. Only `.template` spans are
    /// scanned for `added_tokens` (true special-token boundaries); all non-special bytes
    /// across `.template`, `.input`, and `.assistant` spans are coalesced into contiguous
    /// `encodePlainSegment` runs so cross-boundary BPE merges (e.g. `<function=read`,
    /// `.\n`, `path>`, JSON `"key"`) stay bit-exact while `.input`/`.assistant` bytes
    /// can never activate special/added control tokens.
    pub fn encodeWithSpans(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        spans: []const PromptSpan,
        opts: EncodeOptions,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        if (spans.len == 0) {
            return self.encodeWithOptions(allocator, text, opts);
        }

        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);
        if (text.len >= 32) {
            try ids.ensureTotalCapacity(allocator, text.len / 4 + 16);
        }

        var scratch: EncodeScratch = .{};
        defer scratch.deinit(allocator);

        var local_entries: [LocalWordCache.LARGE_SIZE]LocalWordCache.Entry = undefined;
        var local_cache_storage: LocalWordCache = undefined;
        const local_cache: ?*LocalWordCache = if (text.len >= 1024) blk: {
            local_cache_storage = LocalWordCache.initSlice(text, &local_entries);
            break :blk &local_cache_storage;
        } else if (text.len >= 64) blk: {
            local_cache_storage = LocalWordCache.initSlice(text, local_entries[0..LocalWordCache.SMALL_SIZE]);
            break :blk &local_cache_storage;
        } else null;

        const cache_ptr: ?*EncodeWordCache = self.shared_cache;

        if (opts.add_bos) {
            const bos = self.specials.bos_id orelse return error.MissingSpecialToken;
            try ids.append(allocator, bos);
        }

        var plain_start: ?usize = null;
        var plain_end: usize = 0;

        var idx: usize = 0;
        while (idx < spans.len) {
            const first = spans[idx];
            if (first.start > text.len or first.len > text.len - first.start) {
                return error.UnknownToken;
            }
            idx += 1;
            if (first.len == 0) continue;

            if (plain_start) |ps| {
                if (first.start != plain_end) {
                    try self.encodePlainSegment(allocator, text[ps..plain_end], &ids, &scratch, local_cache, cache_ptr);
                    plain_start = null;
                }
            }

            if (first.origin != .template or self.added_tokens.len == 0) {
                if (plain_start == null) {
                    plain_start = first.start;
                }
                plain_end = first.start + first.len;
                continue;
            }

            // Coalesce contiguous `.template` spans so added tokens emitted across
            // adjacent template writes still match cleanly without crossing `.input`/`.assistant`.
            const tmpl_start = first.start;
            var tmpl_end = first.start + first.len;
            while (idx < spans.len) {
                const next = spans[idx];
                if (next.start > text.len or next.len > text.len - next.start) {
                    return error.UnknownToken;
                }
                if (next.origin != .template or next.start != tmpl_end) break;
                tmpl_end += next.len;
                idx += 1;
            }

            var scan: usize = tmpl_start;
            while (scan < tmpl_end) {
                const next_cand = self.findNextAddedCandidate(text[0..tmpl_end], scan);
                if (next_cand > scan) {
                    if (plain_start == null) plain_start = scan;
                    plain_end = next_cand;
                    scan = next_cand;
                    if (scan >= tmpl_end) break;
                }
                const bucket = self.added_buckets[text[scan]];
                var matched: ?AddedToken = null;
                if (bucket.len > 0) {
                    const rem = text[scan..tmpl_end];
                    for (self.added_tokens[bucket.start .. bucket.start + bucket.len]) |tok| {
                        if (rem.len >= tok.content.len and std.mem.eql(u8, rem[1..tok.content.len], tok.content[1..])) {
                            matched = tok;
                            break;
                        }
                    }
                }
                if (matched) |tok| {
                    if (plain_start) |ps| {
                        if (scan > ps) {
                            try self.encodePlainSegment(allocator, text[ps..scan], &ids, &scratch, local_cache, cache_ptr);
                        }
                        plain_start = null;
                    }
                    try ids.append(allocator, tok.id);
                    scan += tok.content.len;
                } else {
                    if (plain_start == null) {
                        plain_start = scan;
                    }
                    scan += 1;
                    plain_end = scan;
                }
            }
        }

        if (plain_start) |ps| {
            if (plain_end > ps) {
                try self.encodePlainSegment(allocator, text[ps..plain_end], &ids, &scratch, local_cache, cache_ptr);
            }
        }

        if (opts.add_eos) {
            const eos = self.specials.eos_id orelse return error.MissingSpecialToken;
            try ids.append(allocator, eos);
        }

        return ids.toOwnedSlice(allocator);
    }

    inline fn findNextAddedCandidate(self: *const BpeTokenizer, text: []const u8, start: usize) usize {
        if (self.added_first_byte_count == 1) {
            return std.mem.indexOfScalarPos(u8, text, start, self.added_first_bytes[0]) orelse text.len;
        }
        if (self.added_first_byte_count >= 2 and self.added_first_byte_count <= 8) {
            const Vec = @Vector(16, u8);
            const v0: Vec = @splat(self.added_first_bytes[0]);
            const v1: Vec = @splat(self.added_first_bytes[1]);
            const v2: Vec = @splat(self.added_first_bytes[2]);
            const v3: Vec = @splat(self.added_first_bytes[3]);
            const v4: Vec = @splat(self.added_first_bytes[4]);
            const v5: Vec = @splat(self.added_first_bytes[5]);
            const v6: Vec = @splat(self.added_first_bytes[6]);
            const v7: Vec = @splat(self.added_first_bytes[7]);
            const cnt = self.added_first_byte_count;
            var pos = start;
            while (pos + 16 <= text.len) : (pos += 16) {
                const chunk: Vec = text[pos..][0..16].*;
                var mask: u16 = @as(u16, @bitCast(chunk == v0)) | @as(u16, @bitCast(chunk == v1));
                if (cnt >= 3) mask |= @as(u16, @bitCast(chunk == v2));
                if (cnt >= 4) mask |= @as(u16, @bitCast(chunk == v3));
                if (cnt >= 5) mask |= @as(u16, @bitCast(chunk == v4));
                if (cnt >= 6) mask |= @as(u16, @bitCast(chunk == v5));
                if (cnt >= 7) mask |= @as(u16, @bitCast(chunk == v6));
                if (cnt == 8) mask |= @as(u16, @bitCast(chunk == v7));
                if (mask != 0) return pos + @ctz(mask);
            }
            while (pos < text.len) : (pos += 1) {
                if (self.added_first_byte_lut[text[pos]] != 0) return pos;
            }
            return text.len;
        }
        // >8 distinct added first-bytes: 8-byte unrolled branchless reduction over L1-resident 256B LUT.
        const lut = &self.added_first_byte_lut;
        var pos = start;
        while (pos + 8 <= text.len) : (pos += 8) {
            const any = lut[text[pos]] | lut[text[pos + 1]] | lut[text[pos + 2]] | lut[text[pos + 3]] |
                lut[text[pos + 4]] | lut[text[pos + 5]] | lut[text[pos + 6]] | lut[text[pos + 7]];
            if (any != 0) {
                inline for (0..8) |k| {
                    if (lut[text[pos + k]] != 0) return pos + k;
                }
            }
        }
        while (pos < text.len) : (pos += 1) {
            if (lut[text[pos]] != 0) return pos;
        }
        return text.len;
    }

    fn encodeWithAddedTokens(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        ids: *std.ArrayList(u32),
        scratch: *EncodeScratch,
        local_cache: ?*LocalWordCache,
        word_cache: ?*EncodeWordCache,
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        if (self.added_tokens.len == 0) {
            try self.encodePlainSegment(allocator, text, ids, scratch, local_cache, word_cache);
            return;
        }
        var seg_start: usize = 0;
        var scan: usize = 0;
        while (scan < text.len) {
            scan = self.findNextAddedCandidate(text, scan);
            if (scan >= text.len) break;
            const bucket = self.added_buckets[text[scan]];
            const rem = text[scan..];
            var matched: ?AddedToken = null;
            for (self.added_tokens[bucket.start .. bucket.start + bucket.len]) |tok| {
                if (rem.len >= tok.content.len and std.mem.eql(u8, rem[1..tok.content.len], tok.content[1..])) {
                    matched = tok;
                    break;
                }
            }
            if (matched) |tok| {
                if (scan > seg_start) {
                    try self.encodePlainSegment(allocator, text[seg_start..scan], ids, scratch, local_cache, word_cache);
                }
                try ids.append(allocator, tok.id);
                scan += tok.content.len;
                seg_start = scan;
            } else {
                scan += 1;
            }
        }
        if (seg_start < text.len) {
            try self.encodePlainSegment(allocator, text[seg_start..], ids, scratch, local_cache, word_cache);
        }
    }

    const PARALLEL_ENCODE_MIN_BYTES: usize = 64 * 1024;
    const PARALLEL_ENCODE_MAX_THREADS: usize = 6;

    /// Returns true iff splitting a plain BPE segment at `cut` (`0 < cut < segment.len`) is
    /// guaranteed to coincide with an exact pre-token boundary for both CL100K and GPT-2 regexes.
    inline fn isSafePlainSplitBoundary(segment: []const u8, cut: usize) bool {
        const prev = segment[cut - 1];
        const next_cls = ASCII_CLS[segment[cut]];
        if (prev == '\n' and (next_cls & (CLS_WS | CLS_NON_ASCII)) == 0) return true;
        if ((ASCII_CLS[prev] & CLS_LETTER) != 0 and (next_cls & (CLS_LETTER | CLS_NON_ASCII)) == 0) return true;
        return false;
    }

    fn findSafePlainSplitPoint(segment: []const u8, target: usize, min_pos: usize, max_pos: usize) ?usize {
        if (min_pos >= max_pos or max_pos > segment.len) return null;
        const clamped = @min(@max(target, min_pos), max_pos - 1);
        var radius: usize = 0;
        const max_radius: usize = @min(@as(usize, 4096), max_pos - min_pos);
        while (radius < max_radius) : (radius += 1) {
            if (clamped + radius < max_pos and isSafePlainSplitBoundary(segment, clamped + radius)) {
                return clamped + radius;
            }
            if (radius > 0 and clamped >= min_pos + radius and isSafePlainSplitBoundary(segment, clamped - radius)) {
                return clamped - radius;
            }
        }
        return null;
    }

    fn encodePlainSegmentSerial(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        segment: []const u8,
        out_ids: *std.ArrayList(u32),
        scratch: *EncodeScratch,
        local_cache: ?*LocalWordCache,
        word_cache: ?*EncodeWordCache,
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        var pos: usize = 0;
        while (pos < segment.len) {
            const end = nextPreTokenEnd(segment, pos, self.pre_tokenizer);
            try self.encodePreToken(allocator, segment[pos..end], out_ids, scratch, local_cache, word_cache);
            pos = end;
        }
    }

    const ParallelChunkTask = struct {
        tok: *const BpeTokenizer,
        segment: []const u8,
        word_cache: *EncodeWordCache,
        ids: std.ArrayList(u32) = .empty,
        err: ?(TokenizerError || std.mem.Allocator.Error) = null,

        fn run(self: *ParallelChunkTask) void {
            const alloc = self.tok.allocator;
            if (self.segment.len >= 32) {
                self.ids.ensureTotalCapacity(alloc, self.segment.len / 4 + 16) catch |e| {
                    self.err = e;
                    return;
                };
            }
            var scratch: EncodeScratch = .{};
            defer scratch.deinit(alloc);
            var local_entries: [LocalWordCache.LARGE_SIZE]LocalWordCache.Entry = undefined;
            var local_cache_storage = LocalWordCache.initSlice(self.segment, &local_entries);
            self.tok.encodePlainSegmentSerial(
                alloc,
                self.segment,
                &self.ids,
                &scratch,
                &local_cache_storage,
                self.word_cache,
            ) catch |e| {
                self.err = e;
            };
        }
    };

    fn encodePlainSegment(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        segment: []const u8,
        out_ids: *std.ArrayList(u32),
        scratch: *EncodeScratch,
        local_cache: ?*LocalWordCache,
        word_cache: ?*EncodeWordCache,
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        if (segment.len >= PARALLEL_ENCODE_MIN_BYTES) {
            if (word_cache) |wc| {
                const cpu_count = std.Thread.getCpuCount() catch 4;
                const desired: usize = @min(
                    PARALLEL_ENCODE_MAX_THREADS,
                    @min(cpu_count, segment.len / (PARALLEL_ENCODE_MIN_BYTES / 2)),
                );
                if (desired >= 2) {
                    var bounds: [PARALLEL_ENCODE_MAX_THREADS + 1]usize = undefined;
                    var num_chunks: usize = 0;
                    bounds[0] = 0;
                    var prev: usize = 0;
                    for (1..desired) |ci| {
                        const target = (segment.len * ci) / desired;
                        const min_p = prev + 1024;
                        const max_p = segment.len -| 1024;
                        if (min_p >= max_p) break;
                        if (findSafePlainSplitPoint(segment, target, min_p, max_p)) |cut| {
                            if (cut > prev and cut < segment.len) {
                                num_chunks += 1;
                                bounds[num_chunks] = cut;
                                prev = cut;
                            }
                        }
                    }
                    num_chunks += 1;
                    bounds[num_chunks] = segment.len;

                    if (num_chunks >= 2) {
                        var tasks: [PARALLEL_ENCODE_MAX_THREADS]ParallelChunkTask = undefined;
                        var threads: [PARALLEL_ENCODE_MAX_THREADS]?std.Thread = @splat(null);
                        for (0..num_chunks) |i| {
                            tasks[i] = .{
                                .tok = self,
                                .segment = segment[bounds[i]..bounds[i + 1]],
                                .word_cache = wc,
                            };
                        }
                        defer {
                            for (0..num_chunks) |i| {
                                if (threads[i]) |t| {
                                    t.join();
                                    threads[i] = null;
                                }
                            }
                            for (0..num_chunks) |i| {
                                tasks[i].ids.deinit(self.allocator);
                            }
                        }

                        // Spawn worker threads for chunks 1..num_chunks-1; calling thread handles chunk 0
                        // (plus any chunk whose thread spawn fails).
                        for (1..num_chunks) |i| {
                            threads[i] = std.Thread.spawn(.{}, ParallelChunkTask.run, .{&tasks[i]}) catch null;
                        }
                        tasks[0].run();
                        for (1..num_chunks) |i| {
                            if (threads[i] == null) tasks[i].run();
                        }
                        for (1..num_chunks) |i| {
                            if (threads[i]) |t| {
                                t.join();
                                threads[i] = null;
                            }
                        }

                        var total_new: usize = 0;
                        for (0..num_chunks) |i| {
                            if (tasks[i].err) |e| return e;
                            total_new += tasks[i].ids.items.len;
                        }
                        try out_ids.ensureUnusedCapacity(allocator, total_new);
                        for (0..num_chunks) |i| {
                            out_ids.appendSliceAssumeCapacity(tasks[i].ids.items);
                        }
                        return;
                    }
                }
            }
        }
        try self.encodePlainSegmentSerial(allocator, segment, out_ids, scratch, local_cache, word_cache);
    }

    fn encodePreToken(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        chunk: []const u8,
        out_ids: *std.ArrayList(u32),
        scratch: *EncodeScratch,
        local_cache: ?*LocalWordCache,
        word_cache: ?*EncodeWordCache,
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        if (chunk.len == 1) {
            const byte_id = self.byte_token_ids[chunk[0]] orelse return error.UnknownToken;
            try out_ids.append(allocator, byte_id);
            return;
        }

        const has_cache = (local_cache != null) or (word_cache != null);
        const h: u64 = if (has_cache) hashWord(chunk) else 0;

        if (local_cache) |lc| {
            if (try lc.lookupAndAppend(chunk, h, allocator, out_ids)) {
                return;
            }
        }

        if (word_cache) |wc| {
            const tok_start = out_ids.items.len;
            if (try wc.lookupAndAppend(chunk, h, allocator, out_ids)) {
                if (local_cache) |lc| {
                    lc.put(chunk, h, tok_start, out_ids.items[tok_start..]);
                }
                return;
            }
        }

        if (chunk.len == 2) {
            const t0 = self.byte_token_ids[chunk[0]] orelse return error.UnknownToken;
            const t1 = self.byte_token_ids[chunk[1]] orelse return error.UnknownToken;
            const tok_start = out_ids.items.len;
            if (self.merges.get(packPair(t0, t1))) |target| {
                const tok = [1]u32{target.merged_id};
                try out_ids.append(allocator, target.merged_id);
                if (local_cache) |lc| lc.put(chunk, h, tok_start, &tok);
                if (word_cache) |wc| wc.insert(self.allocator, chunk, h, &tok);
            } else {
                const toks = [2]u32{ t0, t1 };
                try out_ids.appendSlice(allocator, &toks);
                if (local_cache) |lc| lc.put(chunk, h, tok_start, &toks);
                if (word_cache) |wc| wc.insert(self.allocator, chunk, h, &toks);
            }
            return;
        }

        if (chunk.len <= 32) {
            try self.encodePreTokenShort(allocator, chunk, h, out_ids, local_cache, word_cache);
            return;
        }

        try self.encodePreTokenLong(allocator, chunk, h, out_ids, scratch, local_cache, word_cache);
    }

    /// Fast zero-alloc stack BPE merge loop for short pre-tokens (`3 <= chunk.len <= 32`).
    /// Caches adjacent pair merge ranks and only updates modified merge boundaries starting at `best_pos`.
    fn encodePreTokenShort(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        chunk: []const u8,
        h: u64,
        out_ids: *std.ArrayList(u32),
        local_cache: ?*LocalWordCache,
        word_cache: ?*EncodeWordCache,
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        const NO_MERGE: u32 = std.math.maxInt(u32);
        var toks: [32]u32 = undefined;
        var ranks: [32]u32 = undefined;
        var merged_ids: [32]u32 = undefined;
        var len: usize = chunk.len;

        for (chunk, 0..) |b, i| {
            toks[i] = self.byte_token_ids[b] orelse return error.UnknownToken;
        }

        for (0..len - 1) |i| {
            if (self.merges.get(packPair(toks[i], toks[i + 1]))) |target| {
                ranks[i] = target.rank;
                merged_ids[i] = target.merged_id;
            } else {
                ranks[i] = NO_MERGE;
            }
        }

        while (len > 1) {
            var best_rank: u32 = NO_MERGE;
            var best_pos: usize = 0;
            for (0..len - 1) |i| {
                if (ranks[i] < best_rank) {
                    best_rank = ranks[i];
                    best_pos = i;
                }
            }
            if (best_rank == NO_MERGE) break;

            const best_left = toks[best_pos];
            const best_right = toks[best_pos + 1];
            const best_merged = merged_ids[best_pos];

            // `best_pos` is guaranteed to be the leftmost occurrence of `best_rank`, so
            // `toks[0..best_pos]` and `ranks[0..best_pos-1]` remain untouched.
            var read_idx: usize = best_pos + 2;
            var write_idx: usize = best_pos + 1;
            toks[best_pos] = best_merged;
            const first_bit: u32 = @as(u32, 1) << @intCast(best_pos);
            var merged_mask: u32 = first_bit;
            while (read_idx < len) {
                if (read_idx + 1 < len and
                    toks[read_idx] == best_left and
                    toks[read_idx + 1] == best_right)
                {
                    toks[write_idx] = best_merged;
                    merged_mask |= (@as(u32, 1) << @intCast(write_idx));
                    write_idx += 1;
                    read_idx += 2;
                } else {
                    toks[write_idx] = toks[read_idx];
                    if (read_idx + 1 < len) {
                        ranks[write_idx] = ranks[read_idx];
                        merged_ids[write_idx] = merged_ids[read_idx];
                    }
                    write_idx += 1;
                    read_idx += 1;
                }
            }
            len = write_idx;

            if (len > 1) {
                if (merged_mask == first_bit) {
                    if (best_pos > 0) {
                        const j = best_pos - 1;
                        if (self.merges.get(packPair(toks[j], toks[j + 1]))) |target| {
                            ranks[j] = target.rank;
                            merged_ids[j] = target.merged_id;
                        } else {
                            ranks[j] = NO_MERGE;
                        }
                    }
                    if (best_pos + 1 < len) {
                        const j = best_pos;
                        if (self.merges.get(packPair(toks[j], toks[j + 1]))) |target| {
                            ranks[j] = target.rank;
                            merged_ids[j] = target.merged_id;
                        } else {
                            ranks[j] = NO_MERGE;
                        }
                    }
                } else {
                    const j_start = best_pos -| 1;
                    for (j_start..len - 1) |j| {
                        const touch: u32 = (@as(u32, 1) << @intCast(j)) | (@as(u32, 1) << @intCast(j + 1));
                        if ((merged_mask & touch) != 0) {
                            if (self.merges.get(packPair(toks[j], toks[j + 1]))) |target| {
                                ranks[j] = target.rank;
                                merged_ids[j] = target.merged_id;
                            } else {
                                ranks[j] = NO_MERGE;
                            }
                        }
                    }
                }
            }
        }

        const result = toks[0..len];
        const tok_start = out_ids.items.len;
        try out_ids.appendSlice(allocator, result);
        if (local_cache) |lc| lc.put(chunk, h, tok_start, result);
        if (word_cache) |wc| {
            wc.insert(self.allocator, chunk, h, result);
        }
    }

    const HeapPair = struct {
        rank: u32,
        pos: u32,
        merged_id: u32,
    };

    inline fn heapPairLess(a: HeapPair, b: HeapPair) bool {
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.pos < b.pos;
    }

    fn heapPush(heap: *std.ArrayList(HeapPair), allocator: std.mem.Allocator, item: HeapPair) std.mem.Allocator.Error!void {
        try heap.append(allocator, item);
        var i = heap.items.len - 1;
        while (i > 0) {
            const parent = (i - 1) >> 1;
            if (!heapPairLess(item, heap.items[parent])) break;
            heap.items[i] = heap.items[parent];
            i = parent;
        }
        heap.items[i] = item;
    }

    fn heapPop(heap: *std.ArrayList(HeapPair)) HeapPair {
        const top = heap.items[0];
        const last = heap.pop().?;
        const n = heap.items.len;
        if (n > 0) {
            var i: usize = 0;
            while (true) {
                const left = (i << 1) + 1;
                if (left >= n) break;
                const right = left + 1;
                var smallest = left;
                if (right < n and heapPairLess(heap.items[right], heap.items[left])) {
                    smallest = right;
                }
                if (!heapPairLess(heap.items[smallest], last)) break;
                heap.items[i] = heap.items[smallest];
                i = smallest;
            }
            heap.items[i] = last;
        }
        return top;
    }

    /// `O(L log L)` doubly-linked list + min-heap BPE merge loop for long pre-tokens (`chunk.len > 32`).
    /// Reuses caller-owned `scratch` buffers to eliminate per-word heap allocations, and
    /// batch-pops all same-rank entries left-to-right before pushing newly formed neighbor pairs so
    /// merge order stays 100% bit-exact even on arbitrary non-monotonic synthetic merge tables.
    fn encodePreTokenLong(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        chunk: []const u8,
        h: u64,
        out_ids: *std.ArrayList(u32),
        scratch: *EncodeScratch,
        local_cache: ?*LocalWordCache,
        word_cache: ?*EncodeWordCache,
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        const NONE: u32 = std.math.maxInt(u32);
        const n = chunk.len;

        scratch.nodes.clearRetainingCapacity();
        try scratch.nodes.resize(allocator, n);
        const nodes = scratch.nodes.items;

        for (chunk, 0..) |b, i| {
            const byte_id = self.byte_token_ids[b] orelse return error.UnknownToken;
            nodes[i] = .{
                .tok = byte_id,
                .prev = if (i == 0) NONE else @intCast(i - 1),
                .next = if (i + 1 < n) @intCast(i + 1) else NONE,
                .alive = true,
            };
        }

        scratch.heap.clearRetainingCapacity();
        try scratch.heap.ensureTotalCapacity(allocator, n);
        const heap = &scratch.heap;

        for (0..n - 1) |i| {
            if (self.merges.get(packPair(nodes[i].tok, nodes[i + 1].tok))) |target| {
                try heapPush(heap, allocator, .{
                    .rank = target.rank,
                    .pos = @intCast(i),
                    .merged_id = target.merged_id,
                });
            }
        }

        const batch_merged = &scratch.batch_merged;

        while (heap.items.len > 0) {
            const first = heapPop(heap);
            const p0 = first.pos;
            if (!nodes[p0].alive) continue;
            const q0 = nodes[p0].next;
            if (q0 == NONE or !nodes[q0].alive) continue;

            const cur_target = self.merges.get(packPair(nodes[p0].tok, nodes[q0].tok)) orelse continue;
            if (cur_target.rank != first.rank) continue;

            const best_rank = first.rank;
            const best_left = nodes[p0].tok;
            const best_right = nodes[q0].tok;
            const best_merged = cur_target.merged_id;

            batch_merged.clearRetainingCapacity();

            // Merge first occurrence.
            nodes[p0].tok = best_merged;
            const after0 = nodes[q0].next;
            nodes[p0].next = after0;
            if (after0 != NONE) nodes[after0].prev = p0;
            nodes[q0].alive = false;
            try batch_merged.append(allocator, p0);

            // Merge all remaining non-overlapping occurrences of the same rank in strict left-to-right order.
            while (heap.items.len > 0 and heap.items[0].rank == best_rank) {
                const entry = heapPop(heap);
                const p = entry.pos;
                if (!nodes[p].alive) continue;
                const q = nodes[p].next;
                if (q == NONE or !nodes[q].alive) continue;
                if (nodes[p].tok != best_left or nodes[q].tok != best_right) continue;

                nodes[p].tok = best_merged;
                const after = nodes[q].next;
                nodes[p].next = after;
                if (after != NONE) nodes[after].prev = p;
                nodes[q].alive = false;
                try batch_merged.append(allocator, p);
            }

            // Push newly created neighbor pairs after the entire same-rank batch has merged.
            for (batch_merged.items) |p| {
                const lp = nodes[p].prev;
                if (lp != NONE and nodes[lp].alive) {
                    if (self.merges.get(packPair(nodes[lp].tok, nodes[p].tok))) |target| {
                        try heapPush(heap, allocator, .{
                            .rank = target.rank,
                            .pos = lp,
                            .merged_id = target.merged_id,
                        });
                    }
                }
                const rp = nodes[p].next;
                if (rp != NONE and nodes[rp].alive) {
                    if (self.merges.get(packPair(nodes[p].tok, nodes[rp].tok))) |target| {
                        try heapPush(heap, allocator, .{
                            .rank = target.rank,
                            .pos = p,
                            .merged_id = target.merged_id,
                        });
                    }
                }
            }
        }

        scratch.work.clearRetainingCapacity();
        var cur: u32 = 0;
        while (cur != NONE) : (cur = nodes[cur].next) {
            try scratch.work.append(allocator, nodes[cur].tok);
        }

        const tok_start = out_ids.items.len;
        try out_ids.appendSlice(allocator, scratch.work.items);

        if (local_cache) |lc| lc.put(chunk, h, tok_start, scratch.work.items);
        if (word_cache) |wc| {
            wc.insert(self.allocator, chunk, h, scratch.work.items);
        }
    }

    inline fn appendDecodedPieceAssumeCapacity(out: *std.ArrayList(u8), piece: []const u8) void {
        var pos: usize = 0;
        while (pos < piece.len) {
            const b = piece[pos];
            if (b < 0x80) {
                const start = pos;
                pos += 1;
                while (pos < piece.len and piece[pos] < 0x80) : (pos += 1) {}
                out.appendSliceAssumeCapacity(piece[start..pos]);
                continue;
            }
            if (b >= 0xC2 and b <= 0xC5 and pos + 1 < piece.len) {
                const b1 = piece[pos + 1];
                if ((b1 & 0xC0) == 0x80) {
                    const cp: u21 = (@as(u21, b & 0x1F) << 6) | @as(u21, b1 & 0x3F);
                    if (cp < MAX_MAPPED_CP) {
                        if (CP_TO_BYTE[cp]) |raw_byte| {
                            out.appendAssumeCapacity(raw_byte);
                            pos += 2;
                            continue;
                        }
                    }
                }
            }
            const dc = decodeCharAt(piece, pos);
            if (dc.valid_utf8) {
                if (unicodeCodepointToByte(dc.cp)) |raw_byte| {
                    out.appendAssumeCapacity(raw_byte);
                    pos += dc.len;
                    continue;
                }
            }
            out.appendSliceAssumeCapacity(piece[pos .. pos + dc.len]);
            pos += dc.len;
        }
    }

    /// O(1) zero-allocation lookup of the pre-decoded UTF-8/raw byte slice for a single token ID.
    pub inline fn decodeTokenSlice(
        self: *const BpeTokenizer,
        id: u32,
        skip_special: bool,
    ) TokenizerError![]const u8 {
        if (id >= self.pieces.len) return error.TokenIdOutOfRange;
        if (skip_special and self.is_special[id]) return &.{};
        return self.decoded_slab[self.decoded_offsets[id]..self.decoded_offsets[id + 1]];
    }

    /// Zero-allocation helper decoding a single token ID into a caller-reusable buffer
    /// (preserves special/added token bytes; used by `VocabByteTable.init`).
    pub fn decodeSingleTokenInto(
        self: *const BpeTokenizer,
        id: u32,
        allocator: std.mem.Allocator,
        out: *std.ArrayList(u8),
    ) (TokenizerError || std.mem.Allocator.Error)![]const u8 {
        const bytes = try self.decodeTokenSlice(id, false);
        out.clearRetainingCapacity();
        try out.ensureTotalCapacity(allocator, bytes.len);
        out.appendSliceAssumeCapacity(bytes);
        return out.items;
    }

    /// Appends decoded bytes for `ids` into caller-owned `out` using exact-size pre-allocation
    /// over the pre-decoded byte slab (zero per-token UTF-8/byte-level unmapping).
    pub fn decodeInto(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
        opts: DecodeOptions,
        out: *std.ArrayList(u8),
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        var total_bytes: usize = 0;
        const vocab_len = self.pieces.len;
        const offsets = self.decoded_offsets;
        for (ids) |id| {
            if (id >= vocab_len) return error.TokenIdOutOfRange;
            if (opts.skip_special_tokens and self.is_special[id]) continue;
            total_bytes += offsets[id + 1] - offsets[id];
        }

        try out.ensureUnusedCapacity(allocator, total_bytes);
        const slab = self.decoded_slab;
        for (ids) |id| {
            if (opts.skip_special_tokens and self.is_special[id]) continue;
            out.appendSliceAssumeCapacity(slab[offsets[id]..offsets[id + 1]]);
        }
    }

    pub fn decode(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
    ) (TokenizerError || std.mem.Allocator.Error)![]u8 {
        return self.decodeWithOptions(allocator, ids, .{});
    }

    pub fn decodeWithOptions(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
        opts: DecodeOptions,
    ) (TokenizerError || std.mem.Allocator.Error)![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        try self.decodeInto(allocator, ids, opts, &out);
        return out.toOwnedSlice(allocator);
    }
};

test "bpe_tokenizer: streaming zero-DOM load, flat merge table, pre-decoded slab, parallel >=64KiB encode" {
    const allocator = std.testing.allocator;

    // Build a valid byte-level BPE tokenizer JSON with all 256 single-byte tokens,
    // real merges, and 9 distinct added-token first bytes (exercising both <=8 SIMD and >8 LUT paths).
    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(allocator);
    try json_buf.appendSlice(allocator, "{\"model\":{\"type\":\"BPE\",\"vocab\":{");

    for (0..256) |b| {
        if (b > 0) try json_buf.append(allocator, ',');
        var ubuf: [4]u8 = undefined;
        const s = byteToUtf8(@intCast(b), &ubuf);
        try json_buf.append(allocator, '"');
        for (s) |ch| {
            switch (ch) {
                '"' => try json_buf.appendSlice(allocator, "\\\""),
                '\\' => try json_buf.appendSlice(allocator, "\\\\"),
                else => try json_buf.append(allocator, ch),
            }
        }
        var id_buf: [24]u8 = undefined;
        const id_s = std.fmt.bufPrint(&id_buf, "\":{d}", .{b}) catch unreachable;
        try json_buf.appendSlice(allocator, id_s);
    }
    try json_buf.appendSlice(allocator,
        \\,"he":256,"ll":257,"lo":258,"hello":259,"wo":260,"rl":261,"ld":262,"world":263,"th":264,"the":265},
        \\"merges":["h e","l l","l o","he ll","hell o","w o","r l","l d","wo rl","t h","th e"]},
        \\"pre_tokenizer":{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}},
        \\"added_tokens":[
        \\{"id":266,"content":"<|im_start|>","special":true},
        \\{"id":267,"content":"[INST]","special":true},
        \\{"id":268,"content":"{SYS}","special":true},
        \\{"id":269,"content":"|SEP|","special":true},
        \\{"id":270,"content":"#TAG#","special":true},
        \\{"id":271,"content":"@USR@","special":true},
        \\{"id":272,"content":"$END$","special":true},
        \\{"id":273,"content":"%BOS%","special":true},
        \\{"id":274,"content":"~EOS~","special":true}
        \\]}
    );

    var bpe = try BpeTokenizer.initFromJsonBytes(allocator, json_buf.items);
    defer bpe.deinit();
    try std.testing.expect(bpe.added_first_byte_count > 8);
    try std.testing.expectEqualStrings("hello", try bpe.decodeTokenSlice(259, true));
    try std.testing.expectEqualStrings("", try bpe.decodeTokenSlice(266, true));
    try std.testing.expectEqualStrings("<|im_start|>", try bpe.decodeTokenSlice(266, false));

    // Construct a >68 KiB prompt with prose, contractions, JSON, newlines, and added tokens.
    var prompt: std.ArrayList(u8) = .empty;
    defer prompt.deinit(allocator);
    for (0..1100) |i| {
        if (i % 40 == 0) try prompt.appendSlice(allocator, "<|im_start|>user\n");
        if (i % 53 == 0) try prompt.appendSlice(allocator, "[INST]{SYS}|SEP|#TAG#@USR@$END$%BOS%~EOS~");
        try prompt.appendSlice(allocator, "hello world! it's the quick brown fox 123456 {\"key\":\"value\",\"n\":42}\n");
    }
    try std.testing.expect(prompt.items.len >= 68 * 1024);

    const par_ids = try bpe.encode(allocator, prompt.items);
    defer allocator.free(par_ids);
    const ref_ids = try bpe.encodeUncached(allocator, prompt.items);
    defer allocator.free(ref_ids);
    try std.testing.expectEqualSlices(u32, ref_ids, par_ids);

    // Verify decodeInto parity with decodeWithOptions.
    const dec_owned = try bpe.decodeWithOptions(allocator, par_ids[0..64], .{ .skip_special_tokens = true });
    defer allocator.free(dec_owned);
    var dec_buf: std.ArrayList(u8) = .empty;
    defer dec_buf.deinit(allocator);
    try bpe.decodeInto(allocator, par_ids[0..64], .{ .skip_special_tokens = true }, &dec_buf);
    try std.testing.expectEqualStrings(dec_owned, dec_buf.items);

    // Exercise clock partial eviction in `EncodeWordCache` directly.
    var shard_cache = EncodeWordCache{};
    defer shard_cache.deinit(allocator);
    const hot_word = "hot_word_retained";
    const hot_h = hashWord(hot_word);
    const hot_toks = [_]u32{ 259, 263 };
    shard_cache.insert(allocator, hot_word, hot_h, &hot_toks);

    var tmp_ids: std.ArrayList(u32) = .empty;
    defer tmp_ids.deinit(allocator);
    var inserted: usize = 0;
    var n: usize = 0;
    const target_shard = (hot_h >> 16) & (WORD_CACHE_SHARDS - 1);
    while (inserted < WORD_CACHE_SHARD_MAX_ENTRIES + 64) : (n += 1) {
        var wbuf: [32]u8 = undefined;
        const w = std.fmt.bufPrint(&wbuf, "cold_{d}", .{n}) catch unreachable;
        const wh = hashWord(w);
        if (((wh >> 16) & (WORD_CACHE_SHARDS - 1)) != target_shard) continue;
        const t = [_]u32{@intCast(n & 0xFF)};
        shard_cache.insert(allocator, w, wh, &t);
        if (inserted < 150) {
            tmp_ids.clearRetainingCapacity();
            try std.testing.expect(try shard_cache.lookupAndAppend(w, wh, allocator, &tmp_ids));
        }
        if (inserted == WORD_CACHE_SHARD_MAX_ENTRIES - 2) {
            tmp_ids.clearRetainingCapacity();
            try std.testing.expect(try shard_cache.lookupAndAppend(hot_word, hot_h, allocator, &tmp_ids));
        }
        inserted += 1;
    }
    try std.testing.expect(shard_cache.shardForHash(hot_h).slots.items.len >= 151);
    try std.testing.expect(shard_cache.shardForHash(hot_h).slots.items.len < WORD_CACHE_SHARD_MAX_ENTRIES);
    tmp_ids.clearRetainingCapacity();
    try std.testing.expect(try shard_cache.lookupAndAppend(hot_word, hot_h, allocator, &tmp_ids));
    try std.testing.expectEqualSlices(u32, &hot_toks, tmp_ids.items);
}

test "bpe_tokenizer: PieceIndexTable, pair-array merges, and JSON unicode escapes" {
    const allocator = std.testing.allocator;
    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(allocator);
    try json_buf.appendSlice(allocator, "{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (0..256) |b| {
        var ubuf: [4]u8 = undefined;
        const enc_b = byteToUtf8(@intCast(b), &ubuf);
        if (b > 0) try json_buf.append(allocator, ',');
        try json_buf.append(allocator, '"');
        for (enc_b) |ch| {
            switch (ch) {
                '"' => try json_buf.appendSlice(allocator, "\\\""),
                '\\' => try json_buf.appendSlice(allocator, "\\\\"),
                else => try json_buf.append(allocator, ch),
            }
        }
        var id_buf: [16]u8 = undefined;
        try json_buf.appendSlice(allocator, std.fmt.bufPrint(&id_buf, "\":{d}", .{b}) catch unreachable);
    }
    // Include \u0120 (Ġ = GPT-2 encoded space) and surrogate-pair emoji in vocab, plus ["a","b"] array merges.
    try json_buf.appendSlice(allocator,
        \\,"\u0120hi":256,"\u0120h":257,"hi":258,"\uD83D\uDE00":259
        \\},"merges":[
        \\["\u0120","h"],
        \\["\u0120h","i"],
        \\["h","i"]
        \\]}}
    );

    var bpe = try BpeTokenizer.initFromJsonBytes(allocator, json_buf.items);
    defer bpe.deinit();

    try std.testing.expectEqual(@as(usize, 260), bpe.vocabSize());
    try std.testing.expectEqual(@as(usize, 3), bpe.mergeCount());
    try std.testing.expectEqual(@as(?u32, 256), bpe.piece_to_id.get(bpe.pieces, "\xC4\xA0hi"));
    try std.testing.expectEqual(@as(?u32, 259), bpe.piece_to_id.get(bpe.pieces, "\xF0\x9F\x98\x80"));

    const ids = try bpe.encode(allocator, " hi");
    defer allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{256}, ids);
    try std.testing.expectEqualStrings(" hi", try bpe.decodeTokenSlice(256, true));
}
