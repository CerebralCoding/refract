const std = @import("std");
const Io = std.Io;

pub const VISION_CACHE_CAPACITY: usize = 8;
pub const VISION_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;

pub const VisionCacheKey = struct {
    hash0: u64,
    hash1: u64,
    size: u64,
    mtime_ns: i96,

    pub fn fromDataUri(uri: []const u8) VisionCacheKey {
        return .{
            .hash0 = std.hash.Wyhash.hash(0, uri),
            .hash1 = std.hash.Wyhash.hash(0x9e3779b97f4a7c15, uri),
            .size = uri.len,
            .mtime_ns = 0,
        };
    }

    pub fn fromFileMeta(path: []const u8, size: u64, mtime_ns: i96) VisionCacheKey {
        return .{
            .hash0 = std.hash.Wyhash.hash(0x517cc1b727220a95, path),
            .hash1 = std.hash.Wyhash.hash(0x94d049bb133111eb, path),
            .size = size,
            .mtime_ns = mtime_ns,
        };
    }

    pub fn fromUri(io: Io, trimmed_uri: []const u8) ?VisionCacheKey {
        if (trimmed_uri.len >= 5 and std.ascii.startsWithIgnoreCase(trimmed_uri, "data:")) {
            return fromDataUri(trimmed_uri);
        }
        if (trimmed_uri.len > 0 and trimmed_uri[0] == '/') {
            const st = Io.Dir.cwd().statFile(io, trimmed_uri, .{}) catch return null;
            return fromFileMeta(trimmed_uri, st.size, st.mtime.nanoseconds);
        }
        return null;
    }

    pub fn eql(a: VisionCacheKey, b: VisionCacheKey) bool {
        return a.hash0 == b.hash0 and a.hash1 == b.hash1 and a.size == b.size and a.mtime_ns == b.mtime_ns;
    }
};

pub const CachedVisionEmbed = struct {
    allocator: std.mem.Allocator,
    embeddings: []f32,
    num_tokens: usize,
    out_hidden_size: usize,
    grid_t: usize = 1,
    grid_h_merged: usize = 0,
    grid_w_merged: usize = 0,

    pub fn deinit(self: *CachedVisionEmbed) void {
        if (self.embeddings.len > 0) self.allocator.free(self.embeddings);
        self.embeddings = &.{};
    }
};

/// Thread-safe bounded LRU cache of projected ViT embeddings keyed by raw image data URI
/// hash or local file `(path, size, mtime)`. Multi-turn multimodal requests that resend
/// the same image skip base64 decoding, Apple ImageIO decoding, resizing, and Metal ViT
/// inference completely.
pub const VisionEmbedCache = struct {
    const Entry = struct {
        valid: bool = false,
        key: VisionCacheKey = .{ .hash0 = 0, .hash1 = 0, .size = 0, .mtime_ns = 0 },
        embeddings: []f32 = &.{},
        num_tokens: usize = 0,
        out_hidden_size: usize = 0,
        grid_t: usize = 1,
        grid_h_merged: usize = 0,
        grid_w_merged: usize = 0,
        last_used: u64 = 0,
    };

    allocator: std.mem.Allocator,
    mutex: Io.Mutex = .init,
    entries: [VISION_CACHE_CAPACITY]Entry = @splat(.{}),
    total_bytes: usize = 0,
    clock: u64 = 0,
    hits: std.atomic.Value(u64) = .init(0),
    misses: std.atomic.Value(u64) = .init(0),

    pub fn init(allocator: std.mem.Allocator) VisionEmbedCache {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *VisionEmbedCache) void {
        for (&self.entries) |*e| {
            if (e.valid and e.embeddings.len > 0) {
                self.allocator.free(e.embeddings);
            }
            e.* = .{};
        }
        self.total_bytes = 0;
    }

    pub fn lookup(
        self: *VisionEmbedCache,
        io: Io,
        out_alloc: std.mem.Allocator,
        key: VisionCacheKey,
    ) std.mem.Allocator.Error!?CachedVisionEmbed {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        for (&self.entries) |*e| {
            if (e.valid and e.key.eql(key)) {
                self.clock +%= 1;
                e.last_used = self.clock;
                _ = self.hits.fetchAdd(1, .monotonic);
                const copy = try out_alloc.dupe(f32, e.embeddings);
                return .{
                    .allocator = out_alloc,
                    .embeddings = copy,
                    .num_tokens = e.num_tokens,
                    .out_hidden_size = e.out_hidden_size,
                    .grid_t = e.grid_t,
                    .grid_h_merged = e.grid_h_merged,
                    .grid_w_merged = e.grid_w_merged,
                };
            }
        }
        _ = self.misses.fetchAdd(1, .monotonic);
        return null;
    }

    pub fn insert(
        self: *VisionEmbedCache,
        io: Io,
        key: VisionCacheKey,
        embeddings: []const f32,
        num_tokens: usize,
        out_hidden_size: usize,
        grid_t: usize,
        grid_h_merged: usize,
        grid_w_merged: usize,
    ) std.mem.Allocator.Error!void {
        const entry_bytes = embeddings.len * @sizeOf(f32);
        if (entry_bytes == 0 or entry_bytes > VISION_CACHE_MAX_BYTES) return;

        const owned = try self.allocator.dupe(f32, embeddings);
        errdefer self.allocator.free(owned);

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        // Replace existing matching key in-place if present.
        for (&self.entries) |*e| {
            if (e.valid and e.key.eql(key)) {
                self.total_bytes -|= e.embeddings.len * @sizeOf(f32);
                if (e.embeddings.len > 0) self.allocator.free(e.embeddings);
                e.* = .{};
                break;
            }
        }

        // Evict LRU entries until byte budget allows the new entry.
        while (self.total_bytes + entry_bytes > VISION_CACHE_MAX_BYTES) {
            var oldest_idx: ?usize = null;
            var oldest_clk: u64 = std.math.maxInt(u64);
            for (&self.entries, 0..) |*e, idx| {
                if (e.valid and e.last_used < oldest_clk) {
                    oldest_clk = e.last_used;
                    oldest_idx = idx;
                }
            }
            const vic = oldest_idx orelse break;
            self.total_bytes -|= self.entries[vic].embeddings.len * @sizeOf(f32);
            if (self.entries[vic].embeddings.len > 0) self.allocator.free(self.entries[vic].embeddings);
            self.entries[vic] = .{};
        }

        // Pick an empty slot or evict LRU slot.
        var victim: usize = 0;
        var oldest: u64 = std.math.maxInt(u64);
        for (&self.entries, 0..) |*e, idx| {
            if (!e.valid) {
                victim = idx;
                break;
            }
            if (e.last_used < oldest) {
                oldest = e.last_used;
                victim = idx;
            }
        }
        if (self.entries[victim].valid) {
            self.total_bytes -|= self.entries[victim].embeddings.len * @sizeOf(f32);
            if (self.entries[victim].embeddings.len > 0) self.allocator.free(self.entries[victim].embeddings);
        }

        self.clock +%= 1;
        self.entries[victim] = .{
            .valid = true,
            .key = key,
            .embeddings = owned,
            .num_tokens = num_tokens,
            .out_hidden_size = out_hidden_size,
            .grid_t = grid_t,
            .grid_h_merged = grid_h_merged,
            .grid_w_merged = grid_w_merged,
            .last_used = self.clock,
        };
        self.total_bytes += entry_bytes;
    }
};
