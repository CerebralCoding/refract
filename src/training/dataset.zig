const std = @import("std");
const Io = std.Io;
const model = @import("../model/mod.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;

pub const RFDS_MAGIC: [4]u8 = .{ 'R', 'F', 'D', 'S' };
pub const RFDS_VERSION: u32 = 1;
pub const RFDS_HEADER_SIZE: usize = 64;
const IO_CHUNK_BYTES: usize = 64 * 1024 * 1024;

pub const DatasetError = error{
    InvalidMagic,
    UnsupportedVersion,
    CorruptShard,
    ChecksumMismatch,
    VocabMismatch,
    EmptyDataset,
    MmapFailed,
    TokenOutOfRange,
    InsufficientTokens,
};

pub const ShardHeader = struct {
    version: u32,
    vocab_size: u32,
    eos_token_id: u32,
    token_count: u64,
    sha256: [32]u8,
};

fn writeU32Le(dst: []u8, val: u32) void {
    std.mem.writeInt(u32, dst[0..4], val, .little);
}

fn writeU64Le(dst: []u8, val: u64) void {
    std.mem.writeInt(u64, dst[0..8], val, .little);
}

fn readU32Le(src: []const u8) u32 {
    return std.mem.readInt(u32, src[0..4], .little);
}

fn readU64Le(src: []const u8) u64 {
    return std.mem.readInt(u64, src[0..8], .little);
}

fn strLessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

/// Computes SHA-256 over the first 32 header bytes concatenated with the raw little-endian `u32` token payload.
pub fn computeShardSha256(header_prefix: *const [32]u8, payload_bytes: []const u8) [32]u8 {
    var hasher = Sha256.init(.{});
    hasher.update(header_prefix);
    hasher.update(payload_bytes);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return digest;
}

/// Atomically writes a validated `RFDS` v1 binary token shard (`.rftd`) to `out_path`.
/// Uses a sibling `.tmp` file + rename so crashes never leave a truncated shard.
pub fn writeTokenShardFile(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    tokens: []const u32,
    vocab_size: u32,
    eos_token_id: u32,
) !ShardHeader {
    if (tokens.len == 0) return error.EmptyDataset;
    if (vocab_size > 0) {
        for (tokens) |t| {
            if (t >= vocab_size) return error.TokenOutOfRange;
        }
    }

    const payload_bytes: []const u8 = std.mem.sliceAsBytes(tokens);

    var header: [RFDS_HEADER_SIZE]u8 = @splat(0);
    @memcpy(header[0..4], &RFDS_MAGIC);
    writeU32Le(header[4..8], RFDS_VERSION);
    writeU32Le(header[8..12], vocab_size);
    writeU32Le(header[12..16], eos_token_id);
    writeU64Le(header[16..24], @intCast(tokens.len));
    writeU64Le(header[24..32], 0);
    const digest = computeShardSha256(header[0..32], payload_bytes);
    @memcpy(header[32..64], &digest);

    if (std.fs.path.dirname(out_path)) |parent| {
        if (parent.len > 0) {
            try Io.Dir.cwd().createDirPath(io, parent);
        }
    }

    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp", .{out_path});
    defer allocator.free(tmp_path);

    {
        var file = try Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
        errdefer {
            file.close(io);
            Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
        }
        var offset: u64 = 0;
        try file.writePositionalAll(io, &header, offset);
        offset += header.len;

        var sent: usize = 0;
        while (sent < payload_bytes.len) {
            const chunk_len: usize = @min(payload_bytes.len - sent, IO_CHUNK_BYTES);
            try file.writePositionalAll(io, payload_bytes[sent .. sent + chunk_len], offset);
            sent += chunk_len;
            offset += @intCast(chunk_len);
        }
        try file.sync(io);
        file.close(io);
    }

    try Io.Dir.cwd().rename(tmp_path, Io.Dir.cwd(), out_path, io);

    return .{
        .version = RFDS_VERSION,
        .vocab_size = vocab_size,
        .eos_token_id = eos_token_id,
        .token_count = @intCast(tokens.len),
        .sha256 = digest,
    };
}

const MappedShard = struct {
    mapping: []align(std.heap.page_size_min) u8,
    tokens: []const u32,
    header: ?ShardHeader,

    fn deinit(self: *MappedShard) void {
        if (self.mapping.len > 0) {
            std.posix.munmap(self.mapping);
        }
        self.* = undefined;
    }
};

/// Zero-copy `mmap`-backed dataset over one or more `.rftd` (`RFDS` v1) or raw `.bin` (`u32` LE) token shards.
pub const TokenShardDataset = struct {
    allocator: std.mem.Allocator,
    shards: []MappedShard,
    total_tokens: u64,
    vocab_size: u32,
    eos_token_id: u32,

    pub fn openPath(
        allocator: std.mem.Allocator,
        io: Io,
        path: []const u8,
        expected_vocab_size: ?u32,
        verify_checksum: bool,
    ) !TokenShardDataset {
        var file_paths: std.ArrayList([]u8) = .empty;
        defer {
            for (file_paths.items) |p| allocator.free(p);
            file_paths.deinit(allocator);
        }

        if (Io.Dir.cwd().openDir(io, path, .{ .iterate = true })) |opened_dir| {
            var dir = opened_dir;
            defer dir.close(io);
            var it = dir.iterate();
            while (try it.next(io)) |entry| {
                if (entry.kind != .file) continue;
                if (!std.mem.endsWith(u8, entry.name, ".rftd") and !std.mem.endsWith(u8, entry.name, ".bin")) continue;
                const full = try std.fs.path.join(allocator, &.{ path, entry.name });
                try file_paths.append(allocator, full);
            }
            std.mem.sort([]u8, file_paths.items, {}, struct {
                fn cmp(_: void, a: []u8, b: []u8) bool {
                    return strLessThan({}, a, b);
                }
            }.cmp);
        } else |_| {
            try file_paths.append(allocator, try allocator.dupe(u8, path));
        }

        if (file_paths.items.len == 0) return error.EmptyDataset;

        const shards = try allocator.alloc(MappedShard, file_paths.items.len);
        var loaded: usize = 0;
        errdefer {
            for (shards[0..loaded]) |*s| s.deinit();
            allocator.free(shards);
        }

        var total_tokens: u64 = 0;
        var resolved_vocab: u32 = expected_vocab_size orelse 0;
        var resolved_eos: u32 = 0;

        for (file_paths.items, 0..) |fp, idx| {
            const sh = try openSingleShard(io, fp, expected_vocab_size, verify_checksum);
            shards[idx] = sh;
            loaded += 1;
            total_tokens += @intCast(sh.tokens.len);
            if (sh.header) |hdr| {
                if (resolved_vocab == 0) {
                    resolved_vocab = hdr.vocab_size;
                } else if (hdr.vocab_size != 0 and hdr.vocab_size != resolved_vocab) {
                    return error.VocabMismatch;
                }
                if (resolved_eos == 0) resolved_eos = hdr.eos_token_id;
            }
        }

        if (total_tokens == 0) return error.EmptyDataset;

        return .{
            .allocator = allocator,
            .shards = shards,
            .total_tokens = total_tokens,
            .vocab_size = resolved_vocab,
            .eos_token_id = resolved_eos,
        };
    }

    pub fn deinit(self: *TokenShardDataset) void {
        for (self.shards) |*s| s.deinit();
        self.allocator.free(self.shards);
        self.* = undefined;
    }

    /// Total non-overlapping or strided windows of length `seq_len` contained wholly inside shards.
    pub fn totalWindows(self: *const TokenShardDataset, seq_len: usize, stride: usize) u64 {
        if (seq_len < 2 or stride == 0) return 0;
        var count: u64 = 0;
        for (self.shards) |*s| {
            if (s.tokens.len >= seq_len) {
                count += @intCast(((s.tokens.len - seq_len) / stride) + 1);
            }
        }
        return count;
    }

    /// Returns a zero-copy `[]const u32` window directly inside the `mmap`'d shard for `window_idx`.
    pub fn windowSlice(self: *const TokenShardDataset, window_idx: u64, seq_len: usize, stride: usize) DatasetError![]const u32 {
        if (seq_len < 2 or stride == 0) return error.InsufficientTokens;
        var rem = window_idx;
        for (self.shards) |*s| {
            if (s.tokens.len < seq_len) continue;
            const n_win: u64 = @intCast(((s.tokens.len - seq_len) / stride) + 1);
            if (rem < n_win) {
                const start: usize = @intCast(rem * @as(u64, @intCast(stride)));
                return s.tokens[start .. start + seq_len];
            }
            rem -= n_win;
        }
        return error.InsufficientTokens;
    }

    /// Collects up to `max_windows` contiguous zero-copy slices (useful for validation windows).
    pub fn collectWindowSlices(
        self: *const TokenShardDataset,
        allocator: std.mem.Allocator,
        seq_len: usize,
        stride: usize,
        max_windows: usize,
    ) ![]const []const u32 {
        const total = self.totalWindows(seq_len, stride);
        if (total == 0) return error.InsufficientTokens;
        const limit: usize = if (max_windows > 0) @min(@as(usize, @intCast(total)), max_windows) else @intCast(total);
        const out = try allocator.alloc([]const u32, limit);
        errdefer allocator.free(out);
        if (self.shards.len > 1 and limit < total) {
            // Evenly stratify across multi-shard corpora so capped subsets preserve domain mix.
            for (0..limit) |i| {
                const wi: u64 = (@as(u64, @intCast(i)) * total) / @as(u64, @intCast(limit));
                out[i] = try self.windowSlice(wi, seq_len, stride);
            }
        } else {
            for (0..limit) |wi| {
                out[wi] = try self.windowSlice(@intCast(wi), seq_len, stride);
            }
        }
        return out;
    }
};

fn openSingleShard(
    io: Io,
    path: []const u8,
    expected_vocab_size: ?u32,
    verify_checksum: bool,
) !MappedShard {
    var file = try Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);

    const stat = try file.stat(io);
    const file_size: u64 = stat.size;
    if (file_size == 0) return error.EmptyDataset;

    const map_len: usize = @intCast(file_size);
    const raw_map = std.posix.mmap(
        null,
        map_len,
        .{ .READ = true },
        .{ .TYPE = .SHARED },
        file.handle,
        0,
    ) catch return error.MmapFailed;
    errdefer std.posix.munmap(raw_map);

    const is_rftd = std.mem.endsWith(u8, path, ".rftd") or
        (raw_map.len >= 4 and std.mem.eql(u8, raw_map[0..4], &RFDS_MAGIC));

    if (is_rftd) {
        if (raw_map.len < RFDS_HEADER_SIZE) return error.CorruptShard;
        if (!std.mem.eql(u8, raw_map[0..4], &RFDS_MAGIC)) return error.InvalidMagic;
        const version = readU32Le(raw_map[4..8]);
        if (version != RFDS_VERSION) return error.UnsupportedVersion;
        const vocab_size = readU32Le(raw_map[8..12]);
        const eos_token_id = readU32Le(raw_map[12..16]);
        const token_count = readU64Le(raw_map[16..24]);
        const reserved = readU64Le(raw_map[24..32]);
        if (reserved != 0 or token_count == 0) return error.CorruptShard;

        const expected_payload_bytes = std.math.mul(u64, token_count, @sizeOf(u32)) catch return error.CorruptShard;
        if (expected_payload_bytes + RFDS_HEADER_SIZE != file_size) return error.CorruptShard;

        if (expected_vocab_size) |ev| {
            if (vocab_size != 0 and vocab_size != ev) return error.VocabMismatch;
        }

        var expected_sha: [32]u8 = undefined;
        @memcpy(&expected_sha, raw_map[32..64]);
        const payload = raw_map[RFDS_HEADER_SIZE..];
        if (verify_checksum) {
            const actual_sha = computeShardSha256(raw_map[0..32], payload);
            if (!std.mem.eql(u8, &actual_sha, &expected_sha)) return error.ChecksumMismatch;
        }

        const tok_ptr: [*]const u32 = @ptrCast(@alignCast(payload.ptr));
        return .{
            .mapping = raw_map,
            .tokens = tok_ptr[0..@intCast(token_count)],
            .header = .{
                .version = version,
                .vocab_size = vocab_size,
                .eos_token_id = eos_token_id,
                .token_count = token_count,
                .sha256 = expected_sha,
            },
        };
    }

    // Raw little-endian `u32` `.bin` shard.
    if ((raw_map.len % @sizeOf(u32)) != 0) return error.CorruptShard;
    const token_count: usize = raw_map.len / @sizeOf(u32);
    if (token_count == 0) return error.EmptyDataset;
    const tok_ptr: [*]const u32 = @ptrCast(@alignCast(raw_map.ptr));
    return .{
        .mapping = raw_map,
        .tokens = tok_ptr[0..token_count],
        .header = null,
    };
}

fn splitmix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn gcdU64(a_in: u64, b_in: u64) u64 {
    var a = a_in;
    var b = b_in;
    while (b != 0) {
        const t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/// Deterministic, bijective, O(1)-state epoch-shuffled window selector.
/// Every window in `[0, total_windows)` is visited exactly once per epoch before repeating,
/// and resuming from a saved `cursor: u64` continues on the exact next window without RAM tables.
pub fn permutedWindowIndex(cursor: u64, total_windows: u64, seed: u64) u64 {
    std.debug.assert(total_windows > 0);
    if (total_windows == 1) return 0;

    const epoch: u64 = cursor / total_windows;
    const pos: u64 = cursor % total_windows;

    const h0 = splitmix64(seed ^ ((epoch +% 1) *% 0x9e3779b97f4a7c15));
    const offset: u64 = (h0 +% epoch) % total_windows;
    var step: u64 = splitmix64(h0 ^ 0xd1b54a32d192ed03) % total_windows;
    if (step == 0) step = 1;
    while (gcdU64(step, total_windows) != 1) {
        step += 1;
        if (step >= total_windows) step = 1;
    }

    const mul_mod: u64 = @intCast((@as(u128, pos) * @as(u128, step) + @as(u128, offset)) % @as(u128, total_windows));
    return mul_mod;
}

fn isPackableCodeOrTextFile(name: []const u8) bool {
    const exts = [_][]const u8{
        ".txt",   ".md",   ".json", ".jsonl",
        ".zig",   ".c",    ".h",    ".m",
        ".metal", ".rs",   ".py",   ".go",
        ".ts",    ".js",   ".swift", ".cpp",
    };
    for (exts) |ext| {
        if (std.mem.endsWith(u8, name, ext)) return true;
    }
    return false;
}

fn appendChatTurn(
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    role: []const u8,
    content: []const u8,
    reasoning: ?[]const u8,
) !void {
    try buf.appendSlice(allocator, "<|im_start|>");
    try buf.appendSlice(allocator, role);
    try buf.append(allocator, '\n');
    if (reasoning) |r| {
        if (r.len > 0) {
            try buf.appendSlice(allocator, "<think>\n");
            try buf.appendSlice(allocator, r);
            try buf.appendSlice(allocator, "\n</think>\n");
        }
    }
    try buf.appendSlice(allocator, content);
    try buf.appendSlice(allocator, "<|im_end|>\n");
}

fn mapShareGptRole(raw_role: []const u8) []const u8 {
    if (std.mem.eql(u8, raw_role, "human")) return "user";
    if (std.mem.eql(u8, raw_role, "gpt")) return "assistant";
    return raw_role;
}

/// Formats a structured JSON row (prose `text`/`content`/`code`, QA `query`+`answer` or
/// `instruction`+[`input`]+`output`, or multi-turn `messages`/`conversations`) into `out_buf`.
/// Returns `true` if non-empty text was extracted.
pub fn formatStructuredRow(
    allocator: std.mem.Allocator,
    obj: std.json.ObjectMap,
    out_buf: *std.ArrayList(u8),
) !bool {
    out_buf.clearRetainingCapacity();

    // 1. Multi-turn ChatML: `messages` ([{role, content, reasoning_content?}]) or `conversations` ([{from, value}])
    if (obj.get("messages") orelse obj.get("conversations")) |arr_v| {
        if (arr_v == .array and arr_v.array.items.len > 0) {
            for (arr_v.array.items) |msg| {
                if (msg != .object) continue;
                const role_v = msg.object.get("role") orelse msg.object.get("from") orelse continue;
                const content_v = msg.object.get("content") orelse msg.object.get("value") orelse continue;
                if (role_v != .string or content_v != .string) continue;
                if (role_v.string.len == 0 or content_v.string.len == 0) continue;
                const reasoning_opt: ?[]const u8 = if (msg.object.get("reasoning_content") orelse msg.object.get("thinking")) |rv|
                    (if (rv == .string and rv.string.len > 0) rv.string else null)
                else
                    null;
                try appendChatTurn(allocator, out_buf, mapShareGptRole(role_v.string), content_v.string, reasoning_opt);
            }
            if (out_buf.items.len > 0) return true;
        }
    }

    // 2. Instruction/QA pairs: `query`+`answer` (CodeFeedback) or `instruction`+[`input`]+`output`
    if (obj.get("query")) |qv| {
        if (obj.get("answer")) |av| {
            if (qv == .string and av == .string and qv.string.len > 0 and av.string.len > 0) {
                try appendChatTurn(allocator, out_buf, "user", qv.string, null);
                try appendChatTurn(allocator, out_buf, "assistant", av.string, null);
                return true;
            }
        }
    }
    if (obj.get("instruction")) |iv| {
        if (obj.get("output") orelse obj.get("response")) |ov| {
            if (iv == .string and ov == .string and iv.string.len > 0 and ov.string.len > 0) {
                try out_buf.appendSlice(allocator, "<|im_start|>user\n");
                try out_buf.appendSlice(allocator, iv.string);
                if (obj.get("input")) |inp_v| {
                    if (inp_v == .string and inp_v.string.len > 0) {
                        try out_buf.appendSlice(allocator, "\n\n");
                        try out_buf.appendSlice(allocator, inp_v.string);
                    }
                }
                try out_buf.appendSlice(allocator, "<|im_end|>\n");
                try appendChatTurn(allocator, out_buf, "assistant", ov.string, null);
                return true;
            }
        }
    }

    // 3. Raw prose or code text: `text`, `content`, `code`, `func_code_string`
    const raw_fields = [_][]const u8{ "text", "content", "code", "func_code_string" };
    for (raw_fields) |field| {
        if (obj.get(field)) |fv| {
            if (fv == .string and fv.string.len > 0) {
                try out_buf.appendSlice(allocator, fv.string);
                return true;
            }
        }
    }

    return false;
}

const PACK_MAX_WORKERS: usize = 16;
const PACK_JSONL_PAR_MIN_BYTES: usize = 16 * 1024;
const PACK_JSON_ROWS_PAR_MIN: usize = 32;

fn packJsonlRange(
    tok: *const model.BpeTokenizer,
    chunk: []const u8,
    eos_token_id: u32,
    out_alloc: std.mem.Allocator,
    out_tokens: *std.ArrayList(u32),
) !void {
    var line_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer line_arena.deinit();
    var row_text_buf: std.ArrayList(u8) = .empty;
    defer row_text_buf.deinit(std.heap.page_allocator);

    var line_it = std.mem.splitScalar(u8, chunk, '\n');
    while (line_it.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \r\t");
        if (trimmed.len == 0) continue;
        _ = line_arena.reset(.retain_capacity);
        const sa = line_arena.allocator();
        const parsed = std.json.parseFromSlice(std.json.Value, sa, trimmed, .{}) catch continue;
        if (parsed.value != .object) continue;
        row_text_buf.clearRetainingCapacity();
        if (try formatStructuredRow(std.heap.page_allocator, parsed.value.object, &row_text_buf)) {
            const ids = try tok.encode(sa, row_text_buf.items);
            try out_tokens.ensureUnusedCapacity(out_alloc, ids.len + 1);
            out_tokens.appendSliceAssumeCapacity(ids);
            out_tokens.appendAssumeCapacity(eos_token_id);
        }
    }
}

fn packJsonlParallel(
    allocator: std.mem.Allocator,
    tok: *const model.BpeTokenizer,
    raw: []const u8,
    eos_token_id: u32,
    all_tokens: *std.ArrayList(u32),
) !void {
    const cpu_count: usize = std.Thread.getCpuCount() catch 1;
    const max_workers: usize = if (raw.len >= PACK_JSONL_PAR_MIN_BYTES and cpu_count > 1)
        @min(cpu_count, PACK_MAX_WORKERS)
    else
        1;

    if (max_workers <= 1) {
        try packJsonlRange(tok, raw, eos_token_id, allocator, all_tokens);
        return;
    }

    // Split `raw` into up to `max_workers` newline-aligned byte slices.
    var starts: [PACK_MAX_WORKERS]usize = @splat(0);
    var ends: [PACK_MAX_WORKERS]usize = @splat(0);
    var num_chunks: usize = 0;
    const target_chunk = (raw.len + max_workers - 1) / max_workers;
    var pos: usize = 0;
    while (pos < raw.len and num_chunks < max_workers) {
        starts[num_chunks] = pos;
        if (num_chunks + 1 == max_workers or pos + target_chunk >= raw.len) {
            ends[num_chunks] = raw.len;
            pos = raw.len;
        } else {
            const split_at = std.mem.indexOfScalarPos(u8, raw, pos + target_chunk, '\n');
            if (split_at) |nl| {
                ends[num_chunks] = nl + 1;
                pos = nl + 1;
            } else {
                ends[num_chunks] = raw.len;
                pos = raw.len;
            }
        }
        num_chunks += 1;
    }

    if (num_chunks <= 1) {
        try packJsonlRange(tok, raw, eos_token_id, allocator, all_tokens);
        return;
    }

    const WorkerSlot = struct {
        tok: *const model.BpeTokenizer,
        chunk: []const u8,
        eos_token_id: u32,
        tokens: std.ArrayList(u32) = .empty,
        err: ?anyerror = null,

        fn run(slot: *@This()) void {
            packJsonlRange(slot.tok, slot.chunk, slot.eos_token_id, std.heap.page_allocator, &slot.tokens) catch |e| {
                slot.err = e;
            };
        }
    };

    var slots: [PACK_MAX_WORKERS]WorkerSlot = undefined;
    for (0..num_chunks) |i| {
        slots[i] = .{
            .tok = tok,
            .chunk = raw[starts[i]..ends[i]],
            .eos_token_id = eos_token_id,
        };
    }
    defer {
        for (0..num_chunks) |i| slots[i].tokens.deinit(std.heap.page_allocator);
    }

    var handles: [PACK_MAX_WORKERS]?std.Thread = @splat(null);
    for (1..num_chunks) |i| {
        handles[i] = std.Thread.spawn(.{}, WorkerSlot.run, .{&slots[i]}) catch blk: {
            WorkerSlot.run(&slots[i]);
            break :blk null;
        };
    }
    WorkerSlot.run(&slots[0]);
    for (handles[1..num_chunks]) |h| {
        if (h) |th| th.join();
    }

    var total_new: usize = 0;
    for (0..num_chunks) |i| {
        if (slots[i].err) |e| return e;
        total_new += slots[i].tokens.items.len;
    }
    try all_tokens.ensureUnusedCapacity(allocator, total_new);
    for (0..num_chunks) |i| {
        all_tokens.appendSliceAssumeCapacity(slots[i].tokens.items);
    }
}

fn packJsonRowsRange(
    tok: *const model.BpeTokenizer,
    items: []const std.json.Value,
    eos_token_id: u32,
    out_alloc: std.mem.Allocator,
    out_tokens: *std.ArrayList(u32),
) !void {
    var row_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer row_arena.deinit();
    var row_text_buf: std.ArrayList(u8) = .empty;
    defer row_text_buf.deinit(std.heap.page_allocator);

    for (items) |item| {
        if (item != .object) continue;
        const row_v = item.object.get("row") orelse continue;
        if (row_v != .object) continue;
        _ = row_arena.reset(.retain_capacity);
        const sa = row_arena.allocator();
        row_text_buf.clearRetainingCapacity();
        if (try formatStructuredRow(std.heap.page_allocator, row_v.object, &row_text_buf)) {
            const ids = try tok.encode(sa, row_text_buf.items);
            try out_tokens.ensureUnusedCapacity(out_alloc, ids.len + 1);
            out_tokens.appendSliceAssumeCapacity(ids);
            out_tokens.appendAssumeCapacity(eos_token_id);
        }
    }
}

fn packJsonRowsParallel(
    allocator: std.mem.Allocator,
    tok: *const model.BpeTokenizer,
    items: []const std.json.Value,
    eos_token_id: u32,
    all_tokens: *std.ArrayList(u32),
) !void {
    const cpu_count: usize = std.Thread.getCpuCount() catch 1;
    const num_workers: usize = if (items.len >= PACK_JSON_ROWS_PAR_MIN and cpu_count > 1)
        @min(cpu_count, @min(PACK_MAX_WORKERS, (items.len + 7) / 8))
    else
        1;

    if (num_workers <= 1) {
        try packJsonRowsRange(tok, items, eos_token_id, allocator, all_tokens);
        return;
    }

    const WorkerSlot = struct {
        tok: *const model.BpeTokenizer,
        items: []const std.json.Value,
        eos_token_id: u32,
        tokens: std.ArrayList(u32) = .empty,
        err: ?anyerror = null,

        fn run(slot: *@This()) void {
            packJsonRowsRange(slot.tok, slot.items, slot.eos_token_id, std.heap.page_allocator, &slot.tokens) catch |e| {
                slot.err = e;
            };
        }
    };

    var slots: [PACK_MAX_WORKERS]WorkerSlot = undefined;
    var active: usize = 0;
    const chunk = (items.len + num_workers - 1) / num_workers;
    for (0..num_workers) |i| {
        const s = i * chunk;
        if (s >= items.len) break;
        const e = @min(items.len, s + chunk);
        slots[i] = .{
            .tok = tok,
            .items = items[s..e],
            .eos_token_id = eos_token_id,
        };
        active += 1;
    }
    defer {
        for (0..active) |i| slots[i].tokens.deinit(std.heap.page_allocator);
    }

    var handles: [PACK_MAX_WORKERS]?std.Thread = @splat(null);
    for (1..active) |i| {
        handles[i] = std.Thread.spawn(.{}, WorkerSlot.run, .{&slots[i]}) catch blk: {
            WorkerSlot.run(&slots[i]);
            break :blk null;
        };
    }
    WorkerSlot.run(&slots[0]);
    for (handles[1..active]) |h| {
        if (h) |th| th.join();
    }

    var total_new: usize = 0;
    for (0..active) |i| {
        if (slots[i].err) |e| return e;
        total_new += slots[i].tokens.items.len;
    }
    try all_tokens.ensureUnusedCapacity(allocator, total_new);
    for (0..active) |i| {
        all_tokens.appendSliceAssumeCapacity(slots[i].tokens.items);
    }
}

fn packSingleFileInto(
    io: Io,
    fp: []const u8,
    tok: *const model.BpeTokenizer,
    eos_token_id: u32,
    out_alloc: std.mem.Allocator,
    out_tokens: *std.ArrayList(u32),
    parallel_inner: bool,
) !void {
    const raw = try Io.Dir.cwd().readFileAlloc(io, fp, out_alloc, .unlimited);
    defer out_alloc.free(raw);

    if (std.mem.endsWith(u8, fp, ".json")) {
        var parsed = try std.json.parseFromSlice(std.json.Value, out_alloc, raw, .{});
        defer parsed.deinit();
        if (parsed.value == .object) {
            if (parsed.value.object.get("rows")) |rows_v| {
                if (rows_v == .array) {
                    if (parallel_inner) {
                        try packJsonRowsParallel(out_alloc, tok, rows_v.array.items, eos_token_id, out_tokens);
                    } else {
                        try packJsonRowsRange(tok, rows_v.array.items, eos_token_id, out_alloc, out_tokens);
                    }
                    return;
                }
            }
        }
    } else if (std.mem.endsWith(u8, fp, ".jsonl")) {
        if (parallel_inner) {
            try packJsonlParallel(out_alloc, tok, raw, eos_token_id, out_tokens);
        } else {
            try packJsonlRange(tok, raw, eos_token_id, out_alloc, out_tokens);
        }
        return;
    }

    if (raw.len > 0) {
        const ids = try tok.encode(out_alloc, raw);
        defer out_alloc.free(ids);
        try out_tokens.ensureUnusedCapacity(out_alloc, ids.len + 1);
        out_tokens.appendSliceAssumeCapacity(ids);
        out_tokens.appendAssumeCapacity(eos_token_id);
    }
}

/// Tokenizes plain-text/code files, JSONL records, or Hugging Face JSON rows
/// (`{"rows":[{"row":{...}}]}` supporting prose `text`/`content`/`code`, QA `query`+`answer` /
/// `instruction`+`output`, and multi-turn `messages`/`conversations` formatted in Qwen3 ChatML)
/// from a file or directory using `BpeTokenizer` and writes a packed `RFDS` v1 shard.
pub fn packInputToTokenShard(
    allocator: std.mem.Allocator,
    io: Io,
    input_path: []const u8,
    tok: *const model.BpeTokenizer,
    out_path: []const u8,
    eos_token_id: u32,
) !ShardHeader {
    var paths: std.ArrayList([]u8) = .empty;
    defer {
        for (paths.items) |p| allocator.free(p);
        paths.deinit(allocator);
    }

    if (Io.Dir.cwd().openDir(io, input_path, .{ .iterate = true })) |opened_dir| {
        var dir = opened_dir;
        defer dir.close(io);
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (!isPackableCodeOrTextFile(entry.name)) continue;
            try paths.append(allocator, try std.fs.path.join(allocator, &.{ input_path, entry.name }));
        }
        std.mem.sort([]u8, paths.items, {}, struct {
            fn cmp(_: void, a: []u8, b: []u8) bool {
                return strLessThan({}, a, b);
            }
        }.cmp);
    } else |_| {
        try paths.append(allocator, try allocator.dupe(u8, input_path));
    }

    if (paths.items.len == 0) return error.EmptyDataset;

    var all_tokens: std.ArrayList(u32) = .empty;
    defer all_tokens.deinit(allocator);

    const cpu_count: usize = std.Thread.getCpuCount() catch 1;
    if (paths.items.len == 1 or cpu_count <= 1) {
        for (paths.items) |fp| {
            try packSingleFileInto(io, fp, tok, eos_token_id, allocator, &all_tokens, true);
        }
    } else {
        // Process multiple files concurrently with atomic work stealing, preserving sorted file order.
        const n_files = paths.items.len;
        const per_file = try allocator.alloc(std.ArrayList(u32), n_files);
        for (per_file) |*list| list.* = .empty;
        defer {
            for (per_file) |*list| list.deinit(std.heap.page_allocator);
            allocator.free(per_file);
        }
        const per_file_err = try allocator.alloc(?anyerror, n_files);
        @memset(per_file_err, null);
        defer allocator.free(per_file_err);

        var next_idx = std.atomic.Value(usize).init(0);
        const FileWorker = struct {
            io: Io,
            paths: []const []u8,
            tok: *const model.BpeTokenizer,
            eos_token_id: u32,
            per_file: []std.ArrayList(u32),
            per_file_err: []?anyerror,
            next_idx: *std.atomic.Value(usize),

            fn run(ctx: @This()) void {
                while (true) {
                    const idx = ctx.next_idx.fetchAdd(1, .monotonic);
                    if (idx >= ctx.paths.len) break;
                    packSingleFileInto(
                        ctx.io,
                        ctx.paths[idx],
                        ctx.tok,
                        ctx.eos_token_id,
                        std.heap.page_allocator,
                        &ctx.per_file[idx],
                        false,
                    ) catch |e| {
                        ctx.per_file_err[idx] = e;
                    };
                }
            }
        };

        const num_workers = @min(cpu_count, @min(PACK_MAX_WORKERS, n_files));
        const worker_ctx = FileWorker{
            .io = io,
            .paths = paths.items,
            .tok = tok,
            .eos_token_id = eos_token_id,
            .per_file = per_file,
            .per_file_err = per_file_err,
            .next_idx = &next_idx,
        };
        var handles: [PACK_MAX_WORKERS]?std.Thread = @splat(null);
        for (1..num_workers) |t| {
            handles[t] = std.Thread.spawn(.{}, FileWorker.run, .{worker_ctx}) catch null;
        }
        FileWorker.run(worker_ctx);
        for (handles[1..num_workers]) |h| {
            if (h) |th| th.join();
        }

        var total_tokens: usize = 0;
        for (0..n_files) |i| {
            if (per_file_err[i]) |e| return e;
            total_tokens += per_file[i].items.len;
        }
        try all_tokens.ensureUnusedCapacity(allocator, total_tokens);
        for (0..n_files) |i| {
            all_tokens.appendSliceAssumeCapacity(per_file[i].items);
        }
    }

    if (all_tokens.items.len == 0) return error.EmptyDataset;
    const vocab_size: u32 = @intCast(tok.vocabSize());
    return writeTokenShardFile(allocator, io, out_path, all_tokens.items, vocab_size, eos_token_id);
}
