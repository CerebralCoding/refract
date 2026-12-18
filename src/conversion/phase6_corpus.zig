const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const model = @import("../model/mod.zig");
const serve = @import("../serve/mod.zig");
const calibrate = @import("calibrate.zig");
const phase3_eval = @import("phase3_eval.zig");
const phase4_corpus = @import("phase4_corpus.zig");
const phase5_corpus = @import("phase5_corpus.zig");
const phase5_confirm_builder = @import("phase5_confirm_builder.zig");

pub const ChatTokenRole = phase5_corpus.ChatTokenRole;
pub const WindowPackingKind = phase5_corpus.WindowPackingKind;
pub const GroupKeyKind = phase5_corpus.GroupKeyKind;

pub const PHASE6_SCHEMA_VERSION: u32 = 4;
pub const PHASE6_SPLIT_SEED: []const u8 = "refract-phase6-split-v1-20261218";
pub const DEFAULT_PHASE6_OUT_DIR: []const u8 = "zig-out/phase6-corpus";
pub const DEFAULT_PHASE6_ACQ_DIR: []const u8 = "zig-out/hf-cache/refract-phase6/acquisition";
pub const DEFAULT_P4_BASE_DIR: []const u8 = phase5_confirm_builder.DEFAULT_P4_BASE_DIR;
pub const DEFAULT_P5_CONFIRM_DIR: []const u8 = phase5_confirm_builder.DEFAULT_CONFIRM_OUT_DIR;
pub const DEFAULT_QWEN38_HF_DIR: []const u8 = phase5_confirm_builder.DEFAULT_QWEN38_HF_DIR;

/// Fail-closed disk-space floor (32 GiB default) before corpus acquisition/writes or large RFRT exports.
pub const DEFAULT_MIN_FREE_DISK_GIB: u64 = 32;
pub const DEFAULT_MIN_FREE_DISK_BYTES: u64 = DEFAULT_MIN_FREE_DISK_GIB * 1024 * 1024 * 1024;
/// Upper bound on raw Phase VI downloaded acquisition cache size (12 GiB default).
pub const MAX_ACQUISITION_CACHE_BYTES: u64 = 12 * 1024 * 1024 * 1024;

pub fn gibToBytesSat(gib: u64) u64 {
    return std.math.mul(u64, gib, 1024 * 1024 * 1024) catch std.math.maxInt(u64);
}

/// Prefix cap in UTF-8 bytes when loading raw candidate documents.
/// Raised from Phase V's 700 KB to 1.3 MB so full 128K-token prose/science books fit cleanly.
pub const MAX_DOC_CHAR_PREFIX_128K: usize = 1_300_000;

/// Winnowing parameters: 13-token shingles with window `w = 32`.
/// Mathematical guarantee: ANY contiguous matching span of `>= w + k - 1 = 44` tokens
/// between a prior P1-P5 document and a Phase VI candidate shares at least one fingerprint.
pub const WINNOW_SHINGLE_K: usize = 13;
pub const WINNOW_WINDOW_W: usize = 32;
pub const WINNOW_GUARANTEED_SPAN: usize = WINNOW_SHINGLE_K + WINNOW_WINDOW_W - 1; // 44

/// Verified pinned dataset revisions (zero remote dataset code execution).
pub const REV_FINEWEB_EDU: []const u8 = phase5_confirm_builder.REV_FINEWEB_EDU;
pub const REV_DOLMA: []const u8 = phase5_confirm_builder.REV_DOLMA;
pub const REV_STACK_V2: []const u8 = "611ef38fbfab78b65b38be47e870e4b3d70de038";
pub const REV_FINEMATH: []const u8 = phase5_confirm_builder.REV_FINEMATH;
pub const REV_OASST1: []const u8 = phase5_confirm_builder.REV_OASST1;
pub const REV_FINEWEB2: []const u8 = phase5_confirm_builder.REV_FINEWEB2;

pub const Phase6CorpusError = error{
    ProtectedHistoricalPath,
    PriorLeakDetected,
    CrossPartitionLeakDetected,
    PackedLongContextForbidden,
    InsufficientLongContextDomains,
    InsufficientWindows,
    InvalidManifest,
    ManifestHashMismatch,
    HoldoutAccessForbidden,
    InvalidTokensFile,
    HttpFetchFailed,
    EmptyCorpus,
    InsufficientDiskSpace,
    DiskSpaceQueryFailed,
    AcquisitionBudgetExceeded,
    UnsafeCleanupPath,
};

pub const Phase6Partition = enum(u8) {
    fit,
    dev,
    holdout,

    pub const ALL = [_]Phase6Partition{ .fit, .dev, .holdout };

    pub fn parse(s: []const u8) ?Phase6Partition {
        if (std.mem.eql(u8, s, "fit")) return .fit;
        if (std.mem.eql(u8, s, "dev")) return .dev;
        if (std.mem.eql(u8, s, "holdout")) return .holdout;
        return null;
    }

    pub fn idx(self: Phase6Partition) usize {
        return @intFromEnum(self);
    }
};

/// 7 coherent domains: 6 core Phase IV/V domains + dedicated `scientific_papers` (Dolma `pes2o`)
/// so 16K/32K/64K/128K contiguous suites have >=3 rich, non-degenerate coherent domains
/// (`dolma_books`, `scientific_papers`, `code`, plus `fineweb_edu`/`math`/`multilingual` where long docs exist).
pub const Phase6Domain = enum(u8) {
    fineweb_edu,
    dolma_books,
    scientific_papers,
    code,
    math,
    chat,
    multilingual,

    pub const ALL = [_]Phase6Domain{
        .fineweb_edu,
        .dolma_books,
        .scientific_papers,
        .code,
        .math,
        .chat,
        .multilingual,
    };

    pub fn parse(s: []const u8) ?Phase6Domain {
        if (std.mem.eql(u8, s, "fineweb_edu")) return .fineweb_edu;
        if (std.mem.eql(u8, s, "dolma_books") or std.mem.eql(u8, s, "dolma_prose")) return .dolma_books;
        if (std.mem.eql(u8, s, "scientific_papers") or std.mem.eql(u8, s, "pes2o")) return .scientific_papers;
        if (std.mem.eql(u8, s, "code")) return .code;
        if (std.mem.eql(u8, s, "math")) return .math;
        if (std.mem.eql(u8, s, "chat")) return .chat;
        if (std.mem.eql(u8, s, "multilingual")) return .multilingual;
        return null;
    }

    pub fn idx(self: Phase6Domain) usize {
        return @intFromEnum(self);
    }

    pub fn isCode(self: Phase6Domain) bool {
        return self == .code;
    }

    pub fn targetShareShort(self: Phase6Domain) f64 {
        return switch (self) {
            .fineweb_edu => 0.22,
            .dolma_books => 0.18,
            .scientific_papers => 0.15,
            .code => 0.18,
            .math => 0.10,
            .chat => 0.10,
            .multilingual => 0.07,
        };
    }
};

pub const Phase6SuiteId = enum(u8) {
    ctx_1k,
    ctx_4k,
    ctx_16k,
    ctx_32k,
    ctx_64k,
    ctx_128k,

    pub const ALL = [_]Phase6SuiteId{
        .ctx_1k,
        .ctx_4k,
        .ctx_16k,
        .ctx_32k,
        .ctx_64k,
        .ctx_128k,
    };

    pub fn name(self: Phase6SuiteId) []const u8 {
        return switch (self) {
            .ctx_1k => "1k",
            .ctx_4k => "4k",
            .ctx_16k => "16k",
            .ctx_32k => "32k",
            .ctx_64k => "64k",
            .ctx_128k => "128k",
        };
    }

    pub fn promptLen(self: Phase6SuiteId) usize {
        return switch (self) {
            .ctx_1k => 1024,
            .ctx_4k => 4096,
            .ctx_16k => 16384,
            .ctx_32k => 32768,
            .ctx_64k => 65536,
            .ctx_128k => 131072,
        };
    }

    pub fn contLen(self: Phase6SuiteId) usize {
        _ = self;
        return 512;
    }

    /// Strict Phase VI rule: ZERO packed short documents for long-context suites (>= 16K).
    pub fn allowPackedChat(self: Phase6SuiteId) bool {
        return self == .ctx_1k or self == .ctx_4k;
    }

    /// Minimum distinct coherent domains required in formal dev/holdout suites.
    pub fn minRequiredDomains(self: Phase6SuiteId) usize {
        return switch (self) {
            .ctx_1k, .ctx_4k => 6,
            .ctx_16k, .ctx_32k, .ctx_64k, .ctx_128k => 3,
        };
    }
};

pub const Phase6SuiteSpec = struct {
    id: Phase6SuiteId,
    name: []const u8,
    prompt_len: usize,
    cont_len: usize,
    target_windows: usize,
    allow_packed_chat: bool,
    min_required_domains: usize,
};

pub fn defaultPhase6SuiteSpecs() [Phase6SuiteId.ALL.len]Phase6SuiteSpec {
    return .{
        .{ .id = .ctx_1k, .name = "1k", .prompt_len = 1024, .cont_len = 512, .target_windows = 42, .allow_packed_chat = true, .min_required_domains = 6 },
        .{ .id = .ctx_4k, .name = "4k", .prompt_len = 4096, .cont_len = 512, .target_windows = 42, .allow_packed_chat = true, .min_required_domains = 6 },
        .{ .id = .ctx_16k, .name = "16k", .prompt_len = 16384, .cont_len = 512, .target_windows = 24, .allow_packed_chat = false, .min_required_domains = 3 },
        .{ .id = .ctx_32k, .name = "32k", .prompt_len = 32768, .cont_len = 512, .target_windows = 15, .allow_packed_chat = false, .min_required_domains = 3 },
        .{ .id = .ctx_64k, .name = "64k", .prompt_len = 65536, .cont_len = 512, .target_windows = 12, .allow_packed_chat = false, .min_required_domains = 3 },
        .{ .id = .ctx_128k, .name = "128k", .prompt_len = 131072, .cont_len = 512, .target_windows = 9, .allow_packed_chat = false, .min_required_domains = 3 },
    };
}

/// Guards immutable P1-P5 ledgers, locks, reports, and corpus directories against accidental writes.
pub fn validatePhase6OutputPath(path: []const u8) Phase6CorpusError!void {
    const protected_substrings = [_][]const u8{
        "phase2_ledger.jsonl",
        "phase3_ledger.jsonl",
        "phase4_ledger.jsonl",
        "phase5_ledger.jsonl",
        "phase5_promotion_lock.json",
        "phase5_corpus_manifest.json",
        "phase4_corpus_manifest.json",
        "phase5_control_manifest.json",
        "phase5-confirm",
        "refract-phase4",
        "refract-phase5",
        "PHASE5_REPORT.md",
        "PHASE5_SPEC.md",
    };
    for (protected_substrings) |frag| {
        if (std.mem.indexOf(u8, path, frag) != null) {
            return error.ProtectedHistoricalPath;
        }
    }
}

const CStatvfs = if (builtin.os.tag.isDarwin()) extern struct {
    f_bsize: c_ulong,
    f_frsize: c_ulong,
    f_blocks: u32, // __darwin_fsblkcnt_t (unsigned int)
    f_bfree: u32,
    f_bavail: u32,
    f_files: u32, // __darwin_fsfilcnt_t (unsigned int)
    f_ffree: u32,
    f_favail: u32,
    f_fsid: c_ulong,
    f_flag: c_ulong,
    f_namemax: c_ulong,
} else extern struct {
    f_bsize: c_ulong,
    f_frsize: c_ulong,
    f_blocks: c_ulong,
    f_bfree: c_ulong,
    f_bavail: c_ulong,
    f_files: c_ulong,
    f_ffree: c_ulong,
    f_favail: c_ulong,
    f_fsid: c_ulong,
    f_flag: c_ulong,
    f_namemax: c_ulong,
    __f_spare: [6]c_int,
};

extern "c" fn statvfs(path: [*:0]const u8, buf: *CStatvfs) c_int;

fn queryStatvfsOnPath(path: []const u8) ?u64 {
    if (path.len == 0 or path.len >= std.fs.max_path_bytes) return null;
    var zbuf: [std.fs.max_path_bytes]u8 = undefined;
    @memcpy(zbuf[0..path.len], path);
    zbuf[path.len] = 0;
    var st: CStatvfs = std.mem.zeroes(CStatvfs);
    if (statvfs(@ptrCast(&zbuf), &st) != 0) return null;
    const bsize: u64 = if (st.f_frsize > 0) @intCast(st.f_frsize) else @intCast(st.f_bsize);
    if (bsize == 0) return null;
    return std.math.mul(u64, @as(u64, st.f_bavail), bsize) catch std.math.maxInt(u64);
}

/// Queries available non-root disk space (bytes) on the filesystem hosting `dir_path`,
/// walking up existing ancestor directories (falling back to `"."`) when `dir_path` does not exist yet.
pub fn queryAvailableDiskSpaceBytes(dir_path: []const u8) Phase6CorpusError!u64 {
    var cur: []const u8 = if (dir_path.len > 0) dir_path else ".";
    var depth: usize = 0;
    while (depth < 32) : (depth += 1) {
        if (queryStatvfsOnPath(cur)) |avail| return avail;
        const parent = std.fs.path.dirname(cur) orelse break;
        if (parent.len == 0 or std.mem.eql(u8, parent, cur)) break;
        cur = parent;
    }
    if (queryStatvfsOnPath(".")) |avail| return avail;
    return error.DiskSpaceQueryFailed;
}

/// Fail-closed disk-space guard: verifies at least `min_free_bytes` are available for `dir_path`.
/// Prints exact available vs required GiB and returns `error.InsufficientDiskSpace` when below floor.
pub fn checkAvailableDiskSpaceBytes(dir_path: []const u8, min_free_bytes: u64) Phase6CorpusError!u64 {
    const avail = try queryAvailableDiskSpaceBytes(dir_path);
    if (avail < min_free_bytes) {
        const gib_f: f64 = 1024.0 * 1024.0 * 1024.0;
        std.debug.print(
            "[DISK-GUARD] FAIL-CLOSED InsufficientDiskSpace for '{s}': available={d:.2} GiB < required={d:.2} GiB\n",
            .{
                dir_path,
                @as(f64, @floatFromInt(avail)) / gib_f,
                @as(f64, @floatFromInt(min_free_bytes)) / gib_f,
            },
        );
        return error.InsufficientDiskSpace;
    }
    return avail;
}

/// Recursively sums regular file sizes under `dir_path` (returns `0` if `dir_path` does not exist).
pub fn computeDirectorySizeBytes(allocator: std.mem.Allocator, io: Io, dir_path: []const u8) !u64 {
    var stack: std.ArrayList([]u8) = .empty;
    defer {
        for (stack.items) |p| allocator.free(p);
        stack.deinit(allocator);
    }
    try stack.append(allocator, try allocator.dupe(u8, dir_path));

    var total: u64 = 0;
    while (stack.items.len > 0) {
        const cur = stack.pop().?;
        defer allocator.free(cur);

        var dir = Io.Dir.cwd().openDir(io, cur, .{ .iterate = true }) catch |err| switch (err) {
            error.FileNotFound, error.NotDir => continue,
            else => return err,
        };
        defer dir.close(io);

        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            switch (entry.kind) {
                .file => {
                    const st = dir.statFile(io, entry.name, .{}) catch continue;
                    total = std.math.add(u64, total, st.size) catch std.math.maxInt(u64);
                },
                .directory => {
                    try stack.append(allocator, try std.fmt.allocPrint(allocator, "{s}/{s}", .{ cur, entry.name }));
                },
                else => {},
            }
        }
    }
    return total;
}

/// Strict defense-in-depth safety predicate for automatic Phase VI raw acquisition cache cleanup.
/// Requires BOTH zero protected/traversal substrings AND a positive dedicated Phase VI acquisition marker.
pub fn isSafePhase6AcquisitionCleanupPath(path: []const u8) bool {
    if (path.len == 0) return false;
    if (std.mem.eql(u8, path, ".") or std.mem.eql(u8, path, "..") or std.mem.eql(u8, path, "/")) return false;

    // Reject path traversal components ("..").
    var seg_it = std.mem.splitScalar(u8, path, '/');
    while (seg_it.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return false;
    }

    // Reject all immutable P1-P5 paths.
    validatePhase6OutputPath(path) catch return false;

    // Reject models, tokenizers, sealed corpora, binaries, repo sources, and weights.
    const forbidden_substrings = [_][]const u8{
        "zig-out/models",
        "/models",
        "Qwen3.8-27B",
        "Qwen",
        "phase6-corpus",
        "zig-out/bin",
        "docs/",
        "src/",
        "tests/",
        "kernels/",
        ".git",
        "tokens.bin",
        "role_masks.bin",
        "manifest.json",
        ".rfrt",
        ".safetensors",
    };
    for (forbidden_substrings) |frag| {
        if (std.mem.indexOf(u8, path, frag) != null) return false;
    }

    const trimmed = std.mem.trimEnd(u8, path, "/");
    if (std.mem.eql(u8, trimmed, "zig-out") or std.mem.eql(u8, trimmed, "zig-out/hf-cache")) return false;

    // Positive allowlist: must explicitly identify a dedicated Phase VI acquisition cache directory.
    const has_p6_scope = std.mem.indexOf(u8, trimmed, "refract-phase6") != null or
        std.mem.indexOf(u8, trimmed, "phase6-acq") != null or
        std.mem.indexOf(u8, trimmed, "test-tmp-phase6-acq") != null;
    const has_acq_marker = std.mem.indexOf(u8, trimmed, "acquisition") != null or
        std.mem.indexOf(u8, trimmed, "phase6-acq") != null or
        std.mem.indexOf(u8, trimmed, "test-tmp-phase6-acq") != null;
    return has_p6_scope and has_acq_marker;
}

/// Fail-closed cleanup of a dedicated Phase VI raw acquisition directory after sealed corpus build.
pub fn cleanupSafePhase6AcquisitionCache(io: Io, acq_dir: []const u8) !void {
    if (!isSafePhase6AcquisitionCleanupPath(acq_dir)) return error.UnsafeCleanupPath;
    try Io.Dir.cwd().deleteTree(io, acq_dir);
}

/// Deterministic 3-way split-before-windowing assignment keyed solely by canonical group key.
/// Split ratios: 45% fit, 25% dev, 30% holdout.
pub fn assignPhase6Partition(
    split_seed: []const u8,
    domain: Phase6Domain,
    canonical_group_key: []const u8,
) Phase6Partition {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(split_seed);
    hasher.update(":");
    hasher.update(@tagName(domain));
    hasher.update(":");
    hasher.update(canonical_group_key);
    var dig: [32]u8 = undefined;
    hasher.final(&dig);
    const val = std.mem.readInt(u64, dig[0..8], .little);
    const bucket = val % 100;
    if (bucket < 45) return .fit;
    if (bucket < 70) return .dev;
    return .holdout;
}

fn trimAsciiWs(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n\x0b\x0c");
}

pub fn utf8ClipPrefix(s: []const u8, max_bytes: usize) []const u8 {
    if (s.len <= max_bytes) return s;
    var end = max_bytes;
    while (end > 0 and (s[end] & 0xC0) == 0x80) : (end -= 1) {}
    return s[0..end];
}

/// Basic secret / credential guard so no private keys or HF tokens ever enter corpus storage.
pub fn containsSecretOrCredential(text: []const u8) bool {
    const needles = [_][]const u8{
        "hf_" ++ "token",
        "BEGIN RSA PRIVATE KEY",
        "BEGIN OPENSSH PRIVATE KEY",
        "BEGIN PRIVATE KEY",
        "AKIA",
        "ghp_",
        "xoxb-",
    };
    for (needles) |n| {
        if (std.mem.indexOf(u8, text, n) != null) return true;
    }
    return false;
}

// ============================================================================
// 1. Exact 13-Token Winnowing (w=32) Fingerprint Index
// ============================================================================

pub fn shingle13Hash(tokens: []const u32) u64 {
    std.debug.assert(tokens.len == WINNOW_SHINGLE_K);
    var bytes: [WINNOW_SHINGLE_K * 4]u8 = undefined;
    for (tokens, 0..) |t, i| {
        std.mem.writeInt(u32, bytes[i * 4 ..][0..4], t, .little);
    }
    return std.hash.Wyhash.hash(0x9e3779b97f4a7c15, &bytes);
}

pub const WinnowOverlapStats = struct {
    total_fingerprints: usize = 0,
    matched_fingerprints: usize = 0,
    overlap_ratio: f64 = 0.0,
};

/// Bounded-memory 13-token winnowing index (`w = 32`).
/// Uses a circular monotonic deque to extract winnowed minimums in O(N) time and O(w) stack space.
pub const WinnowingIndex = struct {
    allocator: std.mem.Allocator,
    fingerprints: std.AutoHashMap(u64, void),
    tokens_indexed: u64 = 0,

    pub fn init(allocator: std.mem.Allocator) WinnowingIndex {
        return .{
            .allocator = allocator,
            .fingerprints = std.AutoHashMap(u64, void).init(allocator),
            .tokens_indexed = 0,
        };
    }

    pub fn deinit(self: *WinnowingIndex) void {
        self.fingerprints.deinit();
    }

    pub fn fingerprintCount(self: *const WinnowingIndex) usize {
        return self.fingerprints.count();
    }

    /// Indexes all winnowed 13-token (`w=32`) fingerprints of a contiguous token slice.
    pub fn indexTokens(self: *WinnowingIndex, tokens: []const u32) !usize {
        if (tokens.len < WINNOW_SHINGLE_K) return 0;
        self.tokens_indexed += tokens.len;
        const n_shingles = tokens.len - WINNOW_SHINGLE_K + 1;

        var added: usize = 0;
        if (n_shingles <= WINNOW_WINDOW_W) {
            var min_h: u64 = std.math.maxInt(u64);
            for (0..n_shingles) |i| {
                const h = shingle13Hash(tokens[i .. i + WINNOW_SHINGLE_K]);
                if (h <= min_h) min_h = h;
            }
            const gop = try self.fingerprints.getOrPut(min_h);
            if (!gop.found_existing) added += 1;
            return added;
        }

        // Monotonic deque of `(shingle_idx, hash)` with capacity `WINNOW_WINDOW_W + 1`.
        const QCap = WINNOW_WINDOW_W + 1;
        var q_idx: [QCap]usize = undefined;
        var q_hash: [QCap]u64 = undefined;
        var head: usize = 0;
        var tail: usize = 0;
        var last_emitted_idx: usize = std.math.maxInt(usize);

        for (0..n_shingles) |i| {
            const h = shingle13Hash(tokens[i .. i + WINNOW_SHINGLE_K]);

            // Evict expired front elements outside `[i + 1 - W, i]`.
            while (head != tail) {
                const front_i = q_idx[head];
                if (i >= WINNOW_WINDOW_W and front_i <= i - WINNOW_WINDOW_W) {
                    head = (head + 1) % QCap;
                } else {
                    break;
                }
            }

            // Pop back elements >= h (rightmost tie-break: <= keeps rightmost minimum).
            while (head != tail) {
                const prev_tail = (tail + QCap - 1) % QCap;
                if (q_hash[prev_tail] >= h) {
                    tail = prev_tail;
                } else {
                    break;
                }
            }

            q_idx[tail] = i;
            q_hash[tail] = h;
            tail = (tail + 1) % QCap;

            if (i + 1 >= WINNOW_WINDOW_W) {
                const min_i = q_idx[head];
                if (min_i != last_emitted_idx) {
                    last_emitted_idx = min_i;
                    const gop = try self.fingerprints.getOrPut(q_hash[head]);
                    if (!gop.found_existing) added += 1;
                }
            }
        }
        return added;
    }

    /// Streams an entire little-endian `u32` token binary file (e.g. `zig-out/phase5-confirm/tokens.bin`,
    /// 60.09M tokens, or P4 `corpus_tokens.bin`) in bounded chunks with `WINNOW_GUARANTEED_SPAN`
    /// overlap so zero cross-chunk spans are missed and zero 16K truncation ever occurs.
    pub fn indexTokenFileStreaming(self: *WinnowingIndex, io: Io, path: []const u8) !u64 {
        var file = try Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);

        const CHUNK_TOKS: usize = 262_144; // 1 MiB per read
        const OVERLAP_TOKS: usize = WINNOW_GUARANTEED_SPAN; // 44 tokens
        const raw_buf = try self.allocator.alloc(u8, CHUNK_TOKS * 4);
        defer self.allocator.free(raw_buf);

        const tok_buf = try self.allocator.alloc(u32, OVERLAP_TOKS + CHUNK_TOKS);
        defer self.allocator.free(tok_buf);

        var file_off: u64 = 0;
        var carry: usize = 0;
        var total_tokens_read: u64 = 0;

        while (true) {
            const n_bytes = try file.readPositional(io, &.{raw_buf}, file_off);
            if (n_bytes == 0) break;
            file_off += n_bytes;
            // Ensure aligned 4-byte reads across partial positional reads.
            const rem = n_bytes % 4;
            if (rem != 0) file_off -= rem;
            const n_toks = n_bytes / 4;
            if (n_toks == 0) break;
            total_tokens_read += n_toks;

            for (0..n_toks) |i| {
                tok_buf[carry + i] = std.mem.readInt(u32, raw_buf[i * 4 ..][0..4], .little);
            }
            const slice_len = carry + n_toks;
            if (slice_len >= WINNOW_SHINGLE_K) {
                // Adjust tokens_indexed so carried overlap tokens are not double-counted.
                const prev_indexed = self.tokens_indexed;
                _ = try self.indexTokens(tok_buf[0..slice_len]);
                self.tokens_indexed = prev_indexed + n_toks;
            }

            const next_carry = @min(OVERLAP_TOKS, slice_len);
            std.mem.copyForwards(u32, tok_buf[0..next_carry], tok_buf[slice_len - next_carry .. slice_len]);
            carry = next_carry;
        }
        return total_tokens_read;
    }

    /// Evaluates winnowing overlap of a candidate token sequence against all indexed prior fingerprints.
    pub fn checkOverlap(self: *const WinnowingIndex, tokens: []const u32) WinnowOverlapStats {
        if (tokens.len < WINNOW_SHINGLE_K) return .{};
        const n_shingles = tokens.len - WINNOW_SHINGLE_K + 1;

        var total: usize = 0;
        var matched: usize = 0;

        if (n_shingles <= WINNOW_WINDOW_W) {
            var min_h: u64 = std.math.maxInt(u64);
            for (0..n_shingles) |i| {
                const h = shingle13Hash(tokens[i .. i + WINNOW_SHINGLE_K]);
                if (h <= min_h) min_h = h;
            }
            total = 1;
            if (self.fingerprints.contains(min_h)) matched = 1;
            return .{
                .total_fingerprints = total,
                .matched_fingerprints = matched,
                .overlap_ratio = @as(f64, @floatFromInt(matched)),
            };
        }

        const QCap = WINNOW_WINDOW_W + 1;
        var q_idx: [QCap]usize = undefined;
        var q_hash: [QCap]u64 = undefined;
        var head: usize = 0;
        var tail: usize = 0;
        var last_emitted_idx: usize = std.math.maxInt(usize);

        for (0..n_shingles) |i| {
            const h = shingle13Hash(tokens[i .. i + WINNOW_SHINGLE_K]);
            while (head != tail) {
                const front_i = q_idx[head];
                if (i >= WINNOW_WINDOW_W and front_i <= i - WINNOW_WINDOW_W) {
                    head = (head + 1) % QCap;
                } else {
                    break;
                }
            }
            while (head != tail) {
                const prev_tail = (tail + QCap - 1) % QCap;
                if (q_hash[prev_tail] >= h) {
                    tail = prev_tail;
                } else {
                    break;
                }
            }
            q_idx[tail] = i;
            q_hash[tail] = h;
            tail = (tail + 1) % QCap;

            if (i + 1 >= WINNOW_WINDOW_W) {
                const min_i = q_idx[head];
                if (min_i != last_emitted_idx) {
                    last_emitted_idx = min_i;
                    total += 1;
                    if (self.fingerprints.contains(q_hash[head])) matched += 1;
                }
            }
        }

        const ratio = if (total > 0) @as(f64, @floatFromInt(matched)) / @as(f64, @floatFromInt(total)) else 0.0;
        return .{
            .total_fingerprints = total,
            .matched_fingerprints = matched,
            .overlap_ratio = ratio,
        };
    }
};

// ============================================================================
// 2. Full P1-P5 Prior Exclusion Index (Zero-Overlap Guarantee)
// ============================================================================

pub const PriorExclusionMatch = enum {
    none,
    doc_id,
    group_key,
    norm_text_hash,
    url_hash,
    winnow_shingle,
};

pub const PriorExclusionLoadReport = struct {
    p1_p3_docs: usize = 0,
    p4_docs: usize = 0,
    p5_manifest_groups: usize = 0,
    p4_tokens_indexed: u64 = 0,
    p5_tokens_indexed: u64 = 0,
    total_winnow_fps: usize = 0,
};

pub const Phase6PriorExclusionIndex = struct {
    allocator: std.mem.Allocator,
    excluded_doc_ids: std.StringHashMap(void),
    excluded_group_keys: std.StringHashMap(void),
    excluded_norm_hashes: std.AutoHashMap([32]u8, void),
    excluded_url_hashes: std.AutoHashMap([32]u8, void),
    owned_keys: std.ArrayList([]u8),
    winnow: WinnowingIndex,
    report: PriorExclusionLoadReport = .{},

    pub fn init(allocator: std.mem.Allocator) Phase6PriorExclusionIndex {
        return .{
            .allocator = allocator,
            .excluded_doc_ids = std.StringHashMap(void).init(allocator),
            .excluded_group_keys = std.StringHashMap(void).init(allocator),
            .excluded_norm_hashes = std.AutoHashMap([32]u8, void).init(allocator),
            .excluded_url_hashes = std.AutoHashMap([32]u8, void).init(allocator),
            .owned_keys = .empty,
            .winnow = WinnowingIndex.init(allocator),
            .report = .{},
        };
    }

    pub fn deinit(self: *Phase6PriorExclusionIndex) void {
        self.excluded_doc_ids.deinit();
        self.excluded_group_keys.deinit();
        self.excluded_norm_hashes.deinit();
        self.excluded_url_hashes.deinit();
        for (self.owned_keys.items) |k| self.allocator.free(k);
        self.owned_keys.deinit(self.allocator);
        self.winnow.deinit();
    }

    fn internKey(self: *Phase6PriorExclusionIndex, map: *std.StringHashMap(void), s: []const u8) !void {
        if (s.len == 0 or map.contains(s)) return;
        const copy = try self.allocator.dupe(u8, s);
        errdefer self.allocator.free(copy);
        try self.owned_keys.append(self.allocator, copy);
        try map.put(copy, {});
    }

    pub fn addPriorDocument(
        self: *Phase6PriorExclusionIndex,
        doc_id: []const u8,
        canonical_group_key: []const u8,
        norm_hash: ?[32]u8,
        url_opt: ?[]const u8,
        tokens_opt: ?[]const u32,
    ) !void {
        try self.internKey(&self.excluded_doc_ids, doc_id);
        try self.internKey(&self.excluded_group_keys, canonical_group_key);
        if (norm_hash) |h| try self.excluded_norm_hashes.put(h, {});
        if (url_opt) |u| {
            if (u.len > 0) {
                var dig: [32]u8 = undefined;
                std.crypto.hash.sha2.Sha256.hash(u, &dig, .{});
                try self.excluded_url_hashes.put(dig, {});
            }
        }
        if (tokens_opt) |toks| {
            _ = try self.winnow.indexTokens(toks);
        }
    }

    /// Loads ALL exposed P1-P5 stores into the exclusion index:
    /// - P4 `manifests/documents.jsonl` (includes P1-P3 excluded entries + all P4 docs)
    /// - P4 `tokens/corpus_tokens.bin` (full unclipped streaming winnowing)
    /// - P5 `confirm_manifest.json` (doc_ids + group_keys)
    /// - P5 `tokens.bin` (full 60.09M-token streaming winnowing across ALL 19,668 P5 cal/dev/confirm docs!)
    pub fn loadAllP1ToP5(
        self: *Phase6PriorExclusionIndex,
        io: Io,
        p4_base_dir: []const u8,
        p5_confirm_dir: []const u8,
    ) !PriorExclusionLoadReport {
        // 1. P4 manifests/documents.jsonl (covers P1-P3 + P4)
        {
            const docs_path = try std.fmt.allocPrint(self.allocator, "{s}/manifests/documents.jsonl", .{p4_base_dir});
            defer self.allocator.free(docs_path);
            if (Io.Dir.cwd().readFileAlloc(io, docs_path, self.allocator, .unlimited)) |bytes| {
                defer self.allocator.free(bytes);
                var lines = std.mem.splitScalar(u8, bytes, '\n');
                while (lines.next()) |raw| {
                    const line = trimAsciiWs(raw);
                    if (line.len == 0) continue;
                    var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, line, .{}) catch continue;
                    defer parsed.deinit();
                    if (parsed.value != .object) continue;
                    const obj = parsed.value.object;

                    if (obj.get("doc_id")) |v| {
                        if (v == .string) try self.internKey(&self.excluded_doc_ids, v.string);
                    }
                    if (obj.get("group_id")) |v| {
                        if (v == .string) try self.internKey(&self.excluded_group_keys, v.string);
                    }
                    if (obj.get("canonical_group_key")) |v| {
                        if (v == .string) try self.internKey(&self.excluded_group_keys, v.string);
                    }
                    if (obj.get("text_sha256")) |v| {
                        if (v == .string and v.string.len == 64) {
                            var dig: [32]u8 = undefined;
                            if (hexTo32(v.string, &dig)) {
                                try self.excluded_norm_hashes.put(dig, {});
                            }
                        }
                    }
                    if (obj.get("normalized_text_sha256")) |v| {
                        if (v == .string and v.string.len == 64) {
                            var dig: [32]u8 = undefined;
                            if (hexTo32(v.string, &dig)) {
                                try self.excluded_norm_hashes.put(dig, {});
                            }
                        }
                    }
                    self.report.p4_docs += 1;
                }
            } else |_| {}
        }

        // 2. Full unclipped P4 corpus_tokens.bin winnowing
        {
            const p4_tok_path = try std.fmt.allocPrint(self.allocator, "{s}/tokens/corpus_tokens.bin", .{p4_base_dir});
            defer self.allocator.free(p4_tok_path);
            if (self.winnow.indexTokenFileStreaming(io, p4_tok_path)) |n_toks| {
                self.report.p4_tokens_indexed += n_toks;
            } else |_| {}
        }

        // 3. P5 confirm_manifest.json doc_ids & group_keys
        {
            const p5_man_path = try std.fmt.allocPrint(self.allocator, "{s}/confirm_manifest.json", .{p5_confirm_dir});
            defer self.allocator.free(p5_man_path);
            if (Io.Dir.cwd().readFileAlloc(io, p5_man_path, self.allocator, .unlimited)) |bytes| {
                defer self.allocator.free(bytes);
                var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, bytes, .{}) catch null;
                if (parsed) |*p| {
                    defer p.deinit();
                    if (p.value == .object) {
                        if (p.value.object.get("suites")) |suites_val| {
                            if (suites_val == .object) {
                                var it = suites_val.object.iterator();
                                while (it.next()) |entry| {
                                    if (entry.value_ptr.* != .array) continue;
                                    for (entry.value_ptr.array.items) |w_val| {
                                        if (w_val != .object) continue;
                                        if (w_val.object.get("doc_ids")) |dv| {
                                            if (dv == .string) {
                                                var sp = std.mem.splitScalar(u8, dv.string, ',');
                                                while (sp.next()) |tok| {
                                                    const t = trimAsciiWs(tok);
                                                    if (t.len > 0) try self.internKey(&self.excluded_doc_ids, t);
                                                }
                                            }
                                        }
                                        if (w_val.object.get("group_keys")) |gv| {
                                            if (gv == .string) {
                                                var sp = std.mem.splitScalar(u8, gv.string, ',');
                                                while (sp.next()) |tok| {
                                                    const t = trimAsciiWs(tok);
                                                    if (t.len > 0) {
                                                        try self.internKey(&self.excluded_group_keys, t);
                                                        self.report.p5_manifest_groups += 1;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else |_| {}
        }

        // 4. Full P5 tokens.bin (all 19,668 cal/dev/confirm docs, 60.09M tokens!)
        {
            const p5_tok_path = try std.fmt.allocPrint(self.allocator, "{s}/tokens.bin", .{p5_confirm_dir});
            defer self.allocator.free(p5_tok_path);
            if (self.winnow.indexTokenFileStreaming(io, p5_tok_path)) |n_toks| {
                self.report.p5_tokens_indexed += n_toks;
            } else |_| {}
        }

        self.report.total_winnow_fps = self.winnow.fingerprintCount();
        return self.report;
    }

    pub fn checkMetadataAndText(
        self: *const Phase6PriorExclusionIndex,
        doc_id: []const u8,
        canonical_group_key: []const u8,
        url_opt: ?[]const u8,
        raw_text: []const u8,
    ) PriorExclusionMatch {
        if (self.excluded_doc_ids.contains(doc_id)) return .doc_id;
        if (self.excluded_group_keys.contains(canonical_group_key)) return .group_key;
        const nh = phase4_corpus.normalizeTextHash(raw_text);
        if (self.excluded_norm_hashes.contains(nh)) return .norm_text_hash;
        if (url_opt) |u| {
            if (u.len > 0) {
                var dig: [32]u8 = undefined;
                std.crypto.hash.sha2.Sha256.hash(u, &dig, .{});
                if (self.excluded_url_hashes.contains(dig)) return .url_hash;
            }
        }
        return .none;
    }

    pub fn checkTokens(
        self: *const Phase6PriorExclusionIndex,
        tokens: []const u32,
        max_overlap_ratio: f64,
        max_matched_fps: usize,
    ) WinnowOverlapStats {
        const stats = self.winnow.checkOverlap(tokens);
        _ = max_overlap_ratio;
        _ = max_matched_fps;
        return stats;
    }

    pub fn isTokenOverlapViolation(
        self: *const Phase6PriorExclusionIndex,
        tokens: []const u32,
        max_overlap_ratio: f64,
        max_matched_fps: usize,
    ) bool {
        const stats = self.winnow.checkOverlap(tokens);
        if (stats.matched_fingerprints > max_matched_fps) return true;
        if (stats.total_fingerprints >= 4 and stats.overlap_ratio > max_overlap_ratio) return true;
        return false;
    }
};

fn hexTo32(hex: []const u8, out: *[32]u8) bool {
    if (hex.len != 64) return false;
    for (0..32) |i| {
        const hi = hexVal(hex[i * 2]) orelse return false;
        const lo = hexVal(hex[i * 2 + 1]) orelse return false;
        out[i] = (hi << 4) | lo;
    }
    return true;
}

fn hexVal(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        'A'...'F' => c - 'A' + 10,
        else => null,
    };
}

// ============================================================================
// 3. Frozen Model-Agnostic Deterministic Degeneracy & Boilerplate Filter
// ============================================================================

pub const DegeneracyRejectReason = enum(u8) {
    pass,
    too_short,
    low_unique_token_block,
    repeated_lines,
    repeated_8gram,
    low_byte_entropy,
    numeric_or_punct_table,
};

/// Purely text/token-based thresholds frozen BEFORE corpus acquisition.
/// NEVER uses Native or Candidate NLL/PPL to filter documents.
pub const DegeneracyFilterConfig = struct {
    min_tokens: usize = 128,
    block_size_tokens: usize = 4096,
    min_unique_token_ratio_4k: f64 = 0.14,
    min_lines_for_line_check: usize = 40,
    max_top_line_fraction: f64 = 0.08,
    max_repeated_8gram_fraction: f64 = 0.30,
    min_byte_entropy_bpb: f64 = 3.20,
    min_alpha_char_ratio_prose: f64 = 0.50,
    min_alpha_char_ratio_code: f64 = 0.30,
    max_non_alnum_punct_prose: f64 = 0.45,
    max_non_alnum_punct_code: f64 = 0.65,
};

pub const FROZEN_DEGENERACY_CONFIG: DegeneracyFilterConfig = .{};

pub const DegeneracyVerdict = struct {
    passed: bool,
    reason: DegeneracyRejectReason,
    min_block_unique_ratio: f64 = 1.0,
    top_line_fraction: f64 = 0.0,
    repeated_8gram_fraction: f64 = 0.0,
    byte_entropy_bpb: f64 = 0.0,
    alpha_char_ratio: f64 = 0.0,
    non_alnum_ratio: f64 = 0.0,
};

/// Evaluates deterministic model-agnostic degeneracy filters on text + tokens.
pub fn evaluateDegeneracy(
    allocator: std.mem.Allocator,
    domain: Phase6Domain,
    raw_text: []const u8,
    tokens: []const u32,
    cfg: DegeneracyFilterConfig,
) !DegeneracyVerdict {
    if (tokens.len < cfg.min_tokens or raw_text.len < 200) {
        return .{ .passed = false, .reason = .too_short };
    }

    // 1. Byte-level Shannon entropy + character composition (catches zero/padding/hex/CSV tables)
    var byte_counts: [256]u64 = @splat(0);
    var alpha_cnt: u64 = 0;
    var non_alnum_non_ws: u64 = 0;
    var non_ws_cnt: u64 = 0;
    for (raw_text) |b| {
        byte_counts[b] += 1;
        const is_ws = (b == ' ' or b == '\t' or b == '\n' or b == '\r');
        if (!is_ws) {
            non_ws_cnt += 1;
            const is_alpha = (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or (b >= 0x80);
            const is_digit = (b >= '0' and b <= '9');
            if (is_alpha) {
                alpha_cnt += 1;
            } else if (!is_digit) {
                non_alnum_non_ws += 1;
            }
        }
    }

    var entropy: f64 = 0.0;
    const total_b_f = @as(f64, @floatFromInt(raw_text.len));
    for (byte_counts) |c| {
        if (c == 0) continue;
        const p = @as(f64, @floatFromInt(c)) / total_b_f;
        entropy -= p * std.math.log2(p);
    }

    const alpha_ratio = if (non_ws_cnt > 0) @as(f64, @floatFromInt(alpha_cnt)) / @as(f64, @floatFromInt(non_ws_cnt)) else 0.0;
    const non_alnum_ratio = if (non_ws_cnt > 0) @as(f64, @floatFromInt(non_alnum_non_ws)) / @as(f64, @floatFromInt(non_ws_cnt)) else 1.0;

    if (entropy < cfg.min_byte_entropy_bpb) {
        return .{
            .passed = false,
            .reason = .low_byte_entropy,
            .byte_entropy_bpb = entropy,
            .alpha_char_ratio = alpha_ratio,
            .non_alnum_ratio = non_alnum_ratio,
        };
    }

    const min_alpha = if (domain.isCode() or domain == .math) cfg.min_alpha_char_ratio_code else cfg.min_alpha_char_ratio_prose;
    const max_punct = if (domain.isCode() or domain == .math) cfg.max_non_alnum_punct_code else cfg.max_non_alnum_punct_prose;
    if (alpha_ratio < min_alpha or non_alnum_ratio > max_punct) {
        return .{
            .passed = false,
            .reason = .numeric_or_punct_table,
            .byte_entropy_bpb = entropy,
            .alpha_char_ratio = alpha_ratio,
            .non_alnum_ratio = non_alnum_ratio,
        };
    }

    // 2. Repeated-line dominance check (catches auto-generated repetitive blocks/logs)
    var line_counts = std.AutoHashMap(u64, u32).init(allocator);
    defer line_counts.deinit();
    var non_empty_lines: usize = 0;
    var max_line_rep: u32 = 0;
    var line_it = std.mem.splitScalar(u8, raw_text, '\n');
    while (line_it.next()) |raw_l| {
        const l = trimAsciiWs(raw_l);
        if (l.len < 6) continue;
        non_empty_lines += 1;
        const lh = std.hash.Wyhash.hash(0x517cc1b727220a95, l);
        const gop = try line_counts.getOrPut(lh);
        if (!gop.found_existing) {
            gop.value_ptr.* = 1;
        } else {
            gop.value_ptr.* += 1;
        }
        if (gop.value_ptr.* > max_line_rep) max_line_rep = gop.value_ptr.*;
    }
    const top_line_frac = if (non_empty_lines >= cfg.min_lines_for_line_check)
        @as(f64, @floatFromInt(max_line_rep)) / @as(f64, @floatFromInt(non_empty_lines))
    else
        0.0;
    if (non_empty_lines >= cfg.min_lines_for_line_check and top_line_frac > cfg.max_top_line_fraction) {
        return .{
            .passed = false,
            .reason = .repeated_lines,
            .top_line_fraction = top_line_frac,
            .byte_entropy_bpb = entropy,
            .alpha_char_ratio = alpha_ratio,
            .non_alnum_ratio = non_alnum_ratio,
        };
    }

    // 3. Per-4K-block minimum unique-token ratio (catches degenerate suffix/middle tables in 128K docs!)
    var min_block_unique: f64 = 1.0;
    var seen_toks = std.AutoHashMap(u32, void).init(allocator);
    defer seen_toks.deinit();
    var off: usize = 0;
    while (off < tokens.len) {
        const end = @min(tokens.len, off + cfg.block_size_tokens);
        const blen = end - off;
        // Skip tiny trailing remainder < 512 tokens if we already checked at least one full block.
        if (off > 0 and blen < 512) break;
        seen_toks.clearRetainingCapacity();
        for (tokens[off..end]) |t| {
            try seen_toks.put(t, {});
        }
        const ur = @as(f64, @floatFromInt(seen_toks.count())) / @as(f64, @floatFromInt(blen));
        if (ur < min_block_unique) min_block_unique = ur;
        off = end;
    }
    if (min_block_unique < cfg.min_unique_token_ratio_4k) {
        return .{
            .passed = false,
            .reason = .low_unique_token_block,
            .min_block_unique_ratio = min_block_unique,
            .top_line_fraction = top_line_frac,
            .byte_entropy_bpb = entropy,
            .alpha_char_ratio = alpha_ratio,
            .non_alnum_ratio = non_alnum_ratio,
        };
    }

    // 4. Repeated 8-gram fraction (catches repetitive boilerplate templates / code-gen loops)
    var ng_counts = std.AutoHashMap(u64, u32).init(allocator);
    defer ng_counts.deinit();
    var total_8g: usize = 0;
    var rep_8g: usize = 0;
    if (tokens.len >= 8) {
        // Bound stride on very long docs so evaluation stays fast while covering entire doc uniformly.
        const n8 = tokens.len - 7;
        const stride: usize = if (n8 > 32768) n8 / 16384 else 1;
        var i: usize = 0;
        while (i < n8) : (i += stride) {
            var buf: [32]u8 = undefined;
            for (0..8) |k| {
                std.mem.writeInt(u32, buf[k * 4 ..][0..4], tokens[i + k], .little);
            }
            const gh = std.hash.Wyhash.hash(0x2545f4914f6cdd1d, &buf);
            const gop = try ng_counts.getOrPut(gh);
            if (!gop.found_existing) {
                gop.value_ptr.* = 1;
            } else {
                gop.value_ptr.* += 1;
            }
            total_8g += 1;
        }
        var it = ng_counts.valueIterator();
        while (it.next()) |cnt| {
            if (cnt.* > 3) rep_8g += cnt.*;
        }
    }
    const rep_8g_frac = if (total_8g > 0) @as(f64, @floatFromInt(rep_8g)) / @as(f64, @floatFromInt(total_8g)) else 0.0;
    if (rep_8g_frac > cfg.max_repeated_8gram_fraction) {
        return .{
            .passed = false,
            .reason = .repeated_8gram,
            .min_block_unique_ratio = min_block_unique,
            .top_line_fraction = top_line_frac,
            .repeated_8gram_fraction = rep_8g_frac,
            .byte_entropy_bpb = entropy,
            .alpha_char_ratio = alpha_ratio,
            .non_alnum_ratio = non_alnum_ratio,
        };
    }

    return .{
        .passed = true,
        .reason = .pass,
        .min_block_unique_ratio = min_block_unique,
        .top_line_fraction = top_line_frac,
        .repeated_8gram_fraction = rep_8g_frac,
        .byte_entropy_bpb = entropy,
        .alpha_char_ratio = alpha_ratio,
        .non_alnum_ratio = non_alnum_ratio,
    };
}

// ============================================================================
// 4. Corpus Builder, Rejection Telemetry & 3-Way Split-Before-Windowing
// ============================================================================

pub const DomainRejectionCounts = struct {
    candidates_seen: usize = 0,
    accepted: usize = 0,
    rejected_secret_or_utf8: usize = 0,
    rejected_prior_doc_id: usize = 0,
    rejected_prior_group: usize = 0,
    rejected_prior_norm_hash: usize = 0,
    rejected_prior_url: usize = 0,
    rejected_prior_winnow: usize = 0,
    rejected_within_dup: usize = 0,
    rejected_degen_too_short: usize = 0,
    rejected_degen_low_unique: usize = 0,
    rejected_degen_repeated_lines: usize = 0,
    rejected_degen_repeated_8gram: usize = 0,
    rejected_degen_low_entropy: usize = 0,
    rejected_degen_table: usize = 0,
};

pub const CandidateDocument = struct {
    doc_id: []const u8,
    group_kind: GroupKeyKind,
    raw_group_key: []const u8,
    domain: Phase6Domain,
    source_repo: []const u8,
    source_revision: []const u8,
    license: []const u8,
    url: ?[]const u8 = null,
    raw_text: []const u8,
    /// Optional pre-tokenized input (used by unit tests or pre-formatted chat docs).
    pre_tokens: ?[]const u32 = null,
    pre_roles: ?[]const ChatTokenRole = null,
};

pub const AcceptedPhase6Doc = struct {
    doc_id: []u8,
    canonical_group_key: []u8,
    domain: Phase6Domain,
    partition: Phase6Partition,
    text_sha256: [32]u8,
    token_offset: usize,
    token_len: usize,
    role_offset: usize,
    source_repo: []u8,
    source_revision: []u8,
    license: []u8,

    pub fn deinit(self: *AcceptedPhase6Doc, allocator: std.mem.Allocator) void {
        allocator.free(self.doc_id);
        allocator.free(self.canonical_group_key);
        allocator.free(self.source_repo);
        allocator.free(self.source_revision);
        allocator.free(self.license);
    }
};

pub const Phase6EvalWindow = struct {
    window_id: []u8,
    suite_name: []u8,
    partition: Phase6Partition,
    domain: Phase6Domain,
    packing: WindowPackingKind,
    token_offset: usize,
    token_len: usize,
    role_offset: usize,
    prompt_len: usize,
    cont_len: usize,
    prompt_sha256: [64]u8,
    target_sha256: [64]u8,
    window_sha256: [64]u8,
    role_mask_sha256: [64]u8,
    doc_ids: []u8,
    group_keys: []u8,

    pub fn deinit(self: *Phase6EvalWindow, allocator: std.mem.Allocator) void {
        allocator.free(self.window_id);
        allocator.free(self.suite_name);
        allocator.free(self.doc_ids);
        allocator.free(self.group_keys);
    }
};

pub const DisjointnessAudit = struct {
    shared_doc_ids_cross_split: usize = 0,
    shared_group_keys_cross_split: usize = 0,
    shared_text_hashes_cross_split: usize = 0,
    winnow_violations_cross_split: usize = 0,
    prior_doc_id_leaks: usize = 0,
    prior_group_leaks: usize = 0,
    prior_winnow_leaks: usize = 0,
    packed_long_context_violations: usize = 0,
    long_context_128k_domains: [Phase6Partition.ALL.len]usize = @splat(0),

    pub fn isZeroLeak(self: DisjointnessAudit) bool {
        return self.shared_doc_ids_cross_split == 0 and
            self.shared_group_keys_cross_split == 0 and
            self.shared_text_hashes_cross_split == 0 and
            self.winnow_violations_cross_split == 0 and
            self.prior_doc_id_leaks == 0 and
            self.prior_group_leaks == 0 and
            self.prior_winnow_leaks == 0 and
            self.packed_long_context_violations == 0;
    }
};

pub const BuildPhase6CorpusConfig = struct {
    out_dir: []const u8 = DEFAULT_PHASE6_OUT_DIR,
    split_seed: []const u8 = PHASE6_SPLIT_SEED,
    degeneracy: DegeneracyFilterConfig = FROZEN_DEGENERACY_CONFIG,
    max_winnow_overlap_ratio: f64 = 0.0,
    max_winnow_matched_fps: usize = 0,
    enforce_min_128k_domains: bool = true,
    min_128k_domains: usize = 3,
    seal_holdout_readonly: bool = true,
    suites: []const Phase6SuiteSpec = &defaultPhase6SuiteSpecs(),
};

pub const BuildPhase6Summary = struct {
    out_dir: []u8,
    tokens_bin_sha256: [64]u8,
    role_masks_bin_sha256: [64]u8,
    fit_manifest_sha256: [64]u8,
    dev_manifest_sha256: [64]u8,
    holdout_manifest_sha256: [64]u8,
    sources_manifest_sha256: [64]u8,
    total_tokens_stored: usize,
    accepted_by_partition: [Phase6Partition.ALL.len]usize,
    accepted_by_domain: [Phase6Domain.ALL.len]usize,
    rejections: [Phase6Domain.ALL.len]DomainRejectionCounts,
    disjointness: DisjointnessAudit,

    pub fn deinit(self: *BuildPhase6Summary, allocator: std.mem.Allocator) void {
        allocator.free(self.out_dir);
    }
};

fn hashTokensHex(tokens: []const u32) [64]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    for (tokens) |t| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, t, .little);
        hasher.update(&b);
    }
    var dig: [32]u8 = undefined;
    hasher.final(&dig);
    return phase4_corpus.digestToHex(dig);
}

fn sealFileReadOnly(io: Io, path: []const u8) void {
    var f = Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return;
    defer f.close(io);
    _ = std.c.fchmod(f.handle, 0o444);
}

/// Core Phase VI corpus builder:
/// 1. Enforces full P1-P5 zero-overlap exclusion (doc_id, group_key, norm_hash, URL, winnowing w=32).
/// 2. Enforces frozen model-agnostic degeneracy filter with full per-domain rejection telemetry.
/// 3. Assigns `fit` / `dev` / `holdout` strictly BEFORE windowing by canonical `group_key`.
/// 4. Builds non-packed contiguous windows for >=16K (and >=3 domains at 128K when enforced).
/// 5. Audits cross-split & P1-P5 zero overlap before emitting manifests & sealing `holdout` 0444.
pub fn buildPhase6CorpusFromCandidates(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: BuildPhase6CorpusConfig,
    prior: *const Phase6PriorExclusionIndex,
    bpe_opt: ?*const model.BpeTokenizer,
    candidates: []const CandidateDocument,
) !BuildPhase6Summary {
    try validatePhase6OutputPath(cfg.out_dir);

    var docs: std.ArrayList(AcceptedPhase6Doc) = .empty;
    defer {
        for (docs.items) |*d| d.deinit(allocator);
        docs.deinit(allocator);
    }
    var all_tokens: std.ArrayList(u32) = .empty;
    defer all_tokens.deinit(allocator);
    var all_roles: std.ArrayList(ChatTokenRole) = .empty;
    defer all_roles.deinit(allocator);

    var seen_doc_ids = std.StringHashMap(void).init(allocator);
    defer seen_doc_ids.deinit();
    var seen_norm_hashes = std.AutoHashMap([32]u8, void).init(allocator);
    defer seen_norm_hashes.deinit();
    var batch_winnow = WinnowingIndex.init(allocator);
    defer batch_winnow.deinit();

    var rejections: [Phase6Domain.ALL.len]DomainRejectionCounts = @splat(.{});
    var accepted_by_part: [Phase6Partition.ALL.len]usize = @splat(0);
    var accepted_by_dom: [Phase6Domain.ALL.len]usize = @splat(0);

    var tmp_toks: std.ArrayList(u32) = .empty;
    defer tmp_toks.deinit(allocator);

    for (candidates) |cand| {
        const di = cand.domain.idx();
        rejections[di].candidates_seen += 1;

        if (!std.unicode.utf8ValidateSlice(cand.raw_text) or containsSecretOrCredential(cand.raw_text)) {
            rejections[di].rejected_secret_or_utf8 += 1;
            continue;
        }

        const canon_group = try phase5_corpus.canonicalizeGroupKey(allocator, cand.group_kind, cand.raw_group_key);
        defer allocator.free(canon_group);

        // 1. Metadata & normalized text exclusion against P1-P5
        switch (prior.checkMetadataAndText(cand.doc_id, canon_group, cand.url, cand.raw_text)) {
            .none => {},
            .doc_id => {
                rejections[di].rejected_prior_doc_id += 1;
                continue;
            },
            .group_key => {
                rejections[di].rejected_prior_group += 1;
                continue;
            },
            .norm_text_hash => {
                rejections[di].rejected_prior_norm_hash += 1;
                continue;
            },
            .url_hash => {
                rejections[di].rejected_prior_url += 1;
                continue;
            },
            .winnow_shingle => {
                rejections[di].rejected_prior_winnow += 1;
                continue;
            },
        }

        const nh = phase4_corpus.normalizeTextHash(cand.raw_text);
        if (seen_doc_ids.contains(cand.doc_id) or seen_norm_hashes.contains(nh)) {
            rejections[di].rejected_within_dup += 1;
            continue;
        }

        // 2. Tokenize (or use caller-provided tokens)
        var tok_slice: []const u32 = &.{};
        if (cand.pre_tokens) |pt| {
            tok_slice = pt;
        } else {
            const bpe = bpe_opt orelse return error.EmptyCorpus;
            tmp_toks.clearRetainingCapacity();
            const enc = try bpe.encodeNoSpecial(allocator, cand.raw_text);
            defer allocator.free(enc);
            try tmp_toks.appendSlice(allocator, enc);
            tok_slice = tmp_toks.items;
        }

        // 3. Frozen model-agnostic degeneracy filter (BEFORE windowing, ZERO model NLL!)
        const deg = try evaluateDegeneracy(allocator, cand.domain, cand.raw_text, tok_slice, cfg.degeneracy);
        if (!deg.passed) {
            switch (deg.reason) {
                .pass => {},
                .too_short => rejections[di].rejected_degen_too_short += 1,
                .low_unique_token_block => rejections[di].rejected_degen_low_unique += 1,
                .repeated_lines => rejections[di].rejected_degen_repeated_lines += 1,
                .repeated_8gram => rejections[di].rejected_degen_repeated_8gram += 1,
                .low_byte_entropy => rejections[di].rejected_degen_low_entropy += 1,
                .numeric_or_punct_table => rejections[di].rejected_degen_table += 1,
            }
            continue;
        }

        // 4. Full-document 13-token winnowing (`w=32`) exclusion against P1-P5 and within-batch
        if (prior.isTokenOverlapViolation(tok_slice, cfg.max_winnow_overlap_ratio, cfg.max_winnow_matched_fps)) {
            rejections[di].rejected_prior_winnow += 1;
            continue;
        }
        const batch_ov = batch_winnow.checkOverlap(tok_slice);
        if (batch_ov.matched_fingerprints > cfg.max_winnow_matched_fps or
            (batch_ov.total_fingerprints >= 4 and batch_ov.overlap_ratio > cfg.max_winnow_overlap_ratio))
        {
            rejections[di].rejected_within_dup += 1;
            continue;
        }

        // 5. Split-before-windowing assignment
        const part = assignPhase6Partition(cfg.split_seed, cand.domain, canon_group);
        const tok_off = all_tokens.items.len;
        const role_off = all_roles.items.len;
        try all_tokens.appendSlice(allocator, tok_slice);
        if (cand.pre_roles) |pr| {
            if (pr.len == tok_slice.len) {
                try all_roles.appendSlice(allocator, pr);
            } else {
                try all_roles.appendNTimes(allocator, .ordinary_content, tok_slice.len);
            }
        } else {
            try all_roles.appendNTimes(allocator, .ordinary_content, tok_slice.len);
        }

        const doc_id_copy = try allocator.dupe(u8, cand.doc_id);
        errdefer allocator.free(doc_id_copy);
        const grp_copy = try allocator.dupe(u8, canon_group);
        errdefer allocator.free(grp_copy);
        const repo_copy = try allocator.dupe(u8, cand.source_repo);
        errdefer allocator.free(repo_copy);
        const rev_copy = try allocator.dupe(u8, cand.source_revision);
        errdefer allocator.free(rev_copy);
        const lic_copy = try allocator.dupe(u8, cand.license);
        errdefer allocator.free(lic_copy);

        try docs.append(allocator, .{
            .doc_id = doc_id_copy,
            .canonical_group_key = grp_copy,
            .domain = cand.domain,
            .partition = part,
            .text_sha256 = nh,
            .token_offset = tok_off,
            .token_len = tok_slice.len,
            .role_offset = role_off,
            .source_repo = repo_copy,
            .source_revision = rev_copy,
            .license = lic_copy,
        });

        try seen_doc_ids.put(docs.items[docs.items.len - 1].doc_id, {});
        try seen_norm_hashes.put(nh, {});
        _ = try batch_winnow.indexTokens(tok_slice);

        rejections[di].accepted += 1;
        accepted_by_part[part.idx()] += 1;
        accepted_by_dom[di] += 1;
    }

    if (docs.items.len == 0) return error.EmptyCorpus;

    // 6. Build per-partition suites (fit, dev, holdout) with ZERO cross-partition mixing
    var part_windows: [Phase6Partition.ALL.len]std.ArrayList(Phase6EvalWindow) = .{ .empty, .empty, .empty };
    defer {
        for (&part_windows) |*pw| {
            for (pw.items) |*w| w.deinit(allocator);
            pw.deinit(allocator);
        }
    }

    for (Phase6Partition.ALL) |part| {
        for (cfg.suites) |sp| {
            const need_len = sp.prompt_len + sp.cont_len;
            var picked_groups = std.StringHashMap(void).init(allocator);
            defer picked_groups.deinit();

            // Round-robin across domains to maximize balanced multi-domain coverage.
            var per_dom_indices: [Phase6Domain.ALL.len]std.ArrayList(usize) = .{
                .empty, .empty, .empty, .empty, .empty, .empty, .empty,
            };
            defer for (&per_dom_indices) |*lst| lst.deinit(allocator);

            for (docs.items, 0..) |doc, doc_idx| {
                if (doc.partition != part) continue;
                if (doc.token_len < need_len) continue;
                try per_dom_indices[doc.domain.idx()].append(allocator, doc_idx);
            }

            var cursors: [Phase6Domain.ALL.len]usize = @splat(0);
            var emitted_for_suite: usize = 0;
            while (emitted_for_suite < sp.target_windows) {
                var progressed = false;
                for (Phase6Domain.ALL) |dom| {
                    if (emitted_for_suite >= sp.target_windows) break;
                    const di = dom.idx();
                    while (cursors[di] < per_dom_indices[di].items.len) {
                        const doc_idx = per_dom_indices[di].items[cursors[di]];
                        cursors[di] += 1;
                        const doc = docs.items[doc_idx];
                        if (picked_groups.contains(doc.canonical_group_key)) continue;
                        try picked_groups.put(doc.canonical_group_key, {});

                        const w_toks = all_tokens.items[doc.token_offset .. doc.token_offset + need_len];
                        const w_roles = all_roles.items[doc.role_offset .. doc.role_offset + need_len];
                        const wid = try std.fmt.allocPrint(allocator, "p6_{s}_{s}_{s}_{d:0>3}", .{
                            @tagName(part),
                            sp.name,
                            @tagName(dom),
                            emitted_for_suite,
                        });
                        errdefer allocator.free(wid);

                        try part_windows[part.idx()].append(allocator, .{
                            .window_id = wid,
                            .suite_name = try allocator.dupe(u8, sp.name),
                            .partition = part,
                            .domain = dom,
                            .packing = .contiguous,
                            .token_offset = doc.token_offset,
                            .token_len = need_len,
                            .role_offset = doc.role_offset,
                            .prompt_len = sp.prompt_len,
                            .cont_len = sp.cont_len,
                            .prompt_sha256 = hashTokensHex(w_toks[0..sp.prompt_len]),
                            .target_sha256 = hashTokensHex(w_toks[sp.prompt_len..need_len]),
                            .window_sha256 = hashTokensHex(w_toks),
                            .role_mask_sha256 = phase5_corpus.hashRoleSliceHex(w_roles),
                            .doc_ids = try allocator.dupe(u8, doc.doc_id),
                            .group_keys = try allocator.dupe(u8, doc.canonical_group_key),
                        });
                        emitted_for_suite += 1;
                        progressed = true;
                        break;
                    }
                }
                if (!progressed) break;
            }
        }
    }

    // 7. Strict Disjointness & Non-Packed Long-Context Audit
    const audit = try verifyPhase6Disjointness(
        allocator,
        prior,
        docs.items,
        all_tokens.items,
        &part_windows,
        cfg.max_winnow_overlap_ratio,
        cfg.max_winnow_matched_fps,
    );
    if (!audit.isZeroLeak()) {
        if (audit.packed_long_context_violations > 0) return error.PackedLongContextForbidden;
        if (audit.prior_doc_id_leaks > 0 or audit.prior_group_leaks > 0 or audit.prior_winnow_leaks > 0) {
            return error.PriorLeakDetected;
        }
        return error.CrossPartitionLeakDetected;
    }
    if (cfg.enforce_min_128k_domains) {
        if (audit.long_context_128k_domains[Phase6Partition.dev.idx()] < cfg.min_128k_domains or
            audit.long_context_128k_domains[Phase6Partition.holdout.idx()] < cfg.min_128k_domains)
        {
            return error.InsufficientLongContextDomains;
        }
    }

    // 8. Write tokens.bin, role_masks.bin, 3 partition manifests, and metadata-only sources.json
    try Io.Dir.cwd().createDirPath(io, cfg.out_dir);

    const tok_bin_path = try std.fmt.allocPrint(allocator, "{s}/tokens.bin", .{cfg.out_dir});
    defer allocator.free(tok_bin_path);
    const tok_bytes = try allocator.alloc(u8, all_tokens.items.len * 4);
    defer allocator.free(tok_bytes);
    for (all_tokens.items, 0..) |t, i| {
        std.mem.writeInt(u32, tok_bytes[i * 4 ..][0..4], t, .little);
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = tok_bin_path, .data = tok_bytes });
    const tok_bin_sha = phase3_eval.hashBytesHex(tok_bytes);

    const role_bin_path = try std.fmt.allocPrint(allocator, "{s}/role_masks.bin", .{cfg.out_dir});
    defer allocator.free(role_bin_path);
    const role_bytes = try allocator.alloc(u8, all_roles.items.len);
    defer allocator.free(role_bytes);
    for (all_roles.items, 0..) |r, i| role_bytes[i] = @intFromEnum(r);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = role_bin_path, .data = role_bytes });
    const role_bin_sha = phase3_eval.hashBytesHex(role_bytes);

    const fit_path = try std.fmt.allocPrint(allocator, "{s}/phase6_fit_manifest.json", .{cfg.out_dir});
    defer allocator.free(fit_path);
    const dev_path = try std.fmt.allocPrint(allocator, "{s}/phase6_dev_manifest.json", .{cfg.out_dir});
    defer allocator.free(dev_path);
    const hold_path = try std.fmt.allocPrint(allocator, "{s}/phase6_holdout_manifest.json", .{cfg.out_dir});
    defer allocator.free(hold_path);
    const src_path = try std.fmt.allocPrint(allocator, "{s}/sources.json", .{cfg.out_dir});
    defer allocator.free(src_path);

    const fit_sha = try writePhase6PartitionManifest(allocator, io, fit_path, .fit, cfg.split_seed, tok_bin_path, tok_bin_sha, role_bin_path, role_bin_sha, part_windows[Phase6Partition.fit.idx()].items);
    const dev_sha = try writePhase6PartitionManifest(allocator, io, dev_path, .dev, cfg.split_seed, tok_bin_path, tok_bin_sha, role_bin_path, role_bin_sha, part_windows[Phase6Partition.dev.idx()].items);
    const hold_sha = try writePhase6PartitionManifest(allocator, io, hold_path, .holdout, cfg.split_seed, tok_bin_path, tok_bin_sha, role_bin_path, role_bin_sha, part_windows[Phase6Partition.holdout.idx()].items);
    const src_sha = try writePhase6SourcesManifest(allocator, io, src_path, cfg, prior.report, tok_bin_sha, role_bin_sha, fit_sha, dev_sha, hold_sha, accepted_by_part, accepted_by_dom, rejections, audit);

    if (cfg.seal_holdout_readonly) {
        sealFileReadOnly(io, hold_path);
    }

    return .{
        .out_dir = try allocator.dupe(u8, cfg.out_dir),
        .tokens_bin_sha256 = tok_bin_sha,
        .role_masks_bin_sha256 = role_bin_sha,
        .fit_manifest_sha256 = fit_sha,
        .dev_manifest_sha256 = dev_sha,
        .holdout_manifest_sha256 = hold_sha,
        .sources_manifest_sha256 = src_sha,
        .total_tokens_stored = all_tokens.items.len,
        .accepted_by_partition = accepted_by_part,
        .accepted_by_domain = accepted_by_dom,
        .rejections = rejections,
        .disjointness = audit,
    };
}

pub fn verifyPhase6Disjointness(
    allocator: std.mem.Allocator,
    prior: *const Phase6PriorExclusionIndex,
    docs: []const AcceptedPhase6Doc,
    all_tokens: []const u32,
    part_windows: *const [Phase6Partition.ALL.len]std.ArrayList(Phase6EvalWindow),
    max_winnow_ratio: f64,
    max_winnow_fps: usize,
) !DisjointnessAudit {
    var audit: DisjointnessAudit = .{};

    var doc_owner = std.StringHashMap(Phase6Partition).init(allocator);
    defer doc_owner.deinit();
    var grp_owner = std.StringHashMap(Phase6Partition).init(allocator);
    defer grp_owner.deinit();
    var hash_owner = std.AutoHashMap([32]u8, Phase6Partition).init(allocator);
    defer hash_owner.deinit();

    var part_winnow: [Phase6Partition.ALL.len]WinnowingIndex = .{
        WinnowingIndex.init(allocator),
        WinnowingIndex.init(allocator),
        WinnowingIndex.init(allocator),
    };
    defer for (&part_winnow) |*pw| pw.deinit();

    for (docs) |d| {
        if (prior.excluded_doc_ids.contains(d.doc_id)) audit.prior_doc_id_leaks += 1;
        if (prior.excluded_group_keys.contains(d.canonical_group_key)) audit.prior_group_leaks += 1;

        const dtoks = all_tokens[d.token_offset .. d.token_offset + d.token_len];
        if (prior.isTokenOverlapViolation(dtoks, max_winnow_ratio, max_winnow_fps)) {
            audit.prior_winnow_leaks += 1;
        }

        if (doc_owner.get(d.doc_id)) |prev_p| {
            if (prev_p != d.partition) audit.shared_doc_ids_cross_split += 1;
        } else {
            try doc_owner.put(d.doc_id, d.partition);
        }

        if (grp_owner.get(d.canonical_group_key)) |prev_p| {
            if (prev_p != d.partition) audit.shared_group_keys_cross_split += 1;
        } else {
            try grp_owner.put(d.canonical_group_key, d.partition);
        }

        if (hash_owner.get(d.text_sha256)) |prev_p| {
            if (prev_p != d.partition) audit.shared_text_hashes_cross_split += 1;
        } else {
            try hash_owner.put(d.text_sha256, d.partition);
        }

        _ = try part_winnow[d.partition.idx()].indexTokens(dtoks);
    }

    // Cross-partition winnowing check: every dev & holdout doc vs every other partition's index.
    for (docs) |d| {
        const dtoks = all_tokens[d.token_offset .. d.token_offset + d.token_len];
        for (Phase6Partition.ALL) |other| {
            if (other == d.partition) continue;
            const ov = part_winnow[other.idx()].checkOverlap(dtoks);
            if (ov.matched_fingerprints > max_winnow_fps or
                (ov.total_fingerprints >= 4 and ov.overlap_ratio > max_winnow_ratio))
            {
                audit.winnow_violations_cross_split += 1;
            }
        }
    }

    // Enforce zero packed windows for >=16K and count distinct coherent domains at 128K per partition.
    for (Phase6Partition.ALL) |part| {
        var dom_seen_128k: [Phase6Domain.ALL.len]bool = @splat(false);
        for (part_windows[part.idx()].items) |w| {
            if (w.prompt_len >= 16384 and w.packing != .contiguous) {
                audit.packed_long_context_violations += 1;
            }
            if (w.prompt_len >= 131072) {
                dom_seen_128k[w.domain.idx()] = true;
            }
        }
        var dom_cnt: usize = 0;
        for (dom_seen_128k) |s| {
            if (s) dom_cnt += 1;
        }
        audit.long_context_128k_domains[part.idx()] = dom_cnt;
    }

    return audit;
}

fn writePhase6PartitionManifest(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    partition: Phase6Partition,
    split_seed: []const u8,
    tokens_bin_path: []const u8,
    tokens_bin_sha: [64]u8,
    role_masks_bin_path: []const u8,
    role_masks_bin_sha: [64]u8,
    windows: []const Phase6EvalWindow,
) ![64]u8 {
    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(allocator);

    try js.print(allocator,
        \\{{
        \\  "schema_version": {d},
        \\  "partition": "{s}",
        \\  "split_seed": "{s}",
        \\  "winnow_k": {d},
        \\  "winnow_w": {d},
        \\  "tokens_bin_path": "{s}",
        \\  "tokens_bin_sha256": "{s}",
        \\  "role_masks_bin_path": "{s}",
        \\  "role_masks_bin_sha256": "{s}",
        \\  "windows": [
        \\
    , .{
        PHASE6_SCHEMA_VERSION,
        @tagName(partition),
        split_seed,
        WINNOW_SHINGLE_K,
        WINNOW_WINDOW_W,
        tokens_bin_path,
        tokens_bin_sha,
        role_masks_bin_path,
        role_masks_bin_sha,
    });

    for (windows, 0..) |w, i| {
        try js.appendSlice(allocator, "    {\"window_id\":");
        try serve.template.appendJsonQuotedString(&js, allocator, w.window_id);
        try js.print(allocator,
            ",\"suite\":\"{s}\",\"domain\":\"{s}\",\"packing\":\"{s}\",\"token_offset\":{d},\"token_len\":{d},\"role_offset\":{d},\"prompt_len\":{d},\"cont_len\":{d},\"prompt_sha256\":\"{s}\",\"target_sha256\":\"{s}\",\"window_sha256\":\"{s}\",\"role_mask_sha256\":\"{s}\",\"doc_ids\":",
            .{
                w.suite_name,
                @tagName(w.domain),
                @tagName(w.packing),
                w.token_offset,
                w.token_len,
                w.role_offset,
                w.prompt_len,
                w.cont_len,
                w.prompt_sha256,
                w.target_sha256,
                w.window_sha256,
                w.role_mask_sha256,
            },
        );
        try serve.template.appendJsonQuotedString(&js, allocator, w.doc_ids);
        try js.appendSlice(allocator, ",\"group_keys\":");
        try serve.template.appendJsonQuotedString(&js, allocator, w.group_keys);
        try js.print(allocator, "}}{s}\n", .{if (i + 1 < windows.len) "," else ""});
    }

    try js.appendSlice(allocator, "  ]\n}\n");
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = js.items });
    return phase3_eval.hashBytesHex(js.items);
}

fn writePhase6SourcesManifest(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    cfg: BuildPhase6CorpusConfig,
    prior_rep: PriorExclusionLoadReport,
    tokens_bin_sha: [64]u8,
    role_masks_bin_sha: [64]u8,
    fit_sha: [64]u8,
    dev_sha: [64]u8,
    hold_sha: [64]u8,
    accepted_by_part: [Phase6Partition.ALL.len]usize,
    accepted_by_dom: [Phase6Domain.ALL.len]usize,
    rejections: [Phase6Domain.ALL.len]DomainRejectionCounts,
    audit: DisjointnessAudit,
) ![64]u8 {
    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(allocator);

    try js.print(allocator,
        \\{{
        \\  "schema_version": {d},
        \\  "split_seed": "{s}",
        \\  "tokens_bin_sha256": "{s}",
        \\  "role_masks_bin_sha256": "{s}",
        \\  "fit_manifest_sha256": "{s}",
        \\  "dev_manifest_sha256": "{s}",
        \\  "holdout_manifest_sha256": "{s}",
        \\  "prior_exclusion": {{
        \\    "p4_docs": {d},
        \\    "p5_manifest_groups": {d},
        \\    "p4_tokens_indexed": {d},
        \\    "p5_tokens_indexed": {d},
        \\    "total_winnow_fps": {d}
        \\  }},
        \\  "degeneracy_filter_frozen": {{
        \\    "model_agnostic": true,
        \\    "min_unique_token_ratio_4k": {d:.4},
        \\    "max_top_line_fraction": {d:.4},
        \\    "max_repeated_8gram_fraction": {d:.4},
        \\    "min_byte_entropy_bpb": {d:.4}
        \\  }},
        \\  "accepted_by_partition": {{"fit": {d}, "dev": {d}, "holdout": {d}}},
        \\  "disjointness": {{
        \\    "zero_leak": {},
        \\    "packed_long_context_violations": {d},
        \\    "long_128k_domains_fit": {d},
        \\    "long_128k_domains_dev": {d},
        \\    "long_128k_domains_holdout": {d}
        \\  }},
        \\  "domain_rejections": {{
        \\
    , .{
        PHASE6_SCHEMA_VERSION,
        cfg.split_seed,
        tokens_bin_sha,
        role_masks_bin_sha,
        fit_sha,
        dev_sha,
        hold_sha,
        prior_rep.p4_docs,
        prior_rep.p5_manifest_groups,
        prior_rep.p4_tokens_indexed,
        prior_rep.p5_tokens_indexed,
        prior_rep.total_winnow_fps,
        cfg.degeneracy.min_unique_token_ratio_4k,
        cfg.degeneracy.max_top_line_fraction,
        cfg.degeneracy.max_repeated_8gram_fraction,
        cfg.degeneracy.min_byte_entropy_bpb,
        accepted_by_part[Phase6Partition.fit.idx()],
        accepted_by_part[Phase6Partition.dev.idx()],
        accepted_by_part[Phase6Partition.holdout.idx()],
        audit.isZeroLeak(),
        audit.packed_long_context_violations,
        audit.long_context_128k_domains[Phase6Partition.fit.idx()],
        audit.long_context_128k_domains[Phase6Partition.dev.idx()],
        audit.long_context_128k_domains[Phase6Partition.holdout.idx()],
    });

    for (Phase6Domain.ALL, 0..) |dom, i| {
        const r = rejections[dom.idx()];
        try js.print(allocator,
            "    \"{s}\": {{\"seen\":{d},\"accepted\":{d},\"secret_utf8\":{d},\"prior_doc\":{d},\"prior_grp\":{d},\"prior_hash\":{d},\"prior_url\":{d},\"prior_winnow\":{d},\"within_dup\":{d},\"degen_short\":{d},\"degen_unique\":{d},\"degen_lines\":{d},\"degen_8gram\":{d},\"degen_entropy\":{d},\"degen_table\":{d}}}{s}\n",
            .{
                @tagName(dom),
                r.candidates_seen,
                accepted_by_dom[dom.idx()],
                r.rejected_secret_or_utf8,
                r.rejected_prior_doc_id,
                r.rejected_prior_group,
                r.rejected_prior_norm_hash,
                r.rejected_prior_url,
                r.rejected_prior_winnow,
                r.rejected_within_dup,
                r.rejected_degen_too_short,
                r.rejected_degen_low_unique,
                r.rejected_degen_repeated_lines,
                r.rejected_degen_repeated_8gram,
                r.rejected_degen_low_entropy,
                r.rejected_degen_table,
                if (i + 1 < Phase6Domain.ALL.len) "," else "",
            },
        );
    }

    try js.appendSlice(allocator, "  }\n}\n");
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = js.items });
    return phase3_eval.hashBytesHex(js.items);
}

// ============================================================================
// 5. Direct Zig-Only Public Shard & HF Page Acquisition (Zero Credentials)
// ============================================================================

/// Direct Dolma v1.6 URLs (ODC-BY, public `olmo-data.org`) targeting coherent long documents:
/// - `books-0000..0002` (long prose/books -> 64K-128K+)
/// - `pes2o_v2-0000..0003` (scientific papers -> 16K-128K+)
/// - `stack-v4-train-0000..0003` (code -> 16K-128K+, passed through degeneracy filter)
pub const RECOMMENDED_DOLMA_V16_LONG_URLS = [_][]const u8{
    "https://olmo-data.org/dolma-v1_6/books/books-0000.json.gz",
    "https://olmo-data.org/dolma-v1_6/books/books-0001.json.gz",
    "https://olmo-data.org/dolma-v1_6/pes2o/pes2o_v2-0000.json.gz",
    "https://olmo-data.org/dolma-v1_6/pes2o/pes2o_v2-0001.json.gz",
    "https://olmo-data.org/dolma-v1_6/stack/stack-v4-train-0000.json.gz",
    "https://olmo-data.org/dolma-v1_6/stack/stack-v4-train-0001.json.gz",
};

/// Downloads unused HF Datasets Server pages at offsets strictly disjoint from P1-P5,
/// enforcing both the fail-closed free-disk floor (`min_free_disk_bytes`) and the bounded
/// raw acquisition cache ceiling (`max_acq_cache_bytes`).
pub fn acquirePhase6FreshHfPagesBounded(
    allocator: std.mem.Allocator,
    io: Io,
    acq_dir: []const u8,
    pages_per_block: usize,
    min_free_disk_bytes: u64,
    max_acq_cache_bytes: u64,
    log_writer: ?*std.Io.Writer,
) !usize {
    try validatePhase6OutputPath(acq_dir);
    _ = try checkAvailableDiskSpaceBytes(acq_dir, min_free_disk_bytes);
    if (try computeDirectorySizeBytes(allocator, io, acq_dir) >= max_acq_cache_bytes) {
        return error.AcquisitionBudgetExceeded;
    }

    var fetched: usize = 0;

    const fw_dir = try std.fmt.allocPrint(allocator, "{s}/fineweb_edu", .{acq_dir});
    defer allocator.free(fw_dir);
    const fw_starts = [_]usize{ 30000, 33000, 36000, 39000 };
    for (fw_starts) |sp| {
        _ = try checkAvailableDiskSpaceBytes(acq_dir, min_free_disk_bytes);
        if (try computeDirectorySizeBytes(allocator, io, acq_dir) >= max_acq_cache_bytes) {
            return error.AcquisitionBudgetExceeded;
        }
        fetched += try calibrate.fetchHfDatasetPages(
            allocator,
            io,
            fw_dir,
            "HuggingFaceFW%2Ffineweb-edu",
            "sample-10BT",
            "train",
            "p6_fw_edu_",
            pages_per_block,
            sp,
            log_writer,
        );
    }

    const fm_dir = try std.fmt.allocPrint(allocator, "{s}/finemath_4plus", .{acq_dir});
    defer allocator.free(fm_dir);
    const fm_starts = [_]usize{ 22000, 25000, 28000 };
    for (fm_starts) |sp| {
        _ = try checkAvailableDiskSpaceBytes(acq_dir, min_free_disk_bytes);
        if (try computeDirectorySizeBytes(allocator, io, acq_dir) >= max_acq_cache_bytes) {
            return error.AcquisitionBudgetExceeded;
        }
        fetched += try calibrate.fetchHfDatasetPages(
            allocator,
            io,
            fm_dir,
            "HuggingFaceTB%2Ffinemath",
            "finemath-4plus",
            "train",
            "p6_finemath_",
            pages_per_block,
            sp,
            log_writer,
        );
    }

    const fw2_dir = try std.fmt.allocPrint(allocator, "{s}/fineweb2", .{acq_dir});
    defer allocator.free(fw2_dir);
    const langs = [_][]const u8{ "deu_Latn", "fra_Latn", "spa_Latn", "cmn_Hani", "dan_Latn" };
    for (langs) |lang| {
        _ = try checkAvailableDiskSpaceBytes(acq_dir, min_free_disk_bytes);
        if (try computeDirectorySizeBytes(allocator, io, acq_dir) >= max_acq_cache_bytes) {
            return error.AcquisitionBudgetExceeded;
        }
        const pref = try std.fmt.allocPrint(allocator, "p6_fw2_{s}_", .{lang});
        defer allocator.free(pref);
        fetched += try calibrate.fetchHfDatasetPages(
            allocator,
            io,
            fw2_dir,
            "HuggingFaceFW%2Ffineweb-2",
            lang,
            "train",
            pref,
            pages_per_block,
            4000,
            log_writer,
        );
    }

    return fetched;
}

pub fn acquirePhase6FreshHfPages(
    allocator: std.mem.Allocator,
    io: Io,
    acq_dir: []const u8,
    pages_per_block: usize,
    log_writer: ?*std.Io.Writer,
) !usize {
    return acquirePhase6FreshHfPagesBounded(
        allocator,
        io,
        acq_dir,
        pages_per_block,
        DEFAULT_MIN_FREE_DISK_BYTES,
        MAX_ACQUISITION_CACHE_BYTES,
        log_writer,
    );
}

/// Maps Dolma v1.6 `source` metadata field to Phase VI's 7-domain taxonomy.
pub fn mapDolmaSourceToPhase6Domain(src: []const u8) ?Phase6Domain {
    if (std.mem.indexOf(u8, src, "gutenberg") != null or std.mem.indexOf(u8, src, "books") != null) {
        return .dolma_books;
    }
    if (std.mem.indexOf(u8, src, "pes2o") != null or std.mem.indexOf(u8, src, "s2orc") != null) {
        return .scientific_papers;
    }
    if (std.mem.indexOf(u8, src, "stack") != null or std.mem.indexOf(u8, src, "starcoder") != null) {
        return .code;
    }
    if (std.mem.indexOf(u8, src, "wiki") != null or std.mem.indexOf(u8, src, "c4") != null or std.mem.indexOf(u8, src, "common-crawl") != null) {
        return .dolma_books;
    }
    return null;
}

/// Fast text-only pre-screen matching `FROZEN_DEGENERACY_CONFIG` byte-entropy & char-composition
/// bounds so obvious boilerplate/tables do not consume finite length-tier reservoir slots before
/// full token-level `evaluateDegeneracy` runs. Strictly model-agnostic!
pub fn passesTextOnlyDegeneracyPrecheck(domain: Phase6Domain, raw_text: []const u8, cfg: DegeneracyFilterConfig) bool {
    if (raw_text.len < 200) return false;
    var byte_counts: [256]u64 = @splat(0);
    var alpha_cnt: u64 = 0;
    var non_alnum_non_ws: u64 = 0;
    var non_ws_cnt: u64 = 0;
    for (raw_text) |b| {
        byte_counts[b] += 1;
        const is_ws = (b == ' ' or b == '\t' or b == '\n' or b == '\r');
        if (!is_ws) {
            non_ws_cnt += 1;
            const is_alpha = (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or (b >= 0x80);
            const is_digit = (b >= '0' and b <= '9');
            if (is_alpha) {
                alpha_cnt += 1;
            } else if (!is_digit) {
                non_alnum_non_ws += 1;
            }
        }
    }
    var entropy: f64 = 0.0;
    const total_b_f = @as(f64, @floatFromInt(raw_text.len));
    for (byte_counts) |c| {
        if (c == 0) continue;
        const p = @as(f64, @floatFromInt(c)) / total_b_f;
        entropy -= p * std.math.log2(p);
    }
    if (entropy < cfg.min_byte_entropy_bpb) return false;
    const alpha_ratio = if (non_ws_cnt > 0) @as(f64, @floatFromInt(alpha_cnt)) / @as(f64, @floatFromInt(non_ws_cnt)) else 0.0;
    const non_alnum_ratio = if (non_ws_cnt > 0) @as(f64, @floatFromInt(non_alnum_non_ws)) / @as(f64, @floatFromInt(non_ws_cnt)) else 1.0;
    const min_alpha = if (domain.isCode() or domain == .math) cfg.min_alpha_char_ratio_code else cfg.min_alpha_char_ratio_prose;
    const max_punct = if (domain.isCode() or domain == .math) cfg.max_non_alnum_punct_code else cfg.max_non_alnum_punct_prose;
    return alpha_ratio >= min_alpha and non_alnum_ratio <= max_punct;
}

/// Per-domain length-tier reservoir caps so streaming multi-GB `.json.gz` shards gathers balanced
/// 1K/4K/16K/32K/64K/128K contiguous documents in bounded RAM and CPU time.
pub const DomainTierReservoir = struct {
    counts: [6]usize = @splat(0),
    caps: [6]usize = .{ 48, 48, 48, 48, 64, 96 }, // 1k, 4k, 16k, 32k, 64k, 128k

    pub fn tierForCharLen(n: usize) ?usize {
        if (n >= 640_000) return 5; // >= 131,584 tokens reliably across prose/arXiv/USGPO/code
        if (n >= 320_000) return 4; // >= 66,048 tokens
        if (n >= 160_000) return 3; // >= 33,280 tokens
        if (n >= 80_000) return 2; // >= 16,896 tokens
        if (n >= 20_000) return 1; // >= 4,608 tokens
        if (n >= 6_000) return 0; // >= 1,536 tokens
        return null;
    }

    pub fn wants(self: *const DomainTierReservoir, char_len: usize) ?usize {
        const t = tierForCharLen(char_len) orelse return null;
        if (self.counts[t] < self.caps[t]) return t;
        return null;
    }

    pub fn allFull(self: *const DomainTierReservoir) bool {
        for (0..6) |i| {
            if (self.counts[i] < self.caps[i]) return false;
        }
        return true;
    }
};

/// Streams a Dolma v1.6 `.json.gz` shard (full or truncated prefix) in bounded ~192 KiB I/O RAM,
/// pre-filtering against P1-P5 metadata/text exclusion and filling `reservoir` across all 6 length tiers.
pub fn streamDolmaGzipShardToCandidates(
    arena_alloc: std.mem.Allocator,
    scratch_alloc: std.mem.Allocator,
    io: Io,
    path: []const u8,
    forced_domain: Phase6Domain,
    source_repo: []const u8,
    source_revision: []const u8,
    license: []const u8,
    prior: *const Phase6PriorExclusionIndex,
    reservoir: *DomainTierReservoir,
    cands: *std.ArrayList(CandidateDocument),
    max_lines: usize,
) !usize {
    var file = try Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);

    const io_buf = try scratch_alloc.alloc(u8, 64 * 1024);
    defer scratch_alloc.free(io_buf);
    var freader = file.reader(io, io_buf);

    const flate_buf = try scratch_alloc.alloc(u8, std.compress.flate.max_window_len);
    defer scratch_alloc.free(flate_buf);
    var decomp = std.compress.flate.Decompress.init(&freader.interface, .gzip, flate_buf);

    const read_buf = try scratch_alloc.alloc(u8, 64 * 1024);
    defer scratch_alloc.free(read_buf);
    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(scratch_alloc);

    var lines_scanned: usize = 0;
    var added: usize = 0;
    var stop = false;

    while (!stop) {
        const n = decomp.reader.readSliceShort(read_buf) catch break;
        if (n == 0) break;

        var start: usize = 0;
        const slice = read_buf[0..n];
        while (std.mem.indexOfScalarPos(u8, slice, start, '\n')) |nl| {
            try line_buf.appendSlice(scratch_alloc, slice[start..nl]);
            const trimmed = trimAsciiWs(line_buf.items);
            if (trimmed.len > 0) {
                lines_scanned += 1;
                if (try maybeIngestDolmaJsonLine(
                    arena_alloc,
                    scratch_alloc,
                    trimmed,
                    forced_domain,
                    source_repo,
                    source_revision,
                    license,
                    prior,
                    reservoir,
                    cands,
                )) {
                    added += 1;
                }
                if (reservoir.allFull() or (max_lines > 0 and lines_scanned >= max_lines)) {
                    stop = true;
                    break;
                }
            }
            line_buf.clearRetainingCapacity();
            start = nl + 1;
        }
        if (!stop and start < slice.len) {
            if (line_buf.items.len + (slice.len - start) <= 16 * 1024 * 1024) {
                try line_buf.appendSlice(scratch_alloc, slice[start..]);
            } else {
                line_buf.clearRetainingCapacity();
            }
        }
    }

    return added;
}

fn maybeIngestDolmaJsonLine(
    arena_alloc: std.mem.Allocator,
    scratch_alloc: std.mem.Allocator,
    line: []const u8,
    forced_domain: Phase6Domain,
    source_repo: []const u8,
    source_revision: []const u8,
    license: []const u8,
    prior: *const Phase6PriorExclusionIndex,
    reservoir: *DomainTierReservoir,
    cands: *std.ArrayList(CandidateDocument),
) !bool {
    // Fast length pre-screen before JSON parsing: even with JSON escaping overhead, short lines
    // cannot satisfy >= 5,500 chars; skip lines whose needed tier is already full.
    if (line.len < 5_600) return false;

    var parsed = std.json.parseFromSlice(std.json.Value, scratch_alloc, line, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const obj = parsed.value.object;

    const text = switch (obj.get("text") orelse return false) {
        .string => |s| s,
        else => return false,
    };
    const tier = reservoir.wants(text.len) orelse return false;
    const clipped = utf8ClipPrefix(text, MAX_DOC_CHAR_PREFIX_128K);
    if (!std.unicode.utf8ValidateSlice(clipped) or containsSecretOrCredential(clipped)) return false;
    if (!passesTextOnlyDegeneracyPrecheck(forced_domain, clipped, FROZEN_DEGENERACY_CONFIG)) return false;

    const raw_id = switch (obj.get("id") orelse return false) {
        .string => |s| s,
        else => return false,
    };
    const src_tag = if (obj.get("source")) |sv| switch (sv) {
        .string => |s| s,
        else => @tagName(forced_domain),
    } else @tagName(forced_domain);

    const doc_id = try std.fmt.allocPrint(scratch_alloc, "dolma:{s}:{s}", .{ src_tag, raw_id });
    defer scratch_alloc.free(doc_id);
    const gkind: GroupKeyKind = if (forced_domain == .code) .repo_name else .document_id;
    const canon_grp = try phase5_corpus.canonicalizeGroupKey(scratch_alloc, gkind, raw_id);
    defer scratch_alloc.free(canon_grp);

    if (prior.checkMetadataAndText(doc_id, canon_grp, null, clipped) != .none) return false;

    try cands.append(arena_alloc, .{
        .doc_id = try arena_alloc.dupe(u8, doc_id),
        .group_kind = gkind,
        .raw_group_key = try arena_alloc.dupe(u8, raw_id),
        .domain = forced_domain,
        .source_repo = source_repo,
        .source_revision = source_revision,
        .license = license,
        .url = null,
        .raw_text = try arena_alloc.dupe(u8, clipped),
    });
    reservoir.counts[tier] += 1;
    return true;
}

/// Streams local OASST1 `2023-04-12_oasst_ready.trees.jsonl`, formats unseen trees with the
/// official Qwen3.8 chat template (`formatQwen38ChatWithSpans` + `tokenizeQwen38ChatWithRoleMask`),
/// and appends fresh `chat` candidates with exact `ChatTokenRole` masks.
pub fn loadOasst1ChatCandidates(
    arena_alloc: std.mem.Allocator,
    scratch_alloc: std.mem.Allocator,
    io: Io,
    trees_jsonl_path: []const u8,
    bpe: *const model.BpeTokenizer,
    prior: *const Phase6PriorExclusionIndex,
    cands: *std.ArrayList(CandidateDocument),
    max_kept: usize,
) !usize {
    var file = Io.Dir.cwd().openFile(io, trees_jsonl_path, .{ .mode = .read_only }) catch return 0;
    defer file.close(io);

    const chunk_buf = try scratch_alloc.alloc(u8, 128 * 1024);
    defer scratch_alloc.free(chunk_buf);
    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(scratch_alloc);

    var file_off: u64 = 0;
    var kept: usize = 0;

    while (kept < max_kept) {
        const n = try file.readPositional(io, &.{chunk_buf}, file_off);
        if (n == 0) break;
        file_off += n;

        var start: usize = 0;
        const slice = chunk_buf[0..n];
        while (std.mem.indexOfScalarPos(u8, slice, start, '\n')) |nl| {
            try line_buf.appendSlice(scratch_alloc, slice[start..nl]);
            const trimmed = trimAsciiWs(line_buf.items);
            if (trimmed.len > 0) {
                if (try maybeIngestOasstTreeLine(arena_alloc, scratch_alloc, trimmed, bpe, prior, cands)) {
                    kept += 1;
                    if (kept >= max_kept) break;
                }
            }
            line_buf.clearRetainingCapacity();
            start = nl + 1;
        }
        if (kept >= max_kept) break;
        if (start < slice.len) {
            if (line_buf.items.len + (slice.len - start) <= 4 * 1024 * 1024) {
                try line_buf.appendSlice(scratch_alloc, slice[start..]);
            } else {
                line_buf.clearRetainingCapacity();
            }
        }
    }
    return kept;
}

fn maybeIngestOasstTreeLine(
    arena_alloc: std.mem.Allocator,
    scratch_alloc: std.mem.Allocator,
    line: []const u8,
    bpe: *const model.BpeTokenizer,
    prior: *const Phase6PriorExclusionIndex,
    cands: *std.ArrayList(CandidateDocument),
) !bool {
    var parsed = std.json.parseFromSlice(std.json.Value, scratch_alloc, line, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const obj = parsed.value.object;

    const tree_id = switch (obj.get("message_tree_id") orelse return false) {
        .string => |s| s,
        else => return false,
    };
    const prompt_obj = switch (obj.get("prompt") orelse return false) {
        .object => |o| o,
        else => return false,
    };

    const turns_opt = try phase5_corpus.extractOasstChatTurns(scratch_alloc, prompt_obj);
    const turns = turns_opt orelse return false;
    defer scratch_alloc.free(turns);
    if (turns.len < 2) return false;

    var rendered = try phase5_corpus.formatQwen38ChatWithSpans(scratch_alloc, turns, .{
        .enable_thinking = false,
        .add_generation_prompt = false,
    });
    defer rendered.deinit(scratch_alloc);
    if (rendered.text.len < 4000 or !std.unicode.utf8ValidateSlice(rendered.text) or containsSecretOrCredential(rendered.text)) {
        return false;
    }

    const doc_id = try std.fmt.allocPrint(scratch_alloc, "oasst1:{s}", .{tree_id});
    defer scratch_alloc.free(doc_id);
    const canon_grp = try phase5_corpus.canonicalizeGroupKey(scratch_alloc, .conversation_tree_id, tree_id);
    defer scratch_alloc.free(canon_grp);
    if (prior.checkMetadataAndText(doc_id, canon_grp, null, rendered.text) != .none) return false;

    var tok_chat = try phase5_corpus.tokenizeQwen38ChatWithRoleMask(scratch_alloc, bpe, &rendered, false);
    defer tok_chat.deinit(scratch_alloc);
    if (tok_chat.tokens.len < 1536) return false;

    try cands.append(arena_alloc, .{
        .doc_id = try arena_alloc.dupe(u8, doc_id),
        .group_kind = .conversation_tree_id,
        .raw_group_key = try arena_alloc.dupe(u8, tree_id),
        .domain = .chat,
        .source_repo = "OpenAssistant/oasst1",
        .source_revision = REV_OASST1,
        .license = "Apache-2.0",
        .url = null,
        .raw_text = try arena_alloc.dupe(u8, rendered.text),
        .pre_tokens = try arena_alloc.dupe(u32, tok_chat.tokens),
        .pre_roles = try arena_alloc.dupe(ChatTokenRole, tok_chat.roles),
    });
    return true;
}

// ============================================================================
// 6. Phase VI Manifest Loader (Used by Eval, Needles & Grounded QA)
// ============================================================================

pub const LoadedPhase6Window = struct {
    window_id: []u8,
    suite_name: []u8,
    domain: Phase6Domain,
    packing: WindowPackingKind,
    prompt_len: usize,
    cont_len: usize,
    prompt_sha256: [64]u8,
    target_sha256: [64]u8,
    window_sha256: [64]u8,
    doc_ids: []u8,
    group_keys: []u8,
    tokens: []u32,
    roles: []ChatTokenRole,

    pub fn deinit(self: *LoadedPhase6Window, allocator: std.mem.Allocator) void {
        allocator.free(self.window_id);
        allocator.free(self.suite_name);
        allocator.free(self.doc_ids);
        allocator.free(self.group_keys);
        allocator.free(self.tokens);
        allocator.free(self.roles);
    }
};

pub fn loadPhase6ManifestSuite(
    allocator: std.mem.Allocator,
    io: Io,
    manifest_path: []const u8,
    suite_filter: ?[]const u8,
    allow_holdout: bool,
) ![]LoadedPhase6Window {
    const man_bytes = try Io.Dir.cwd().readFileAlloc(io, manifest_path, allocator, .unlimited);
    defer allocator.free(man_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, man_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidManifest;
    const root = parsed.value.object;

    // 1. Fail-closed schema version & partition access guard
    const schema_ver_val = root.get("schema_version") orelse return error.InvalidManifest;
    if (schema_ver_val != .integer or schema_ver_val.integer != PHASE6_SCHEMA_VERSION) {
        return error.InvalidManifest;
    }
    const part_s = switch (root.get("partition") orelse return error.InvalidManifest) {
        .string => |s| s,
        else => return error.InvalidManifest,
    };
    const part = Phase6Partition.parse(part_s) orelse return error.InvalidManifest;
    if (part == .holdout and !allow_holdout) return error.HoldoutAccessForbidden;

    const tok_path = switch (root.get("tokens_bin_path") orelse return error.InvalidManifest) {
        .string => |s| s,
        else => return error.InvalidManifest,
    };
    const role_path = switch (root.get("role_masks_bin_path") orelse return error.InvalidManifest) {
        .string => |s| s,
        else => return error.InvalidManifest,
    };
    const win_arr = switch (root.get("windows") orelse return error.InvalidManifest) {
        .array => |a| a,
        else => return error.InvalidManifest,
    };

    var tok_file = try Io.Dir.cwd().openFile(io, tok_path, .{ .mode = .read_only });
    defer tok_file.close(io);
    var role_file = try Io.Dir.cwd().openFile(io, role_path, .{ .mode = .read_only });
    defer role_file.close(io);

    var out: std.ArrayList(LoadedPhase6Window) = .empty;
    errdefer {
        for (out.items) |*w| w.deinit(allocator);
        out.deinit(allocator);
    }

    for (win_arr.items) |wv| {
        if (wv != .object) return error.InvalidManifest;
        const wo = wv.object;
        const sname = switch (wo.get("suite") orelse return error.InvalidManifest) {
            .string => |s| s,
            else => return error.InvalidManifest,
        };
        if (suite_filter) |sf| {
            if (!std.mem.eql(u8, sname, sf)) continue;
        }
        const wid = switch (wo.get("window_id") orelse return error.InvalidManifest) {
            .string => |s| s,
            else => return error.InvalidManifest,
        };
        const dom_s = switch (wo.get("domain") orelse return error.InvalidManifest) {
            .string => |s| s,
            else => return error.InvalidManifest,
        };
        const dom = Phase6Domain.parse(dom_s) orelse return error.InvalidManifest;
        const pack_s = switch (wo.get("packing") orelse return error.InvalidManifest) {
            .string => |s| s,
            else => return error.InvalidManifest,
        };
        const packing = WindowPackingKind.parse(pack_s) orelse return error.InvalidManifest;

        const tok_off: usize = @intCast((wo.get("token_offset") orelse return error.InvalidManifest).integer);
        const tok_len: usize = @intCast((wo.get("token_len") orelse return error.InvalidManifest).integer);
        const role_off: usize = @intCast((wo.get("role_offset") orelse return error.InvalidManifest).integer);
        const prompt_len: usize = @intCast((wo.get("prompt_len") orelse return error.InvalidManifest).integer);
        const cont_len: usize = @intCast((wo.get("cont_len") orelse return error.InvalidManifest).integer);
        if (tok_len != prompt_len + cont_len) return error.InvalidManifest;

        const exp_prompt_sha = switch (wo.get("prompt_sha256") orelse return error.InvalidManifest) {
            .string => |s| s,
            else => return error.InvalidManifest,
        };
        const exp_target_sha = switch (wo.get("target_sha256") orelse return error.InvalidManifest) {
            .string => |s| s,
            else => return error.InvalidManifest,
        };
        const exp_window_sha = switch (wo.get("window_sha256") orelse return error.InvalidManifest) {
            .string => |s| s,
            else => return error.InvalidManifest,
        };
        const exp_role_sha = switch (wo.get("role_mask_sha256") orelse return error.InvalidManifest) {
            .string => |s| s,
            else => return error.InvalidManifest,
        };
        const doc_ids = (wo.get("doc_ids") orelse return error.InvalidManifest).string;
        const group_keys = (wo.get("group_keys") orelse return error.InvalidManifest).string;

        if (prompt_len >= 16384 and packing != .contiguous) {
            return error.PackedLongContextForbidden;
        }

        const raw_tok_bytes = try allocator.alloc(u8, tok_len * 4);
        defer allocator.free(raw_tok_bytes);
        var tok_got: usize = 0;
        while (tok_got < raw_tok_bytes.len) {
            const n_read = try tok_file.readPositional(io, &.{raw_tok_bytes[tok_got..]}, @as(u64, tok_off) * 4 + tok_got);
            if (n_read == 0) return error.InvalidTokensFile;
            tok_got += n_read;
        }

        const toks = try allocator.alloc(u32, tok_len);
        errdefer allocator.free(toks);
        for (0..tok_len) |i| {
            toks[i] = std.mem.readInt(u32, raw_tok_bytes[i * 4 ..][0..4], .little);
        }

        const raw_role_bytes = try allocator.alloc(u8, tok_len);
        defer allocator.free(raw_role_bytes);
        var role_got: usize = 0;
        while (role_got < raw_role_bytes.len) {
            const nr = try role_file.readPositional(io, &.{raw_role_bytes[role_got..]}, @as(u64, role_off) + role_got);
            if (nr == 0) return error.InvalidTokensFile;
            role_got += nr;
        }

        const roles = try allocator.alloc(ChatTokenRole, tok_len);
        errdefer allocator.free(roles);
        for (raw_role_bytes, 0..) |rb, i| {
            roles[i] = ChatTokenRole.fromByte(rb) orelse return error.InvalidManifest;
        }

        // 2. Recompute and strictly verify all 4 window integrity hashes!
        const actual_prompt_sha = hashTokensHex(toks[0..prompt_len]);
        const actual_target_sha = hashTokensHex(toks[prompt_len .. prompt_len + cont_len]);
        const actual_window_sha = hashTokensHex(toks);
        const actual_role_sha = phase5_corpus.hashRoleSliceHex(roles);
        if (!std.mem.eql(u8, &actual_prompt_sha, exp_prompt_sha) or
            !std.mem.eql(u8, &actual_target_sha, exp_target_sha) or
            !std.mem.eql(u8, &actual_window_sha, exp_window_sha) or
            !std.mem.eql(u8, &actual_role_sha, exp_role_sha))
        {
            return error.ManifestHashMismatch;
        }

        try out.append(allocator, .{
            .window_id = try allocator.dupe(u8, wid),
            .suite_name = try allocator.dupe(u8, sname),
            .domain = dom,
            .packing = packing,
            .prompt_len = prompt_len,
            .cont_len = cont_len,
            .prompt_sha256 = actual_prompt_sha,
            .target_sha256 = actual_target_sha,
            .window_sha256 = actual_window_sha,
            .doc_ids = try allocator.dupe(u8, doc_ids),
            .group_keys = try allocator.dupe(u8, group_keys),
            .tokens = toks,
            .roles = roles,
        });
    }

    return try out.toOwnedSlice(allocator);
}
