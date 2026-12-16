const std = @import("std");
const Io = std.Io;
const model = @import("../model/mod.zig");
const serve = @import("../serve/mod.zig");
const calibrate = @import("calibrate.zig");
const phase2_eval = @import("phase2_eval.zig");
const phase3_eval = @import("phase3_eval.zig");
const phase4_corpus = @import("phase4_corpus.zig");
const phase5_corpus = @import("phase5_corpus.zig");
const phase5_lock = @import("phase5_lock.zig");
const phase5_chat_eval = @import("phase5_chat_eval.zig");

pub const DomainKind = phase4_corpus.DomainKind;
pub const PartitionKind = phase4_corpus.PartitionKind;
pub const ChatTokenRole = phase5_corpus.ChatTokenRole;
pub const WindowPackingKind = phase5_corpus.WindowPackingKind;
pub const GroupKeyKind = phase5_corpus.GroupKeyKind;

pub const DEFAULT_CONFIRM_OUT_DIR: []const u8 = "zig-out/phase5-confirm";
pub const DEFAULT_P4_BASE_DIR: []const u8 = "zig-out/hf-cache/refract-phase4";
pub const DEFAULT_P5_ACQ_DIR: []const u8 = "zig-out/hf-cache/refract-phase5/acquisition";
pub const DEFAULT_QWEN38_HF_DIR: []const u8 = "zig-out/hf-cache/Qwen3.8-27B";
pub const DEFAULT_CONFIRM_SPLIT_SEED: []const u8 = phase5_corpus.PHASE5_SPLIT_SEED;

pub const REV_FINEWEB_EDU: []const u8 = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9";
pub const REV_DOLMA: []const u8 = "7f48140530a023e9ea4c5cfb141160922727d4d3";
pub const REV_FINEMATH: []const u8 = "e92b25a616738fe95dc186b64dfb19f9c8525594";
pub const REV_OASST1: []const u8 = "fdf72ae0827c1cda404aff25b6603abec9e3399b";
pub const REV_FINEWEB2: []const u8 = "af9c13333eb981300149d5ca60a8e9d659b276b9";

pub const ConfirmBuilderError = error{
    EmptyConfirmationStore,
    NoValidConfirmationSuites,
    JinjaParityMismatch,
    InvalidRoleBoundary,
    DrafterMustBeDisabled,
    SuiteNotFoundInManifest,
    InvalidConfirmManifest,
    TokenBufferHashMismatch,
    RoleMasksBufferHashMismatch,
    TokenizerHashMismatch,
    TokenizerConfigHashMismatch,
    ChatTemplateHashMismatch,
    PackedLongContextForbidden,
    DuplicateGroupAcrossPartitions,
    PriorLeakDetected,
    HfRevisionMismatch,
};

// ============================================================================
// 1. Predeclared §9.1 Fresh Confirmation Suite Geometry
// ============================================================================

pub const ConfirmSuiteId = enum(u8) {
    legacy_1k = 0,
    true_1k = 1,
    ctx_4k = 2,
    ctx_16k = 3,
    ctx_32k = 4,
    ctx_128k = 5,

    pub const ALL = [_]ConfirmSuiteId{
        .legacy_1k,
        .true_1k,
        .ctx_4k,
        .ctx_16k,
        .ctx_32k,
        .ctx_128k,
    };

    pub fn idx(self: ConfirmSuiteId) usize {
        return @backingInt(self);
    }

    pub fn name(self: ConfirmSuiteId) []const u8 {
        return switch (self) {
            .legacy_1k => "legacy_1k",
            .true_1k => "true_1k",
            .ctx_4k => "4k",
            .ctx_16k => "16k",
            .ctx_32k => "32k",
            .ctx_128k => "128k",
        };
    }

    pub fn promptLen(self: ConfirmSuiteId) usize {
        return switch (self) {
            .legacy_1k => 64,
            .true_1k => 1024,
            .ctx_4k => 3072,
            .ctx_16k => 15360,
            .ctx_32k => 31744,
            .ctx_128k => 130816,
        };
    }

    pub fn contLen(self: ConfirmSuiteId) usize {
        return switch (self) {
            .legacy_1k => 1024,
            .true_1k => 512,
            .ctx_4k => 1024,
            .ctx_16k => 512,
            .ctx_32k => 512,
            .ctx_128k => 256,
        };
    }

    pub fn windowLen(self: ConfirmSuiteId) usize {
        return self.promptLen() + self.contLen();
    }

    pub fn targetWindows(self: ConfirmSuiteId) usize {
        return switch (self) {
            .legacy_1k => 36,
            .true_1k => 36,
            .ctx_4k => 36,
            .ctx_16k => 24,
            .ctx_32k => 12,
            .ctx_128k => 4,
        };
    }

    pub fn minRequiredWindows(self: ConfirmSuiteId) usize {
        return switch (self) {
            .legacy_1k => 36,
            .true_1k => 36,
            .ctx_4k => 36,
            .ctx_16k => 12,
            .ctx_32k => 12,
            .ctx_128k => 4,
        };
    }

    pub fn perDomainBalanced(self: ConfirmSuiteId) bool {
        return switch (self) {
            .legacy_1k, .true_1k, .ctx_4k => true,
            .ctx_16k, .ctx_32k, .ctx_128k => false,
        };
    }

    /// Long-context suites (16K, 32K, 128K) MUST NEVER pack concatenated short documents
    /// and misrepresent them as contiguous long documents.
    pub fn allowPackedMultiDoc(self: ConfirmSuiteId) bool {
        return switch (self) {
            .legacy_1k, .true_1k, .ctx_4k => true,
            .ctx_16k, .ctx_32k, .ctx_128k => false,
        };
    }
};

pub const CustomSuiteSpec = struct {
    name: []const u8,
    prompt_len: usize,
    cont_len: usize,
    target_windows: usize,
    min_required_windows: usize,
    per_domain_balanced: bool,
    allow_packed: bool,
};

pub fn defaultSuiteSpecs() [ConfirmSuiteId.ALL.len]CustomSuiteSpec {
    var out: [ConfirmSuiteId.ALL.len]CustomSuiteSpec = undefined;
    for (ConfirmSuiteId.ALL, 0..) |sid, i| {
        out[i] = .{
            .name = sid.name(),
            .prompt_len = sid.promptLen(),
            .cont_len = sid.contLen(),
            .target_windows = sid.targetWindows(),
            .min_required_windows = sid.minRequiredWindows(),
            .per_domain_balanced = sid.perDomainBalanced(),
            .allow_packed = sid.allowPackedMultiDoc(),
        };
    }
    return out;
}

fn trimAsciiWs(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n\x0b\x0c");
}

fn utf8ClipPrefix(text: []const u8, max_bytes: usize) []const u8 {
    if (text.len <= max_bytes) return text;
    var end = max_bytes;
    while (end > 0 and (text[end] & 0xC0) == 0x80) {
        end -= 1;
    }
    return text[0..end];
}

fn sha256Bytes32(bytes: []const u8) [32]u8 {
    var dig: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &dig, .{});
    return dig;
}

fn hexToBytes32(hex: []const u8) ?[32]u8 {
    if (hex.len != 64) return null;
    var out: [32]u8 = undefined;
    for (0..32) |i| {
        const hi = std.fmt.charToDigit(hex[i * 2], 16) catch return null;
        const lo = std.fmt.charToDigit(hex[i * 2 + 1], 16) catch return null;
        out[i] = (@as(u8, hi) << 4) | @as(u8, lo);
    }
    return out;
}

fn containsSecretOrLeak(text: []const u8) bool {
    const blocked = [_][]const u8{
        "BEGIN RSA PRIVATE KEY",
        "BEGIN OPENSSH PRIVATE KEY",
        "BEGIN PRIVATE KEY",
        "AKIAIOSFODNN7EXAMPLE",
        "ghp_",
    };
    for (blocked) |pat| {
        if (std.mem.indexOf(u8, text, pat) != null) return true;
    }
    return false;
}

fn mapDolmaSourceToDomain(src: []const u8) ?DomainKind {
    if (std.mem.eql(u8, src, "gutenberg") or
        std.mem.eql(u8, src, "s2") or
        std.mem.eql(u8, src, "peS2o") or
        std.mem.eql(u8, src, "pes2o") or
        std.mem.eql(u8, src, "wiki") or
        std.mem.eql(u8, src, "wikipedia") or
        std.mem.eql(u8, src, "c4") or
        std.mem.eql(u8, src, "cc") or
        std.mem.eql(u8, src, "common-crawl") or
        std.mem.eql(u8, src, "books") or
        std.mem.eql(u8, src, "reddit"))
    {
        return .dolma_prose;
    }
    if (std.mem.eql(u8, src, "stack-dedup") or
        std.mem.eql(u8, src, "starcoder") or
        std.mem.eql(u8, src, "the-stack"))
    {
        return .code;
    }
    if (std.mem.eql(u8, src, "algebraic-stack") or
        std.mem.eql(u8, src, "open-web-math") or
        std.mem.eql(u8, src, "proof-pile-2"))
    {
        return .math;
    }
    return null;
}

fn findAddedTokenId(bpe: *const model.BpeTokenizer, content: []const u8) ?u32 {
    for (bpe.added_tokens) |at| {
        if (std.mem.eql(u8, at.content, content)) return at.id;
    }
    return null;
}

// ============================================================================
// 2. P1-P4 Prior Document Exclusion Index (Normalized Hash + ID + Group Key)
// ============================================================================

pub const PriorExclusionIndex = struct {
    allocator: std.mem.Allocator,
    doc_ids: std.StringHashMap(void),
    group_keys: std.StringHashMap(void),
    norm_text_hashes: std.AutoHashMap([32]u8, void),
    raw_text_hashes: std.AutoHashMap([32]u8, void),
    prior_token_slices: std.ArrayList([]u32),
    prior_doc_count: usize = 0,
    prior_domain_counts: [DomainKind.ALL.len]usize = @splat(0),

    pub fn init(allocator: std.mem.Allocator) PriorExclusionIndex {
        return .{
            .allocator = allocator,
            .doc_ids = std.StringHashMap(void).init(allocator),
            .group_keys = std.StringHashMap(void).init(allocator),
            .norm_text_hashes = std.AutoHashMap([32]u8, void).init(allocator),
            .raw_text_hashes = std.AutoHashMap([32]u8, void).init(allocator),
            .prior_token_slices = .empty,
        };
    }

    pub fn deinit(self: *PriorExclusionIndex) void {
        {
            var it = self.doc_ids.keyIterator();
            while (it.next()) |kp| self.allocator.free(kp.*);
            self.doc_ids.deinit();
        }
        {
            var it = self.group_keys.keyIterator();
            while (it.next()) |kp| self.allocator.free(kp.*);
            self.group_keys.deinit();
        }
        self.norm_text_hashes.deinit();
        self.raw_text_hashes.deinit();
        for (self.prior_token_slices.items) |sl| self.allocator.free(sl);
        self.prior_token_slices.deinit(self.allocator);
    }

    pub fn addPriorTokens(self: *PriorExclusionIndex, tokens: []const u32) !void {
        if (tokens.len == 0) return;
        try self.prior_token_slices.append(self.allocator, try self.allocator.dupe(u32, tokens));
    }

    /// Optionally indexes P1-P4 tokenized documents from `documents.jsonl` + `tokens/corpus_tokens.bin`
    /// into `prior_token_slices` for 13-token shingle LSH + MinHash dedupe against P1-P4.
    pub fn loadPriorTokenSlices(self: *PriorExclusionIndex, io: Io, p4_base_dir: []const u8) !usize {
        const docs_path = try std.fmt.allocPrint(self.allocator, "{s}/manifests/documents.jsonl", .{p4_base_dir});
        defer self.allocator.free(docs_path);
        const bin_path = try std.fmt.allocPrint(self.allocator, "{s}/tokens/corpus_tokens.bin", .{p4_base_dir});
        defer self.allocator.free(bin_path);

        const docs_bytes = Io.Dir.cwd().readFileAlloc(io, docs_path, self.allocator, .unlimited) catch return 0;
        defer self.allocator.free(docs_bytes);
        const bin_bytes = Io.Dir.cwd().readFileAlloc(io, bin_path, self.allocator, .unlimited) catch return 0;
        defer self.allocator.free(bin_bytes);
        if (bin_bytes.len % 4 != 0) return 0;
        const n_tot = bin_bytes.len / 4;

        var loaded: usize = 0;
        var lit = std.mem.splitScalar(u8, docs_bytes, '\n');
        while (lit.next()) |raw_line| {
            const line = trimAsciiWs(raw_line);
            if (line.len == 0) continue;
            var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, line, .{}) catch continue;
            defer parsed.deinit();
            if (parsed.value != .object) continue;
            const obj = parsed.value.object;
            const off_v = obj.get("token_offset") orelse continue;
            const len_v = obj.get("token_len") orelse continue;
            if (off_v != .integer or len_v != .integer) continue;
            const off: usize = @intCast(off_v.integer);
            const tlen: usize = @intCast(len_v.integer);
            if (tlen == 0 or off + tlen > n_tot) continue;
            // Index up to 16384 tokens per prior doc to cover shingles across long P4 documents
            const take = @min(tlen, 16_384);
            const toks = try self.allocator.alloc(u32, take);
            for (0..take) |ti| {
                const bo = (off + ti) * 4;
                toks[ti] = std.mem.readInt(u32, bin_bytes[bo..][0..4], .little);
            }
            try self.prior_token_slices.append(self.allocator, toks);
            loaded += 1;
        }
        return loaded;
    }

    /// Loads Phase I-III prior HF Datasets Server `.json` pages (e.g. `fineweb-edu-qwen38`,
    /// `wikitext2-full`) into normalized hashes, canonical URL group keys, and prefix token slices.
    pub fn loadPhase3JsonDir(
        self: *PriorExclusionIndex,
        io: Io,
        bpe_opt: ?*const model.BpeTokenizer,
        dir_path: []const u8,
    ) !usize {
        const files = try collectSortedJsonFiles(self.allocator, io, dir_path, ".json");
        defer {
            for (files) |f| self.allocator.free(f);
            self.allocator.free(files);
        }
        var dir = Io.Dir.cwd().openDir(io, dir_path, .{}) catch return 0;
        defer dir.close(io);

        var loaded: usize = 0;
        for (files) |fnm| {
            const bytes = dir.readFileAlloc(io, fnm, self.allocator, .unlimited) catch continue;
            defer self.allocator.free(bytes);
            var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, bytes, .{}) catch continue;
            defer parsed.deinit();
            if (parsed.value != .object) continue;
            const rows_v = parsed.value.object.get("rows") orelse continue;
            if (rows_v != .array) continue;
            for (rows_v.array.items) |item| {
                if (item != .object) continue;
                const row_v = item.object.get("row") orelse continue;
                if (row_v != .object) continue;
                const text = switch (row_v.object.get("text") orelse continue) {
                    .string => |s| s,
                    else => continue,
                };
                if (text.len < 64) continue;
                const url_opt: ?[]const u8 = if (row_v.object.get("url")) |uv| switch (uv) {
                    .string => |s| s,
                    else => null,
                } else null;
                var canon_url: ?[]u8 = null;
                defer if (canon_url) |cu| self.allocator.free(cu);
                if (url_opt) |u| {
                    canon_url = phase5_corpus.canonicalizeGroupKey(self.allocator, .canonical_url, u) catch null;
                }
                const nh = phase4_corpus.normalizeTextHash(text);
                const rh = sha256Bytes32(text);
                try self.addPriorEntry(null, canon_url, nh, rh, null);
                if (bpe_opt) |bpe| {
                    const prefix = utf8ClipPrefix(text, 2048);
                    const ids = bpe.encodeNoSpecial(self.allocator, prefix) catch null;
                    if (ids) |toks| {
                        defer self.allocator.free(toks);
                        if (toks.len >= phase5_corpus.Phase5DedupeIndex.SHINGLE_LEN) {
                            try self.addPriorTokens(toks);
                        }
                    }
                }
                loaded += 1;
            }
        }
        return loaded;
    }

    pub fn addDocId(self: *PriorExclusionIndex, doc_id: []const u8) !void {
        if (doc_id.len == 0 or self.doc_ids.contains(doc_id)) return;
        const owned = try self.allocator.dupe(u8, doc_id);
        errdefer self.allocator.free(owned);
        try self.doc_ids.put(owned, {});
    }

    pub fn addGroupKey(self: *PriorExclusionIndex, key: []const u8) !void {
        if (key.len == 0 or self.group_keys.contains(key)) return;
        const owned = try self.allocator.dupe(u8, key);
        errdefer self.allocator.free(owned);
        try self.group_keys.put(owned, {});
    }

    pub fn addPriorEntry(
        self: *PriorExclusionIndex,
        doc_id_opt: ?[]const u8,
        group_key_opt: ?[]const u8,
        norm_hash_opt: ?[32]u8,
        raw_hash_opt: ?[32]u8,
        domain_opt: ?DomainKind,
    ) !void {
        if (doc_id_opt) |did| try self.addDocId(did);
        if (group_key_opt) |gk| try self.addGroupKey(gk);
        if (norm_hash_opt) |nh| try self.norm_text_hashes.put(nh, {});
        if (raw_hash_opt) |rh| try self.raw_text_hashes.put(rh, {});
        self.prior_doc_count += 1;
        if (domain_opt) |d| self.prior_domain_counts[d.idx()] += 1;
    }

    pub fn isExcluded(
        self: *const PriorExclusionIndex,
        doc_id_opt: ?[]const u8,
        group_key_opt: ?[]const u8,
        raw_text_opt: ?[]const u8,
    ) bool {
        if (doc_id_opt) |did| {
            if (self.doc_ids.contains(did)) return true;
        }
        if (group_key_opt) |gk| {
            if (self.group_keys.contains(gk)) return true;
        }
        if (raw_text_opt) |txt| {
            const nh = phase4_corpus.normalizeTextHash(txt);
            if (self.norm_text_hashes.contains(nh)) return true;
            const trimmed = trimAsciiWs(txt);
            if (trimmed.len != txt.len) {
                const tnh = phase4_corpus.normalizeTextHash(trimmed);
                if (self.norm_text_hashes.contains(tnh)) return true;
            }
            const rh = sha256Bytes32(txt);
            if (self.raw_text_hashes.contains(rh)) return true;
            // Also check Phase IV clipped normalized hashes (e.g. 65536 / 48000 / 32768 / 240000)
            const clip_lens = [_]usize{ 32_768, 48_000, 65_536, 240_000 };
            for (clip_lens) |cl| {
                if (txt.len > cl) {
                    const ch = phase4_corpus.normalizeTextHash(txt[0..cl]);
                    if (self.norm_text_hashes.contains(ch)) return true;
                }
            }
        }
        return false;
    }

    /// Loads ALL P1-P4 prior documents from `documents.jsonl`, indexing `doc_id`,
    /// derived canonical group IDs (`oasst1:`, `dolma:`, `stackv2:`), and normalized SHA-256 hashes.
    pub fn loadDocumentsJsonl(self: *PriorExclusionIndex, io: Io, path: []const u8) !usize {
        const bytes = Io.Dir.cwd().readFileAlloc(io, path, self.allocator, .unlimited) catch |err| switch (err) {
            error.FileNotFound => return 0,
            else => return err,
        };
        defer self.allocator.free(bytes);

        var loaded: usize = 0;
        var lit = std.mem.splitScalar(u8, bytes, '\n');
        while (lit.next()) |raw_line| {
            const line = trimAsciiWs(raw_line);
            if (line.len == 0) continue;
            var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, line, .{}) catch continue;
            defer parsed.deinit();
            if (parsed.value != .object) continue;
            const obj = parsed.value.object;

            const did_opt: ?[]const u8 = if (obj.get("doc_id")) |v| switch (v) {
                .string => |s| s,
                else => null,
            } else null;
            const dom_opt: ?DomainKind = if (obj.get("domain")) |v| switch (v) {
                .string => |s| DomainKind.parse(s),
                else => null,
            } else null;
            const sha_opt: ?[32]u8 = if (obj.get("text_sha256")) |v| switch (v) {
                .string => |s| hexToBytes32(s),
                else => null,
            } else null;

            var grp_opt: ?[]const u8 = null;
            if (did_opt) |did| {
                if (std.mem.startsWith(u8, did, "oasst1:")) {
                    grp_opt = did["oasst1:".len..];
                } else if (std.mem.startsWith(u8, did, "dolma:")) {
                    const rest = did["dolma:".len..];
                    if (std.mem.indexOfScalar(u8, rest, ':')) |ci| {
                        grp_opt = rest[ci + 1 ..];
                    }
                } else if (std.mem.startsWith(u8, did, "stackv2:")) {
                    const rest = did["stackv2:".len..];
                    if (std.mem.indexOfScalar(u8, rest, ':')) |ci| {
                        grp_opt = rest[ci + 1 ..];
                    }
                }
            }

            try self.addPriorEntry(did_opt, grp_opt, sha_opt, sha_opt, dom_opt);
            loaded += 1;
        }
        return loaded;
    }

    /// Registers all loaded prior hashes/IDs into a `FreshPhase5CorpusBuilder` (and optionally
    /// also loads P4 prior tokenized documents into the 13-token shingle LSH index when provided).
    pub fn populateBuilder(
        self: *const PriorExclusionIndex,
        builder: *phase5_chat_eval.FreshPhase5CorpusBuilder,
    ) !void {
        {
            var it = self.doc_ids.keyIterator();
            while (it.next()) |kp| {
                try builder.registerPriorDocument(kp.*, null, null, null, null);
            }
        }
        {
            var it = self.group_keys.keyIterator();
            while (it.next()) |kp| {
                try builder.registerPriorDocument(null, kp.*, null, null, null);
            }
        }
        {
            var it = self.norm_text_hashes.keyIterator();
            while (it.next()) |kp| {
                if (!builder.dedupe.exact_hashes.contains(kp.*)) {
                    try builder.dedupe.exact_hashes.put(kp.*, .phase1_4_prior);
                }
            }
        }
        {
            var it = self.raw_text_hashes.keyIterator();
            while (it.next()) |kp| {
                if (!builder.dedupe.exact_hashes.contains(kp.*)) {
                    try builder.dedupe.exact_hashes.put(kp.*, .phase1_4_prior);
                }
            }
        }
        for (self.prior_token_slices.items) |toks| {
            try builder.registerPriorDocument(null, null, null, null, toks);
        }
    }
};

// ============================================================================
// 3. Read-Only Local Unused Acquisition Inventory (Zero Network, Zero Leaks)
// ============================================================================

pub const DomainBucketCounts = struct {
    total_scanned: usize = 0,
    prior_or_dup_excluded: usize = 0,
    unseen_total: usize = 0,
    unseen_ge_legacy_1k: usize = 0, // >= 1088 tokens (p=64, h=1024)
    unseen_ge_true_1k: usize = 0, // >= 1536 tokens (p=1024, h=512)
    unseen_ge_4k: usize = 0, // >= 4096 tokens (p=3072, h=1024)
    unseen_ge_16k: usize = 0, // >= 15872 tokens (p=15360, h=512)
    unseen_ge_32k: usize = 0, // >= 32256 tokens (p=31744, h=512)
    unseen_ge_128k: usize = 0, // >= 131072 tokens (p=130816, h=256)
    max_unseen_tokens: usize = 0,
    exact_tokenized_count: usize = 0,

    pub fn recordUnseen(self: *DomainBucketCounts, tok_len: usize, exact: bool) void {
        self.unseen_total += 1;
        if (exact) self.exact_tokenized_count += 1;
        if (tok_len > self.max_unseen_tokens) self.max_unseen_tokens = tok_len;
        if (tok_len >= ConfirmSuiteId.legacy_1k.windowLen()) self.unseen_ge_legacy_1k += 1;
        if (tok_len >= ConfirmSuiteId.true_1k.windowLen()) self.unseen_ge_true_1k += 1;
        if (tok_len >= ConfirmSuiteId.ctx_4k.windowLen()) self.unseen_ge_4k += 1;
        if (tok_len >= ConfirmSuiteId.ctx_16k.windowLen()) self.unseen_ge_16k += 1;
        if (tok_len >= ConfirmSuiteId.ctx_32k.windowLen()) self.unseen_ge_32k += 1;
        if (tok_len >= ConfirmSuiteId.ctx_128k.windowLen()) self.unseen_ge_128k += 1;
    }
};

pub const LocalAcquisitionInventory = struct {
    prior_docs_loaded: usize = 0,
    prior_domain_counts: [DomainKind.ALL.len]usize = @splat(0),
    per_domain: [DomainKind.ALL.len]DomainBucketCounts = @splat(.{}),
    dolma_gz_files_scanned: usize = 0,
    dolma_unknown_source_docs: usize = 0,
    oasst_trees_scanned: usize = 0,
    used_exact_bpe: bool = false,

    pub fn printTable(self: *const LocalAcquisitionInventory, out: *Io.Writer) !void {
        try out.print(
            "\n=== Local Unused Acquisition Inventory (prior_p4_docs={d}, dolma_gz={d}, oasst_trees={d}, exact_bpe={}) ===\n",
            .{ self.prior_docs_loaded, self.dolma_gz_files_scanned, self.oasst_trees_scanned, self.used_exact_bpe },
        );
        try out.writeAll("  domain       | prior | scanned | excl  | unseen | >=1088 | >=1536 | >=4096 | >=15872 | >=32256 | >=131072 | max_tok\n");
        try out.writeAll("  -------------+-------+---------+-------+--------+--------+--------+--------+---------+---------+----------+--------\n");
        for (DomainKind.ALL) |dom| {
            const c = self.per_domain[dom.idx()];
            try out.print(
                "  {s: <12} | {d: >5} | {d: >7} | {d: >5} | {d: >6} | {d: >6} | {d: >6} | {d: >6} | {d: >7} | {d: >7} | {d: >8} | {d: >7}\n",
                .{
                    @tagName(dom),
                    self.prior_domain_counts[dom.idx()],
                    c.total_scanned,
                    c.prior_or_dup_excluded,
                    c.unseen_total,
                    c.unseen_ge_legacy_1k,
                    c.unseen_ge_true_1k,
                    c.unseen_ge_4k,
                    c.unseen_ge_16k,
                    c.unseen_ge_32k,
                    c.unseen_ge_128k,
                    c.max_unseen_tokens,
                },
            );
        }
    }
};

pub const InventoryOptions = struct {
    /// Optional BPE tokenizer for exact token counting on candidate documents.
    bpe: ?*const model.BpeTokenizer = null,
    /// Optional fresh Phase V acquisition directory (e.g. `zig-out/hf-cache/refract-phase5/acquisition`).
    p5_acq_dir: ?[]const u8 = null,
    /// Scan the large compressed `dolma_v1_6_sample_*.json.gz` shards (streaming, bounded RAM).
    scan_dolma_gz: bool = true,
    /// Cap per-shard lines when scanning huge `.json.gz` files (0 = scan entire file).
    max_lines_per_dolma_gz: usize = 0,
    /// Only invoke exact BPE tokenization on huge Dolma gz docs when `text.len >= min_bytes_exact_bpe_gz`
    /// (for shorter docs, estimate `bytes / 4` cleanly, avoiding 500K redundant BPE calls on tiny docs).
    min_bytes_exact_bpe_gz: usize = 3200,
    /// Cap exact BPE calls per Dolma gz shard for fast inventory (0 = unlimited).
    max_exact_bpe_per_gz_domain: usize = 0,
    /// Cap OASST1 trees scanned (0 = full file).
    max_oasst_trees: usize = 0,
};

/// Verifies that a public HuggingFace dataset repository's HEAD commit SHA matches
/// `expected_sha` before downloading rows (never prints credentials or dataset text).
pub fn verifyHfDatasetRevision(
    allocator: std.mem.Allocator,
    io: Io,
    repo_id: []const u8,
    expected_sha: []const u8,
) !void {
    const url = try std.fmt.allocPrint(allocator, "https://huggingface.co/api/datasets/{s}", .{repo_id});
    defer allocator.free(url);

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var body: std.Io.Writer.Allocating = .init(allocator);
    defer body.deinit();
    const res = try client.fetch(.{
        .location = .{ .url = url },
        .response_writer = &body.writer,
    });
    if (res.status != .ok or body.written().len < 16) return error.HfRevisionMismatch;

    // Fast exact scan for `"sha":"<40-hex>"` (avoids full JSON DOM parse of 1MB dataset sibling listings)
    const needle = try std.fmt.allocPrint(allocator, "\"sha\":\"{s}\"", .{expected_sha});
    defer allocator.free(needle);
    if (std.mem.indexOf(u8, body.written(), needle) == null) return error.HfRevisionMismatch;
}

pub const FreshAcqReport = struct {
    fineweb_edu_pages: usize = 0,
    finemath_pages: usize = 0,
    fineweb2_pages: usize = 0,
};

/// Acquires fresh, non-overlapping high-offset HF Datasets Server rows for `fineweb_edu`,
/// `finemath` (`math`), and `fineweb-2` (`multilingual`) at the EXACT recorded Phase IV
/// dataset revisions, storing ONLY into `p5_acq_dir` (NEVER mutating `refract-phase4/`).
pub fn acquirePhase5FreshSources(
    allocator: std.mem.Allocator,
    io: Io,
    p5_acq_dir: []const u8,
    out: ?*Io.Writer,
) !FreshAcqReport {
    if (out) |w| {
        try w.print("\n=== [P5-G7.1] Verifying exact Phase IV HF revisions & acquiring fresh sources -> {s} ===\n", .{p5_acq_dir});
        try w.flush();
    }

    try verifyHfDatasetRevision(allocator, io, "HuggingFaceFW/fineweb-edu", REV_FINEWEB_EDU);
    try verifyHfDatasetRevision(allocator, io, "HuggingFaceTB/finemath", REV_FINEMATH);
    try verifyHfDatasetRevision(allocator, io, "HuggingFaceFW/fineweb-2", REV_FINEWEB2);
    if (out) |w| {
        try w.print("  verified HF Hub revisions: fineweb-edu={s}, finemath={s}, fineweb-2={s}\n", .{
            REV_FINEWEB_EDU[0..12],
            REV_FINEMATH[0..12],
            REV_FINEWEB2[0..12],
        });
        try w.flush();
    }

    const fw_dir = try std.fmt.allocPrint(allocator, "{s}/fineweb_edu_fresh", .{p5_acq_dir});
    defer allocator.free(fw_dir);
    const fm_dir = try std.fmt.allocPrint(allocator, "{s}/finemath_4plus", .{p5_acq_dir});
    defer allocator.free(fm_dir);
    const fw2_dir = try std.fmt.allocPrint(allocator, "{s}/fineweb2", .{p5_acq_dir});
    defer allocator.free(fw2_dir);

    try Io.Dir.cwd().createDirPath(io, fw_dir);
    try Io.Dir.cwd().createDirPath(io, fm_dir);
    try Io.Dir.cwd().createDirPath(io, fw2_dir);

    var rep = FreshAcqReport{};

    // 1. fineweb-edu (sample-10BT): high offsets strictly disjoint from P3 (0..149) and P4 (2000,4500,7000,9500,12000,14500)
    const fw_start_pages = [_]usize{ 3000, 5500, 8000, 10500, 13000, 16000, 18500, 21000, 23500, 26000 };
    for (fw_start_pages) |sp| {
        rep.fineweb_edu_pages += try calibrate.fetchHfDatasetPages(
            allocator,
            io,
            fw_dir,
            "HuggingFaceFW%2Ffineweb-edu",
            "sample-10BT",
            "train",
            "fw_p5_",
            3,
            sp,
            out,
        );
    }

    // 2. finemath (finemath-4plus): high offsets strictly disjoint from P4 (500,2500,5000,7500)
    const fm_start_pages = [_]usize{ 1000, 3500, 6000, 8500, 11000, 13500, 16000, 18500 };
    for (fm_start_pages) |sp| {
        rep.finemath_pages += try calibrate.fetchHfDatasetPages(
            allocator,
            io,
            fm_dir,
            "HuggingFaceTB%2Ffinemath",
            "finemath-4plus",
            "train",
            "fm4p_p5_",
            3,
            sp,
            out,
        );
    }

    // 3. fineweb-2 (5 languages): high offsets strictly disjoint from P4 (page 10)
    const langs = [_][]const u8{ "deu_Latn", "fra_Latn", "spa_Latn", "cmn_Hani", "dan_Latn" };
    const fw2_start_pages = [_]usize{ 500, 1500, 2500 };
    for (langs) |lang| {
        const pfx = try std.fmt.allocPrint(allocator, "fw2_p5_{s}_", .{lang});
        defer allocator.free(pfx);
        for (fw2_start_pages) |sp| {
            rep.fineweb2_pages += try calibrate.fetchHfDatasetPages(
                allocator,
                io,
                fw2_dir,
                "HuggingFaceFW%2Ffineweb-2",
                lang,
                "train",
                pfx,
                2,
                sp,
                out,
            );
        }
    }

    if (out) |w| {
        try w.print("  acquisition complete (newly fetched pages): fineweb_edu={d}, finemath={d}, fineweb2={d}\n", .{
            rep.fineweb_edu_pages,
            rep.finemath_pages,
            rep.fineweb2_pages,
        });
        try w.flush();
    }
    return rep;
}

fn estimateTokenLenFast(text: []const u8, dom: DomainKind) usize {
    if (text.len == 0) return 0;
    const div: usize = switch (dom) {
        .code => 3,
        .multilingual => 3,
        else => 4,
    };
    return (text.len + div - 1) / div;
}

fn measureTokenLen(
    allocator: std.mem.Allocator,
    bpe_opt: ?*const model.BpeTokenizer,
    text: []const u8,
    dom: DomainKind,
    use_exact: bool,
) !struct { len: usize, exact: bool } {
    if (use_exact) {
        if (bpe_opt) |bpe| {
            const ids = bpe.encodeNoSpecial(allocator, text) catch return .{
                .len = estimateTokenLenFast(text, dom),
                .exact = false,
            };
            defer allocator.free(ids);
            return .{ .len = ids.len, .exact = true };
        }
    }
    return .{ .len = estimateTokenLenFast(text, dom), .exact = false };
}

fn collectSortedJsonFiles(allocator: std.mem.Allocator, io: Io, dir_path: []const u8, suffix: []const u8) ![][]u8 {
    var fnames: std.ArrayList([]u8) = .empty;
    errdefer {
        for (fnames.items) |f| allocator.free(f);
        fnames.deinit(allocator);
    }
    var dir = Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return try fnames.toOwnedSlice(allocator),
        else => return err,
    };
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        if (e.kind == .file and std.mem.endsWith(u8, e.name, suffix)) {
            try fnames.append(allocator, try allocator.dupe(u8, e.name));
        }
    }
    std.mem.sort([]u8, fnames.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    return try fnames.toOwnedSlice(allocator);
}

/// Streams a `.json.gz` line-by-line with bounded memory (~192 KiB I/O + line buffer) and invokes `callback(line)`.
fn streamGzipJsonl(
    allocator: std.mem.Allocator,
    io: Io,
    path: []const u8,
    max_lines: usize,
    ctx: anytype,
    comptime callback: fn (@TypeOf(ctx), []const u8) anyerror!bool,
) !usize {
    var file = try Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);

    const io_buf = try allocator.alloc(u8, 64 * 1024);
    defer allocator.free(io_buf);
    var freader = file.reader(io, io_buf);

    const flate_buf = try allocator.alloc(u8, std.compress.flate.max_window_len);
    defer allocator.free(flate_buf);
    var decomp = std.compress.flate.Decompress.init(&freader.interface, .gzip, flate_buf);

    const read_buf = try allocator.alloc(u8, 64 * 1024);
    defer allocator.free(read_buf);
    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(allocator);

    var lines_processed: usize = 0;
    var stop = false;

    while (!stop) {
        const n = decomp.reader.readSliceShort(read_buf) catch |err| return err;
        if (n == 0) break;

        var start: usize = 0;
        const slice = read_buf[0..n];
        while (std.mem.indexOfScalarPos(u8, slice, start, '\n')) |nl| {
            try line_buf.appendSlice(allocator, slice[start..nl]);
            const trimmed = trimAsciiWs(line_buf.items);
            if (trimmed.len > 0) {
                lines_processed += 1;
                const keep_going = try callback(ctx, trimmed);
                if (!keep_going or (max_lines > 0 and lines_processed >= max_lines)) {
                    stop = true;
                    break;
                }
            }
            line_buf.clearRetainingCapacity();
            start = nl + 1;
        }
        if (!stop and start < slice.len) {
            // Guard against corrupt multi-megabyte lines without newlines (allow up to 16 MiB book lines).
            if (line_buf.items.len + (slice.len - start) <= 16 * 1024 * 1024) {
                try line_buf.appendSlice(allocator, slice[start..]);
            } else {
                line_buf.clearRetainingCapacity();
            }
        }
    }

    if (!stop and line_buf.items.len > 0) {
        const trimmed = trimAsciiWs(line_buf.items);
        if (trimmed.len > 0) {
            lines_processed += 1;
            _ = try callback(ctx, trimmed);
        }
    }
    return lines_processed;
}

/// Read-only local acquisition inventory across all 6 domains (`fineweb_edu`, `dolma_prose`,
/// `code`, `math`, `chat`, `multilingual`) relative to `manifests/documents.jsonl`.
/// Zero network access, zero credentials, zero raw text printed.
pub fn inventoryLocalUnusedAcquisition(
    allocator: std.mem.Allocator,
    io: Io,
    p4_base_dir: []const u8,
    opts: InventoryOptions,
) !LocalAcquisitionInventory {
    var prior = PriorExclusionIndex.init(allocator);
    defer prior.deinit();

    const docs_jsonl = try std.fmt.allocPrint(allocator, "{s}/manifests/documents.jsonl", .{p4_base_dir});
    defer allocator.free(docs_jsonl);
    const prior_loaded = try prior.loadDocumentsJsonl(io, docs_jsonl);

    var inv = LocalAcquisitionInventory{
        .prior_docs_loaded = prior_loaded,
        .prior_domain_counts = prior.prior_domain_counts,
        .used_exact_bpe = opts.bpe != null,
    };

    var seen_hashes = std.AutoHashMap([32]u8, void).init(allocator);
    defer seen_hashes.deinit();

    const recordCandidate = struct {
        fn run(
            alloc: std.mem.Allocator,
            pr: *const PriorExclusionIndex,
            seen: *std.AutoHashMap([32]u8, void),
            inv_out: *LocalAcquisitionInventory,
            dom: DomainKind,
            doc_id: []const u8,
            grp_key: []const u8,
            text: []const u8,
            bpe_opt: ?*const model.BpeTokenizer,
            use_exact: bool,
        ) !void {
            inv_out.per_domain[dom.idx()].total_scanned += 1;
            if (text.len < 200 or containsSecretOrLeak(text) or !std.unicode.utf8ValidateSlice(text)) {
                inv_out.per_domain[dom.idx()].prior_or_dup_excluded += 1;
                return;
            }
            if (pr.isExcluded(doc_id, grp_key, text)) {
                inv_out.per_domain[dom.idx()].prior_or_dup_excluded += 1;
                return;
            }
            const nh = phase4_corpus.normalizeTextHash(text);
            if (seen.contains(nh)) {
                inv_out.per_domain[dom.idx()].prior_or_dup_excluded += 1;
                return;
            }
            try seen.put(nh, {});
            const m = try measureTokenLen(alloc, bpe_opt, text, dom, use_exact);
            inv_out.per_domain[dom.idx()].recordUnseen(m.len, m.exact);
        }
    }.run;

    // 1-3. fineweb_edu, finemath_4plus, fineweb2 (scan fresh p5_acq_dir first if set, plus p4_base_dir/acquisition)
    const InvJsonSpec = struct { subdir: []const u8, dom: DomainKind, prefix: []const u8 };
    const inv_json_specs = [_]InvJsonSpec{
        .{ .subdir = "fineweb_edu_fresh", .dom = .fineweb_edu, .prefix = "fw" },
        .{ .subdir = "finemath_4plus", .dom = .math, .prefix = "fm4p" },
        .{ .subdir = "fineweb2", .dom = .multilingual, .prefix = "fw2" },
    };
    const p4_acq_root = try std.fmt.allocPrint(allocator, "{s}/acquisition", .{p4_base_dir});
    defer allocator.free(p4_acq_root);
    const acq_roots = [_]?[]const u8{ opts.p5_acq_dir, p4_acq_root };
    for (inv_json_specs) |js| {
        for (acq_roots) |root_opt| {
            const root_dir = root_opt orelse continue;
            const sdir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root_dir, js.subdir });
            defer allocator.free(sdir);
            const files = try collectSortedJsonFiles(allocator, io, sdir, ".json");
            defer {
                for (files) |f| allocator.free(f);
                allocator.free(files);
            }
            var dir_opt = Io.Dir.cwd().openDir(io, sdir, .{}) catch null;
            defer if (dir_opt) |*d| d.close(io);
            if (dir_opt) |*dir| {
                for (files) |fnm| {
                    const bytes = dir.readFileAlloc(io, fnm, allocator, .unlimited) catch continue;
                    defer allocator.free(bytes);
                    var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch continue;
                    defer parsed.deinit();
                    const rows_v = parsed.value.object.get("rows") orelse continue;
                    if (rows_v != .array) continue;
                    for (rows_v.array.items, 0..) |item, ri| {
                        const row = (item.object.get("row") orelse continue).object;
                        const text = switch (row.get("text") orelse continue) {
                            .string => |s| s,
                            else => continue,
                        };
                        const url_opt: ?[]const u8 = if (row.get("url")) |uv| switch (uv) {
                            .string => |s| s,
                            else => null,
                        } else null;
                        const doc_id = if (js.dom == .multilingual) blk_id: {
                            const lang_s: []const u8 = if (row.get("language")) |lv| switch (lv) {
                                .string => |s| s,
                                else => "multi",
                            } else "multi";
                            break :blk_id try std.fmt.allocPrint(allocator, "fw2:{s}:{s}:{d}", .{ lang_s, fnm, ri });
                        } else try std.fmt.allocPrint(allocator, "{s}:{s}:{d}", .{ js.prefix, fnm, ri });
                        defer allocator.free(doc_id);
                        const grp = url_opt orelse doc_id;
                        try recordCandidate(allocator, &prior, &seen_hashes, &inv, js.dom, doc_id, grp, text, opts.bpe, opts.bpe != null);
                    }
                }
            }
        }
    }

    // 4. code (`acquisition/candidates/stack_v2_candidates.jsonl` + `stack_blobs/*.txt`)
    {
        const s_path = try std.fmt.allocPrint(allocator, "{s}/acquisition/candidates/stack_v2_candidates.jsonl", .{p4_base_dir});
        defer allocator.free(s_path);
        const blobs_dir = try std.fmt.allocPrint(allocator, "{s}/acquisition/stack_blobs", .{p4_base_dir});
        defer allocator.free(blobs_dir);
        if (Io.Dir.cwd().readFileAlloc(io, s_path, allocator, .unlimited)) |bytes| {
            defer allocator.free(bytes);
            if (Io.Dir.cwd().openDir(io, blobs_dir, .{})) |bdir_val| {
                var bdir = bdir_val;
                defer bdir.close(io);
                var lit = std.mem.splitScalar(u8, bytes, '\n');
                while (lit.next()) |raw_line| {
                    const line = trimAsciiWs(raw_line);
                    if (line.len == 0) continue;
                    var parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch continue;
                    defer parsed.deinit();
                    if (parsed.value != .object) continue;
                    const obj = parsed.value.object;
                    const bid = switch (obj.get("blob_id") orelse continue) {
                        .string => |s| s,
                        else => continue,
                    };
                    const repo = switch (obj.get("repo_name") orelse continue) {
                        .string => |s| s,
                        else => continue,
                    };
                    const lang = switch (obj.get("language") orelse continue) {
                        .string => |s| s,
                        else => continue,
                    };
                    const bname = try std.fmt.allocPrint(allocator, "{s}.txt", .{bid});
                    defer allocator.free(bname);
                    const code_bytes = bdir.readFileAlloc(io, bname, allocator, .limited(2 * 1024 * 1024)) catch continue;
                    defer allocator.free(code_bytes);
                    const doc_id = try std.fmt.allocPrint(allocator, "stackv2:{s}:{s}", .{ lang, bid[0..@min(bid.len, 16)] });
                    defer allocator.free(doc_id);
                    try recordCandidate(allocator, &prior, &seen_hashes, &inv, .code, doc_id, repo, code_bytes, opts.bpe, opts.bpe != null);
                }
            } else |_| {}
        } else |_| {}
    }

    // 5. chat (`acquisition/oasst1/2023-04-12_oasst_ready.trees.jsonl` streamed in 1 MiB chunks)
    {
        const oa_path = try std.fmt.allocPrint(allocator, "{s}/acquisition/oasst1/2023-04-12_oasst_ready.trees.jsonl", .{p4_base_dir});
        defer allocator.free(oa_path);
        if (Io.Dir.cwd().openFile(io, oa_path, .{ .mode = .read_only })) |file_val| {
            var file = file_val;
            defer file.close(io);
            const stat = try file.stat(io);
            const chunk_buf = try allocator.alloc(u8, 1024 * 1024);
            defer allocator.free(chunk_buf);
            var line_buf: std.ArrayList(u8) = .empty;
            defer line_buf.deinit(allocator);
            var file_off: u64 = 0;

            const processOasstLine = struct {
                fn run(
                    alloc: std.mem.Allocator,
                    pr: *const PriorExclusionIndex,
                    seen: *std.AutoHashMap([32]u8, void),
                    inv_out: *LocalAcquisitionInventory,
                    bpe_opt: ?*const model.BpeTokenizer,
                    raw_line: []const u8,
                ) !void {
                    const line = trimAsciiWs(raw_line);
                    if (line.len == 0) return;
                    inv_out.oasst_trees_scanned += 1;
                    var parsed = std.json.parseFromSlice(std.json.Value, alloc, line, .{}) catch return;
                    defer parsed.deinit();
                    if (parsed.value != .object) return;
                    const obj = parsed.value.object;
                    const tree_id = switch (obj.get("message_tree_id") orelse return) {
                        .string => |s| s,
                        else => return,
                    };
                    const prompt_v = obj.get("prompt") orelse return;
                    if (prompt_v != .object) return;

                    inv_out.per_domain[DomainKind.chat.idx()].total_scanned += 1;
                    const doc_id = try std.fmt.allocPrint(alloc, "oasst1:{s}", .{tree_id});
                    defer alloc.free(doc_id);
                    if (pr.isExcluded(doc_id, tree_id, null)) {
                        inv_out.per_domain[DomainKind.chat.idx()].prior_or_dup_excluded += 1;
                        return;
                    }
                    const turns = (try phase5_corpus.extractOasstChatTurns(alloc, prompt_v.object)) orelse {
                        inv_out.per_domain[DomainKind.chat.idx()].prior_or_dup_excluded += 1;
                        return;
                    };
                    defer alloc.free(turns);

                    var rendered = phase5_corpus.formatQwen38ChatWithSpans(alloc, turns, .{
                        .enable_thinking = false,
                        .preserve_thinking = true,
                        .add_generation_prompt = false,
                    }) catch {
                        inv_out.per_domain[DomainKind.chat.idx()].prior_or_dup_excluded += 1;
                        return;
                    };
                    defer rendered.deinit(alloc);

                    if (rendered.text.len < 200 or containsSecretOrLeak(rendered.text) or pr.isExcluded(doc_id, tree_id, rendered.text)) {
                        inv_out.per_domain[DomainKind.chat.idx()].prior_or_dup_excluded += 1;
                        return;
                    }
                    const nh = phase4_corpus.normalizeTextHash(rendered.text);
                    if (seen.contains(nh)) {
                        inv_out.per_domain[DomainKind.chat.idx()].prior_or_dup_excluded += 1;
                        return;
                    }
                    try seen.put(nh, {});
                    // Only exact-tokenize long chat trees (>= 3200 chars) if BPE provided, else fast estimate for short trees
                    const exact = (bpe_opt != null and rendered.text.len >= 3200);
                    if (exact) {
                        var tc = phase5_corpus.tokenizeQwen38ChatWithRoleMask(alloc, bpe_opt.?, &rendered, false) catch {
                            inv_out.per_domain[DomainKind.chat.idx()].recordUnseen(estimateTokenLenFast(rendered.text, .chat), false);
                            return;
                        };
                        defer tc.deinit(alloc);
                        inv_out.per_domain[DomainKind.chat.idx()].recordUnseen(tc.tokens.len, true);
                    } else {
                        inv_out.per_domain[DomainKind.chat.idx()].recordUnseen(estimateTokenLenFast(rendered.text, .chat), false);
                    }
                }
            }.run;

            outer_oa: while (file_off < stat.size) {
                const n = try file.readPositional(io, &.{chunk_buf}, file_off);
                if (n == 0) break;
                file_off += n;
                var start: usize = 0;
                const slice = chunk_buf[0..n];
                while (std.mem.indexOfScalarPos(u8, slice, start, '\n')) |nl| {
                    try line_buf.appendSlice(allocator, slice[start..nl]);
                    try processOasstLine(allocator, &prior, &seen_hashes, &inv, opts.bpe, line_buf.items);
                    line_buf.clearRetainingCapacity();
                    start = nl + 1;
                    if (opts.max_oasst_trees > 0 and inv.oasst_trees_scanned >= opts.max_oasst_trees) break :outer_oa;
                }
                if (start < slice.len) try line_buf.appendSlice(allocator, slice[start..]);
            }
            if (line_buf.items.len > 0 and (opts.max_oasst_trees == 0 or inv.oasst_trees_scanned < opts.max_oasst_trees)) {
                try processOasstLine(allocator, &prior, &seen_hashes, &inv, opts.bpe, line_buf.items);
            }
        } else |_| {}
    }

    // 6. dolma_v1_6_sample_*.json.gz (streaming gzip across all local Dolma shards!)
    if (opts.scan_dolma_gz) {
        const acq_dir = try std.fmt.allocPrint(allocator, "{s}/acquisition", .{p4_base_dir});
        defer allocator.free(acq_dir);
        const gz_files = try collectSortedJsonFiles(allocator, io, acq_dir, ".json.gz");
        defer {
            for (gz_files) |f| allocator.free(f);
            allocator.free(gz_files);
        }

        const GzCtx = struct {
            alloc: std.mem.Allocator,
            pr: *const PriorExclusionIndex,
            seen: *std.AutoHashMap([32]u8, void),
            inv_out: *LocalAcquisitionInventory,
            opts: InventoryOptions,
            exact_per_dom: [DomainKind.ALL.len]usize = @splat(0),
        };

        for (gz_files) |fnm| {
            if (!std.mem.startsWith(u8, fnm, "dolma_")) continue;
            const full_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ acq_dir, fnm });
            defer allocator.free(full_path);

            var gctx = GzCtx{
                .alloc = allocator,
                .pr = &prior,
                .seen = &seen_hashes,
                .inv_out = &inv,
                .opts = opts,
            };

            const onLine = struct {
                fn handle(c: *GzCtx, line: []const u8) anyerror!bool {
                    var parsed = std.json.parseFromSlice(std.json.Value, c.alloc, line, .{}) catch return true;
                    defer parsed.deinit();
                    if (parsed.value != .object) return true;
                    const obj = parsed.value.object;
                    const src = switch (obj.get("source") orelse return true) {
                        .string => |s| s,
                        else => return true,
                    };
                    const dom = mapDolmaSourceToDomain(src) orelse {
                        c.inv_out.dolma_unknown_source_docs += 1;
                        return true;
                    };
                    const raw_id = switch (obj.get("id") orelse return true) {
                        .string => |s| s,
                        else => return true,
                    };
                    const text = switch (obj.get("text") orelse return true) {
                        .string => |s| s,
                        else => return true,
                    };
                    c.inv_out.per_domain[dom.idx()].total_scanned += 1;
                    if (text.len < 200 or containsSecretOrLeak(text) or !std.unicode.utf8ValidateSlice(text)) {
                        c.inv_out.per_domain[dom.idx()].prior_or_dup_excluded += 1;
                        return true;
                    }
                    const doc_id = try std.fmt.allocPrint(c.alloc, "dolma:{s}:{s}", .{ src, raw_id });
                    defer c.alloc.free(doc_id);
                    if (c.pr.isExcluded(doc_id, raw_id, text)) {
                        c.inv_out.per_domain[dom.idx()].prior_or_dup_excluded += 1;
                        return true;
                    }
                    const nh = phase4_corpus.normalizeTextHash(text);
                    if (c.seen.contains(nh)) {
                        c.inv_out.per_domain[dom.idx()].prior_or_dup_excluded += 1;
                        return true;
                    }
                    try c.seen.put(nh, {});
                    const allow_exact = (c.opts.bpe != null) and
                        (text.len >= c.opts.min_bytes_exact_bpe_gz) and
                        (c.opts.max_exact_bpe_per_gz_domain == 0 or c.exact_per_dom[dom.idx()] < c.opts.max_exact_bpe_per_gz_domain);
                    if (allow_exact) c.exact_per_dom[dom.idx()] += 1;
                    const m = try measureTokenLen(c.alloc, c.opts.bpe, text, dom, allow_exact);
                    c.inv_out.per_domain[dom.idx()].recordUnseen(m.len, m.exact);
                    return true;
                }
            }.handle;

            _ = streamGzipJsonl(allocator, io, full_path, opts.max_lines_per_dolma_gz, &gctx, onLine) catch continue;
            inv.dolma_gz_files_scanned += 1;
        }
    }

    return inv;
}

// ============================================================================
// 4. Fresh Sealed Confirmation Corpus Builder (Schema v3 + Role Masks + Dedupe)
// ============================================================================

pub const CandidateDocRecord = struct {
    doc_id: []u8,
    group_kind: GroupKeyKind,
    raw_group_key: []u8,
    source_label: []u8,
    source_revision: []u8,
    license: []u8,
    domain: DomainKind,
    raw_text: []u8,
    canonical_url_opt: ?[]u8 = null,
    /// Optional pre-extracted chat turns (used when `domain == .chat` so formatting uses native Qwen3.8 v2).
    chat_turns: ?[]phase5_corpus.ChatTurn = null,
    /// Owned backing strings for `chat_turns` when populated by JSONL loader.
    chat_turn_strings: ?[][]u8 = null,

    pub fn deinit(self: *CandidateDocRecord, allocator: std.mem.Allocator) void {
        allocator.free(self.doc_id);
        allocator.free(self.raw_group_key);
        allocator.free(self.source_label);
        allocator.free(self.source_revision);
        allocator.free(self.license);
        allocator.free(self.raw_text);
        if (self.canonical_url_opt) |u| allocator.free(u);
        if (self.chat_turns) |t| allocator.free(t);
        if (self.chat_turn_strings) |ss| {
            for (ss) |s| allocator.free(s);
            allocator.free(ss);
        }
    }
};

pub const BuildConfirmConfig = struct {
    hf_dir: []const u8 = DEFAULT_QWEN38_HF_DIR,
    p4_base_dir: []const u8 = DEFAULT_P4_BASE_DIR,
    /// Optional fresh Phase V acquisition dir (e.g. `zig-out/hf-cache/refract-phase5/acquisition`).
    /// Read alongside `p4_base_dir/acquisition/{dolma,oasst1}` while STILL excluding ALL P1-P4 docs + shingles.
    p5_acq_dir: ?[]const u8 = null,
    /// When true, verifies exact Phase IV HF revisions and downloads fresh high-offset pages into
    /// `p5_acq_dir` (defaulting to `DEFAULT_P5_ACQ_DIR`) before building/inventorying.
    acquire_fresh: bool = false,
    /// Optional Phase I-III prior HF JSON dirs (`fineweb-edu-qwen38`, `wikitext2-full`) to exclude
    /// alongside Phase IV `documents.jsonl` + `corpus_tokens.bin`.
    p3_fw_dir: ?[]const u8 = null,
    p3_wt2_dir: ?[]const u8 = null,
    out_dir: []const u8 = DEFAULT_CONFIRM_OUT_DIR,
    split_seed: []const u8 = DEFAULT_CONFIRM_SPLIT_SEED,
    jaccard_threshold: f64 = 0.70,
    shingle_overlap_threshold: f64 = 0.25,
    include_assistant_eos: bool = false,
    verify_jinja_parity: bool = true,
    /// When true, sets written corpus files (`tokens.bin`, `role_masks.bin`, manifests) to 0444 read-only.
    seal_readonly: bool = true,
    /// Optional custom suite specs (defaults to the 6 predeclared §9.1 suites).
    custom_suites: ?[]const CustomSuiteSpec = null,
    /// Cap documents ingested per domain from huge local shards (keeps build fast & bounded in RAM).
    max_docs_per_domain: usize = 2500,
    /// Cap lines scanned per Dolma `.json.gz` shard (0 = full scan).
    max_lines_per_dolma_gz: usize = 0,
    /// Cap OASST1 trees scanned (0 = scan until target met).
    max_oasst_trees: usize = 0,
    /// Optional extra prior `documents.jsonl` path (defaults to `<p4_base_dir>/manifests/documents.jsonl`).
    prior_docs_jsonl_path: ?[]const u8 = null,
    /// If true, skips writing corpus and only runs the local unused inventory.
    inventory_only: bool = false,
};

pub const ZeroOverlapProof = struct {
    windows_checked: usize = 0,
    prior_docs_checked: usize = 0,
    prior_shingles_indexed: usize = 0,
    shared_doc_ids: usize = 0,
    shared_group_keys: usize = 0,
    shared_norm_hashes: usize = 0,
    exact_shingle13_hit_windows: usize = 0,
    exact_shingle13_total_hits: usize = 0,
    shingle_overlap_violations: usize = 0,
};

fn splitMix64Local(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn hashTokenShingle13Local(tokens: []const u32) u64 {
    var h: u64 = 0x243f6a8885a308d3;
    for (tokens, 0..) |t, i| {
        h = splitMix64Local(h ^ (@as(u64, t) +% (@as(u64, i) *% 0x9e3779b97f4a7c15)));
    }
    return h;
}

fn buildPriorShingle13Set(
    allocator: std.mem.Allocator,
    prior: *const PriorExclusionIndex,
) !std.AutoHashMap(u64, void) {
    var set = std.AutoHashMap(u64, void).init(allocator);
    errdefer set.deinit();
    const sh_len = phase5_corpus.Phase5DedupeIndex.SHINGLE_LEN;
    for (prior.prior_token_slices.items) |toks| {
        if (toks.len < sh_len) continue;
        const n_sh = toks.len - sh_len + 1;
        // Stride-1 for full coverage up to 2048 shingles, bounded stride for huge prior docs
        const stride: usize = @max(@as(usize, 1), n_sh / 2048);
        var i: usize = 0;
        while (i < n_sh) : (i += stride) {
            const sh = hashTokenShingle13Local(toks[i .. i + sh_len]);
            try set.put(sh, {});
        }
    }
    return set;
}

fn countPriorShingle13Hits(
    prior_shingles: *const std.AutoHashMap(u64, void),
    tokens: []const u32,
) struct { hits: usize, checked: usize } {
    const sh_len = phase5_corpus.Phase5DedupeIndex.SHINGLE_LEN;
    if (prior_shingles.count() == 0 or tokens.len < sh_len) return .{ .hits = 0, .checked = 0 };
    const n_sh = tokens.len - sh_len + 1;
    var hits: usize = 0;
    for (0..n_sh) |i| {
        const sh = hashTokenShingle13Local(tokens[i .. i + sh_len]);
        if (prior_shingles.contains(sh)) hits += 1;
    }
    return .{ .hits = hits, .checked = n_sh };
}

fn auditZeroPriorOverlap(
    prior: *const PriorExclusionIndex,
    prior_shingles: *const std.AutoHashMap(u64, void),
    builder: *const phase5_chat_eval.FreshPhase5CorpusBuilder,
    all_suite_windows: []const []phase5_corpus.Phase5EvalWindow,
    shingle_overlap_threshold: f64,
) ZeroOverlapProof {
    var proof = ZeroOverlapProof{
        .prior_docs_checked = prior.prior_doc_count,
        .prior_shingles_indexed = prior_shingles.count(),
    };
    for (all_suite_windows) |wins| {
        for (wins) |w| {
            proof.windows_checked += 1;
            var did_it = std.mem.splitScalar(u8, w.doc_ids, ',');
            while (did_it.next()) |did| {
                if (did.len > 0 and prior.doc_ids.contains(did)) {
                    proof.shared_doc_ids += 1;
                }
            }
            var gk_it = std.mem.splitScalar(u8, w.group_keys, ',');
            while (gk_it.next()) |gk| {
                if (gk.len > 0 and prior.group_keys.contains(gk)) {
                    proof.shared_group_keys += 1;
                }
            }
            const tok_sl = builder.tokens.items[w.token_offset .. w.token_offset + w.token_len];
            const sh_res = countPriorShingle13Hits(prior_shingles, tok_sl);
            if (sh_res.hits > 0) {
                proof.exact_shingle13_hit_windows += 1;
                proof.exact_shingle13_total_hits += sh_res.hits;
                if (sh_res.checked > 0) {
                    const ratio = @as(f64, @floatFromInt(sh_res.hits)) / @as(f64, @floatFromInt(sh_res.checked));
                    if (ratio >= shingle_overlap_threshold) {
                        proof.shingle_overlap_violations += 1;
                    }
                }
            }
        }
    }
    for (builder.docs.items) |doc| {
        if (doc.partition != .confirmation) continue;
        if (hexToBytes32(&doc.text_sha256)) |h32| {
            if (prior.norm_text_hashes.contains(h32) or prior.raw_text_hashes.contains(h32)) {
                proof.shared_norm_hashes += 1;
            }
        }
    }
    return proof;
}

pub const SuiteCoverageStats = struct {
    suite_name: []u8,
    prompt_len: usize,
    cont_len: usize,
    target_windows: usize,
    min_required_windows: usize,
    actual_windows: usize,
    contiguous_windows: usize,
    packed_windows: usize,
    per_domain_contiguous: [DomainKind.ALL.len]usize = @splat(0),
    per_domain_packed: [DomainKind.ALL.len]usize = @splat(0),
    domains_represented: usize = 0,
    meets_minimum: bool = false,
    emitted_in_manifest: bool = false,

    pub fn deinit(self: *SuiteCoverageStats, allocator: std.mem.Allocator) void {
        allocator.free(self.suite_name);
    }
};

pub const BuildConfirmSummary = struct {
    allocator: std.mem.Allocator,
    prior_excluded_loaded: usize,
    candidates_seen: usize,
    accepted_total: usize,
    accepted_by_partition: [3]usize,
    accepted_confirm_by_domain: [DomainKind.ALL.len]usize,
    rejected_prior_doc_id: usize,
    rejected_prior_group: usize,
    rejected_prior_norm_hash: usize,
    rejected_exact_dup: usize,
    rejected_url_dup: usize,
    rejected_minhash_dup: usize,
    rejected_shingle_dup: usize,
    total_tokens_stored: usize,
    assets: phase5_corpus.ChatAssetHashes,
    tokens_bin_sha256: [64]u8,
    role_masks_bin_sha256: [64]u8,
    confirm_manifest_sha256: [64]u8,
    sources_manifest_sha256: [64]u8,
    corpus_manifest_sha256: [64]u8,
    confirm_manifest_path: []u8,
    corpus_manifest_path: []u8,
    sources_manifest_path: []u8,
    suite_stats: []SuiteCoverageStats,
    zero_overlap: ZeroOverlapProof = .{},

    pub fn deinit(self: *BuildConfirmSummary) void {
        self.allocator.free(self.confirm_manifest_path);
        self.allocator.free(self.corpus_manifest_path);
        self.allocator.free(self.sources_manifest_path);
        for (self.suite_stats) |*ss| ss.deinit(self.allocator);
        self.allocator.free(self.suite_stats);
    }
};

fn makeContiguousEvalWindow(
    allocator: std.mem.Allocator,
    wid: []const u8,
    doc: *const phase5_corpus.Phase5Document,
    all_tokens: []const u32,
    all_roles: []const ChatTokenRole,
    prompt_len: usize,
    cont_len: usize,
    include_assistant_eos: bool,
) !?phase5_corpus.Phase5EvalWindow {
    const win_len = prompt_len + cont_len;
    if (doc.token_len < win_len) return null;

    const tok_sl = all_tokens[doc.token_offset .. doc.token_offset + win_len];
    const role_sl = all_roles[doc.role_offset .. doc.role_offset + win_len];

    var asst_cnt: usize = 0;
    if (doc.domain == .chat) {
        asst_cnt = phase5_corpus.validateChatContinuationBoundary(
            role_sl,
            prompt_len,
            cont_len,
            include_assistant_eos,
        ) catch return null;
    }

    var full_cnt: usize = 0;
    var sep_cnt: usize = 0;
    for (role_sl[prompt_len .. prompt_len + cont_len]) |r| {
        if (r.isScoredInFullTranscript()) {
            full_cnt += 1;
        } else if (r == .separator) {
            sep_cnt += 1;
        }
    }
    if (full_cnt == 0) return null;

    return .{
        .window_id = try allocator.dupe(u8, wid),
        .domain = doc.domain,
        .packing = .contiguous,
        .doc_ids = try allocator.dupe(u8, doc.doc_id),
        .group_keys = try allocator.dupe(u8, doc.canonical_group_key),
        .token_offset = doc.token_offset,
        .token_len = win_len,
        .role_offset = doc.role_offset,
        .prompt_len = prompt_len,
        .cont_len = cont_len,
        .separator_token_count = sep_cnt,
        .full_transcript_target_tokens = full_cnt,
        .assistant_target_tokens = asst_cnt,
        .prompt_sha256 = phase2_eval.hashTokenSliceHex(tok_sl[0..prompt_len]),
        .target_sha256 = phase2_eval.hashTokenSliceHex(tok_sl[prompt_len .. prompt_len + cont_len]),
        .window_sha256 = phase2_eval.hashTokenSliceHex(tok_sl),
        .role_mask_sha256 = phase5_corpus.hashRoleSliceHex(role_sl),
    };
}

/// Builds a single confirmation suite strictly from `.confirmation` partition documents:
/// - At most ONE window per canonical group key within the suite (independent groups!).
/// - Contiguous single documents ALWAYS prioritized first.
/// - Explicitly `.packed_multi_doc` (with `.separator` tokens excluded from scoring) ONLY
///   when `spec.allow_packed == true` (NEVER for 16K/32K/128K!).
fn buildConfirmationSuiteWindows(
    allocator: std.mem.Allocator,
    builder: *phase5_chat_eval.FreshPhase5CorpusBuilder,
    spec: CustomSuiteSpec,
    sep_token_id: u32,
    include_assistant_eos: bool,
    prior_shingles: *const std.AutoHashMap(u64, void),
) !struct { windows: []phase5_corpus.Phase5EvalWindow, stats: SuiteCoverageStats } {
    const win_len = spec.prompt_len + spec.cont_len;
    var out: std.ArrayList(phase5_corpus.Phase5EvalWindow) = .empty;
    errdefer {
        for (out.items) |*w| w.deinit(allocator);
        out.deinit(allocator);
    }

    var stats = SuiteCoverageStats{
        .suite_name = try allocator.dupe(u8, spec.name),
        .prompt_len = spec.prompt_len,
        .cont_len = spec.cont_len,
        .target_windows = spec.target_windows,
        .min_required_windows = spec.min_required_windows,
        .actual_windows = 0,
        .contiguous_windows = 0,
        .packed_windows = 0,
    };
    errdefer stats.deinit(allocator);

    // Track used canonical groups in THIS suite so every window comes from independent groups.
    var used_groups = std.StringHashMap(void).init(allocator);
    defer used_groups.deinit();
    var used_doc = try allocator.alloc(bool, builder.docs.items.len);
    defer allocator.free(used_doc);
    @memset(used_doc, false);

    if (spec.per_domain_balanced) {
        const per_dom = @max(@as(usize, 1), spec.target_windows / DomainKind.ALL.len);
        for (DomainKind.ALL) |dom| {
            var added: usize = 0;
            // Pass 1a (strict 0 exact prior 13-token shingle hits) then Pass 1b (fallback if needed)
            for ([_]bool{ true, false }) |require_zero_shingle| {
                if (added >= per_dom) break;
                for (builder.docs.items, 0..) |*doc, di| {
                    if (added >= per_dom) break;
                    if (doc.partition != .confirmation or doc.domain != dom or used_doc[di]) continue;
                    if (used_groups.contains(doc.canonical_group_key)) continue;
                    if (doc.token_len < win_len) continue;
                    if (require_zero_shingle and prior_shingles.count() > 0) {
                        const sh = countPriorShingle13Hits(prior_shingles, builder.tokens.items[doc.token_offset .. doc.token_offset + win_len]);
                        if (sh.hits > 0) continue;
                    }

                    const wid = try std.fmt.allocPrint(allocator, "conf_{s}_{s}_c{d}", .{ spec.name, @tagName(dom), added });
                    defer allocator.free(wid);
                    if (try makeContiguousEvalWindow(
                        allocator,
                        wid,
                        doc,
                        builder.tokens.items,
                        builder.roles.items,
                        spec.prompt_len,
                        spec.cont_len,
                        include_assistant_eos,
                    )) |win| {
                        used_doc[di] = true;
                        try used_groups.put(doc.canonical_group_key, {});
                        try out.append(allocator, win);
                        stats.contiguous_windows += 1;
                        stats.per_domain_contiguous[dom.idx()] += 1;
                        added += 1;
                    }
                }
            }

            // Pass 2: Explicitly tagged `.packed_multi_doc` windows (ONLY when spec.allow_packed == true!)
            if (added < per_dom and spec.allow_packed) {
                var pack_toks: std.ArrayList(u32) = .empty;
                defer pack_toks.deinit(allocator);
                var pack_roles: std.ArrayList(ChatTokenRole) = .empty;
                defer pack_roles.deinit(allocator);
                var ids_buf: std.ArrayList(u8) = .empty;
                defer ids_buf.deinit(allocator);
                var grp_buf: std.ArrayList(u8) = .empty;
                defer grp_buf.deinit(allocator);

                for ([_]bool{ true, false }) |require_zero_shingle| {
                    if (added >= per_dom) break;
                    pack_toks.clearRetainingCapacity();
                    pack_roles.clearRetainingCapacity();
                    ids_buf.clearRetainingCapacity();
                    grp_buf.clearRetainingCapacity();

                    for (builder.docs.items, 0..) |*doc, di| {
                        if (added >= per_dom) break;
                        if (doc.partition != .confirmation or doc.domain != dom or used_doc[di]) continue;
                        if (used_groups.contains(doc.canonical_group_key)) continue;
                        if (require_zero_shingle and prior_shingles.count() > 0) {
                            const sh = countPriorShingle13Hits(prior_shingles, builder.tokens.items[doc.token_offset .. doc.token_offset + doc.token_len]);
                            if (sh.hits > 0) continue;
                        }
                        used_doc[di] = true;
                        try used_groups.put(doc.canonical_group_key, {});

                        if (pack_toks.items.len > 0) {
                            try pack_toks.append(allocator, sep_token_id);
                            try pack_roles.append(allocator, .separator);
                            try ids_buf.append(allocator, ',');
                            try grp_buf.append(allocator, ',');
                        }
                        try pack_toks.appendSlice(allocator, builder.tokens.items[doc.token_offset .. doc.token_offset + doc.token_len]);
                        try pack_roles.appendSlice(allocator, builder.roles.items[doc.role_offset .. doc.role_offset + doc.token_len]);
                        try ids_buf.appendSlice(allocator, doc.doc_id);
                        try grp_buf.appendSlice(allocator, doc.canonical_group_key);

                        if (pack_toks.items.len >= win_len) {
                            const slice_t = pack_toks.items[0..win_len];
                            const slice_r = pack_roles.items[0..win_len];

                            var asst_cnt: usize = 0;
                            var valid_pack = true;
                            if (dom == .chat) {
                                if (phase5_corpus.validateChatContinuationBoundary(
                                    slice_r,
                                    spec.prompt_len,
                                    spec.cont_len,
                                    include_assistant_eos,
                                )) |ac| {
                                    asst_cnt = ac;
                                } else |_| {
                                    // Adjust boundary if landing on separator: skip packing this attempt if invalid
                                    valid_pack = false;
                                }
                            }
                            if (valid_pack) {
                                var full_cnt: usize = 0;
                                var sep_cnt: usize = 0;
                                for (slice_r[spec.prompt_len..win_len]) |r| {
                                    if (r.isScoredInFullTranscript()) {
                                        full_cnt += 1;
                                    } else if (r == .separator) {
                                        sep_cnt += 1;
                                    }
                                }
                                if (full_cnt > 0) {
                                    const off_t = builder.tokens.items.len;
                                    const off_r = builder.roles.items.len;
                                    try builder.tokens.appendSlice(allocator, slice_t);
                                    try builder.roles.appendSlice(allocator, slice_r);
                                    try out.append(allocator, .{
                                        .window_id = try std.fmt.allocPrint(allocator, "conf_{s}_{s}_pk{d}", .{ spec.name, @tagName(dom), added }),
                                        .domain = dom,
                                        .packing = .packed_multi_doc,
                                        .doc_ids = try ids_buf.toOwnedSlice(allocator),
                                        .group_keys = try grp_buf.toOwnedSlice(allocator),
                                        .token_offset = off_t,
                                        .token_len = win_len,
                                        .role_offset = off_r,
                                        .prompt_len = spec.prompt_len,
                                        .cont_len = spec.cont_len,
                                        .separator_token_count = sep_cnt,
                                        .full_transcript_target_tokens = full_cnt,
                                        .assistant_target_tokens = asst_cnt,
                                        .prompt_sha256 = phase2_eval.hashTokenSliceHex(slice_t[0..spec.prompt_len]),
                                        .target_sha256 = phase2_eval.hashTokenSliceHex(slice_t[spec.prompt_len..win_len]),
                                        .window_sha256 = phase2_eval.hashTokenSliceHex(slice_t),
                                        .role_mask_sha256 = phase5_corpus.hashRoleSliceHex(slice_r),
                                    });
                                    stats.packed_windows += 1;
                                    stats.per_domain_packed[dom.idx()] += 1;
                                    added += 1;
                                    ids_buf = .empty;
                                    grp_buf = .empty;
                                } else {
                                    ids_buf.clearRetainingCapacity();
                                    grp_buf.clearRetainingCapacity();
                                }
                            } else {
                                ids_buf.clearRetainingCapacity();
                                grp_buf.clearRetainingCapacity();
                            }
                            pack_toks.clearRetainingCapacity();
                            pack_roles.clearRetainingCapacity();
                        }
                    }
                }
            }
        }
    } else {
        // Long-context suites (16K / 32K / 128K): STRICTLY contiguous single documents ONLY!
        // Round-robin across domains to maximize honest domain diversity without ever faking coverage.
        // Prefer strictly 0 exact prior 13-token shingle hits first, then fallback if needed.
        var added: usize = 0;
        for ([_]bool{ true, false }) |require_zero_shingle| {
            if (added >= spec.target_windows) break;
            var dom_cursors: [DomainKind.ALL.len]usize = @splat(0);
            while (added < spec.target_windows) {
                var progressed = false;
                for (DomainKind.ALL) |dom| {
                    if (added >= spec.target_windows) break;
                    const d_idx = dom.idx();
                    while (dom_cursors[d_idx] < builder.docs.items.len) {
                        const di = dom_cursors[d_idx];
                        dom_cursors[d_idx] += 1;
                        const doc = &builder.docs.items[di];
                        if (doc.partition != .confirmation or doc.domain != dom or used_doc[di]) continue;
                        if (used_groups.contains(doc.canonical_group_key)) continue;
                        if (doc.token_len < win_len) continue;
                        if (require_zero_shingle and prior_shingles.count() > 0) {
                            const sh = countPriorShingle13Hits(prior_shingles, builder.tokens.items[doc.token_offset .. doc.token_offset + win_len]);
                            if (sh.hits > 0) continue;
                        }

                        const wid = try std.fmt.allocPrint(allocator, "conf_{s}_{s}_c{d}", .{ spec.name, @tagName(dom), added });
                        defer allocator.free(wid);
                        if (try makeContiguousEvalWindow(
                            allocator,
                            wid,
                            doc,
                            builder.tokens.items,
                            builder.roles.items,
                            spec.prompt_len,
                            spec.cont_len,
                            include_assistant_eos,
                        )) |win| {
                            used_doc[di] = true;
                            try used_groups.put(doc.canonical_group_key, {});
                            try out.append(allocator, win);
                            stats.contiguous_windows += 1;
                            stats.per_domain_contiguous[d_idx] += 1;
                            added += 1;
                            progressed = true;
                            break;
                        }
                    }
                }
                if (!progressed) break;
            }
        }
    }

    stats.actual_windows = out.items.len;
    var dom_rep: usize = 0;
    for (DomainKind.ALL) |dom| {
        if (stats.per_domain_contiguous[dom.idx()] + stats.per_domain_packed[dom.idx()] > 0) {
            dom_rep += 1;
        }
    }
    stats.domains_represented = dom_rep;
    stats.meets_minimum = stats.actual_windows >= spec.min_required_windows;
    stats.emitted_in_manifest = stats.actual_windows > 0;

    return .{
        .windows = try out.toOwnedSlice(allocator),
        .stats = stats,
    };
}

fn sealFileReadOnly(io: Io, path: []const u8) void {
    var f = Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return;
    defer f.close(io);
    _ = std.c.fchmod(f.handle, 0o444);
}

fn writeCorpusSummaryManifest(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    cfg: BuildConfirmConfig,
    assets: phase5_corpus.ChatAssetHashes,
    tokens_bin_sha: [64]u8,
    role_masks_bin_sha: [64]u8,
    confirm_manifest_sha: [64]u8,
    sources_manifest_sha: [64]u8,
    summary: *const BuildConfirmSummary,
    sources: []const phase5_corpus.SourceProvenance,
) ![64]u8 {
    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(allocator);

    try js.print(allocator,
        \\{{
        \\  "schema_version": {d},
        \\  "role": "fresh_sealed_phase5_confirmation_store",
        \\  "split_seed": "{s}",
        \\  "chat_format_version": "{s}",
        \\  "tokenizer_sha256": "{s}",
        \\  "tokenizer_config_sha256": "{s}",
        \\  "chat_template_sha256": "{s}",
        \\  "tokens_bin_sha256": "{s}",
        \\  "role_masks_bin_sha256": "{s}",
        \\  "confirm_manifest_sha256": "{s}",
        \\  "sources_manifest_sha256": "{s}",
        \\  "sealed_readonly": {},
        \\  "group_disjointness_verified": true,
        \\  "dedupe_stats": {{
        \\    "prior_p1_p4_docs_loaded": {d},
        \\    "candidates_seen": {d},
        \\    "accepted_total": {d},
        \\    "accepted_calibration": {d},
        \\    "accepted_development": {d},
        \\    "accepted_confirmation": {d},
        \\    "rejected_prior_doc_id": {d},
        \\    "rejected_prior_group": {d},
        \\    "rejected_prior_norm_hash": {d},
        \\    "rejected_exact_dup": {d},
        \\    "rejected_url_dup": {d},
        \\    "rejected_minhash_dup": {d},
        \\    "rejected_shingle_dup": {d},
        \\    "total_tokens_stored": {d}
        \\  }},
        \\
    , .{
        phase5_corpus.PHASE5_SCHEMA_VERSION,
        cfg.split_seed,
        phase5_corpus.QWEN38_CHAT_FORMAT_VERSION,
        assets.tokenizer_sha256,
        assets.tokenizer_config_sha256,
        assets.chat_template_sha256,
        tokens_bin_sha,
        role_masks_bin_sha,
        confirm_manifest_sha,
        sources_manifest_sha,
        cfg.seal_readonly,
        summary.prior_excluded_loaded,
        summary.candidates_seen,
        summary.accepted_total,
        summary.accepted_by_partition[0],
        summary.accepted_by_partition[1],
        summary.accepted_by_partition[2],
        summary.rejected_prior_doc_id,
        summary.rejected_prior_group,
        summary.rejected_prior_norm_hash,
        summary.rejected_exact_dup,
        summary.rejected_url_dup,
        summary.rejected_minhash_dup,
        summary.rejected_shingle_dup,
        summary.total_tokens_stored,
    });

    try js.print(allocator,
        \\  "zero_overlap_audit": {{
        \\    "windows_checked": {d},
        \\    "prior_docs_checked": {d},
        \\    "prior_shingles_indexed": {d},
        \\    "shared_doc_ids": {d},
        \\    "shared_group_keys": {d},
        \\    "shared_norm_hashes": {d},
        \\    "exact_shingle13_hit_windows": {d},
        \\    "exact_shingle13_total_hits": {d},
        \\    "shingle_overlap_violations": {d}
        \\  }},
        \\  "confirm_docs_by_domain": {{
        \\
    , .{
        summary.zero_overlap.windows_checked,
        summary.zero_overlap.prior_docs_checked,
        summary.zero_overlap.prior_shingles_indexed,
        summary.zero_overlap.shared_doc_ids,
        summary.zero_overlap.shared_group_keys,
        summary.zero_overlap.shared_norm_hashes,
        summary.zero_overlap.exact_shingle13_hit_windows,
        summary.zero_overlap.exact_shingle13_total_hits,
        summary.zero_overlap.shingle_overlap_violations,
    });

    for (DomainKind.ALL, 0..) |dom, i| {
        try js.print(allocator, "    \"{s}\": {d}{s}\n", .{
            @tagName(dom),
            summary.accepted_confirm_by_domain[dom.idx()],
            if (i + 1 < DomainKind.ALL.len) "," else "",
        });
    }
    try js.appendSlice(allocator, "  },\n  \"suites\": [\n");

    for (summary.suite_stats, 0..) |ss, si| {
        try js.appendSlice(allocator, "    {\"suite\":");
        try serve.template.appendJsonQuotedString(&js, allocator, ss.suite_name);
        try js.print(
            allocator,
            ",\"prompt_len\":{d},\"cont_len\":{d},\"target_windows\":{d},\"min_required\":{d},\"actual_windows\":{d},\"contiguous_windows\":{d},\"packed_windows\":{d},\"domains_represented\":{d},\"meets_minimum\":{},\"emitted_in_manifest\":{},\"per_domain\":{{",
            .{
                ss.prompt_len,
                ss.cont_len,
                ss.target_windows,
                ss.min_required_windows,
                ss.actual_windows,
                ss.contiguous_windows,
                ss.packed_windows,
                ss.domains_represented,
                ss.meets_minimum,
                ss.emitted_in_manifest,
            },
        );
        for (DomainKind.ALL, 0..) |dom, di| {
            try js.print(allocator, "\"{s}\":{{\"contiguous\":{d},\"packed\":{d}}}{s}", .{
                @tagName(dom),
                ss.per_domain_contiguous[dom.idx()],
                ss.per_domain_packed[dom.idx()],
                if (di + 1 < DomainKind.ALL.len) "," else "",
            });
        }
        try js.print(allocator, "}}}}{s}\n", .{if (si + 1 < summary.suite_stats.len) "," else ""});
    }

    try js.appendSlice(allocator, "  ],\n  \"sources\": [\n");
    for (sources, 0..) |src, si| {
        try js.appendSlice(allocator, "    {\"domain\":\"");
        try js.appendSlice(allocator, @tagName(src.domain));
        try js.appendSlice(allocator, "\",\"repo\":");
        try serve.template.appendJsonQuotedString(&js, allocator, src.repo);
        try js.appendSlice(allocator, ",\"config\":");
        try serve.template.appendJsonQuotedString(&js, allocator, src.config);
        try js.appendSlice(allocator, ",\"revision\":");
        try serve.template.appendJsonQuotedString(&js, allocator, src.revision);
        try js.appendSlice(allocator, ",\"license\":");
        try serve.template.appendJsonQuotedString(&js, allocator, src.license);
        try js.print(
            allocator,
            ",\"raw_sha256\":\"{s}\",\"cal_tokens\":{d},\"dev_tokens\":{d},\"confirm_tokens\":{d}}}{s}\n",
            .{ src.raw_sha256, src.cal_tokens, src.dev_tokens, src.confirm_tokens, if (si + 1 < sources.len) "," else "" },
        );
    }
    try js.appendSlice(allocator, "  ]\n}\n");

    if (std.fs.path.dirname(out_path)) |parent| {
        try Io.Dir.cwd().createDirPath(io, parent);
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = js.items });
    return phase3_eval.hashBytesHex(js.items);
}

/// Pure-CPU core builder (used by both production CLI and deterministic CPU unit tests):
/// - Excludes ALL P1-P4 prior documents (`PriorExclusionIndex` + `FreshPhase5CorpusBuilder` dedupe)
/// - Enforces canonical grouping, split-before-windowing, zero same-group partition crossing
/// - Formats `.chat` strictly with Qwen3.8 v2 native template + Jinja parity check + exact `role_masks.bin`
/// - Builds predeclared confirmation suites with honest `.contiguous` vs `.packed_multi_doc` tagging
/// - Emits `tokens.bin`, `role_masks.bin`, `confirm_manifest.json`, `sources.json`, `phase5_corpus_manifest.json`
pub fn buildConfirmationCorpusFromDocs(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: BuildConfirmConfig,
    prior: *const PriorExclusionIndex,
    candidates: []const CandidateDocRecord,
    bpe: *const model.BpeTokenizer,
    tmpl_opt: ?*const serve.template.ChatTemplate,
    assets: phase5_corpus.ChatAssetHashes,
    base_sources: []const phase5_corpus.SourceProvenance,
) !BuildConfirmSummary {
    var builder = phase5_chat_eval.FreshPhase5CorpusBuilder.init(
        allocator,
        cfg.split_seed,
        cfg.jaccard_threshold,
        cfg.shingle_overlap_threshold,
    );
    defer builder.deinit();

    try prior.populateBuilder(&builder);

    const sep_tok_id: u32 = findAddedTokenId(bpe, "<|endoftext|>") orelse bpe.eosId() orelse 0;

    var accepted_by_part: [3]usize = @splat(0);
    var accepted_conf_by_dom: [DomainKind.ALL.len]usize = @splat(0);
    var dom_cal_toks: [DomainKind.ALL.len]usize = @splat(0);
    var dom_dev_toks: [DomainKind.ALL.len]usize = @splat(0);
    var dom_conf_toks: [DomainKind.ALL.len]usize = @splat(0);

    var rej_prior_doc: usize = 0;
    var rej_prior_grp: usize = 0;
    var rej_prior_norm: usize = 0;
    var rej_exact: usize = 0;
    var rej_url: usize = 0;
    var rej_minhash: usize = 0;
    var rej_shingle: usize = 0;

    for (candidates) |cand| {
        const canon_key = try phase5_corpus.canonicalizeGroupKey(allocator, cand.group_kind, cand.raw_group_key);
        defer allocator.free(canon_key);

        // Layer 0: Explicit P1-P4 prior exclusion (doc_id, canonical group key, normalized SHA-256)
        if (prior.doc_ids.contains(cand.doc_id)) {
            rej_prior_doc += 1;
            continue;
        }
        if (prior.group_keys.contains(canon_key) or prior.group_keys.contains(cand.raw_group_key)) {
            rej_prior_grp += 1;
            continue;
        }
        if (cand.raw_text.len > 0 and prior.isExcluded(null, null, cand.raw_text)) {
            rej_prior_norm += 1;
            continue;
        }

        // Tokenize and compute exact role masks
        var owned_toks: []u32 = &.{};
        var owned_roles: []ChatTokenRole = &.{};
        var owned_raw_text: ?[]u8 = null;
        defer {
            if (owned_toks.len > 0) allocator.free(owned_toks);
            if (owned_roles.len > 0) allocator.free(owned_roles);
            if (owned_raw_text) |t| allocator.free(t);
        }

        var eff_raw_text: []const u8 = cand.raw_text;

        if (cand.domain == .chat) {
            const turns = cand.chat_turns orelse continue;
            if (cfg.verify_jinja_parity) {
                if (tmpl_opt) |tmpl| {
                    const ok = try phase5_corpus.verifyParityAgainstJinjaTemplate(allocator, tmpl, turns, .{
                        .enable_thinking = false,
                        .preserve_thinking = true,
                        .add_generation_prompt = false,
                    });
                    if (!ok) return error.JinjaParityMismatch;
                }
            }
            var rendered = phase5_corpus.formatQwen38ChatWithSpans(allocator, turns, .{
                .enable_thinking = false,
                .preserve_thinking = true,
                .add_generation_prompt = false,
            }) catch continue;
            defer rendered.deinit(allocator);

            if (prior.isExcluded(cand.doc_id, canon_key, rendered.text)) {
                rej_prior_norm += 1;
                continue;
            }

            const tc = phase5_corpus.tokenizeQwen38ChatWithRoleMask(allocator, bpe, &rendered, cfg.include_assistant_eos) catch continue;
            owned_toks = tc.tokens;
            owned_roles = tc.roles;
            allocator.free(tc.assistant_mask);
            owned_raw_text = try allocator.dupe(u8, rendered.text);
            eff_raw_text = owned_raw_text.?;
        } else {
            if (cand.raw_text.len < 64 or containsSecretOrLeak(cand.raw_text) or !std.unicode.utf8ValidateSlice(cand.raw_text)) {
                continue;
            }
            const toks = bpe.encodeNoSpecial(allocator, cand.raw_text) catch continue;
            if (toks.len == 0) {
                allocator.free(toks);
                continue;
            }
            const roles = try allocator.alloc(ChatTokenRole, toks.len);
            @memset(roles, .ordinary_content);
            owned_toks = toks;
            owned_roles = roles;
        }

        const res = try builder.addDocument(.{
            .doc_id = cand.doc_id,
            .group_kind = cand.group_kind,
            .raw_group_key = cand.raw_group_key,
            .source_label = cand.source_label,
            .source_revision = cand.source_revision,
            .license = cand.license,
            .domain = cand.domain,
            .raw_text = eff_raw_text,
            .canonical_url_opt = cand.canonical_url_opt,
            .tokens = owned_toks,
            .roles = owned_roles,
        });

        switch (res.status) {
            .accepted => {
                const part = res.partition.?;
                switch (part) {
                    .calibration => {
                        accepted_by_part[0] += 1;
                        dom_cal_toks[cand.domain.idx()] += owned_toks.len;
                    },
                    .development => {
                        accepted_by_part[1] += 1;
                        dom_dev_toks[cand.domain.idx()] += owned_toks.len;
                    },
                    .confirmation => {
                        accepted_by_part[2] += 1;
                        accepted_conf_by_dom[cand.domain.idx()] += 1;
                        dom_conf_toks[cand.domain.idx()] += owned_toks.len;
                    },
                }
            },
            .prior_doc_id_dup => rej_prior_doc += 1,
            .prior_group_key_dup => rej_prior_grp += 1,
            .exact_text_dup => rej_exact += 1,
            .canonical_url_dup => rej_url += 1,
            .minhash_near_dup => rej_minhash += 1,
            .shingle_overlap_dup => rej_shingle += 1,
        }
    }

    if (builder.docs.items.len == 0) return error.EmptyConfirmationStore;
    try phase5_corpus.verifyPartitionDisjointness(allocator, builder.docs.items);

    var prior_shingles = try buildPriorShingle13Set(allocator, prior);
    defer prior_shingles.deinit();

    const default_specs = defaultSuiteSpecs();
    const specs: []const CustomSuiteSpec = cfg.custom_suites orelse &default_specs;

    var all_suite_windows = try allocator.alloc([]phase5_corpus.Phase5EvalWindow, specs.len);
    var sw_init: usize = 0;
    defer {
        for (all_suite_windows[0..sw_init]) |wins| {
            for (wins) |*w| w.deinit(allocator);
            allocator.free(wins);
        }
        allocator.free(all_suite_windows);
    }

    var suite_stats = try allocator.alloc(SuiteCoverageStats, specs.len);
    var ss_init: usize = 0;
    errdefer {
        for (suite_stats[0..ss_init]) |*ss| ss.deinit(allocator);
        allocator.free(suite_stats);
    }

    var emitted_specs: std.ArrayList(phase5_corpus.Phase5SuiteSpec) = .empty;
    defer emitted_specs.deinit(allocator);

    for (specs, 0..) |sp, i| {
        const built = try buildConfirmationSuiteWindows(allocator, &builder, sp, sep_tok_id, cfg.include_assistant_eos, &prior_shingles);
        all_suite_windows[i] = built.windows;
        sw_init += 1;
        suite_stats[i] = built.stats;
        ss_init += 1;
        if (built.windows.len > 0) {
            try emitted_specs.append(allocator, .{
                .name = sp.name,
                .windows = built.windows,
            });
        }
    }

    if (emitted_specs.items.len == 0) return error.NoValidConfirmationSuites;

    const zero_overlap = auditZeroPriorOverlap(
        prior,
        &prior_shingles,
        &builder,
        all_suite_windows,
        cfg.shingle_overlap_threshold,
    );
    if (zero_overlap.shared_doc_ids > 0 or
        zero_overlap.shared_group_keys > 0 or
        zero_overlap.shared_norm_hashes > 0 or
        zero_overlap.shingle_overlap_violations > 0)
    {
        return error.PriorLeakDetected;
    }

    // Compute deterministic per-domain raw_sha256 over accepted documents
    var dom_hashers: [DomainKind.ALL.len]std.crypto.hash.sha2.Sha256 = undefined;
    for (0..DomainKind.ALL.len) |di| dom_hashers[di] = std.crypto.hash.sha2.Sha256.init(.{});
    for (builder.docs.items) |doc| {
        dom_hashers[doc.domain.idx()].update(doc.doc_id);
        dom_hashers[doc.domain.idx()].update(":");
        dom_hashers[doc.domain.idx()].update(&doc.text_sha256);
        dom_hashers[doc.domain.idx()].update("\n");
    }
    var dom_raw_shas: [DomainKind.ALL.len][64]u8 = undefined;
    for (0..DomainKind.ALL.len) |di| {
        var dig: [32]u8 = undefined;
        dom_hashers[di].final(&dig);
        dom_raw_shas[di] = phase4_corpus.digestToHex(dig);
    }

    // Populate source provenance token counts & raw hashes
    var sources_buf = try allocator.alloc(phase5_corpus.SourceProvenance, if (base_sources.len > 0) base_sources.len else DomainKind.ALL.len);
    defer allocator.free(sources_buf);
    if (base_sources.len > 0) {
        for (base_sources, 0..) |src, i| {
            sources_buf[i] = src;
            sources_buf[i].raw_sha256 = dom_raw_shas[src.domain.idx()];
            sources_buf[i].cal_tokens = dom_cal_toks[src.domain.idx()];
            sources_buf[i].dev_tokens = dom_dev_toks[src.domain.idx()];
            sources_buf[i].confirm_tokens = dom_conf_toks[src.domain.idx()];
        }
    } else {
        for (DomainKind.ALL, 0..) |dom, i| {
            sources_buf[i] = .{
                .domain = dom,
                .repo = "local-cached-acquisition",
                .config = @tagName(dom),
                .revision = "local",
                .license = "permissive",
                .raw_sha256 = dom_raw_shas[dom.idx()],
                .target_share = dom.targetShare(),
                .cal_tokens = dom_cal_toks[dom.idx()],
                .dev_tokens = dom_dev_toks[dom.idx()],
                .confirm_tokens = dom_conf_toks[dom.idx()],
            };
        }
    }

    const written = try builder.writeManifests(
        io,
        cfg.out_dir,
        assets,
        &.{},
        emitted_specs.items,
        sources_buf,
    );

    const conf_man_path = try std.fmt.allocPrint(allocator, "{s}/confirm_manifest.json", .{cfg.out_dir});
    errdefer allocator.free(conf_man_path);
    const src_man_path = try std.fmt.allocPrint(allocator, "{s}/sources.json", .{cfg.out_dir});
    errdefer allocator.free(src_man_path);
    const corp_man_path = try std.fmt.allocPrint(allocator, "{s}/phase5_corpus_manifest.json", .{cfg.out_dir});
    errdefer allocator.free(corp_man_path);

    var summary = BuildConfirmSummary{
        .allocator = allocator,
        .prior_excluded_loaded = prior.prior_doc_count,
        .candidates_seen = candidates.len,
        .accepted_total = builder.docs.items.len,
        .accepted_by_partition = accepted_by_part,
        .accepted_confirm_by_domain = accepted_conf_by_dom,
        .rejected_prior_doc_id = rej_prior_doc,
        .rejected_prior_group = rej_prior_grp,
        .rejected_prior_norm_hash = rej_prior_norm,
        .rejected_exact_dup = rej_exact,
        .rejected_url_dup = rej_url,
        .rejected_minhash_dup = rej_minhash,
        .rejected_shingle_dup = rej_shingle,
        .total_tokens_stored = builder.tokens.items.len,
        .assets = assets,
        .tokens_bin_sha256 = written.tokens_bin_sha256,
        .role_masks_bin_sha256 = written.role_masks_bin_sha256,
        .confirm_manifest_sha256 = written.confirm_manifest_sha256.?,
        .sources_manifest_sha256 = written.sources_manifest_sha256.?,
        .corpus_manifest_sha256 = @splat('0'),
        .confirm_manifest_path = conf_man_path,
        .corpus_manifest_path = corp_man_path,
        .sources_manifest_path = src_man_path,
        .suite_stats = suite_stats,
        .zero_overlap = zero_overlap,
    };

    summary.corpus_manifest_sha256 = try writeCorpusSummaryManifest(
        allocator,
        io,
        corp_man_path,
        cfg,
        assets,
        written.tokens_bin_sha256,
        written.role_masks_bin_sha256,
        written.confirm_manifest_sha256.?,
        written.sources_manifest_sha256.?,
        &summary,
        sources_buf,
    );

    if (cfg.seal_readonly) {
        const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokens.bin", .{cfg.out_dir});
        defer allocator.free(tok_path);
        const rm_path = try std.fmt.allocPrint(allocator, "{s}/role_masks.bin", .{cfg.out_dir});
        defer allocator.free(rm_path);
        sealFileReadOnly(io, tok_path);
        sealFileReadOnly(io, rm_path);
        sealFileReadOnly(io, conf_man_path);
        sealFileReadOnly(io, src_man_path);
        sealFileReadOnly(io, corp_man_path);
    }

    return summary;
}

/// Loads unseen candidate documents across all 6 local cached domains under `p4_base_dir/acquisition`
/// (zero network, zero credentials) and runs `buildConfirmationCorpusFromDocs`.
pub fn buildFreshConfirmationCorpus(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: BuildConfirmConfig,
) !BuildConfirmSummary {
    const assets = try phase5_corpus.hashQwen38TokenizerAssets(allocator, io, cfg.hf_dir);

    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.hf_dir});
    defer allocator.free(tok_path);
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited);
    defer allocator.free(tok_bytes);
    var bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes);
    defer bpe.deinit();

    var tmpl_opt: ?serve.template.ChatTemplate = null;
    defer if (tmpl_opt) |*t| t.deinit();
    if (cfg.verify_jinja_parity) {
        const tmpl_path = try std.fmt.allocPrint(allocator, "{s}/chat_template.jinja", .{cfg.hf_dir});
        defer allocator.free(tmpl_path);
        tmpl_opt = try serve.template.ChatTemplate.loadFromFile(allocator, Io.Dir.cwd(), io, tmpl_path);
    }

    var prior = PriorExclusionIndex.init(allocator);
    defer prior.deinit();
    const docs_jsonl = if (cfg.prior_docs_jsonl_path) |p|
        try allocator.dupe(u8, p)
    else
        try std.fmt.allocPrint(allocator, "{s}/manifests/documents.jsonl", .{cfg.p4_base_dir});
    defer allocator.free(docs_jsonl);
    _ = try prior.loadDocumentsJsonl(io, docs_jsonl);
    _ = try prior.loadPriorTokenSlices(io, cfg.p4_base_dir);

    // Also exclude Phase I-III prior HF JSON pages (`fineweb-edu-qwen38`, `wikitext2-full`) when present!
    const p4_parent = std.fs.path.dirname(cfg.p4_base_dir);
    if (cfg.p3_fw_dir) |d| {
        _ = try prior.loadPhase3JsonDir(io, &bpe, d);
    } else if (p4_parent) |par| {
        const auto_fw = try std.fmt.allocPrint(allocator, "{s}/fineweb-edu-qwen38", .{par});
        defer allocator.free(auto_fw);
        _ = try prior.loadPhase3JsonDir(io, &bpe, auto_fw);
    }
    if (cfg.p3_wt2_dir) |d| {
        _ = try prior.loadPhase3JsonDir(io, &bpe, d);
    } else if (p4_parent) |par| {
        const auto_wt = try std.fmt.allocPrint(allocator, "{s}/wikitext2-full", .{par});
        defer allocator.free(auto_wt);
        _ = try prior.loadPhase3JsonDir(io, &bpe, auto_wt);
    }

    var candidates: std.ArrayList(CandidateDocRecord) = .empty;
    defer {
        for (candidates.items) |*c| c.deinit(allocator);
        candidates.deinit(allocator);
    }
    var per_dom_loaded: [DomainKind.ALL.len]usize = @splat(0);

    // 1. OASST1 chat trees (streamed, unseen trees only, native Qwen3.8 v2 turns;
    //    always retain all long multi-turn trees >= 2500 chars across the full file!)
    {
        const oa_path = try std.fmt.allocPrint(allocator, "{s}/acquisition/oasst1/2023-04-12_oasst_ready.trees.jsonl", .{cfg.p4_base_dir});
        defer allocator.free(oa_path);
        if (Io.Dir.cwd().openFile(io, oa_path, .{ .mode = .read_only })) |file_val| {
            var file = file_val;
            defer file.close(io);
            const stat = try file.stat(io);
            const chunk_buf = try allocator.alloc(u8, 1024 * 1024);
            defer allocator.free(chunk_buf);
            var line_buf: std.ArrayList(u8) = .empty;
            defer line_buf.deinit(allocator);
            var file_off: u64 = 0;
            var scanned: usize = 0;
            var long_chat_kept: usize = 0;

            const ingestOasst = struct {
                fn run(
                    alloc: std.mem.Allocator,
                    pr: *const PriorExclusionIndex,
                    cands: *std.ArrayList(CandidateDocRecord),
                    dom_cnt: *usize,
                    long_cnt: *usize,
                    max_dom: usize,
                    raw_line: []const u8,
                ) !void {
                    const line = trimAsciiWs(raw_line);
                    if (line.len == 0) return;
                    // Fast reject tiny JSON lines once short cap is reached
                    if (dom_cnt.* >= max_dom and line.len < 2500) return;
                    var parsed = std.json.parseFromSlice(std.json.Value, alloc, line, .{}) catch return;
                    defer parsed.deinit();
                    if (parsed.value != .object) return;
                    const obj = parsed.value.object;
                    const tree_id = switch (obj.get("message_tree_id") orelse return) {
                        .string => |s| s,
                        else => return,
                    };
                    const doc_id = try std.fmt.allocPrint(alloc, "oasst1:{s}", .{tree_id});
                    errdefer alloc.free(doc_id);
                    if (pr.isExcluded(doc_id, tree_id, null)) {
                        alloc.free(doc_id);
                        return;
                    }
                    const prompt_v = obj.get("prompt") orelse {
                        alloc.free(doc_id);
                        return;
                    };
                    if (prompt_v != .object) {
                        alloc.free(doc_id);
                        return;
                    }
                    const turns = (try phase5_corpus.extractOasstChatTurns(alloc, prompt_v.object)) orelse {
                        alloc.free(doc_id);
                        return;
                    };
                    defer alloc.free(turns);

                    var total_turn_chars: usize = 0;
                    for (turns) |t| total_turn_chars += t.content.len;
                    const is_long_chat = total_turn_chars >= 2500;
                    if (dom_cnt.* >= max_dom and !(is_long_chat and long_cnt.* < 1024)) {
                        alloc.free(doc_id);
                        return;
                    }

                    // Deep-copy turn strings so they outlive `parsed`
                    const owned_turns = try alloc.alloc(phase5_corpus.ChatTurn, turns.len);
                    errdefer alloc.free(owned_turns);
                    const owned_strs = try alloc.alloc([]u8, turns.len);
                    var s_init: usize = 0;
                    errdefer {
                        for (owned_strs[0..s_init]) |s| alloc.free(s);
                        alloc.free(owned_strs);
                    }
                    for (turns, 0..) |t, ti| {
                        owned_strs[ti] = try alloc.dupe(u8, t.content);
                        s_init += 1;
                        owned_turns[ti] = .{ .role = t.role, .content = owned_strs[ti], .reasoning_content = null };
                    }

                    try cands.append(alloc, .{
                        .doc_id = doc_id,
                        .group_kind = .conversation_tree_id,
                        .raw_group_key = try alloc.dupe(u8, tree_id),
                        .source_label = try alloc.dupe(u8, "OpenAssistant/oasst1"),
                        .source_revision = try alloc.dupe(u8, REV_OASST1),
                        .license = try alloc.dupe(u8, "apache-2.0"),
                        .domain = .chat,
                        .raw_text = try alloc.alloc(u8, 0),
                        .chat_turns = owned_turns,
                        .chat_turn_strings = owned_strs,
                    });
                    dom_cnt.* += 1;
                    if (is_long_chat) long_cnt.* += 1;
                }
            }.run;

            outer_oa: while (file_off < stat.size) {
                const n = try file.readPositional(io, &.{chunk_buf}, file_off);
                if (n == 0) break;
                file_off += n;
                var start: usize = 0;
                const slice = chunk_buf[0..n];
                while (std.mem.indexOfScalarPos(u8, slice, start, '\n')) |nl| {
                    try line_buf.appendSlice(allocator, slice[start..nl]);
                    scanned += 1;
                    try ingestOasst(allocator, &prior, &candidates, &per_dom_loaded[DomainKind.chat.idx()], &long_chat_kept, cfg.max_docs_per_domain, line_buf.items);
                    line_buf.clearRetainingCapacity();
                    start = nl + 1;
                    if (cfg.max_oasst_trees > 0 and scanned >= cfg.max_oasst_trees) {
                        break :outer_oa;
                    }
                }
                if (start < slice.len) try line_buf.appendSlice(allocator, slice[start..]);
            }
            if (line_buf.items.len > 0 and (cfg.max_oasst_trees == 0 or scanned < cfg.max_oasst_trees)) {
                try ingestOasst(allocator, &prior, &candidates, &per_dom_loaded[DomainKind.chat.idx()], &long_chat_kept, cfg.max_docs_per_domain, line_buf.items);
            }
        } else |_| {}
    }

    // 2. Dolma v1.6 sample `.json.gz` shards (streaming; yields fresh dolma_prose + stack-dedup code + long Gutenberg books!)
    {
        const acq_dir = try std.fmt.allocPrint(allocator, "{s}/acquisition", .{cfg.p4_base_dir});
        defer allocator.free(acq_dir);
        const gz_files = try collectSortedJsonFiles(allocator, io, acq_dir, ".json.gz");
        defer {
            for (gz_files) |f| allocator.free(f);
            allocator.free(gz_files);
        }

        const DolmaLoadCtx = struct {
            alloc: std.mem.Allocator,
            pr: *const PriorExclusionIndex,
            cands: *std.ArrayList(CandidateDocRecord),
            per_dom: *[DomainKind.ALL.len]usize,
            max_per_dom: usize,
            kept_4k: [DomainKind.ALL.len]usize = @splat(0),
            kept_16k: [DomainKind.ALL.len]usize = @splat(0),
            kept_32k: [DomainKind.ALL.len]usize = @splat(0),
            kept_128k: [DomainKind.ALL.len]usize = @splat(0),
        };

        var dctx = DolmaLoadCtx{
            .alloc = allocator,
            .pr = &prior,
            .cands = &candidates,
            .per_dom = &per_dom_loaded,
            .max_per_dom = cfg.max_docs_per_domain,
        };

        const onDolmaLine = struct {
            fn handle(c: *DolmaLoadCtx, line: []const u8) anyerror!bool {
                var parsed = std.json.parseFromSlice(std.json.Value, c.alloc, line, .{}) catch return true;
                defer parsed.deinit();
                if (parsed.value != .object) return true;
                const obj = parsed.value.object;
                const src = switch (obj.get("source") orelse return true) {
                    .string => |s| s,
                    else => return true,
                };
                const dom = mapDolmaSourceToDomain(src) orelse return true;
                const raw_id = switch (obj.get("id") orelse return true) {
                    .string => |s| s,
                    else => return true,
                };
                const text = switch (obj.get("text") orelse return true) {
                    .string => |s| s,
                    else => return true,
                };
                if (text.len < 200 or containsSecretOrLeak(text) or !std.unicode.utf8ValidateSlice(text)) return true;

                // Tiered per-domain long-doc reservoirs so 16K/32K/128K contiguous docs are never starved!
                const di = dom.idx();
                const keep_tier = if (text.len >= 380_000 and c.kept_128k[di] < 128)
                    true
                else if (text.len >= 100_000 and c.kept_32k[di] < 128)
                    true
                else if (text.len >= 50_000 and c.kept_16k[di] < 128)
                    true
                else if (text.len >= 14_000 and c.kept_4k[di] < 128)
                    true
                else
                    false;
                if (c.per_dom[di] >= c.max_per_dom and !keep_tier) {
                    return true;
                }

                const doc_id = try std.fmt.allocPrint(c.alloc, "dolma:{s}:{s}", .{ src, raw_id });
                errdefer c.alloc.free(doc_id);
                if (c.pr.isExcluded(doc_id, raw_id, text)) {
                    c.alloc.free(doc_id);
                    return true;
                }

                // Clip at 700K chars (~150K-180K tokens) on a valid UTF-8 boundary so 128K contiguous docs fit cleanly
                const clipped = utf8ClipPrefix(text, 700_000);
                const gkind: GroupKeyKind = if (dom == .code) .repo_name else .document_id;
                try c.cands.append(c.alloc, .{
                    .doc_id = doc_id,
                    .group_kind = gkind,
                    .raw_group_key = try c.alloc.dupe(u8, raw_id),
                    .source_label = try std.fmt.allocPrint(c.alloc, "allenai/dolma/{s}", .{src}),
                    .source_revision = try c.alloc.dupe(u8, REV_DOLMA),
                    .license = try c.alloc.dupe(u8, "odc-by"),
                    .domain = dom,
                    .raw_text = try c.alloc.dupe(u8, clipped),
                });
                c.per_dom[di] += 1;
                if (text.len >= 380_000) {
                    c.kept_128k[di] += 1;
                } else if (text.len >= 100_000) {
                    c.kept_32k[di] += 1;
                } else if (text.len >= 50_000) {
                    c.kept_16k[di] += 1;
                } else if (text.len >= 14_000) {
                    c.kept_4k[di] += 1;
                }
                return true;
            }
        }.handle;

        for (gz_files) |fnm| {
            if (!std.mem.startsWith(u8, fnm, "dolma_")) continue;
            const full_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ acq_dir, fnm });
            defer allocator.free(full_path);
            _ = streamGzipJsonl(allocator, io, full_path, cfg.max_lines_per_dolma_gz, &dctx, onDolmaLine) catch continue;
        }
    }

    // 3. Fresh Phase V (`cfg.p5_acq_dir`) + remaining unseen Phase IV JSON pages for fineweb_edu, finemath, fineweb2
    const JsonSourceSpec = struct { subdir: []const u8, dom: DomainKind, prefix: []const u8, label: []const u8, rev: []const u8 };
    const json_specs = [_]JsonSourceSpec{
        .{ .subdir = "fineweb_edu_fresh", .dom = .fineweb_edu, .prefix = "fw", .label = "HuggingFaceFW/fineweb-edu", .rev = REV_FINEWEB_EDU },
        .{ .subdir = "finemath_4plus", .dom = .math, .prefix = "fm4p", .label = "HuggingFaceTB/finemath", .rev = REV_FINEMATH },
        .{ .subdir = "fineweb2", .dom = .multilingual, .prefix = "fw2", .label = "HuggingFaceFW/fineweb-2", .rev = REV_FINEWEB2 },
    };
    const p4_acq_root = try std.fmt.allocPrint(allocator, "{s}/acquisition", .{cfg.p4_base_dir});
    defer allocator.free(p4_acq_root);
    const acq_roots = [_]?[]const u8{ cfg.p5_acq_dir, p4_acq_root };
    var json_long_kept: [DomainKind.ALL.len]usize = @splat(0);

    for (json_specs) |js| {
        for (acq_roots) |root_opt| {
            const root_dir = root_opt orelse continue;
            const sdir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root_dir, js.subdir });
            defer allocator.free(sdir);
            const files = try collectSortedJsonFiles(allocator, io, sdir, ".json");
            defer {
                for (files) |f| allocator.free(f);
                allocator.free(files);
            }
            var dir_opt = Io.Dir.cwd().openDir(io, sdir, .{}) catch null;
            defer if (dir_opt) |*d| d.close(io);
            if (dir_opt) |*dir| {
                for (files) |fnm| {
                    const bytes = dir.readFileAlloc(io, fnm, allocator, .unlimited) catch continue;
                    defer allocator.free(bytes);
                    var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch continue;
                    defer parsed.deinit();
                    const rows_v = parsed.value.object.get("rows") orelse continue;
                    if (rows_v != .array) continue;
                    for (rows_v.array.items, 0..) |item, ri| {
                        const row = (item.object.get("row") orelse continue).object;
                        const text = switch (row.get("text") orelse continue) {
                            .string => |s| s,
                            else => continue,
                        };
                        if (text.len < 200 or containsSecretOrLeak(text) or !std.unicode.utf8ValidateSlice(text)) continue;
                        const is_long = text.len >= 14_000;
                        if (per_dom_loaded[js.dom.idx()] >= cfg.max_docs_per_domain and !(is_long and json_long_kept[js.dom.idx()] < 512)) {
                            continue;
                        }
                        const url_opt: ?[]const u8 = if (row.get("url")) |uv| switch (uv) {
                            .string => |s| s,
                            else => null,
                        } else null;
                        const doc_id = if (js.dom == .multilingual) blk_id: {
                            const lang_s: []const u8 = if (row.get("language")) |lv| switch (lv) {
                                .string => |s| s,
                                else => "multi",
                            } else "multi";
                            break :blk_id try std.fmt.allocPrint(allocator, "fw2:{s}:{s}:{d}", .{ lang_s, fnm, ri });
                        } else try std.fmt.allocPrint(allocator, "{s}:{s}:{d}", .{ js.prefix, fnm, ri });
                        errdefer allocator.free(doc_id);
                        const grp = url_opt orelse doc_id;
                        if (prior.isExcluded(doc_id, grp, text)) {
                            allocator.free(doc_id);
                            continue;
                        }
                        const clipped = utf8ClipPrefix(text, 700_000);
                        try candidates.append(allocator, .{
                            .doc_id = doc_id,
                            .group_kind = if (url_opt != null) .canonical_url else .document_id,
                            .raw_group_key = try allocator.dupe(u8, grp),
                            .source_label = try allocator.dupe(u8, js.label),
                            .source_revision = try allocator.dupe(u8, js.rev),
                            .license = try allocator.dupe(u8, "odc-by"),
                            .domain = js.dom,
                            .raw_text = try allocator.dupe(u8, clipped),
                            .canonical_url_opt = if (url_opt) |u| try allocator.dupe(u8, u) else null,
                        });
                        per_dom_loaded[js.dom.idx()] += 1;
                        if (is_long) json_long_kept[js.dom.idx()] += 1;
                    }
                }
            }
        }
    }

    const base_sources = [_]phase5_corpus.SourceProvenance{
        .{ .domain = .fineweb_edu, .repo = "HuggingFaceFW/fineweb-edu", .config = "sample-10BT", .revision = REV_FINEWEB_EDU, .license = "odc-by", .raw_sha256 = @splat('0'), .target_share = 0.30 },
        .{ .domain = .dolma_prose, .repo = "allenai/dolma", .config = "v1_6-sample(gutenberg,s2,wiki,c4,cc)", .revision = REV_DOLMA, .license = "odc-by", .raw_sha256 = @splat('0'), .target_share = 0.25 },
        .{ .domain = .code, .repo = "allenai/dolma", .config = "v1_6-sample(stack-dedup)", .revision = REV_DOLMA, .license = "odc-by", .raw_sha256 = @splat('0'), .target_share = 0.20 },
        .{ .domain = .math, .repo = "HuggingFaceTB/finemath", .config = "finemath-4plus", .revision = REV_FINEMATH, .license = "odc-by", .raw_sha256 = @splat('0'), .target_share = 0.10 },
        .{ .domain = .chat, .repo = "OpenAssistant/oasst1", .config = "ready_trees_qwen38_v2", .revision = REV_OASST1, .license = "apache-2.0", .raw_sha256 = @splat('0'), .target_share = 0.10 },
        .{ .domain = .multilingual, .repo = "HuggingFaceFW/fineweb-2", .config = "deu_Latn,fra_Latn,spa_Latn,cmn_Hani,dan_Latn", .revision = REV_FINEWEB2, .license = "odc-by", .raw_sha256 = @splat('0'), .target_share = 0.05 },
    };

    return buildConfirmationCorpusFromDocs(
        allocator,
        io,
        cfg,
        &prior,
        candidates.items,
        &bpe,
        if (tmpl_opt) |*t| t else null,
        assets,
        &base_sources,
    );
}

// ============================================================================
// 5. Canonical Promotion Lock File Generator (Never Executes Confirmation Eval)
// ============================================================================

pub const PromotionLockBuildConfig = struct {
    /// Path to Schema v3 `confirm_manifest.json`
    confirm_manifest_path: []const u8,
    /// Path to `sources.json` (or `phase5_corpus_manifest.json`)
    sources_manifest_path: []const u8,
    /// Output path for `phase5_promotion_lock.json`
    out_lock_path: []const u8,
    /// Optional subset of suite names to bind (empty = bind ALL suites present in `confirm_manifest.json`)
    suite_names: []const []const u8 = &.{},
    /// Build provenance
    build_git_sha: []const u8,
    build_flags: []const u8,
    binary_sha256: [64]u8,
    /// Either provide on-disk RFRT paths OR explicit precomputed `RfrtIdentity` structs (for CPU tests)
    native_rfrt_path: ?[]const u8 = null,
    candidate_rfrt_path: ?[]const u8 = null,
    native_rfrt_identity: ?phase5_lock.RfrtIdentity = null,
    candidate_rfrt_identity: ?phase5_lock.RfrtIdentity = null,
    /// Expected Qwen3.8 tokenizer/template asset hashes
    assets: phase5_corpus.ChatAssetHashes,
    /// Predeclared dev selection criterion
    dev_selection_criterion: []const u8,
    /// Operating point lock (`load_drafter` MUST be false)
    op: phase5_lock.OperatingPointLock,
    expected_run_id: []const u8,
    expected_ledger_path: []const u8,
};

pub const GeneratedPromotionLock = struct {
    canonical_sha256: [64]u8,
    confirm_manifest_sha256: [64]u8,
    source_manifest_sha256: [64]u8,
    tokens_bin_sha256: [64]u8,
    role_masks_bin_sha256: [64]u8,
    suite_count: usize,
};

/// Reads an immutable Schema v3 `confirm_manifest.json`, validates every window's token and
/// role-mask hashes against `tokens.bin` + `role_masks.bin`, computes exact combined suite hashes,
/// binds full + manifest RFRT SHA-256s + build + tokenizer/template + OP + run_id + ledger path,
/// and atomically emits a canonical `phase5_promotion_lock.json`.
/// Strictly NEVER executes confirmation evaluation!
pub fn generatePromotionLockFile(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: PromotionLockBuildConfig,
) !GeneratedPromotionLock {
    if (cfg.op.load_drafter) return error.DrafterMustBeDisabled;
    try phase5_lock.validatePhase5LedgerPath(cfg.expected_ledger_path);

    const native_id: phase5_lock.RfrtIdentity = if (cfg.native_rfrt_identity) |nid|
        nid
    else if (cfg.native_rfrt_path) |np|
        try phase5_lock.computeRfrtIdentity(allocator, io, np)
    else
        return error.InvalidConfirmManifest;

    const cand_id: phase5_lock.RfrtIdentity = if (cfg.candidate_rfrt_identity) |cid|
        cid
    else if (cfg.candidate_rfrt_path) |cp|
        try phase5_lock.computeRfrtIdentity(allocator, io, cp)
    else
        return error.InvalidConfirmManifest;

    const source_manifest_sha = try phase3_eval.hashFileHex(allocator, io, cfg.sources_manifest_path);

    const m_bytes = try Io.Dir.cwd().readFileAlloc(io, cfg.confirm_manifest_path, allocator, .unlimited);
    defer allocator.free(m_bytes);
    const confirm_manifest_sha = phase3_eval.hashBytesHex(m_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, m_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfirmManifest;
    const root = parsed.value.object;

    const ver_v = root.get("schema_version") orelse return error.InvalidConfirmManifest;
    if (ver_v != .integer or ver_v.integer != phase5_corpus.PHASE5_SCHEMA_VERSION) return error.InvalidConfirmManifest;

    const part_s = (root.get("partition") orelse return error.InvalidConfirmManifest).string;
    if (!std.mem.eql(u8, part_s, "confirmation")) return error.InvalidConfirmManifest;

    const m_tok = (root.get("tokenizer_sha256") orelse return error.InvalidConfirmManifest).string;
    const m_cfg = (root.get("tokenizer_config_sha256") orelse return error.InvalidConfirmManifest).string;
    const m_tmpl = (root.get("chat_template_sha256") orelse return error.InvalidConfirmManifest).string;
    const m_fmt = (root.get("chat_format_version") orelse return error.InvalidConfirmManifest).string;
    if (!std.mem.eql(u8, m_tok, &cfg.assets.tokenizer_sha256)) return error.TokenizerHashMismatch;
    if (!std.mem.eql(u8, m_cfg, &cfg.assets.tokenizer_config_sha256)) return error.TokenizerConfigHashMismatch;
    if (!std.mem.eql(u8, m_tmpl, &cfg.assets.chat_template_sha256)) return error.ChatTemplateHashMismatch;

    const bin_path = (root.get("tokens_bin_path") orelse return error.InvalidConfirmManifest).string;
    const exp_bin_sha = (root.get("tokens_bin_sha256") orelse return error.InvalidConfirmManifest).string;
    const bin_bytes = try Io.Dir.cwd().readFileAlloc(io, bin_path, allocator, .unlimited);
    defer allocator.free(bin_bytes);
    const actual_bin_sha = phase3_eval.hashBytesHex(bin_bytes);
    if (!std.mem.eql(u8, exp_bin_sha, &actual_bin_sha)) return error.TokenBufferHashMismatch;
    if (bin_bytes.len % 4 != 0) return error.InvalidConfirmManifest;

    const rm_path = (root.get("role_masks_bin_path") orelse return error.InvalidConfirmManifest).string;
    const exp_rm_sha = (root.get("role_masks_bin_sha256") orelse return error.InvalidConfirmManifest).string;
    const rm_bytes = try Io.Dir.cwd().readFileAlloc(io, rm_path, allocator, .unlimited);
    defer allocator.free(rm_bytes);
    const actual_rm_sha = phase3_eval.hashBytesHex(rm_bytes);
    if (!std.mem.eql(u8, exp_rm_sha, &actual_rm_sha)) return error.RoleMasksBufferHashMismatch;

    const n_tot_toks = bin_bytes.len / 4;
    const suites_obj = (root.get("suites") orelse return error.InvalidConfirmManifest).object;

    // Collect suite names to bind
    var names_to_bind: std.ArrayList([]const u8) = .empty;
    defer names_to_bind.deinit(allocator);
    if (cfg.suite_names.len > 0) {
        for (cfg.suite_names) |sn| {
            if (!suites_obj.contains(sn)) return error.SuiteNotFoundInManifest;
            try names_to_bind.append(allocator, sn);
        }
    } else {
        var it = suites_obj.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* == .array and e.value_ptr.array.items.len > 0) {
                try names_to_bind.append(allocator, e.key_ptr.*);
            }
        }
    }
    if (names_to_bind.items.len == 0) return error.NoValidConfirmationSuites;

    var lock_entries = try allocator.alloc(phase5_lock.SuiteLockEntry, names_to_bind.items.len);
    defer allocator.free(lock_entries);

    for (names_to_bind.items, 0..) |sn, si| {
        const arr = (suites_obj.get(sn) orelse return error.SuiteNotFoundInManifest).array;
        if (arr.items.len == 0) return error.NoValidConfirmationSuites;

        var win_hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var prm_hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var tgt_hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var rmk_hasher = std.crypto.hash.sha2.Sha256.init(.{});

        var first_prompt_len: usize = 0;
        var first_cont_len: usize = 0;

        for (arr.items, 0..) |item, wi| {
            const obj = item.object;
            const tok_off: usize = @intCast((obj.get("token_offset") orelse return error.InvalidConfirmManifest).integer);
            const tok_len: usize = @intCast((obj.get("token_len") orelse return error.InvalidConfirmManifest).integer);
            const role_off: usize = @intCast((obj.get("role_offset") orelse return error.InvalidConfirmManifest).integer);
            const prompt_len: usize = @intCast((obj.get("prompt_len") orelse return error.InvalidConfirmManifest).integer);
            const cont_len: usize = @intCast((obj.get("cont_len") orelse return error.InvalidConfirmManifest).integer);
            if (tok_off + tok_len > n_tot_toks or role_off + tok_len > rm_bytes.len or prompt_len + cont_len != tok_len) {
                return error.InvalidConfirmManifest;
            }
            if (wi == 0) {
                first_prompt_len = prompt_len;
                first_cont_len = cont_len;
            }

            const toks = try allocator.alloc(u32, tok_len);
            defer allocator.free(toks);
            for (0..tok_len) |ti| {
                const bo = (tok_off + ti) * 4;
                toks[ti] = std.mem.readInt(u32, bin_bytes[bo..][0..4], .little);
            }
            const roles = try allocator.alloc(ChatTokenRole, tok_len);
            defer allocator.free(roles);
            for (0..tok_len) |ti| {
                roles[ti] = ChatTokenRole.fromByte(rm_bytes[role_off + ti]) orelse return error.InvalidConfirmManifest;
            }

            const p_sha = phase2_eval.hashTokenSliceHex(toks[0..prompt_len]);
            const t_sha = phase2_eval.hashTokenSliceHex(toks[prompt_len..tok_len]);
            const w_sha = phase2_eval.hashTokenSliceHex(toks);
            const r_sha = phase5_corpus.hashRoleSliceHex(roles);

            if (!std.mem.eql(u8, (obj.get("prompt_sha256") orelse return error.InvalidConfirmManifest).string, &p_sha)) return error.InvalidConfirmManifest;
            if (!std.mem.eql(u8, (obj.get("target_sha256") orelse return error.InvalidConfirmManifest).string, &t_sha)) return error.InvalidConfirmManifest;
            if (!std.mem.eql(u8, (obj.get("window_sha256") orelse return error.InvalidConfirmManifest).string, &w_sha)) return error.InvalidConfirmManifest;
            if (!std.mem.eql(u8, (obj.get("role_mask_sha256") orelse return error.InvalidConfirmManifest).string, &r_sha)) return error.InvalidConfirmManifest;

            win_hasher.update(&w_sha);
            prm_hasher.update(&p_sha);
            tgt_hasher.update(&t_sha);
            rmk_hasher.update(&r_sha);
        }

        var wd: [32]u8 = undefined;
        var pd: [32]u8 = undefined;
        var td: [32]u8 = undefined;
        var rd: [32]u8 = undefined;
        win_hasher.final(&wd);
        prm_hasher.final(&pd);
        tgt_hasher.final(&td);
        rmk_hasher.final(&rd);

        lock_entries[si] = .{
            .suite_name = sn,
            .window_count = arr.items.len,
            .prompt_len = first_prompt_len,
            .cont_len = first_cont_len,
            .role_mask_sha256 = phase4_corpus.digestToHex(rd),
            .combined_window_sha256 = phase4_corpus.digestToHex(wd),
            .combined_prompt_sha256 = phase4_corpus.digestToHex(pd),
            .combined_target_sha256 = phase4_corpus.digestToHex(td),
            .require_full_suite = true,
        };
    }

    const spec = phase5_lock.PromotionLockSpec{
        .build_git_sha = cfg.build_git_sha,
        .build_flags = cfg.build_flags,
        .binary_sha256 = cfg.binary_sha256,
        .native_rfrt_full_sha256 = native_id.full_sha256,
        .native_rfrt_manifest_sha256 = native_id.manifest_sha256,
        .candidate_rfrt_full_sha256 = cand_id.full_sha256,
        .candidate_rfrt_manifest_sha256 = cand_id.manifest_sha256,
        .tokenizer_sha256 = cfg.assets.tokenizer_sha256,
        .tokenizer_config_sha256 = cfg.assets.tokenizer_config_sha256,
        .chat_template_sha256 = cfg.assets.chat_template_sha256,
        .chat_format_version = m_fmt,
        .dev_selection_criterion = cfg.dev_selection_criterion,
        .source_manifest_sha256 = source_manifest_sha,
        .confirm_manifest_sha256 = confirm_manifest_sha,
        .tokens_bin_sha256 = actual_bin_sha,
        .role_masks_bin_sha256 = actual_rm_sha,
        .required_suites = lock_entries,
        .op = cfg.op,
        .expected_run_id = cfg.expected_run_id,
        .expected_ledger_path = cfg.expected_ledger_path,
    };

    const canon_sha = try phase5_lock.writePromotionLockFile(allocator, io, cfg.out_lock_path, &spec);

    return .{
        .canonical_sha256 = canon_sha,
        .confirm_manifest_sha256 = confirm_manifest_sha,
        .source_manifest_sha256 = source_manifest_sha,
        .tokens_bin_sha256 = actual_bin_sha,
        .role_masks_bin_sha256 = actual_rm_sha,
        .suite_count = lock_entries.len,
    };
}

// ============================================================================
// 6. CLI Entrypoint (`--phase5-mode build_confirm_corpus`)
// ============================================================================

pub fn runBuildConfirmCorpusCli(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: BuildConfirmConfig,
    out: *Io.Writer,
) !void {
    const eff_p5_acq: ?[]const u8 = cfg.p5_acq_dir orelse if (cfg.acquire_fresh) DEFAULT_P5_ACQ_DIR else null;
    try out.print(
        "\n=== REFRACT Phase V P5-G7 Fresh Sealed Confirmation Corpus Builder ===\n  hf_dir={s}\n  p4_base_dir={s}\n  p5_acq_dir={s}\n  out_dir={s}\n  split_seed={s}\n  acquire_fresh={}\n  inventory_only={}\n",
        .{ cfg.hf_dir, cfg.p4_base_dir, eff_p5_acq orelse "(none)", cfg.out_dir, cfg.split_seed, cfg.acquire_fresh, cfg.inventory_only },
    );
    try out.flush();

    if (cfg.acquire_fresh) {
        _ = try acquirePhase5FreshSources(allocator, io, eff_p5_acq.?, out);
    }

    if (cfg.inventory_only) {
        const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.hf_dir});
        defer allocator.free(tok_path);
        var bpe_opt: ?model.BpeTokenizer = null;
        defer if (bpe_opt) |*b| b.deinit();
        if (Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited)) |tb| {
            defer allocator.free(tb);
            bpe_opt = model.BpeTokenizer.initFromJsonBytes(allocator, tb) catch null;
        } else |_| {}

        const inv = try inventoryLocalUnusedAcquisition(allocator, io, cfg.p4_base_dir, .{
            .bpe = if (bpe_opt) |*b| b else null,
            .p5_acq_dir = eff_p5_acq,
            .scan_dolma_gz = true,
            .max_lines_per_dolma_gz = cfg.max_lines_per_dolma_gz,
            .max_oasst_trees = cfg.max_oasst_trees,
        });
        try inv.printTable(out);
        try out.flush();
        return;
    }

    var eff_cfg = cfg;
    eff_cfg.p5_acq_dir = eff_p5_acq;
    var summary = try buildFreshConfirmationCorpus(allocator, io, eff_cfg);
    defer summary.deinit();

    try out.print(
        "  prior_p1_p4_loaded={d} | candidates={d} | accepted={d} (cal={d}, dev={d}, confirm={d})\n",
        .{
            summary.prior_excluded_loaded,
            summary.candidates_seen,
            summary.accepted_total,
            summary.accepted_by_partition[0],
            summary.accepted_by_partition[1],
            summary.accepted_by_partition[2],
        },
    );
    try out.print(
        "  rejected: prior_id={d} prior_grp={d} prior_norm={d} exact={d} url={d} minhash={d} shingle13={d}\n",
        .{
            summary.rejected_prior_doc_id,
            summary.rejected_prior_group,
            summary.rejected_prior_norm_hash,
            summary.rejected_exact_dup,
            summary.rejected_url_dup,
            summary.rejected_minhash_dup,
            summary.rejected_shingle_dup,
        },
    );
    try out.print(
        "  zero_overlap_audit: windows={d} prior_docs={d} prior_shingles={d} | shared_ids={d} shared_grps={d} shared_norm={d} exact_sh13_wins={d} exact_sh13_hits={d} sh_thresh_viol={d}\n",
        .{
            summary.zero_overlap.windows_checked,
            summary.zero_overlap.prior_docs_checked,
            summary.zero_overlap.prior_shingles_indexed,
            summary.zero_overlap.shared_doc_ids,
            summary.zero_overlap.shared_group_keys,
            summary.zero_overlap.shared_norm_hashes,
            summary.zero_overlap.exact_shingle13_hit_windows,
            summary.zero_overlap.exact_shingle13_total_hits,
            summary.zero_overlap.shingle_overlap_violations,
        },
    );
    try out.print(
        "  tokens_bin_sha={s}\n  role_masks_sha={s}\n  confirm_manifest_sha={s}\n  sources_manifest_sha={s}\n  corpus_manifest_sha={s}\n",
        .{
            summary.tokens_bin_sha256,
            summary.role_masks_bin_sha256,
            summary.confirm_manifest_sha256,
            summary.sources_manifest_sha256,
            summary.corpus_manifest_sha256,
        },
    );
    for (summary.suite_stats) |ss| {
        try out.print(
            "  suite {s: <10} (p={d: >6}, h={d: >4}): actual={d: >2}/{d: >2} (contig={d: >2}, packed={d: >2}, doms={d}/6, meets_min={})\n",
            .{
                ss.suite_name,
                ss.prompt_len,
                ss.cont_len,
                ss.actual_windows,
                ss.target_windows,
                ss.contiguous_windows,
                ss.packed_windows,
                ss.domains_represented,
                ss.meets_minimum,
            },
        );
    }
    try out.flush();
}

pub const GeneratePromotionLockCliConfig = struct {
    hf_dir: []const u8 = "zig-out/hf-cache/Qwen3.8-27B",
    confirm_manifest_path: ?[]const u8 = null,
    sources_manifest_path: ?[]const u8 = null,
    out_lock_path: ?[]const u8 = null,
    required_suites_csv: ?[]const u8 = null,
    binary_path: ?[]const u8 = null,
    build_git_sha: []const u8 = "",
    build_flags: []const u8 = "",
    native_rfrt_path: ?[]const u8 = null,
    candidate_rfrt_path: ?[]const u8 = null,
    tokenizer_json_path: ?[]const u8 = null,
    chat_template_path: ?[]const u8 = null,
    dev_selection_criterion: []const u8 = "",
    op: phase5_lock.OperatingPointLock,
    expected_run_id: []const u8,
    expected_ledger_path: []const u8,
};

fn resolveLockTokenizerAssets(
    allocator: std.mem.Allocator,
    io: Io,
    hf_dir: []const u8,
    tokenizer_json_path: ?[]const u8,
    chat_template_path: ?[]const u8,
) !phase5_corpus.ChatAssetHashes {
    if (tokenizer_json_path == null and chat_template_path == null) {
        return phase5_corpus.hashQwen38TokenizerAssets(allocator, io, hf_dir);
    }
    const tok_path = if (tokenizer_json_path) |p|
        try allocator.dupe(u8, p)
    else
        try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{hf_dir});
    defer allocator.free(tok_path);

    const tmpl_path = if (chat_template_path) |p|
        try allocator.dupe(u8, p)
    else
        try std.fmt.allocPrint(allocator, "{s}/chat_template.jinja", .{hf_dir});
    defer allocator.free(tmpl_path);

    const primary_cfg = try std.fmt.allocPrint(allocator, "{s}/tokenizer_config.json", .{hf_dir});
    defer allocator.free(primary_cfg);
    const cfg_sha = phase3_eval.hashFileHex(allocator, io, primary_cfg) catch blk: {
        if (std.fs.path.dirname(tok_path)) |dir| {
            const alt_cfg = try std.fmt.allocPrint(allocator, "{s}/tokenizer_config.json", .{dir});
            defer allocator.free(alt_cfg);
            break :blk try phase3_eval.hashFileHex(allocator, io, alt_cfg);
        }
        return error.FileNotFound;
    };

    return .{
        .tokenizer_sha256 = try phase3_eval.hashFileHex(allocator, io, tok_path),
        .tokenizer_config_sha256 = cfg_sha,
        .chat_template_sha256 = try phase3_eval.hashFileHex(allocator, io, tmpl_path),
    };
}

/// CLI entrypoint for `--phase5-mode generate_promotion_lock`.
/// Strictly emits canonical `phase5_promotion_lock.json` and NEVER executes confirmation eval.
pub fn runGeneratePromotionLockCli(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: GeneratePromotionLockCliConfig,
    out: *Io.Writer,
) !GeneratedPromotionLock {
    const confirm_man = cfg.confirm_manifest_path orelse return error.InvalidConfirmManifest;
    const sources_man = cfg.sources_manifest_path orelse return error.SourceManifestHashMismatch;
    const lock_out = cfg.out_lock_path orelse return error.InvalidPromotionLock;
    const bin_path = cfg.binary_path orelse return error.BuildIdentityMismatch;
    const nat_path = cfg.native_rfrt_path orelse return error.NativeCheckpointFullShaMismatch;
    const cand_path = cfg.candidate_rfrt_path orelse return error.CandidateCheckpointFullShaMismatch;

    try phase5_lock.validatePhase5LedgerPath(cfg.expected_ledger_path);
    const bin_sha = try phase3_eval.hashFileHex(allocator, io, bin_path);
    const assets = try resolveLockTokenizerAssets(
        allocator,
        io,
        cfg.hf_dir,
        cfg.tokenizer_json_path,
        cfg.chat_template_path,
    );

    var suites_list: std.ArrayList([]const u8) = .empty;
    defer suites_list.deinit(allocator);
    if (cfg.required_suites_csv) |csv| {
        var it = std.mem.splitScalar(u8, csv, ',');
        while (it.next()) |tok| {
            const trimmed = std.mem.trim(u8, tok, " \t\r\n");
            if (trimmed.len > 0) try suites_list.append(allocator, trimmed);
        }
        if (suites_list.items.len == 0) return error.EmptySuiteBinding;
    }

    const gen = try generatePromotionLockFile(allocator, io, .{
        .confirm_manifest_path = confirm_man,
        .sources_manifest_path = sources_man,
        .out_lock_path = lock_out,
        .suite_names = suites_list.items,
        .build_git_sha = cfg.build_git_sha,
        .build_flags = cfg.build_flags,
        .binary_sha256 = bin_sha,
        .native_rfrt_path = nat_path,
        .candidate_rfrt_path = cand_path,
        .assets = assets,
        .dev_selection_criterion = cfg.dev_selection_criterion,
        .op = cfg.op,
        .expected_run_id = cfg.expected_run_id,
        .expected_ledger_path = cfg.expected_ledger_path,
    });

    try out.print(
        "\n=== REFRACT Phase V Canonical Promotion Lock Generated ===\n  out_lock_path={s}\n  canonical_sha256={s}\n  binary_sha256={s}\n  confirm_manifest_sha256={s}\n  source_manifest_sha256={s}\n  tokens_bin_sha256={s}\n  role_masks_bin_sha256={s}\n  suites_bound={d}\n  expected_run_id={s}\n  expected_ledger_path={s}\n  op: prefill={s} Q={d} W={d} K={d} router={s}/{s} bg={s}(M={d}) repr={s} cache={s} miss={s} cap={d}MiB rel_low_enc={} seed={d}\n",
        .{
            lock_out,
            gen.canonical_sha256,
            bin_sha,
            gen.confirm_manifest_sha256,
            gen.source_manifest_sha256,
            gen.tokens_bin_sha256,
            gen.role_masks_bin_sha256,
            gen.suite_count,
            cfg.expected_run_id,
            cfg.expected_ledger_path,
            cfg.op.prefill_mode,
            cfg.op.p5_group_q,
            cfg.op.swa_window,
            cfg.op.recall_k,
            cfg.op.router_mode,
            cfg.op.p5_router_mode,
            cfg.op.bg_mode,
            cfg.op.bg_adaptive_top_m,
            cfg.op.recall_repr_mode,
            cfg.op.p5_cache_policy,
            cfg.op.p5_miss_policy,
            cfg.op.recall_kv_cache_cap_mib,
            cfg.op.release_lower_enc_weights,
            cfg.op.seed,
        },
    );
    try out.flush();
    return gen;
}
