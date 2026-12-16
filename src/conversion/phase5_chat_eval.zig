const std = @import("std");
const Io = std.Io;
const model = @import("../model/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const serve = @import("../serve/mod.zig");
const phase2_eval = @import("phase2_eval.zig");
const phase3_eval = @import("phase3_eval.zig");
const phase4_corpus = @import("phase4_corpus.zig");
const phase5_corpus = @import("phase5_corpus.zig");
const phase5_lock = @import("phase5_lock.zig");
const phase5_stats = @import("phase5_stats.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;

pub const DEFAULT_CHAT_SANITY_OUT_DIR: []const u8 = "zig-out/phase5-chat-sanity";
pub const DEFAULT_OASST_JSONL_PATH: []const u8 = "zig-out/hf-cache/refract-phase4/acquisition/oasst1/2023-04-12_oasst_ready.trees.jsonl";
pub const DEFAULT_P4_DOCS_JSONL_PATH: []const u8 = "zig-out/hf-cache/refract-phase4/manifests/documents.jsonl";
pub const DEFAULT_CHAT_SANITY_SUITE_V2: []const u8 = "chat_sanity_dev";
pub const DEFAULT_CHAT_SANITY_SUITE_V1_LEGACY: []const u8 = "chat_sanity_dev_v1_legacy";
pub const DEFAULT_PHASE5_LEDGER_PATH: []const u8 = "docs/experiments/wsp/phase5_ledger.jsonl";

pub const ChatEvalError = error{
    Phase4LedgerProtected,
    DrafterMustBeDisabled,
    JinjaParityMismatch,
    LegacyFormatParityMismatch,
    InsufficientChatConversations,
    EmptySuite,
    WindowCountMismatch,
    TargetSequenceMismatch,
    RoleMaskSequenceMismatch,
    StepCountMismatch,
    NoModelConfigured,
    SeparatorOrPaddingScored,
    InvalidManifest,
};

fn trimAsciiWs(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n\x0b\x0c");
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

fn utcNowIso8601(buf: *[32]u8) []const u8 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.REALTIME, &ts);
    const secs: u64 = if (ts.sec > 0) @intCast(ts.sec) else 0;
    const epoch = std.time.epoch.EpochSeconds{ .secs = secs };
    const day = epoch.getEpochDay();
    const yd = day.calculateYearDay();
    const md = yd.calculateMonthDay();
    const ds = epoch.getDaySeconds();
    return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
        yd.year,
        md.month.numeric(),
        md.day_index + 1,
        ds.getHoursIntoDay(),
        ds.getMinutesIntoHour(),
        ds.getSecondsIntoMinute(),
    }) catch "1970-01-01T00:00:00Z";
}

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

fn elapsedMs(t0: i128) f64 {
    return @as(f64, @floatFromInt(nowNs() -| t0)) / 1_000_000.0;
}

pub fn validatePhase5LedgerPath(path: []const u8) ChatEvalError!void {
    if (std.mem.endsWith(u8, path, "phase4_ledger.jsonl") or
        std.mem.endsWith(u8, path, "phase3_ledger.jsonl") or
        std.mem.endsWith(u8, path, "phase2_ledger.jsonl"))
    {
        return error.Phase4LedgerProtected;
    }
}

pub fn appendPhase5LedgerLine(
    allocator: std.mem.Allocator,
    io: Io,
    path: []const u8,
    line: []const u8,
) !void {
    try validatePhase5LedgerPath(path);
    if (std.fs.path.dirname(path)) |parent| {
        try Io.Dir.cwd().createDirPath(io, parent);
    }
    const existing = Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited) catch |err| switch (err) {
        error.FileNotFound => try allocator.alloc(u8, 0),
        else => return err,
    };
    defer allocator.free(existing);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try out.appendSlice(allocator, existing);
    if (existing.len > 0 and existing[existing.len - 1] != '\n') try out.append(allocator, '\n');
    try out.appendSlice(allocator, line);
    try out.append(allocator, '\n');
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.append.tmp", .{path});
    defer allocator.free(tmp_path);
    {
        var f = try Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, out.items, 0);
        try f.sync(io);
    }
    try Io.Dir.cwd().rename(tmp_path, Io.Dir.cwd(), path, io);
}

fn writeLittleEndianTokensFile(
    allocator: std.mem.Allocator,
    io: Io,
    path: []const u8,
    tokens: []const u32,
) ![64]u8 {
    const bytes = try allocator.alloc(u8, tokens.len * 4);
    defer allocator.free(bytes);
    for (tokens, 0..) |t, i| {
        std.mem.writeInt(u32, bytes[i * 4 ..][0..4], t, .little);
    }
    if (std.fs.path.dirname(path)) |parent| {
        try Io.Dir.cwd().createDirPath(io, parent);
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
    return phase3_eval.hashBytesHex(bytes);
}

fn writeRoleMasksFile(
    io: Io,
    path: []const u8,
    roles: []const phase5_corpus.ChatTokenRole,
) ![64]u8 {
    const bytes = std.mem.sliceAsBytes(roles);
    if (std.fs.path.dirname(path)) |parent| {
        try Io.Dir.cwd().createDirPath(io, parent);
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
    return phase3_eval.hashBytesHex(bytes);
}

// ============================================================================
// 1. Fresh Phase V Schema v3 Corpus & Manifest Builder Helper
// ============================================================================

pub const RawPhase5DocInput = struct {
    doc_id: []const u8,
    group_kind: phase5_corpus.GroupKeyKind,
    raw_group_key: []const u8,
    source_label: []const u8,
    source_revision: []const u8,
    license: []const u8,
    domain: phase5_corpus.DomainKind,
    raw_text: []const u8,
    canonical_url_opt: ?[]const u8 = null,
    tokens: []const u32,
    roles: []const phase5_corpus.ChatTokenRole,
};

pub const AddDocStatus = enum {
    accepted,
    prior_doc_id_dup,
    prior_group_key_dup,
    exact_text_dup,
    canonical_url_dup,
    minhash_near_dup,
    shingle_overlap_dup,
};

pub const AddDocResult = struct {
    status: AddDocStatus,
    partition: ?phase5_corpus.PartitionKind = null,
    doc_index: ?usize = null,
};

pub const WrittenCorpusArtifacts = struct {
    tokens_bin_sha256: [64]u8,
    role_masks_bin_sha256: [64]u8,
    dev_manifest_sha256: ?[64]u8 = null,
    confirm_manifest_sha256: ?[64]u8 = null,
    sources_manifest_sha256: ?[64]u8 = null,
};

/// Schema v3 fresh corpus & manifest builder helper enforcing:
/// - Canonical group key normalization + deterministic split-before-windowing
/// - Multi-layer deduplication against P1–P4 prior documents & across P5 partitions
/// - Sealed confirmation partition isolation (`verifyPartitionDisjointness` + separate manifests)
pub const FreshPhase5CorpusBuilder = struct {
    allocator: std.mem.Allocator,
    split_seed: []const u8,
    dedupe: phase5_corpus.Phase5DedupeIndex,
    prior_doc_ids: std.StringHashMap(void),
    prior_group_keys: std.StringHashMap(void),
    docs: std.ArrayList(phase5_corpus.Phase5Document),
    tokens: std.ArrayList(u32),
    roles: std.ArrayList(phase5_corpus.ChatTokenRole),
    prior_excluded_count: usize = 0,
    dups_rejected_count: usize = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        split_seed: []const u8,
        jaccard_threshold: f64,
        shingle_overlap_threshold: f64,
    ) FreshPhase5CorpusBuilder {
        return .{
            .allocator = allocator,
            .split_seed = split_seed,
            .dedupe = phase5_corpus.Phase5DedupeIndex.init(allocator, jaccard_threshold, shingle_overlap_threshold),
            .prior_doc_ids = std.StringHashMap(void).init(allocator),
            .prior_group_keys = std.StringHashMap(void).init(allocator),
            .docs = .empty,
            .tokens = .empty,
            .roles = .empty,
        };
    }

    pub fn deinit(self: *FreshPhase5CorpusBuilder) void {
        self.dedupe.deinit();
        {
            var it = self.prior_doc_ids.keyIterator();
            while (it.next()) |kp| self.allocator.free(kp.*);
            self.prior_doc_ids.deinit();
        }
        {
            var it = self.prior_group_keys.keyIterator();
            while (it.next()) |kp| self.allocator.free(kp.*);
            self.prior_group_keys.deinit();
        }
        for (self.docs.items) |*d| d.deinit(self.allocator);
        self.docs.deinit(self.allocator);
        self.tokens.deinit(self.allocator);
        self.roles.deinit(self.allocator);
    }

    /// Registers an already-used P1–P4 document (doc_id, optional group key, text SHA-256,
    /// optional tokenized representation) into the `.phase1_4_prior` exclusion set.
    pub fn registerPriorDocument(
        self: *FreshPhase5CorpusBuilder,
        doc_id: ?[]const u8,
        group_key: ?[]const u8,
        text_hash_32: ?[32]u8,
        url_hash_32: ?[32]u8,
        tokens: ?[]const u32,
    ) !void {
        if (doc_id) |did| {
            if (!self.prior_doc_ids.contains(did)) {
                const owned = try self.allocator.dupe(u8, did);
                errdefer self.allocator.free(owned);
                try self.prior_doc_ids.put(owned, {});
            }
        }
        if (group_key) |gk| {
            if (!self.prior_group_keys.contains(gk)) {
                const owned = try self.allocator.dupe(u8, gk);
                errdefer self.allocator.free(owned);
                try self.prior_group_keys.put(owned, {});
            }
        }
        if (tokens) |toks| {
            const th = text_hash_32 orelse sha256Bytes32(std.mem.sliceAsBytes(toks));
            _ = try self.dedupe.checkAndInsert(.phase1_4_prior, th, url_hash_32, toks);
        } else if (text_hash_32) |th| {
            if (!self.dedupe.exact_hashes.contains(th)) {
                try self.dedupe.exact_hashes.put(th, .phase1_4_prior);
            }
            if (url_hash_32) |uh| {
                if (!self.dedupe.url_hashes.contains(uh)) {
                    try self.dedupe.url_hashes.put(uh, .phase1_4_prior);
                }
            }
        }
        self.prior_excluded_count += 1;
    }

    /// Loads P1–P4 prior document IDs, conversation tree keys (`oasst1:<tree_id>`), and
    /// text SHA-256 hashes from a Phase IV `documents.jsonl` file into `.phase1_4_prior`.
    pub fn loadPriorDocumentsJsonl(self: *FreshPhase5CorpusBuilder, io: Io, path: []const u8) !usize {
        const bytes = try Io.Dir.cwd().readFileAlloc(io, path, self.allocator, .unlimited);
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
            const sha_opt: ?[32]u8 = if (obj.get("text_sha256")) |v| switch (v) {
                .string => |s| hexToBytes32(s),
                else => null,
            } else null;
            var grp_opt: ?[]const u8 = null;
            if (did_opt) |did| {
                if (std.mem.startsWith(u8, did, "oasst1:")) {
                    grp_opt = did["oasst1:".len..];
                }
            }
            try self.registerPriorDocument(did_opt, grp_opt, sha_opt, null, null);
            loaded += 1;
        }
        return loaded;
    }

    /// Evaluates canonical grouping, split-before-windowing partition assignment, P1–P4 exclusion,
    /// and multi-layer deduplication, then appends accepted documents into the Schema v3 buffers.
    pub fn addDocument(self: *FreshPhase5CorpusBuilder, input: RawPhase5DocInput) !AddDocResult {
        if (input.tokens.len == 0 or input.tokens.len != input.roles.len) {
            return error.InvalidRoleBoundary;
        }
        const canon_key = try phase5_corpus.canonicalizeGroupKey(self.allocator, input.group_kind, input.raw_group_key);
        defer self.allocator.free(canon_key);

        if (self.prior_doc_ids.contains(input.doc_id)) {
            self.dups_rejected_count += 1;
            return .{ .status = .prior_doc_id_dup };
        }
        if (self.prior_group_keys.contains(canon_key)) {
            self.dups_rejected_count += 1;
            return .{ .status = .prior_group_key_dup };
        }

        const partition = phase5_corpus.assignPhase5Partition(
            self.split_seed,
            input.domain,
            input.group_kind,
            canon_key,
        );
        const text_hash_32 = sha256Bytes32(input.raw_text);
        var url_hash_32: ?[32]u8 = null;
        if (input.canonical_url_opt) |u| {
            const cu = try phase5_corpus.canonicalizeGroupKey(self.allocator, .canonical_url, u);
            defer self.allocator.free(cu);
            url_hash_32 = sha256Bytes32(cu);
        }

        const dec = try self.dedupe.checkAndInsert(
            phase5_corpus.ExclusionOrigin.fromPartition(partition),
            text_hash_32,
            url_hash_32,
            input.tokens,
        );
        if (dec.isDuplicate()) {
            self.dups_rejected_count += 1;
            return .{
                .status = switch (dec.status) {
                    .accepted => unreachable,
                    .exact_text_dup => .exact_text_dup,
                    .canonical_url_dup => .canonical_url_dup,
                    .minhash_near_dup => .minhash_near_dup,
                    .shingle_overlap_dup => .shingle_overlap_dup,
                },
            };
        }

        const tok_off = self.tokens.items.len;
        const role_off = self.roles.items.len;
        try self.tokens.appendSlice(self.allocator, input.tokens);
        try self.roles.appendSlice(self.allocator, input.roles);

        const doc_idx = self.docs.items.len;
        try self.docs.append(self.allocator, .{
            .doc_id = try self.allocator.dupe(u8, input.doc_id),
            .group_kind = input.group_kind,
            .canonical_group_key = try self.allocator.dupe(u8, canon_key),
            .source_label = try self.allocator.dupe(u8, input.source_label),
            .source_revision = try self.allocator.dupe(u8, input.source_revision),
            .license = try self.allocator.dupe(u8, input.license),
            .domain = input.domain,
            .partition = partition,
            .text_sha256 = phase4_corpus.digestToHex(text_hash_32),
            .token_offset = tok_off,
            .token_len = input.tokens.len,
            .role_offset = role_off,
        });
        return .{ .status = .accepted, .partition = partition, .doc_index = doc_idx };
    }

    /// Writes `tokens.bin`, `role_masks.bin`, separate `dev_manifest.json` and sealed
    /// `confirm_manifest.json` (never mixing partitions!), and optional `sources.json`,
    /// after verifying strict split-before-windowing partition disjointness.
    pub fn writeManifests(
        self: *const FreshPhase5CorpusBuilder,
        io: Io,
        out_dir: []const u8,
        assets: phase5_corpus.ChatAssetHashes,
        dev_suites: []const phase5_corpus.Phase5SuiteSpec,
        confirm_suites: []const phase5_corpus.Phase5SuiteSpec,
        sources: []const phase5_corpus.SourceProvenance,
    ) !WrittenCorpusArtifacts {
        try phase5_corpus.verifyPartitionDisjointness(self.allocator, self.docs.items);

        const tok_path = try std.fmt.allocPrint(self.allocator, "{s}/tokens.bin", .{out_dir});
        defer self.allocator.free(tok_path);
        const rmask_path = try std.fmt.allocPrint(self.allocator, "{s}/role_masks.bin", .{out_dir});
        defer self.allocator.free(rmask_path);

        const tok_sha = try writeLittleEndianTokensFile(self.allocator, io, tok_path, self.tokens.items);
        const rmask_sha = try writeRoleMasksFile(io, rmask_path, self.roles.items);

        var res = WrittenCorpusArtifacts{
            .tokens_bin_sha256 = tok_sha,
            .role_masks_bin_sha256 = rmask_sha,
        };

        if (dev_suites.len > 0) {
            const dev_path = try std.fmt.allocPrint(self.allocator, "{s}/dev_manifest.json", .{out_dir});
            defer self.allocator.free(dev_path);
            const w = try phase5_corpus.writePhase5EvalManifestFile(
                self.allocator,
                io,
                dev_path,
                .development,
                self.split_seed,
                assets,
                tok_path,
                tok_sha,
                rmask_path,
                rmask_sha,
                dev_suites,
            );
            res.dev_manifest_sha256 = w.manifest_sha256;
        }

        if (confirm_suites.len > 0) {
            const conf_path = try std.fmt.allocPrint(self.allocator, "{s}/confirm_manifest.json", .{out_dir});
            defer self.allocator.free(conf_path);
            const w = try phase5_corpus.writePhase5EvalManifestFile(
                self.allocator,
                io,
                conf_path,
                .confirmation,
                self.split_seed,
                assets,
                tok_path,
                tok_sha,
                rmask_path,
                rmask_sha,
                confirm_suites,
            );
            res.confirm_manifest_sha256 = w.manifest_sha256;
        }

        if (sources.len > 0) {
            const src_path = try std.fmt.allocPrint(self.allocator, "{s}/sources.json", .{out_dir});
            defer self.allocator.free(src_path);
            res.sources_manifest_sha256 = try phase5_corpus.writePhase5SourcesManifestFile(
                self.allocator,
                io,
                src_path,
                self.split_seed,
                assets,
                tok_sha,
                rmask_sha,
                @splat('0'),
                res.dev_manifest_sha256 orelse @splat('0'),
                res.confirm_manifest_sha256 orelse @splat('0'),
                self.prior_excluded_count,
                self.docs.items.len,
                self.dups_rejected_count,
                sources,
            );
        }

        return res;
    }
};

// ============================================================================
// 2. Legacy v1 Span-Tracked ChatML Formatter & Chat Sanity Suite Builder (§2.4)
// ============================================================================

fn appendRoleAndPromptSpan(
    allocator: std.mem.Allocator,
    text: *std.ArrayList(u8),
    role_spans: *std.ArrayList(phase5_corpus.RoleByteSpan),
    prompt_spans: *std.ArrayList(model.tokenizer.PromptSpan),
    bytes: []const u8,
    origin: model.tokenizer.PromptOrigin,
    role: phase5_corpus.ChatTokenRole,
) !void {
    if (bytes.len == 0) return;
    const start = text.items.len;
    try text.appendSlice(allocator, bytes);
    try role_spans.append(allocator, .{ .start = start, .len = bytes.len, .origin = origin, .role = role });
    try prompt_spans.append(allocator, .{ .start = start, .len = bytes.len, .origin = origin });
}

/// Renders legacy Phase IV ChatML (`<|im_start|>role\ncontent<|im_end|>\n`, NO `<think>` block)
/// with exact byte-level role & prompt spans so it can be tokenized with `tokenizeQwen38ChatWithRoleMask`
/// for an exact apples-to-apples v1 vs v2 comparison on identical OASST1 conversations.
pub fn formatLegacyChatMlV1WithSpans(
    allocator: std.mem.Allocator,
    turns: []const phase5_corpus.ChatTurn,
) !phase5_corpus.RenderedQwen38Chat {
    if (turns.len == 0) return error.EmptyMessages;

    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(allocator);
    var role_spans: std.ArrayList(phase5_corpus.RoleByteSpan) = .empty;
    errdefer role_spans.deinit(allocator);
    var prompt_spans: std.ArrayList(model.tokenizer.PromptSpan) = .empty;
    errdefer prompt_spans.deinit(allocator);

    for (turns) |t| {
        const content = trimAsciiWs(t.content);
        switch (t.role) {
            .system => {
                try appendRoleAndPromptSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_start|>system\n", .template, .template_control);
                try appendRoleAndPromptSpan(allocator, &text, &role_spans, &prompt_spans, content, .input, .system_content);
                try appendRoleAndPromptSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_end|>\n", .template, .template_control);
            },
            .user, .tool => {
                try appendRoleAndPromptSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_start|>user\n", .template, .template_control);
                try appendRoleAndPromptSpan(allocator, &text, &role_spans, &prompt_spans, content, .input, .user_content);
                try appendRoleAndPromptSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_end|>\n", .template, .template_control);
            },
            .assistant => {
                try appendRoleAndPromptSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_start|>assistant\n", .template, .template_control);
                try appendRoleAndPromptSpan(allocator, &text, &role_spans, &prompt_spans, content, .assistant, .assistant_content);
                try appendRoleAndPromptSpan(allocator, &text, &role_spans, &prompt_spans, "<|im_end|>", .template, .assistant_eos);
                try appendRoleAndPromptSpan(allocator, &text, &role_spans, &prompt_spans, "\n", .template, .template_control);
            },
        }
    }

    return .{
        .text = try text.toOwnedSlice(allocator),
        .role_spans = try role_spans.toOwnedSlice(allocator),
        .prompt_spans = try prompt_spans.toOwnedSlice(allocator),
    };
}

/// Writes a Schema v3 manifest with an explicit `ChatFormatVersion` tag (used for the v1 legacy
/// comparison fixture so metadata honestly records `qwen3_chatml_im_start_im_end_v1` while
/// remaining 100% loadable by `phase5_corpus.loadPhase5EvalSuite`).
fn writeVersionedEvalManifestFile(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    partition: phase5_corpus.PartitionKind,
    split_seed: []const u8,
    chat_format_version: phase5_corpus.ChatFormatVersion,
    assets: phase5_corpus.ChatAssetHashes,
    tokens_bin_path: []const u8,
    tokens_bin_sha256: [64]u8,
    role_masks_bin_path: []const u8,
    role_masks_bin_sha256: [64]u8,
    suites: []const phase5_corpus.Phase5SuiteSpec,
) !phase5_corpus.WrittenEvalManifest {
    if (chat_format_version == .phase5_qwen38_native_v2) {
        return phase5_corpus.writePhase5EvalManifestFile(
            allocator,
            io,
            out_path,
            partition,
            split_seed,
            assets,
            tokens_bin_path,
            tokens_bin_sha256,
            role_masks_bin_path,
            role_masks_bin_sha256,
            suites,
        );
    }

    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(allocator);
    try js.print(allocator,
        \\{{
        \\  "schema_version": {d},
        \\  "partition": "{s}",
        \\  "split_seed": "{s}",
        \\  "chat_format_version": "{s}",
        \\  "tokenizer_sha256": "{s}",
        \\  "tokenizer_config_sha256": "{s}",
        \\  "chat_template_sha256": "{s}",
        \\  "tokens_bin_path": "{s}",
        \\  "tokens_bin_sha256": "{s}",
        \\  "role_masks_bin_path": "{s}",
        \\  "role_masks_bin_sha256": "{s}",
        \\  "suites": {{
        \\
    , .{
        phase5_corpus.PHASE5_SCHEMA_VERSION,
        @tagName(partition),
        split_seed,
        chat_format_version.tag(),
        assets.tokenizer_sha256,
        assets.tokenizer_config_sha256,
        assets.chat_template_sha256,
        tokens_bin_path,
        tokens_bin_sha256,
        role_masks_bin_path,
        role_masks_bin_sha256,
    });

    for (suites, 0..) |sp, si| {
        try js.print(allocator, "    \"{s}\": [\n", .{sp.name});
        for (sp.windows, 0..) |w, wi| {
            try js.appendSlice(allocator, "      {\"window_id\":");
            try serve.template.appendJsonQuotedString(&js, allocator, w.window_id);
            try js.print(allocator,
                ",\"domain\":\"{s}\",\"packing\":\"{s}\",\"token_offset\":{d},\"token_len\":{d},\"role_offset\":{d},\"prompt_len\":{d},\"cont_len\":{d},\"separator_token_count\":{d},\"full_transcript_target_tokens\":{d},\"assistant_target_tokens\":{d},\"prompt_sha256\":\"{s}\",\"target_sha256\":\"{s}\",\"window_sha256\":\"{s}\",\"role_mask_sha256\":\"{s}\",\"doc_ids\":",
                .{
                    @tagName(w.domain),
                    @tagName(w.packing),
                    w.token_offset,
                    w.token_len,
                    w.role_offset,
                    w.prompt_len,
                    w.cont_len,
                    w.separator_token_count,
                    w.full_transcript_target_tokens,
                    w.assistant_target_tokens,
                    w.prompt_sha256,
                    w.target_sha256,
                    w.window_sha256,
                    w.role_mask_sha256,
                },
            );
            try serve.template.appendJsonQuotedString(&js, allocator, w.doc_ids);
            try js.appendSlice(allocator, ",\"group_keys\":");
            try serve.template.appendJsonQuotedString(&js, allocator, w.group_keys);
            try js.print(allocator, "}}{s}\n", .{if (wi + 1 < sp.windows.len) "," else ""});
        }
        try js.print(allocator, "    ]{s}\n", .{if (si + 1 < suites.len) "," else ""});
    }
    try js.appendSlice(allocator, "  }\n}\n");

    if (std.fs.path.dirname(out_path)) |parent| {
        try Io.Dir.cwd().createDirPath(io, parent);
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = js.items });
    return .{ .manifest_sha256 = phase3_eval.hashBytesHex(js.items) };
}

pub const ChatSanityBuildConfig = struct {
    hf_dir: []const u8 = "zig-out/hf-cache/Qwen3.8-27B",
    oasst_jsonl_path: []const u8 = DEFAULT_OASST_JSONL_PATH,
    prior_p4_docs_jsonl_path: ?[]const u8 = DEFAULT_P4_DOCS_JSONL_PATH,
    out_dir: []const u8 = DEFAULT_CHAT_SANITY_OUT_DIR,
    suite_name_v2: []const u8 = DEFAULT_CHAT_SANITY_SUITE_V2,
    suite_name_v1_legacy: []const u8 = DEFAULT_CHAT_SANITY_SUITE_V1_LEGACY,
    max_conversations: usize = 32,
    min_assistant_tokens: usize = 16,
    max_window_tokens: usize = 1024,
    min_chat_chars: usize = 200,
    include_assistant_eos: bool = false,
    verify_jinja_parity: bool = true,
    /// When true, selects ONLY conversations assigned to `.development` by `assignPhase5Partition`.
    only_dev_partition: bool = true,
    split_seed: []const u8 = phase5_corpus.PHASE5_SPLIT_SEED,
};

pub const ChatSanityBuildSummary = struct {
    conversations_selected: usize,
    trees_scanned: usize,
    prior_p4_docs_loaded: usize,
    prior_or_dup_skipped: usize,
    non_dev_partition_skipped: usize,
    v2_total_tokens: usize,
    v2_full_target_tokens: usize,
    v2_assistant_target_tokens: usize,
    v1_total_tokens: usize,
    v1_full_target_tokens: usize,
    v1_assistant_target_tokens: usize,
    assets: phase5_corpus.ChatAssetHashes,
    v2_manifest_sha256: [64]u8,
    v2_tokens_bin_sha256: [64]u8,
    v2_role_masks_bin_sha256: [64]u8,
    v1_manifest_sha256: [64]u8,
    v1_tokens_bin_sha256: [64]u8,
    v1_role_masks_bin_sha256: [64]u8,
    v2_manifest_path: []u8,
    v1_manifest_path: []u8,

    pub fn deinit(self: *ChatSanityBuildSummary, allocator: std.mem.Allocator) void {
        allocator.free(self.v2_manifest_path);
        allocator.free(self.v1_manifest_path);
    }
};

fn findFirstAssistantContentIdx(roles: []const phase5_corpus.ChatTokenRole) ?usize {
    for (roles, 0..) |r, idx| {
        if (r == .assistant_content and idx > 0) return idx;
    }
    return null;
}

fn makeChatWindow(
    allocator: std.mem.Allocator,
    window_id: []const u8,
    doc_id: []const u8,
    tree_id: []const u8,
    tok_offset: usize,
    role_offset: usize,
    tokens: []const u32,
    roles: []const phase5_corpus.ChatTokenRole,
    prompt_len: usize,
    cont_len: usize,
    include_assistant_eos: bool,
) !phase5_corpus.Phase5EvalWindow {
    const asst_cnt = try phase5_corpus.validateChatContinuationBoundary(
        roles,
        prompt_len,
        cont_len,
        include_assistant_eos,
    );
    var full_cnt: usize = 0;
    var sep_cnt: usize = 0;
    for (roles[prompt_len .. prompt_len + cont_len]) |r| {
        if (r.isScoredInFullTranscript()) {
            full_cnt += 1;
        } else if (r == .separator) {
            sep_cnt += 1;
        }
    }
    return .{
        .window_id = try allocator.dupe(u8, window_id),
        .domain = .chat,
        .packing = .contiguous,
        .doc_ids = try allocator.dupe(u8, doc_id),
        .group_keys = try allocator.dupe(u8, tree_id),
        .token_offset = tok_offset,
        .token_len = prompt_len + cont_len,
        .role_offset = role_offset,
        .prompt_len = prompt_len,
        .cont_len = cont_len,
        .separator_token_count = sep_cnt,
        .full_transcript_target_tokens = full_cnt,
        .assistant_target_tokens = asst_cnt,
        .prompt_sha256 = phase2_eval.hashTokenSliceHex(tokens[0..prompt_len]),
        .target_sha256 = phase2_eval.hashTokenSliceHex(tokens[prompt_len .. prompt_len + cont_len]),
        .window_sha256 = phase2_eval.hashTokenSliceHex(tokens[0 .. prompt_len + cont_len]),
        .role_mask_sha256 = phase5_corpus.hashRoleSliceHex(roles[0 .. prompt_len + cont_len]),
    };
}

/// Constructs a fresh local dev chat sanity Schema v3 suite (`v2` native Qwen3.8 nonthinking
/// `<think>\n\n</think>\n\n` format) alongside a `v1` legacy comparison fixture on the EXACT
/// same OASST1 conversations, streaming the local OASST1 JSONL file with bounded memory,
/// excluding P1–P4 prior docs when configured, and verifying exact Jinja + token-ID parity.
pub fn buildChatSanitySuite(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: ChatSanityBuildConfig,
) !ChatSanityBuildSummary {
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

    return buildChatSanitySuiteWithAssets(allocator, io, cfg, &bpe, if (tmpl_opt) |*t| t else null, assets);
}

/// Core builder accepting preloaded tokenizer, optional compiled Jinja template, and asset hashes
/// (reused by both CLI production path and fast CPU unit tests).
pub fn buildChatSanitySuiteWithAssets(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: ChatSanityBuildConfig,
    bpe: *const model.BpeTokenizer,
    tmpl_opt: ?*const serve.template.ChatTemplate,
    assets: phase5_corpus.ChatAssetHashes,
) !ChatSanityBuildSummary {
    if (cfg.max_conversations == 0) return error.InsufficientChatConversations;

    var dedupe = phase5_corpus.Phase5DedupeIndex.init(allocator, 0.80, 0.30);
    defer dedupe.deinit();

    var prior_tree_ids = std.StringHashMap(void).init(allocator);
    defer {
        var it = prior_tree_ids.keyIterator();
        while (it.next()) |kp| allocator.free(kp.*);
        prior_tree_ids.deinit();
    }

    var prior_loaded: usize = 0;
    if (cfg.prior_p4_docs_jsonl_path) |p4_path| {
        if (Io.Dir.cwd().readFileAlloc(io, p4_path, allocator, .unlimited)) |p4_bytes| {
            defer allocator.free(p4_bytes);
            var lit = std.mem.splitScalar(u8, p4_bytes, '\n');
            while (lit.next()) |raw_line| {
                const line = trimAsciiWs(raw_line);
                if (line.len == 0) continue;
                var parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch continue;
                defer parsed.deinit();
                if (parsed.value != .object) continue;
                const obj = parsed.value.object;
                if (obj.get("doc_id")) |dv| {
                    if (dv == .string and std.mem.startsWith(u8, dv.string, "oasst1:")) {
                        const tid = dv.string["oasst1:".len..];
                        if (!prior_tree_ids.contains(tid)) {
                            const owned = try allocator.dupe(u8, tid);
                            errdefer allocator.free(owned);
                            try prior_tree_ids.put(owned, {});
                        }
                    }
                }
                if (obj.get("text_sha256")) |sv| {
                    if (sv == .string) {
                        if (hexToBytes32(sv.string)) |h32| {
                            if (!dedupe.exact_hashes.contains(h32)) {
                                try dedupe.exact_hashes.put(h32, .phase1_4_prior);
                            }
                        }
                    }
                }
                prior_loaded += 1;
            }
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }
    }

    var v2_tokens: std.ArrayList(u32) = .empty;
    defer v2_tokens.deinit(allocator);
    var v2_roles: std.ArrayList(phase5_corpus.ChatTokenRole) = .empty;
    defer v2_roles.deinit(allocator);
    var v2_windows: std.ArrayList(phase5_corpus.Phase5EvalWindow) = .empty;
    defer {
        for (v2_windows.items) |*w| w.deinit(allocator);
        v2_windows.deinit(allocator);
    }

    var v1_tokens: std.ArrayList(u32) = .empty;
    defer v1_tokens.deinit(allocator);
    var v1_roles: std.ArrayList(phase5_corpus.ChatTokenRole) = .empty;
    defer v1_roles.deinit(allocator);
    var v1_windows: std.ArrayList(phase5_corpus.Phase5EvalWindow) = .empty;
    defer {
        for (v1_windows.items) |*w| w.deinit(allocator);
        v1_windows.deinit(allocator);
    }

    var selected_tree_ids: std.ArrayList([]u8) = .empty;
    defer {
        for (selected_tree_ids.items) |s| allocator.free(s);
        selected_tree_ids.deinit(allocator);
    }

    var trees_scanned: usize = 0;
    var prior_or_dup_skipped: usize = 0;
    var non_dev_skipped: usize = 0;
    var v2_full_tgts: usize = 0;
    var v2_asst_tgts: usize = 0;
    var v1_full_tgts: usize = 0;
    var v1_asst_tgts: usize = 0;

    // Stream OASST1 JSONL in 1 MiB positional chunks so we never load all 166 MB just to pick 32 dev trees.
    var file = try Io.Dir.cwd().openFile(io, cfg.oasst_jsonl_path, .{ .mode = .read_only });
    defer file.close(io);
    const stat = try file.stat(io);
    const total_size: u64 = stat.size;
    var file_off: u64 = 0;
    const chunk_buf = try allocator.alloc(u8, 1024 * 1024);
    defer allocator.free(chunk_buf);
    var carry: std.ArrayList(u8) = .empty;
    defer carry.deinit(allocator);

    const processLine = struct {
        fn run(
            alloc: std.mem.Allocator,
            c_cfg: ChatSanityBuildConfig,
            c_bpe: *const model.BpeTokenizer,
            c_tmpl: ?*const serve.template.ChatTemplate,
            c_prior_trees: *const std.StringHashMap(void),
            c_dedupe: *phase5_corpus.Phase5DedupeIndex,
            c_v2_toks: *std.ArrayList(u32),
            c_v2_roles: *std.ArrayList(phase5_corpus.ChatTokenRole),
            c_v2_wins: *std.ArrayList(phase5_corpus.Phase5EvalWindow),
            c_v1_toks: *std.ArrayList(u32),
            c_v1_roles: *std.ArrayList(phase5_corpus.ChatTokenRole),
            c_v1_wins: *std.ArrayList(phase5_corpus.Phase5EvalWindow),
            c_sel_trees: *std.ArrayList([]u8),
            c_trees_scanned: *usize,
            c_prior_dup: *usize,
            c_non_dev: *usize,
            c_v2_full: *usize,
            c_v2_asst: *usize,
            c_v1_full: *usize,
            c_v1_asst: *usize,
            raw_line: []const u8,
        ) !void {
            const line = trimAsciiWs(raw_line);
            if (line.len == 0) return;
            c_trees_scanned.* += 1;

            var parsed = std.json.parseFromSlice(std.json.Value, alloc, line, .{}) catch return;
            defer parsed.deinit();
            if (parsed.value != .object) return;
            const obj = parsed.value.object;

            const tree_id = switch (obj.get("message_tree_id") orelse return) {
                .string => |s| trimAsciiWs(s),
                else => return,
            };
            if (tree_id.len == 0) return;
            if (c_prior_trees.contains(tree_id)) {
                c_prior_dup.* += 1;
                return;
            }

            if (c_cfg.only_dev_partition) {
                const part = phase5_corpus.assignPhase5Partition(
                    c_cfg.split_seed,
                    .chat,
                    .conversation_tree_id,
                    tree_id,
                );
                if (part != .development) {
                    c_non_dev.* += 1;
                    return;
                }
            }

            const prompt_v = obj.get("prompt") orelse return;
            if (prompt_v != .object) return;
            const turns = (try phase5_corpus.extractOasstChatTurns(alloc, prompt_v.object)) orelse return;
            defer alloc.free(turns);

            // Render v2 native Qwen3.8 nonthinking format (`<think>\n\n</think>\n\n`).
            const render_opts = phase5_corpus.Qwen38ChatRenderOptions{
                .enable_thinking = false,
                .preserve_thinking = true,
                .add_generation_prompt = false,
                .include_assistant_eos_in_mask = c_cfg.include_assistant_eos,
            };
            var rendered_v2 = phase5_corpus.formatQwen38ChatWithSpans(alloc, turns, render_opts) catch return;
            defer rendered_v2.deinit(alloc);
            if (rendered_v2.text.len < c_cfg.min_chat_chars) return;

            if (c_tmpl) |tmpl| {
                const ok = try phase5_corpus.verifyParityAgainstJinjaTemplate(alloc, tmpl, turns, render_opts);
                if (!ok) return error.JinjaParityMismatch;
            }

            var tok_v2 = try phase5_corpus.tokenizeQwen38ChatWithRoleMask(alloc, c_bpe, &rendered_v2, c_cfg.include_assistant_eos);
            defer tok_v2.deinit(alloc);

            // Render v1 legacy ChatML on the EXACT same turns and verify byte parity with buildOasstChatTextVersioned.
            var rendered_v1 = try formatLegacyChatMlV1WithSpans(alloc, turns);
            defer rendered_v1.deinit(alloc);
            if (try phase5_corpus.buildOasstChatTextVersioned(alloc, prompt_v.object, .phase4_legacy_chatml_v1)) |ref_v1| {
                defer alloc.free(ref_v1);
                if (!std.mem.eql(u8, rendered_v1.text, ref_v1)) return error.LegacyFormatParityMismatch;
            }
            var tok_v1 = try phase5_corpus.tokenizeQwen38ChatWithRoleMask(alloc, c_bpe, &rendered_v1, c_cfg.include_assistant_eos);
            defer tok_v1.deinit(alloc);

            // Place prompt_len cleanly before the first `.assistant_content` token in both v2 and v1.
            const p2 = findFirstAssistantContentIdx(tok_v2.roles) orelse return;
            const p1 = findFirstAssistantContentIdx(tok_v1.roles) orelse return;

            const len2 = @min(tok_v2.tokens.len, c_cfg.max_window_tokens);
            const len1 = @min(tok_v1.tokens.len, c_cfg.max_window_tokens);
            if (len2 <= p2 or len1 <= p1) return;
            const cont2 = len2 - p2;
            const cont1 = len1 - p1;

            const asst2 = phase5_corpus.validateChatContinuationBoundary(
                tok_v2.roles[0..len2],
                p2,
                cont2,
                c_cfg.include_assistant_eos,
            ) catch return;
            const asst1 = phase5_corpus.validateChatContinuationBoundary(
                tok_v1.roles[0..len1],
                p1,
                cont1,
                c_cfg.include_assistant_eos,
            ) catch return;
            if (asst2 < c_cfg.min_assistant_tokens or asst1 < c_cfg.min_assistant_tokens) return;

            // Check multi-layer dedupe against P1–P4 priors (both v1 legacy hash and v2 text hash) & earlier selected trees.
            const v1_hash_32 = sha256Bytes32(rendered_v1.text);
            if (c_dedupe.exact_hashes.contains(v1_hash_32)) {
                c_prior_dup.* += 1;
                return;
            }
            const v2_hash_32 = sha256Bytes32(rendered_v2.text);
            const dec = try c_dedupe.checkAndInsert(.phase5_development, v2_hash_32, null, tok_v2.tokens[0..len2]);
            if (dec.isDuplicate()) {
                c_prior_dup.* += 1;
                return;
            }

            const idx = c_v2_wins.items.len;
            const doc_id = try std.fmt.allocPrint(alloc, "oasst1:{s}", .{tree_id});
            defer alloc.free(doc_id);
            const wid_v2 = try std.fmt.allocPrint(alloc, "chat_sanity_v2_{d:0>4}:{s}", .{ idx, tree_id });
            defer alloc.free(wid_v2);
            const wid_v1 = try std.fmt.allocPrint(alloc, "chat_sanity_v1_{d:0>4}:{s}", .{ idx, tree_id });
            defer alloc.free(wid_v1);

            const v2_tok_off = c_v2_toks.items.len;
            const v2_role_off = c_v2_roles.items.len;
            try c_v2_toks.appendSlice(alloc, tok_v2.tokens[0..len2]);
            try c_v2_roles.appendSlice(alloc, tok_v2.roles[0..len2]);
            const w2 = try makeChatWindow(
                alloc,
                wid_v2,
                doc_id,
                tree_id,
                v2_tok_off,
                v2_role_off,
                tok_v2.tokens[0..len2],
                tok_v2.roles[0..len2],
                p2,
                cont2,
                c_cfg.include_assistant_eos,
            );
            try c_v2_wins.append(alloc, w2);
            c_v2_full.* += w2.full_transcript_target_tokens;
            c_v2_asst.* += w2.assistant_target_tokens;

            const v1_tok_off = c_v1_toks.items.len;
            const v1_role_off = c_v1_roles.items.len;
            try c_v1_toks.appendSlice(alloc, tok_v1.tokens[0..len1]);
            try c_v1_roles.appendSlice(alloc, tok_v1.roles[0..len1]);
            const w1 = try makeChatWindow(
                alloc,
                wid_v1,
                doc_id,
                tree_id,
                v1_tok_off,
                v1_role_off,
                tok_v1.tokens[0..len1],
                tok_v1.roles[0..len1],
                p1,
                cont1,
                c_cfg.include_assistant_eos,
            );
            try c_v1_wins.append(alloc, w1);
            c_v1_full.* += w1.full_transcript_target_tokens;
            c_v1_asst.* += w1.assistant_target_tokens;

            try c_sel_trees.append(alloc, try alloc.dupe(u8, tree_id));
        }
    }.run;

    while (file_off < total_size and v2_windows.items.len < cfg.max_conversations) {
        const want: usize = @intCast(@min(@as(u64, chunk_buf.len), total_size - file_off));
        const got = try file.readPositional(io, &.{chunk_buf[0..want]}, file_off);
        if (got == 0) break;
        file_off += got;

        const slice = chunk_buf[0..got];
        var start: usize = 0;
        while (std.mem.indexOfScalarPos(u8, slice, start, '\n')) |nl| {
            if (carry.items.len > 0) {
                try carry.appendSlice(allocator, slice[start..nl]);
                try processLine(
                    allocator,
                    cfg,
                    bpe,
                    tmpl_opt,
                    &prior_tree_ids,
                    &dedupe,
                    &v2_tokens,
                    &v2_roles,
                    &v2_windows,
                    &v1_tokens,
                    &v1_roles,
                    &v1_windows,
                    &selected_tree_ids,
                    &trees_scanned,
                    &prior_or_dup_skipped,
                    &non_dev_skipped,
                    &v2_full_tgts,
                    &v2_asst_tgts,
                    &v1_full_tgts,
                    &v1_asst_tgts,
                    carry.items,
                );
                carry.clearRetainingCapacity();
            } else {
                try processLine(
                    allocator,
                    cfg,
                    bpe,
                    tmpl_opt,
                    &prior_tree_ids,
                    &dedupe,
                    &v2_tokens,
                    &v2_roles,
                    &v2_windows,
                    &v1_tokens,
                    &v1_roles,
                    &v1_windows,
                    &selected_tree_ids,
                    &trees_scanned,
                    &prior_or_dup_skipped,
                    &non_dev_skipped,
                    &v2_full_tgts,
                    &v2_asst_tgts,
                    &v1_full_tgts,
                    &v1_asst_tgts,
                    slice[start..nl],
                );
            }
            start = nl + 1;
            if (v2_windows.items.len >= cfg.max_conversations) break;
        }
        if (v2_windows.items.len < cfg.max_conversations and start < slice.len) {
            try carry.appendSlice(allocator, slice[start..]);
        }
    }
    if (v2_windows.items.len < cfg.max_conversations and carry.items.len > 0) {
        try processLine(
            allocator,
            cfg,
            bpe,
            tmpl_opt,
            &prior_tree_ids,
            &dedupe,
            &v2_tokens,
            &v2_roles,
            &v2_windows,
            &v1_tokens,
            &v1_roles,
            &v1_windows,
            &selected_tree_ids,
            &trees_scanned,
            &prior_or_dup_skipped,
            &non_dev_skipped,
            &v2_full_tgts,
            &v2_asst_tgts,
            &v1_full_tgts,
            &v1_asst_tgts,
            carry.items,
        );
    }

    if (v2_windows.items.len == 0) return error.InsufficientChatConversations;

    try Io.Dir.cwd().createDirPath(io, cfg.out_dir);

    const v2_tok_path = try std.fmt.allocPrint(allocator, "{s}/tokens_v2.bin", .{cfg.out_dir});
    defer allocator.free(v2_tok_path);
    const v2_rmask_path = try std.fmt.allocPrint(allocator, "{s}/role_masks_v2.bin", .{cfg.out_dir});
    defer allocator.free(v2_rmask_path);
    const v2_man_path = try std.fmt.allocPrint(allocator, "{s}/dev_chat_sanity_v2_manifest.json", .{cfg.out_dir});
    errdefer allocator.free(v2_man_path);

    const v2_tok_sha = try writeLittleEndianTokensFile(allocator, io, v2_tok_path, v2_tokens.items);
    const v2_rmask_sha = try writeRoleMasksFile(io, v2_rmask_path, v2_roles.items);
    const v2_written = try writeVersionedEvalManifestFile(
        allocator,
        io,
        v2_man_path,
        .development,
        cfg.split_seed,
        .phase5_qwen38_native_v2,
        assets,
        v2_tok_path,
        v2_tok_sha,
        v2_rmask_path,
        v2_rmask_sha,
        &.{.{ .name = cfg.suite_name_v2, .windows = v2_windows.items }},
    );

    const v1_tok_path = try std.fmt.allocPrint(allocator, "{s}/tokens_v1_legacy.bin", .{cfg.out_dir});
    defer allocator.free(v1_tok_path);
    const v1_rmask_path = try std.fmt.allocPrint(allocator, "{s}/role_masks_v1_legacy.bin", .{cfg.out_dir});
    defer allocator.free(v1_rmask_path);
    const v1_man_path = try std.fmt.allocPrint(allocator, "{s}/dev_chat_sanity_v1_legacy_manifest.json", .{cfg.out_dir});
    errdefer allocator.free(v1_man_path);

    const v1_tok_sha = try writeLittleEndianTokensFile(allocator, io, v1_tok_path, v1_tokens.items);
    const v1_rmask_sha = try writeRoleMasksFile(io, v1_rmask_path, v1_roles.items);
    const v1_written = try writeVersionedEvalManifestFile(
        allocator,
        io,
        v1_man_path,
        .development,
        cfg.split_seed,
        .phase4_legacy_chatml_v1,
        assets,
        v1_tok_path,
        v1_tok_sha,
        v1_rmask_path,
        v1_rmask_sha,
        &.{.{ .name = cfg.suite_name_v1_legacy, .windows = v1_windows.items }},
    );

    // Write compact comparison_summary.json recording exact pairing & SHA-256 hashes.
    var summary_js: std.ArrayList(u8) = .empty;
    defer summary_js.deinit(allocator);
    try summary_js.print(allocator,
        \\{{
        \\  "schema_version": {d},
        \\  "partition": "development",
        \\  "split_seed": "{s}",
        \\  "conversations_selected": {d},
        \\  "trees_scanned": {d},
        \\  "prior_p4_docs_loaded": {d},
        \\  "prior_or_dup_skipped": {d},
        \\  "non_dev_partition_skipped": {d},
        \\  "tokenizer_sha256": "{s}",
        \\  "tokenizer_config_sha256": "{s}",
        \\  "chat_template_sha256": "{s}",
        \\  "v2_native": {{"format": "{s}", "suite": "{s}", "manifest_sha256": "{s}", "tokens_bin_sha256": "{s}", "role_masks_bin_sha256": "{s}", "total_tokens": {d}, "full_target_tokens": {d}, "assistant_target_tokens": {d}}},
        \\  "v1_legacy": {{"format": "{s}", "suite": "{s}", "manifest_sha256": "{s}", "tokens_bin_sha256": "{s}", "role_masks_bin_sha256": "{s}", "total_tokens": {d}, "full_target_tokens": {d}, "assistant_target_tokens": {d}}},
        \\  "tree_ids": [
    , .{
        phase5_corpus.PHASE5_SCHEMA_VERSION,
        cfg.split_seed,
        v2_windows.items.len,
        trees_scanned,
        prior_loaded,
        prior_or_dup_skipped,
        non_dev_skipped,
        assets.tokenizer_sha256,
        assets.tokenizer_config_sha256,
        assets.chat_template_sha256,
        phase5_corpus.ChatFormatVersion.phase5_qwen38_native_v2.tag(),
        cfg.suite_name_v2,
        v2_written.manifest_sha256,
        v2_tok_sha,
        v2_rmask_sha,
        v2_tokens.items.len,
        v2_full_tgts,
        v2_asst_tgts,
        phase5_corpus.ChatFormatVersion.phase4_legacy_chatml_v1.tag(),
        cfg.suite_name_v1_legacy,
        v1_written.manifest_sha256,
        v1_tok_sha,
        v1_rmask_sha,
        v1_tokens.items.len,
        v1_full_tgts,
        v1_asst_tgts,
    });
    for (selected_tree_ids.items, 0..) |tid, i| {
        if (i > 0) try summary_js.append(allocator, ',');
        try serve.template.appendJsonQuotedString(&summary_js, allocator, tid);
    }
    try summary_js.appendSlice(allocator, "]\n}\n");

    const sum_path = try std.fmt.allocPrint(allocator, "{s}/comparison_summary.json", .{cfg.out_dir});
    defer allocator.free(sum_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = sum_path, .data = summary_js.items });

    return .{
        .conversations_selected = v2_windows.items.len,
        .trees_scanned = trees_scanned,
        .prior_p4_docs_loaded = prior_loaded,
        .prior_or_dup_skipped = prior_or_dup_skipped,
        .non_dev_partition_skipped = non_dev_skipped,
        .v2_total_tokens = v2_tokens.items.len,
        .v2_full_target_tokens = v2_full_tgts,
        .v2_assistant_target_tokens = v2_asst_tgts,
        .v1_total_tokens = v1_tokens.items.len,
        .v1_full_target_tokens = v1_full_tgts,
        .v1_assistant_target_tokens = v1_asst_tgts,
        .assets = assets,
        .v2_manifest_sha256 = v2_written.manifest_sha256,
        .v2_tokens_bin_sha256 = v2_tok_sha,
        .v2_role_masks_bin_sha256 = v2_rmask_sha,
        .v1_manifest_sha256 = v1_written.manifest_sha256,
        .v1_tokens_bin_sha256 = v1_tok_sha,
        .v1_role_masks_bin_sha256 = v1_rmask_sha,
        .v2_manifest_path = v2_man_path,
        .v1_manifest_path = v1_man_path,
    };
}

// ============================================================================
// 3. Dual-Masked Chat NLL/PPL Evaluator (CPU-Testable Core + GPU Wiring) (§2.4)
// ============================================================================

pub const DualEvalWindowInput = struct {
    window_id: []const u8,
    group_key: []const u8,
    cont_tokens: []const u32,
    cont_roles: []const phase5_corpus.ChatTokenRole,
};

pub const PerConversationDualResult = struct {
    window_id: []u8,
    group_key: []u8,
    metrics: phase5_corpus.DualChatNllMetrics,
    target_sha256: [64]u8,
    role_mask_sha256: [64]u8,

    pub fn deinit(self: *PerConversationDualResult, allocator: std.mem.Allocator) void {
        allocator.free(self.window_id);
        allocator.free(self.group_key);
    }
};

pub const DualMaskedSuiteResult = struct {
    allocator: std.mem.Allocator,
    model_label: []u8,
    n_conversations: usize,
    include_assistant_eos: bool,

    // Strictly separate token-pooled aggregates (never mixed, never scoring .separator/.padding).
    full_transcript_nll: f64,
    full_transcript_ppl: f64,
    full_transcript_tokens: usize,
    assistant_content_nll: f64,
    assistant_content_ppl: f64,
    assistant_content_tokens: usize,
    excluded_sep_or_pad_tokens: usize,

    // Equal-conversation-weight log-scale NLL averages (NEVER averaging raw PPL!).
    mean_conv_full_nll: f64,
    mean_conv_full_ppl: f64,
    mean_conv_assistant_nll: f64,
    mean_conv_assistant_ppl: f64,

    combined_target_sha256: [64]u8,
    combined_role_mask_sha256: [64]u8,
    per_conversation: []PerConversationDualResult,
    wall_ms: f64 = 0.0,

    pub fn deinit(self: *DualMaskedSuiteResult) void {
        self.allocator.free(self.model_label);
        for (self.per_conversation) |*c| c.deinit(self.allocator);
        self.allocator.free(self.per_conversation);
        self.per_conversation = &.{};
    }
};

/// Pure CPU dual-masked evaluator over per-window continuation step NLLs and real `ChatTokenRole`
/// slices from `role_masks.bin`. Computes BOTH assistant-content-only NLL/PPL and full-formatted-
/// transcript NLL/PPL strictly separately, guaranteeing zero scoring of `.separator`/`.padding`.
pub fn evaluateDualMaskedStepNlls(
    allocator: std.mem.Allocator,
    model_label: []const u8,
    windows: []const DualEvalWindowInput,
    per_window_step_nlls: []const []const f64,
    include_assistant_eos: bool,
) !DualMaskedSuiteResult {
    if (windows.len == 0) return error.EmptySuite;
    if (windows.len != per_window_step_nlls.len) return error.WindowCountMismatch;

    var per_conv = try allocator.alloc(PerConversationDualResult, windows.len);
    var init_n: usize = 0;
    errdefer {
        for (per_conv[0..init_n]) |*c| c.deinit(allocator);
        allocator.free(per_conv);
    }

    var full_sum: f64 = 0.0;
    var full_toks: usize = 0;
    var asst_sum: f64 = 0.0;
    var asst_toks: usize = 0;
    var excl_toks: usize = 0;
    var conv_full_nll_sum: f64 = 0.0;
    var conv_full_cnt: usize = 0;
    var conv_asst_nll_sum: f64 = 0.0;
    var conv_asst_cnt: usize = 0;

    var tgt_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var rmk_hasher = std.crypto.hash.sha2.Sha256.init(.{});

    for (windows, per_window_step_nlls, 0..) |w, step_nlls, i| {
        if (w.cont_tokens.len != w.cont_roles.len or step_nlls.len != w.cont_roles.len) {
            return error.StepCountMismatch;
        }
        const m = try phase5_corpus.computeDualMaskedNll(step_nlls, w.cont_roles, include_assistant_eos);

        // Sanity invariant: scored + excluded must partition the continuation exactly,
        // and assistant targets must be a strict subset of full-transcript targets.
        if (m.full_transcript_tokens + m.excluded_sep_or_pad_tokens != w.cont_roles.len or
            m.assistant_content_tokens > m.full_transcript_tokens)
        {
            return error.SeparatorOrPaddingScored;
        }

        const t_sha = phase2_eval.hashTokenSliceHex(w.cont_tokens);
        const r_sha = phase5_corpus.hashRoleSliceHex(w.cont_roles);
        tgt_hasher.update(&t_sha);
        rmk_hasher.update(&r_sha);

        if (m.full_transcript_tokens > 0) {
            full_sum += m.full_transcript_nll * @as(f64, @floatFromInt(m.full_transcript_tokens));
            full_toks += m.full_transcript_tokens;
            conv_full_nll_sum += m.full_transcript_nll;
            conv_full_cnt += 1;
        }
        if (m.assistant_content_tokens > 0) {
            asst_sum += m.assistant_content_nll * @as(f64, @floatFromInt(m.assistant_content_tokens));
            asst_toks += m.assistant_content_tokens;
            conv_asst_nll_sum += m.assistant_content_nll;
            conv_asst_cnt += 1;
        }
        excl_toks += m.excluded_sep_or_pad_tokens;

        per_conv[i] = .{
            .window_id = try allocator.dupe(u8, w.window_id),
            .group_key = try allocator.dupe(u8, w.group_key),
            .metrics = m,
            .target_sha256 = t_sha,
            .role_mask_sha256 = r_sha,
        };
        init_n += 1;
    }

    var td: [32]u8 = undefined;
    var rd: [32]u8 = undefined;
    tgt_hasher.final(&td);
    rmk_hasher.final(&rd);

    const full_nll = if (full_toks > 0) full_sum / @as(f64, @floatFromInt(full_toks)) else 0.0;
    const asst_nll = if (asst_toks > 0) asst_sum / @as(f64, @floatFromInt(asst_toks)) else 0.0;
    const mean_conv_full = if (conv_full_cnt > 0) conv_full_nll_sum / @as(f64, @floatFromInt(conv_full_cnt)) else 0.0;
    const mean_conv_asst = if (conv_asst_cnt > 0) conv_asst_nll_sum / @as(f64, @floatFromInt(conv_asst_cnt)) else 0.0;

    return .{
        .allocator = allocator,
        .model_label = try allocator.dupe(u8, model_label),
        .n_conversations = windows.len,
        .include_assistant_eos = include_assistant_eos,
        .full_transcript_nll = full_nll,
        .full_transcript_ppl = if (full_toks > 0) @exp(full_nll) else 0.0,
        .full_transcript_tokens = full_toks,
        .assistant_content_nll = asst_nll,
        .assistant_content_ppl = if (asst_toks > 0) @exp(asst_nll) else 0.0,
        .assistant_content_tokens = asst_toks,
        .excluded_sep_or_pad_tokens = excl_toks,
        .mean_conv_full_nll = mean_conv_full,
        .mean_conv_full_ppl = if (conv_full_cnt > 0) @exp(mean_conv_full) else 0.0,
        .mean_conv_assistant_nll = mean_conv_asst,
        .mean_conv_assistant_ppl = if (conv_asst_cnt > 0) @exp(mean_conv_asst) else 0.0,
        .combined_target_sha256 = phase4_corpus.digestToHex(td),
        .combined_role_mask_sha256 = phase4_corpus.digestToHex(rd),
        .per_conversation = per_conv,
    };
}

pub const DualMaskedPairedComparison = struct {
    assistant_only_gate: phase5_stats.PairedNllGateReport,
    full_transcript_gate: phase5_stats.PairedNllGateReport,
};

/// Computes separate paired cluster-bootstrap statistical gates for assistant-content-only
/// and full-formatted-transcript NLL between Native and a candidate on identical conversations.
pub fn compareDualMaskedSuites(
    allocator: std.mem.Allocator,
    native_res: *const DualMaskedSuiteResult,
    cand_res: *const DualMaskedSuiteResult,
    boot_cfg: phase5_stats.BootstrapConfig,
) !DualMaskedPairedComparison {
    if (native_res.per_conversation.len != cand_res.per_conversation.len or native_res.per_conversation.len == 0) {
        return error.WindowCountMismatch;
    }
    if (!std.mem.eql(u8, &native_res.combined_target_sha256, &cand_res.combined_target_sha256)) {
        return error.TargetSequenceMismatch;
    }
    if (!std.mem.eql(u8, &native_res.combined_role_mask_sha256, &cand_res.combined_role_mask_sha256)) {
        return error.RoleMaskSequenceMismatch;
    }

    var asst_obs: std.ArrayList(phase5_stats.PairedWindowObservation) = .empty;
    defer asst_obs.deinit(allocator);
    var full_obs: std.ArrayList(phase5_stats.PairedWindowObservation) = .empty;
    defer full_obs.deinit(allocator);

    for (native_res.per_conversation, cand_res.per_conversation) |nc, cc| {
        if (!std.mem.eql(u8, &nc.target_sha256, &cc.target_sha256)) return error.TargetSequenceMismatch;
        if (!std.mem.eql(u8, &nc.role_mask_sha256, &cc.role_mask_sha256)) return error.RoleMaskSequenceMismatch;

        if (nc.metrics.assistant_content_tokens > 0) {
            try asst_obs.append(allocator, .{
                .window_id = nc.window_id,
                .group_id = nc.group_key,
                .domain = .chat,
                .native_nll = nc.metrics.assistant_content_nll,
                .candidate_nll = cc.metrics.assistant_content_nll,
                .target_tokens = nc.metrics.assistant_content_tokens,
            });
        }
        if (nc.metrics.full_transcript_tokens > 0) {
            try full_obs.append(allocator, .{
                .window_id = nc.window_id,
                .group_id = nc.group_key,
                .domain = .chat,
                .native_nll = nc.metrics.full_transcript_nll,
                .candidate_nll = cc.metrics.full_transcript_nll,
                .target_tokens = nc.metrics.full_transcript_tokens,
            });
        }
    }

    return .{
        .assistant_only_gate = try phase5_stats.evaluatePairedNll(allocator, asst_obs.items, boot_cfg),
        .full_transcript_gate = try phase5_stats.evaluatePairedNll(allocator, full_obs.items, boot_cfg),
    };
}

/// Formats one machine-readable Phase V JSONL ledger record for `chat_sanity_eval`.
pub fn formatChatSanityLedgerRecord(
    allocator: std.mem.Allocator,
    run_id: []const u8,
    utc: []const u8,
    suite_name: []const u8,
    manifest_sha: [64]u8,
    role_masks_bin_sha: [64]u8,
    chat_format_version: []const u8,
    res: *const DualMaskedSuiteResult,
    paired_opt: ?*const DualMaskedPairedComparison,
) ![]u8 {
    var rec: std.ArrayList(u8) = .empty;
    errdefer rec.deinit(allocator);

    try rec.appendSlice(allocator, "{\"run_id\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, run_id);
    try rec.appendSlice(allocator, ",\"gate\":\"P5-G0.4b\",\"record_kind\":\"chat_sanity_eval\",\"utc\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, utc);
    try rec.appendSlice(allocator, ",\"model\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, res.model_label);
    try rec.appendSlice(allocator, ",\"suite\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, suite_name);
    try rec.appendSlice(allocator, ",\"chat_format_version\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, chat_format_version);
    try rec.print(
        allocator,
        ",\"manifest_sha\":\"{s}\",\"role_masks_bin_sha\":\"{s}\",\"combined_target_sha\":\"{s}\",\"combined_role_mask_sha\":\"{s}\",\"load_drafter\":false,\"include_assistant_eos\":{},\"n_conversations\":{d},\"assistant_content\":{{\"nll\":{d:.6},\"ppl\":{d:.4},\"mean_conv_nll\":{d:.6},\"mean_conv_ppl\":{d:.4},\"tokens\":{d}}},\"full_transcript\":{{\"nll\":{d:.6},\"ppl\":{d:.4},\"mean_conv_nll\":{d:.6},\"mean_conv_ppl\":{d:.4},\"tokens\":{d}}},\"excluded_sep_or_pad_tokens\":{d},\"wall_ms\":{d:.2},\"per_conversation\":[",
        .{
            manifest_sha,
            role_masks_bin_sha,
            res.combined_target_sha256,
            res.combined_role_mask_sha256,
            res.include_assistant_eos,
            res.n_conversations,
            res.assistant_content_nll,
            res.assistant_content_ppl,
            res.mean_conv_assistant_nll,
            res.mean_conv_assistant_ppl,
            res.assistant_content_tokens,
            res.full_transcript_nll,
            res.full_transcript_ppl,
            res.mean_conv_full_nll,
            res.mean_conv_full_ppl,
            res.full_transcript_tokens,
            res.excluded_sep_or_pad_tokens,
            res.wall_ms,
        },
    );
    for (res.per_conversation, 0..) |c, i| {
        if (i > 0) try rec.append(allocator, ',');
        try rec.appendSlice(allocator, "{\"window_id\":");
        try serve.template.appendJsonQuotedString(&rec, allocator, c.window_id);
        try rec.appendSlice(allocator, ",\"group_key\":");
        try serve.template.appendJsonQuotedString(&rec, allocator, c.group_key);
        try rec.print(
            allocator,
            ",\"assistant_nll\":{d:.6},\"assistant_ppl\":{d:.4},\"assistant_tokens\":{d},\"full_nll\":{d:.6},\"full_ppl\":{d:.4},\"full_tokens\":{d},\"excluded_tokens\":{d}}}",
            .{
                c.metrics.assistant_content_nll,
                c.metrics.assistant_content_ppl,
                c.metrics.assistant_content_tokens,
                c.metrics.full_transcript_nll,
                c.metrics.full_transcript_ppl,
                c.metrics.full_transcript_tokens,
                c.metrics.excluded_sep_or_pad_tokens,
            },
        );
    }
    try rec.append(allocator, ']');

    if (paired_opt) |p| {
        const am = p.assistant_only_gate.micro;
        const fm = p.full_transcript_gate.micro;
        try rec.print(
            allocator,
            ",\"paired_vs_native\":{{\"assistant_only\":{{\"d_bar_nats\":{d:.6},\"rel_ppl_pct\":{d:.4},\"ci95_lo_nats\":{d:.6},\"ci95_hi_nats\":{d:.6},\"one_sided_95_hi_nats\":{d:.6},\"passes_5pct\":{},\"passes_1pct\":{},\"n_groups\":{d},\"underpowered\":{}}},\"full_transcript\":{{\"d_bar_nats\":{d:.6},\"rel_ppl_pct\":{d:.4},\"ci95_lo_nats\":{d:.6},\"ci95_hi_nats\":{d:.6},\"one_sided_95_hi_nats\":{d:.6},\"passes_5pct\":{},\"passes_1pct\":{},\"n_groups\":{d},\"underpowered\":{}}}}}",
            .{
                am.d_bar_nats,
                am.rel_ppl_pct,
                am.ci95_lo_nats,
                am.ci95_hi_nats,
                am.one_sided_95_hi_nats,
                am.passes_non_inferiority_5pct,
                am.passes_non_inferiority_1pct,
                am.n_groups,
                am.underpowered,
                fm.d_bar_nats,
                fm.rel_ppl_pct,
                fm.ci95_lo_nats,
                fm.ci95_hi_nats,
                fm.one_sided_95_hi_nats,
                fm.passes_non_inferiority_5pct,
                fm.passes_non_inferiority_1pct,
                fm.n_groups,
                fm.underpowered,
            },
        );
    }
    try rec.append(allocator, '}');
    return rec.toOwnedSlice(allocator);
}

// ============================================================================
// 4. Metal GPU Chat Sanity Evaluation Runner (`--phase5-mode chat_sanity_eval`)
// ============================================================================

pub const ChatSanityEvalConfig = struct {
    hf_dir: []const u8 = "zig-out/hf-cache/Qwen3.8-27B",
    manifest_path: []const u8 = "zig-out/phase5-chat-sanity/dev_chat_sanity_v2_manifest.json",
    suite_name: []const u8 = DEFAULT_CHAT_SANITY_SUITE_V2,
    native_hint8_rfrt_path: ?[]const u8 = null,
    photon_rfrt_path: ?[]const u8 = null,
    ledger_out_path: []const u8 = DEFAULT_PHASE5_LEDGER_PATH,
    run_id: []const u8 = "p5_chat_sanity",
    model_label: []const u8 = "p5_photon",
    include_assistant_eos: bool = false,
    eval_windows_limit: usize = 0,
    native_kv_precision: metal.KvPrecision = .f32,
    native_prefill_chunk: usize = 0,
    // PHOTON runtime options (used only when `photon_rfrt_path != null`)
    gen_mode: generation.GenerationMode = .rec_gen,
    max_context_tokens: usize = 4096,
    recall_k: u32 = 16,
    bg_mode: generation.OneSoftmaxBgMode = .hier_adaptive,
    bg_log_w_bias: f32 = 0.0,
    bg_adaptive_top_m: u32 = 32,
    router_mode: generation.SparseRouterMode = .mean_key_q,
    router_refresh_interval: u32 = 16,
    router_inv_temp: f32 = 4.0,
    router_min_layer_frac: f32 = 0.35,
    use_fused_hint8_decode: bool = true,
    recall_repr_mode: generation.RecallRepresentationMode = .compressed_kv_int8,
    recall_halo_blocks: u32 = 1,
    recall_kv_cache_cap_mib: u32 = 256,
    bootstrap_replicates: usize = phase5_stats.DEFAULT_BOOTSTRAP_REPLICATES,
    seed: u64 = phase5_stats.DEFAULT_BOOTSTRAP_SEED,
    /// Must remain `false` for all Phase V evaluation runs.
    load_drafter: bool = false,
};

fn nllFromLogitsF64(logits: []const f32, target: u32) f64 {
    var m: f64 = -std.math.inf(f64);
    for (logits) |lv| {
        if (@as(f64, lv) > m) m = lv;
    }
    var se: f64 = 0.0;
    for (logits) |lv| se += @exp(@as(f64, lv) - m);
    const lse = m + @log(se);
    return -(@as(f64, logits[@intCast(target)]) - lse);
}

fn readManifestMetaAndGroupKeys(
    allocator: std.mem.Allocator,
    io: Io,
    manifest_path: []const u8,
    suite_name: []const u8,
) !struct { chat_format_version: []u8, group_keys: [][]u8 } {
    const bytes = try Io.Dir.cwd().readFileAlloc(io, manifest_path, allocator, .unlimited);
    defer allocator.free(bytes);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidManifest;
    const root = parsed.value.object;
    const fmt_str = if (root.get("chat_format_version")) |v| switch (v) {
        .string => |s| s,
        else => phase5_corpus.QWEN38_CHAT_FORMAT_VERSION,
    } else phase5_corpus.QWEN38_CHAT_FORMAT_VERSION;

    const suites_obj = (root.get("suites") orelse return error.InvalidManifest).object;
    const suite_arr = (suites_obj.get(suite_name) orelse return error.SuiteNotFound).array;

    var gkeys = try allocator.alloc([]u8, suite_arr.items.len);
    var init_n: usize = 0;
    errdefer {
        for (gkeys[0..init_n]) |g| allocator.free(g);
        allocator.free(gkeys);
    }
    for (suite_arr.items, 0..) |item, i| {
        const obj = item.object;
        const gk = if (obj.get("group_keys")) |v| switch (v) {
            .string => |s| s,
            else => (obj.get("window_id") orelse return error.InvalidManifest).string,
        } else (obj.get("window_id") orelse return error.InvalidManifest).string;
        gkeys[i] = try allocator.dupe(u8, gk);
        init_n += 1;
    }
    return .{
        .chat_format_version = try allocator.dupe(u8, fmt_str),
        .group_keys = gkeys,
    };
}

fn evalDualChatNative(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    rfrt_path: []const u8,
    windows: []const phase5_corpus.LoadedPhase5EvalWindow,
    inputs: []const DualEvalWindowInput,
    cfg: ChatSanityEvalConfig,
) !DualMaskedSuiteResult {
    const t0 = nowNs();
    var q38_kernels = try qwen38.Qwen38KernelLib.init(device);
    defer q38_kernels.deinit();
    var int8_kernels = try Int8KernelLib.init(device);
    defer int8_kernels.deinit();

    var loaded = try qwen38.loadQ38pToMetal(allocator, io, device, rfrt_path, .{
        .verify_checksum = false,
        .load_hybrid_coarse = false,
        .load_mtp = false,
        .load_vision = false,
        .load_drafter = false,
    });
    defer loaded.deinit();

    var max_seq_needed: usize = 128;
    for (windows) |w| {
        max_seq_needed = @max(max_seq_needed, w.prompt_len + w.cont_len + 64);
    }
    const pref_chunk: usize = if (cfg.native_prefill_chunk > 0) cfg.native_prefill_chunk else 512;

    var sess = try qwen38.Qwen38MetalSession.init(allocator, device, photon_kernels, &q38_kernels, &int8_kernels, &loaded.weights, .{
        .max_seq = max_seq_needed,
        .max_prefill_chunk = pref_chunk,
        .kv_precision = cfg.native_kv_precision,
        .use_wy_prefill = true,
        .max_verify_tokens = 1,
    });
    defer sess.deinit();

    const per_step = try allocator.alloc([]f64, windows.len);
    var init_n: usize = 0;
    defer {
        for (per_step[0..init_n]) |s| allocator.free(s);
        allocator.free(per_step);
    }

    for (windows, 0..) |w, wi| {
        const win_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(win_pool);
        const prompt = w.tokens[0..w.prompt_len];
        const cont = w.tokens[w.prompt_len .. w.prompt_len + w.cont_len];

        sess.reset();
        var lg = try sess.prefill(prompt);
        const snlls = try allocator.alloc(f64, w.cont_len);
        per_step[wi] = snlls;
        init_n += 1;

        for (0..w.cont_len) |step| {
            const nll = nllFromLogitsF64(lg, cont[step]);
            if (!std.math.isFinite(nll)) return error.NonFiniteLogits;
            snlls[step] = nll;
            if (step + 1 < w.cont_len) {
                lg = try sess.decodeStep(cont[step]);
            }
        }
    }

    const const_steps = try allocator.alloc([]const f64, windows.len);
    defer allocator.free(const_steps);
    for (per_step, 0..) |s, i| const_steps[i] = s;

    var res = try evaluateDualMaskedStepNlls(
        allocator,
        "native_27b",
        inputs,
        const_steps,
        cfg.include_assistant_eos,
    );
    res.wall_ms = elapsedMs(t0);
    return res;
}

fn evalDualChatPhoton(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    rfrt_path: []const u8,
    windows: []const phase5_corpus.LoadedPhase5EvalWindow,
    inputs: []const DualEvalWindowInput,
    cfg: ChatSanityEvalConfig,
) !DualMaskedSuiteResult {
    const t0 = nowNs();
    var file = try Io.Dir.cwd().openFile(io, rfrt_path, .{ .mode = .read_only });
    defer file.close(io);
    const stat = try file.stat(io);
    const map_len: usize = @intCast(stat.size);
    const raw_map = try std.posix.mmap(null, map_len, .{ .READ = true }, .{ .TYPE = .SHARED }, file.handle, 0);
    defer std.posix.munmap(raw_map);

    var reader = try model.CheckpointReader.openBorrowed(allocator, raw_map);
    defer reader.deinit();
    var gpu_w = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, device, &reader, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    var max_ctx: usize = cfg.max_context_tokens;
    for (windows) |w| {
        max_ctx = @max(max_ctx, w.prompt_len + w.cont_len + 64);
    }

    var sess = try MetalSession.init(allocator, device, photon_kernels, &gpu_w, .{
        .mode = cfg.gen_mode,
        .max_context_tokens = max_ctx,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = cfg.recall_k,
        .one_softmax_bg_mode = cfg.bg_mode,
        .bg_log_w_bias = cfg.bg_log_w_bias,
        .sparse_router_mode = cfg.router_mode,
        .router_seed = cfg.seed,
        .router_refresh_interval = cfg.router_refresh_interval,
        .router_inv_temp = cfg.router_inv_temp,
        .router_min_layer_frac = cfg.router_min_layer_frac,
        .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
        .recall_repr_mode = cfg.recall_repr_mode,
        .recall_halo_blocks = cfg.recall_halo_blocks,
        .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
        .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
    });
    defer sess.deinit();

    const per_step = try allocator.alloc([]f64, windows.len);
    var init_n: usize = 0;
    defer {
        for (per_step[0..init_n]) |s| allocator.free(s);
        allocator.free(per_step);
    }

    for (windows, 0..) |w, wi| {
        const win_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(win_pool);
        const prompt = w.tokens[0..w.prompt_len];
        const cont = w.tokens[w.prompt_len .. w.prompt_len + w.cont_len];

        try sess.prefill(prompt);
        if (cfg.gen_mode == .rec_gen) {
            _ = sess.releaseLowerEncoders();
        }
        const snlls = try allocator.alloc(f64, w.cont_len);
        per_step[wi] = snlls;
        init_n += 1;

        for (0..w.cont_len) |step| {
            const lg = try sess.nextLogits();
            const nll = nllFromLogitsF64(lg, cont[step]);
            if (!std.math.isFinite(nll)) return error.NonFiniteLogits;
            snlls[step] = nll;
            if (step + 1 < w.cont_len) {
                _ = try sess.stepForcedToken(cont[step]);
            }
        }
    }

    const const_steps = try allocator.alloc([]const f64, windows.len);
    defer allocator.free(const_steps);
    for (per_step, 0..) |s, i| const_steps[i] = s;

    var res = try evaluateDualMaskedStepNlls(
        allocator,
        cfg.model_label,
        inputs,
        const_steps,
        cfg.include_assistant_eos,
    );
    res.wall_ms = elapsedMs(t0);
    return res;
}

pub fn runBuildChatSanityCli(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: ChatSanityBuildConfig,
    out: *Io.Writer,
) !void {
    var summary = try buildChatSanitySuite(allocator, io, cfg);
    defer summary.deinit(allocator);

    try out.print(
        \\
        \\=== REFRACT Phase V P5-G0.4b Chat Sanity Suite Built ===
        \\  out_dir:                 {s}
        \\  conversations_selected:  {d} (scanned={d}, prior_p4_loaded={d}, dup_or_prior_skipped={d}, non_dev_skipped={d})
        \\  v2_native_manifest:      {s} (sha={s})
        \\    v2 tokens={d} full_targets={d} assistant_targets={d}
        \\  v1_legacy_manifest:      {s} (sha={s})
        \\    v1 tokens={d} full_targets={d} assistant_targets={d}
        \\
    , .{
        cfg.out_dir,
        summary.conversations_selected,
        summary.trees_scanned,
        summary.prior_p4_docs_loaded,
        summary.prior_or_dup_skipped,
        summary.non_dev_partition_skipped,
        summary.v2_manifest_path,
        summary.v2_manifest_sha256[0..16],
        summary.v2_total_tokens,
        summary.v2_full_target_tokens,
        summary.v2_assistant_target_tokens,
        summary.v1_manifest_path,
        summary.v1_manifest_sha256[0..16],
        summary.v1_total_tokens,
        summary.v1_full_target_tokens,
        summary.v1_assistant_target_tokens,
    });
    try out.flush();
}

/// Runs `--phase5-mode chat_sanity_eval` (strictly `load_drafter = false`, dev partition only,
/// never touching `phase4_ledger.jsonl`), reporting BOTH assistant-content-only NLL/PPL and
/// full-formatted-transcript NLL/PPL separately and appending atomically to the Phase V ledger.
pub fn runChatSanityEvalCli(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: ChatSanityEvalConfig,
    out: *Io.Writer,
) !void {
    if (cfg.load_drafter) return error.DrafterMustBeDisabled;
    try validatePhase5LedgerPath(cfg.ledger_out_path);
    if (cfg.native_hint8_rfrt_path == null and cfg.photon_rfrt_path == null) {
        return error.NoModelConfigured;
    }

    const assets = try phase5_corpus.hashQwen38TokenizerAssets(allocator, io, cfg.hf_dir);
    var suite = try phase5_corpus.loadPhase5EvalSuite(
        allocator,
        io,
        cfg.manifest_path,
        cfg.suite_name,
        assets,
        .dev_tuning,
        null,
    );
    defer suite.deinit();

    const meta = try readManifestMetaAndGroupKeys(allocator, io, cfg.manifest_path, cfg.suite_name);
    defer {
        allocator.free(meta.chat_format_version);
        for (meta.group_keys) |g| allocator.free(g);
        allocator.free(meta.group_keys);
    }

    const n_eval: usize = if (cfg.eval_windows_limit > 0 and cfg.eval_windows_limit < suite.windows.len)
        cfg.eval_windows_limit
    else
        suite.windows.len;
    if (n_eval == 0) return error.EmptySuite;

    const sel_windows = suite.windows[0..n_eval];
    const inputs = try allocator.alloc(DualEvalWindowInput, n_eval);
    defer allocator.free(inputs);
    for (sel_windows, 0..) |w, i| {
        inputs[i] = .{
            .window_id = w.window_id,
            .group_key = if (i < meta.group_keys.len) meta.group_keys[i] else w.window_id,
            .cont_tokens = w.tokens[w.prompt_len .. w.prompt_len + w.cont_len],
            .cont_roles = w.roles[w.prompt_len .. w.prompt_len + w.cont_len],
        };
    }

    var ts_buf: [32]u8 = undefined;
    const utc = utcNowIso8601(&ts_buf);

    try out.print(
        "\n=== REFRACT Phase V P5-G0.4b Dual-Masked Chat Sanity Eval | run_id={s} | suite={s} ({d} convs, fmt={s}, load_drafter=false) ===\n",
        .{ cfg.run_id, suite.suite_name, n_eval, meta.chat_format_version },
    );

    var device = try Device.initDefault();
    defer device.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    var native_res_opt: ?DualMaskedSuiteResult = null;
    defer if (native_res_opt) |*nr| nr.deinit();

    if (cfg.native_hint8_rfrt_path) |npath| {
        native_res_opt = try evalDualChatNative(allocator, io, &device, &photon_kernels, npath, sel_windows, inputs, cfg);
        const nr = &native_res_opt.?;
        try out.print(
            "  [Native 27B] assistant_only: NLL={d:.6} PPL={d:.4} ({d} tok) | full_transcript: NLL={d:.6} PPL={d:.4} ({d} tok) | excl_sep_pad={d}\n",
            .{
                nr.assistant_content_nll,
                nr.assistant_content_ppl,
                nr.assistant_content_tokens,
                nr.full_transcript_nll,
                nr.full_transcript_ppl,
                nr.full_transcript_tokens,
                nr.excluded_sep_or_pad_tokens,
            },
        );
        const line = try formatChatSanityLedgerRecord(
            allocator,
            cfg.run_id,
            utc,
            suite.suite_name,
            suite.manifest_sha256,
            suite.role_masks_bin_sha256,
            meta.chat_format_version,
            nr,
            null,
        );
        defer allocator.free(line);
        try appendPhase5LedgerLine(allocator, io, cfg.ledger_out_path, line);
    }

    if (cfg.photon_rfrt_path) |ppath| {
        var ph_res = try evalDualChatPhoton(allocator, io, &device, &photon_kernels, ppath, sel_windows, inputs, cfg);
        defer ph_res.deinit();

        var paired_opt: ?DualMaskedPairedComparison = null;
        if (native_res_opt) |*nr| {
            paired_opt = try compareDualMaskedSuites(allocator, nr, &ph_res, .{
                .replicates = cfg.bootstrap_replicates,
                .seed = cfg.seed,
            });
        }

        try out.print(
            "  [{s}] assistant_only: NLL={d:.6} PPL={d:.4} ({d} tok) | full_transcript: NLL={d:.6} PPL={d:.4} ({d} tok) | excl_sep_pad={d}\n",
            .{
                ph_res.model_label,
                ph_res.assistant_content_nll,
                ph_res.assistant_content_ppl,
                ph_res.assistant_content_tokens,
                ph_res.full_transcript_nll,
                ph_res.full_transcript_ppl,
                ph_res.full_transcript_tokens,
                ph_res.excluded_sep_or_pad_tokens,
            },
        );
        if (paired_opt) |*p| {
            try out.print(
                "    paired vs Native: assistant d_bar={d:.6} ({d:.2}%, 95%CI=[{d:.2}%, {d:.2}%]) | full d_bar={d:.6} ({d:.2}%, 95%CI=[{d:.2}%, {d:.2}%])\n",
                .{
                    p.assistant_only_gate.micro.d_bar_nats,
                    p.assistant_only_gate.micro.rel_ppl_pct,
                    p.assistant_only_gate.micro.ci95_lo_rel_ppl_pct,
                    p.assistant_only_gate.micro.ci95_hi_rel_ppl_pct,
                    p.full_transcript_gate.micro.d_bar_nats,
                    p.full_transcript_gate.micro.rel_ppl_pct,
                    p.full_transcript_gate.micro.ci95_lo_rel_ppl_pct,
                    p.full_transcript_gate.micro.ci95_hi_rel_ppl_pct,
                },
            );
        }

        const line = try formatChatSanityLedgerRecord(
            allocator,
            cfg.run_id,
            utc,
            suite.suite_name,
            suite.manifest_sha256,
            suite.role_masks_bin_sha256,
            meta.chat_format_version,
            &ph_res,
            if (paired_opt) |*p| p else null,
        );
        defer allocator.free(line);
        try appendPhase5LedgerLine(allocator, io, cfg.ledger_out_path, line);
    }

    try out.flush();
}
