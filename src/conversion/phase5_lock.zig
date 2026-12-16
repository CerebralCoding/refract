const std = @import("std");
const Io = std.Io;
const model = @import("../model/mod.zig");
const generation = @import("../generation/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const serve = @import("../serve/mod.zig");
const phase3_eval = @import("phase3_eval.zig");
const phase4_corpus = @import("phase4_corpus.zig");

pub const PROMOTION_LOCK_SCHEMA_VERSION: u32 = 1;

pub const LockError = error{
    PromotionLockMissing,
    InvalidPromotionLock,
    InvalidSha256Hex,
    LockCanonicalHashMismatch,
    DrafterMustBeDisabled,
    BuildIdentityMismatch,
    NativeCheckpointFullShaMismatch,
    NativeCheckpointManifestShaMismatch,
    CandidateCheckpointFullShaMismatch,
    CandidateCheckpointManifestShaMismatch,
    TokenizerHashMismatch,
    TokenizerConfigHashMismatch,
    ChatTemplateHashMismatch,
    ChatFormatVersionMismatch,
    DevSelectionCriterionMissing,
    DevSelectionCriterionMismatch,
    SourceManifestHashMismatch,
    ConfirmManifestHashMismatch,
    TokenBufferHashMismatch,
    RoleMasksBufferHashMismatch,
    EmptySuiteBinding,
    DuplicateSuiteInLock,
    SuiteNotBoundInLock,
    IncompleteConfirmationSubsetForbidden,
    RoleMaskHashMismatch,
    WindowHashMismatch,
    PromptHashMismatch,
    TargetHashMismatch,
    OperatingPointMismatch,
    RunIdMismatch,
    LedgerPathMismatch,
    Phase4LedgerProtected,
    DuplicateLedgerRunId,
    InvalidLedgerRecord,
    CorruptLedgerTrailingNewline,
    ConfirmationPartitionAccessForbidden,
    UnsupportedRfrtCheckpoint,
};

pub const ExecutionPhase = enum {
    calibration_fit,
    dev_tuning,
    dev_selection,
    confirmation_eval,

    pub fn allowConfirmationPartition(self: ExecutionPhase) bool {
        return self == .confirmation_eval;
    }
};

/// Unconditionally blocks fit, calibration, tuning, and dev-selection phases from
/// opening or accessing the confirmation partition.
pub fn enforcePartitionAccess(phase: ExecutionPhase, partition: phase4_corpus.PartitionKind) LockError!void {
    if (partition == .confirmation and !phase.allowConfirmationPartition()) {
        return error.ConfirmationPartitionAccessForbidden;
    }
}

/// Blocks Phase V confirmation/eval runs from appending into historical Phase II-IV ledgers.
pub fn validatePhase5LedgerPath(path: []const u8) LockError!void {
    if (std.mem.endsWith(u8, path, "phase4_ledger.jsonl") or
        std.mem.endsWith(u8, path, "phase3_ledger.jsonl") or
        std.mem.endsWith(u8, path, "phase2_ledger.jsonl"))
    {
        return error.Phase4LedgerProtected;
    }
}

/// Multi-run master lock policy: allows either exact `expected_run_id` OR a suite/gate-qualified
/// `<expected_run_id>:<non_empty_suffix>` under one master lock while `ledgerContainsRunId`
/// still enforces strict exact-`run_id` uniqueness.
pub fn matchesExpectedRunId(expected_run_id: []const u8, actual_run_id: []const u8) bool {
    if (expected_run_id.len == 0 or actual_run_id.len == 0) return false;
    if (std.mem.eql(u8, expected_run_id, actual_run_id)) return true;
    return actual_run_id.len > expected_run_id.len + 1 and
        std.mem.startsWith(u8, actual_run_id, expected_run_id) and
        actual_run_id[expected_run_id.len] == ':';
}

/// Resolves the canonical `p5_miss_policy` string matching `SessionConfig.effectiveCompressedKvMissPolicy`.
pub fn resolveEffectiveMissPolicyName(
    prefill_mode: generation.session.Phase5PrefillMode,
    router_mode: generation.session.Phase5RouterMode,
    cache_policy: generation.session.Phase5CachePolicy,
    miss_policy: ?generation.session.CompressedKvMissPolicy,
) []const u8 {
    if (miss_policy) |pol| return @tagName(pol);
    if (prefill_mode != .legacy_swa or
        router_mode != .legacy or
        cache_policy != .recency_ring)
    {
        return @tagName(generation.session.CompressedKvMissPolicy.demote_to_bg_summary);
    }
    return @tagName(generation.session.CompressedKvMissPolicy.stateless_halo_fallback);
}

pub fn isValidSha256Hex(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        const is_hex = (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f');
        if (!is_hex) return false;
    }
    return true;
}

pub fn isNonZeroSha256Hex(s: []const u8) bool {
    if (!isValidSha256Hex(s)) return false;
    for (s) |c| {
        if (c != '0') return true;
    }
    return false;
}

pub fn parseSha256Hex(s: []const u8) LockError![64]u8 {
    if (!isNonZeroSha256Hex(s)) return error.InvalidSha256Hex;
    return s[0..64].*;
}

pub const RfrtIdentity = struct {
    full_sha256: [64]u8,
    manifest_sha256: [64]u8,
    byte_size: u64,
    arch_kind: model.schema.RfrtArchKind,
};

/// Computes BOTH the full on-disk RFRT file SHA-256 and the validated RFRT header/manifest
/// trailer SHA-256 for either PHOTON (`photon-hierarchical`) or Native (`qwen38-hybrid-photon`) RFRT files.
pub fn computeRfrtIdentity(
    allocator: std.mem.Allocator,
    io: Io,
    rfrt_path: []const u8,
) !RfrtIdentity {
    var file = try Io.Dir.cwd().openFile(io, rfrt_path, .{ .mode = .read_only });
    defer file.close(io);
    const stat = try file.stat(io);
    const map_len: usize = @intCast(stat.size);
    if (map_len < 48) return error.UnsupportedRfrtCheckpoint;

    var header_prefix: [128]u8 = @splat(0);
    const head_n = @min(map_len, header_prefix.len);
    const got = try file.readPositional(io, &.{header_prefix[0..head_n]}, 0);
    if (got < 48) return error.UnsupportedRfrtCheckpoint;

    const arch = model.schema.peekRfrtArchKind(header_prefix[0..got]) catch return error.UnsupportedRfrtCheckpoint;
    const full_sha = try phase3_eval.hashFileHex(allocator, io, rfrt_path);

    const manifest_sha: [64]u8 = switch (arch) {
        .photon_hierarchical => blk: {
            const raw_map = try std.posix.mmap(
                null,
                map_len,
                .{ .READ = true },
                .{ .TYPE = .SHARED },
                file.handle,
                0,
            );
            defer std.posix.munmap(raw_map);
            var reader = try model.CheckpointReader.openBorrowed(allocator, raw_map);
            defer reader.deinit();
            break :blk phase4_corpus.digestToHex(reader.validated.sha256);
        },
        .qwen38_hybrid_photon => blk: {
            var reader = try qwen38.q38p_io.Q38pReader.open(allocator, io, rfrt_path, true);
            defer reader.deinit();
            break :blk phase4_corpus.digestToHex(reader.sha256);
        },
        .qwen4_moe => return error.UnsupportedRfrtCheckpoint,
    };

    return .{
        .full_sha256 = full_sha,
        .manifest_sha256 = manifest_sha,
        .byte_size = stat.size,
        .arch_kind = arch,
    };
}

pub const SuiteLockEntry = struct {
    suite_name: []const u8,
    window_count: usize,
    prompt_len: usize,
    cont_len: usize,
    role_mask_sha256: [64]u8,
    combined_window_sha256: [64]u8,
    combined_prompt_sha256: [64]u8,
    combined_target_sha256: [64]u8,
    require_full_suite: bool = true,
};

pub const OperatingPointLock = struct {
    prefill_mode: []const u8,
    decode_mode: []const u8,
    swa_window: u32,
    block_size: u32,
    recall_k: u32,
    adaptive_policy: []const u8,
    router_mode: []const u8,
    router_refresh_interval: u32,
    router_inv_temp_milli: i32,
    router_min_layer_frac_milli: i32,
    bg_mode: []const u8,
    bg_adaptive_top_m: u32,
    bg_log_w_bias_milli: i32,
    recall_repr_mode: []const u8,
    recall_halo_blocks: u32,
    recall_kv_cache_cap_mib: u32,
    native_kv_precision: []const u8,
    weight_quantization: []const u8,
    use_fused_hint8_decode: bool,
    recgen_cadence: u32,
    seed: u64,
    measurement_mode: []const u8,
    load_drafter: bool = false,
    p5_group_q: u32 = 32,
    p5_router_mode: []const u8 = "legacy",
    p5_cache_policy: []const u8 = "recency_ring",
    p5_miss_policy: []const u8 = "stateless_halo_fallback",
    release_lower_enc_weights: bool = false,

    pub fn eql(a: OperatingPointLock, b: OperatingPointLock) bool {
        return std.mem.eql(u8, a.prefill_mode, b.prefill_mode) and
            std.mem.eql(u8, a.decode_mode, b.decode_mode) and
            a.swa_window == b.swa_window and
            a.block_size == b.block_size and
            a.recall_k == b.recall_k and
            std.mem.eql(u8, a.adaptive_policy, b.adaptive_policy) and
            std.mem.eql(u8, a.router_mode, b.router_mode) and
            a.router_refresh_interval == b.router_refresh_interval and
            a.router_inv_temp_milli == b.router_inv_temp_milli and
            a.router_min_layer_frac_milli == b.router_min_layer_frac_milli and
            std.mem.eql(u8, a.bg_mode, b.bg_mode) and
            a.bg_adaptive_top_m == b.bg_adaptive_top_m and
            a.bg_log_w_bias_milli == b.bg_log_w_bias_milli and
            std.mem.eql(u8, a.recall_repr_mode, b.recall_repr_mode) and
            a.recall_halo_blocks == b.recall_halo_blocks and
            a.recall_kv_cache_cap_mib == b.recall_kv_cache_cap_mib and
            std.mem.eql(u8, a.native_kv_precision, b.native_kv_precision) and
            std.mem.eql(u8, a.weight_quantization, b.weight_quantization) and
            a.use_fused_hint8_decode == b.use_fused_hint8_decode and
            a.recgen_cadence == b.recgen_cadence and
            a.seed == b.seed and
            std.mem.eql(u8, a.measurement_mode, b.measurement_mode) and
            a.load_drafter == b.load_drafter and
            a.p5_group_q == b.p5_group_q and
            std.mem.eql(u8, a.p5_router_mode, b.p5_router_mode) and
            std.mem.eql(u8, a.p5_cache_policy, b.p5_cache_policy) and
            std.mem.eql(u8, a.p5_miss_policy, b.p5_miss_policy) and
            a.release_lower_enc_weights == b.release_lower_enc_weights;
    }
};

pub const PromotionLockSpec = struct {
    schema_version: u32 = PROMOTION_LOCK_SCHEMA_VERSION,
    // Build provenance (git SHA + build flags AND compiled binary SHA-256 separately)
    build_git_sha: []const u8,
    build_flags: []const u8,
    binary_sha256: [64]u8,
    // Native and candidate RFRT FULL file SHA-256 AND header/manifest SHA-256
    native_rfrt_full_sha256: [64]u8,
    native_rfrt_manifest_sha256: [64]u8,
    candidate_rfrt_full_sha256: [64]u8,
    candidate_rfrt_manifest_sha256: [64]u8,
    // Tokenizer and chat template hashes
    tokenizer_sha256: [64]u8,
    tokenizer_config_sha256: [64]u8,
    chat_template_sha256: [64]u8,
    chat_format_version: []const u8,
    // Dev selection provenance & frozen corpus manifest hashes
    dev_selection_criterion: []const u8,
    source_manifest_sha256: [64]u8,
    confirm_manifest_sha256: [64]u8,
    tokens_bin_sha256: [64]u8,
    role_masks_bin_sha256: [64]u8,
    // Bound confirmation suites
    required_suites: []const SuiteLockEntry,
    // Bound operating point & measurement settings
    op: OperatingPointLock,
    // Expected ledger & run ID binding
    expected_run_id: []const u8,
    expected_ledger_path: []const u8,
};

pub fn validateSpecInvariants(spec: *const PromotionLockSpec) LockError!void {
    if (spec.schema_version != PROMOTION_LOCK_SCHEMA_VERSION) return error.InvalidPromotionLock;
    if (spec.build_git_sha.len < 7) return error.InvalidPromotionLock;
    if (spec.build_flags.len == 0) return error.InvalidPromotionLock;
    if (!isNonZeroSha256Hex(&spec.binary_sha256)) return error.InvalidSha256Hex;
    if (!isNonZeroSha256Hex(&spec.native_rfrt_full_sha256)) return error.InvalidSha256Hex;
    if (!isNonZeroSha256Hex(&spec.native_rfrt_manifest_sha256)) return error.InvalidSha256Hex;
    if (!isNonZeroSha256Hex(&spec.candidate_rfrt_full_sha256)) return error.InvalidSha256Hex;
    if (!isNonZeroSha256Hex(&spec.candidate_rfrt_manifest_sha256)) return error.InvalidSha256Hex;
    if (!isNonZeroSha256Hex(&spec.tokenizer_sha256)) return error.InvalidSha256Hex;
    if (!isNonZeroSha256Hex(&spec.tokenizer_config_sha256)) return error.InvalidSha256Hex;
    if (!isNonZeroSha256Hex(&spec.chat_template_sha256)) return error.InvalidSha256Hex;
    if (spec.chat_format_version.len == 0) return error.InvalidPromotionLock;
    if (spec.dev_selection_criterion.len == 0) return error.DevSelectionCriterionMissing;
    if (!isNonZeroSha256Hex(&spec.source_manifest_sha256)) return error.InvalidSha256Hex;
    if (!isNonZeroSha256Hex(&spec.confirm_manifest_sha256)) return error.InvalidSha256Hex;
    if (!isNonZeroSha256Hex(&spec.tokens_bin_sha256)) return error.InvalidSha256Hex;
    if (!isNonZeroSha256Hex(&spec.role_masks_bin_sha256)) return error.InvalidSha256Hex;
    if (spec.expected_run_id.len == 0) return error.InvalidPromotionLock;
    if (spec.expected_ledger_path.len == 0) return error.InvalidPromotionLock;
    if (spec.op.load_drafter) return error.DrafterMustBeDisabled;
    if (spec.op.prefill_mode.len == 0 or spec.op.decode_mode.len == 0 or
        spec.op.adaptive_policy.len == 0 or spec.op.router_mode.len == 0 or
        spec.op.bg_mode.len == 0 or spec.op.recall_repr_mode.len == 0 or
        spec.op.native_kv_precision.len == 0 or spec.op.weight_quantization.len == 0 or
        spec.op.measurement_mode.len == 0 or spec.op.p5_group_q == 0 or
        spec.op.p5_router_mode.len == 0 or spec.op.p5_cache_policy.len == 0 or
        spec.op.p5_miss_policy.len == 0)
    {
        return error.InvalidPromotionLock;
    }
    if (spec.required_suites.len == 0) return error.EmptySuiteBinding;

    for (spec.required_suites, 0..) |s, i| {
        if (s.suite_name.len == 0 or s.window_count == 0 or s.cont_len == 0) return error.InvalidPromotionLock;
        if (!s.require_full_suite) return error.IncompleteConfirmationSubsetForbidden;
        if (!isNonZeroSha256Hex(&s.role_mask_sha256)) return error.InvalidSha256Hex;
        if (!isNonZeroSha256Hex(&s.combined_window_sha256)) return error.InvalidSha256Hex;
        if (!isNonZeroSha256Hex(&s.combined_prompt_sha256)) return error.InvalidSha256Hex;
        if (!isNonZeroSha256Hex(&s.combined_target_sha256)) return error.InvalidSha256Hex;
        for (spec.required_suites[i + 1 ..]) |other| {
            if (std.mem.eql(u8, s.suite_name, other.suite_name)) return error.DuplicateSuiteInLock;
        }
    }
}

fn appendCanonicalKvStr(out: *std.ArrayList(u8), allocator: std.mem.Allocator, first: *bool, key: []const u8, val: []const u8) !void {
    if (!first.*) try out.append(allocator, ',');
    first.* = false;
    try serve.template.appendJsonQuotedString(out, allocator, key);
    try out.append(allocator, ':');
    try serve.template.appendJsonQuotedString(out, allocator, val);
}

fn appendCanonicalKvInt(out: *std.ArrayList(u8), allocator: std.mem.Allocator, first: *bool, key: []const u8, val: anytype) !void {
    if (!first.*) try out.append(allocator, ',');
    first.* = false;
    try serve.template.appendJsonQuotedString(out, allocator, key);
    try out.print(allocator, ":{d}", .{val});
}

fn appendCanonicalKvBool(out: *std.ArrayList(u8), allocator: std.mem.Allocator, first: *bool, key: []const u8, val: bool) !void {
    if (!first.*) try out.append(allocator, ',');
    first.* = false;
    try serve.template.appendJsonQuotedString(out, allocator, key);
    try out.appendSlice(allocator, if (val) ":true" else ":false");
}

/// Encodes `PromotionLockSpec` as strictly canonical JSON (lexicographically sorted keys,
/// suites sorted by `suite_name`, compact RFC 8785-style representation) and returns bytes + SHA-256 hex.
pub fn encodeCanonicalSpecJson(
    allocator: std.mem.Allocator,
    spec: *const PromotionLockSpec,
) !struct { json: []u8, sha256: [64]u8 } {
    try validateSpecInvariants(spec);

    // Sort a view of suites lexicographically by suite_name so canonical bytes are order-independent.
    const sorted_suites = try allocator.dupe(SuiteLockEntry, spec.required_suites);
    defer allocator.free(sorted_suites);
    std.mem.sort(SuiteLockEntry, sorted_suites, {}, struct {
        fn lt(_: void, a: SuiteLockEntry, b: SuiteLockEntry) bool {
            return std.mem.lessThan(u8, a.suite_name, b.suite_name);
        }
    }.lt);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.append(allocator, '{');
    var f = true;
    try appendCanonicalKvStr(&out, allocator, &f, "binary_sha256", &spec.binary_sha256);
    try appendCanonicalKvStr(&out, allocator, &f, "build_flags", spec.build_flags);
    try appendCanonicalKvStr(&out, allocator, &f, "build_git_sha", spec.build_git_sha);
    try appendCanonicalKvStr(&out, allocator, &f, "candidate_rfrt_full_sha256", &spec.candidate_rfrt_full_sha256);
    try appendCanonicalKvStr(&out, allocator, &f, "candidate_rfrt_manifest_sha256", &spec.candidate_rfrt_manifest_sha256);
    try appendCanonicalKvStr(&out, allocator, &f, "chat_format_version", spec.chat_format_version);
    try appendCanonicalKvStr(&out, allocator, &f, "chat_template_sha256", &spec.chat_template_sha256);
    try appendCanonicalKvStr(&out, allocator, &f, "confirm_manifest_sha256", &spec.confirm_manifest_sha256);
    try appendCanonicalKvStr(&out, allocator, &f, "dev_selection_criterion", spec.dev_selection_criterion);
    try appendCanonicalKvStr(&out, allocator, &f, "expected_ledger_path", spec.expected_ledger_path);
    try appendCanonicalKvStr(&out, allocator, &f, "expected_run_id", spec.expected_run_id);
    try appendCanonicalKvStr(&out, allocator, &f, "native_rfrt_full_sha256", &spec.native_rfrt_full_sha256);
    try appendCanonicalKvStr(&out, allocator, &f, "native_rfrt_manifest_sha256", &spec.native_rfrt_manifest_sha256);

    // "op": {...} (lexicographically sorted keys)
    try out.appendSlice(allocator, ",\"op\":{");
    var opf = true;
    try appendCanonicalKvStr(&out, allocator, &opf, "adaptive_policy", spec.op.adaptive_policy);
    try appendCanonicalKvInt(&out, allocator, &opf, "bg_adaptive_top_m", spec.op.bg_adaptive_top_m);
    try appendCanonicalKvInt(&out, allocator, &opf, "bg_log_w_bias_milli", spec.op.bg_log_w_bias_milli);
    try appendCanonicalKvStr(&out, allocator, &opf, "bg_mode", spec.op.bg_mode);
    try appendCanonicalKvInt(&out, allocator, &opf, "block_size", spec.op.block_size);
    try appendCanonicalKvStr(&out, allocator, &opf, "decode_mode", spec.op.decode_mode);
    try appendCanonicalKvBool(&out, allocator, &opf, "load_drafter", spec.op.load_drafter);
    try appendCanonicalKvStr(&out, allocator, &opf, "measurement_mode", spec.op.measurement_mode);
    try appendCanonicalKvStr(&out, allocator, &opf, "native_kv_precision", spec.op.native_kv_precision);
    try appendCanonicalKvStr(&out, allocator, &opf, "p5_cache_policy", spec.op.p5_cache_policy);
    try appendCanonicalKvInt(&out, allocator, &opf, "p5_group_q", spec.op.p5_group_q);
    try appendCanonicalKvStr(&out, allocator, &opf, "p5_miss_policy", spec.op.p5_miss_policy);
    try appendCanonicalKvStr(&out, allocator, &opf, "p5_router_mode", spec.op.p5_router_mode);
    try appendCanonicalKvStr(&out, allocator, &opf, "prefill_mode", spec.op.prefill_mode);
    try appendCanonicalKvInt(&out, allocator, &opf, "recall_halo_blocks", spec.op.recall_halo_blocks);
    try appendCanonicalKvInt(&out, allocator, &opf, "recall_k", spec.op.recall_k);
    try appendCanonicalKvInt(&out, allocator, &opf, "recall_kv_cache_cap_mib", spec.op.recall_kv_cache_cap_mib);
    try appendCanonicalKvStr(&out, allocator, &opf, "recall_repr_mode", spec.op.recall_repr_mode);
    try appendCanonicalKvInt(&out, allocator, &opf, "recgen_cadence", spec.op.recgen_cadence);
    try appendCanonicalKvBool(&out, allocator, &opf, "release_lower_enc_weights", spec.op.release_lower_enc_weights);
    try appendCanonicalKvInt(&out, allocator, &opf, "router_inv_temp_milli", spec.op.router_inv_temp_milli);
    try appendCanonicalKvInt(&out, allocator, &opf, "router_min_layer_frac_milli", spec.op.router_min_layer_frac_milli);
    try appendCanonicalKvStr(&out, allocator, &opf, "router_mode", spec.op.router_mode);
    try appendCanonicalKvInt(&out, allocator, &opf, "router_refresh_interval", spec.op.router_refresh_interval);
    try appendCanonicalKvInt(&out, allocator, &opf, "seed", spec.op.seed);
    try appendCanonicalKvInt(&out, allocator, &opf, "swa_window", spec.op.swa_window);
    try appendCanonicalKvBool(&out, allocator, &opf, "use_fused_hint8_decode", spec.op.use_fused_hint8_decode);
    try appendCanonicalKvStr(&out, allocator, &opf, "weight_quantization", spec.op.weight_quantization);
    try out.append(allocator, '}');

    // "required_suites": [...]
    try out.appendSlice(allocator, ",\"required_suites\":[");
    for (sorted_suites, 0..) |s, si| {
        if (si > 0) try out.append(allocator, ',');
        try out.append(allocator, '{');
        var sf = true;
        try appendCanonicalKvStr(&out, allocator, &sf, "combined_prompt_sha256", &s.combined_prompt_sha256);
        try appendCanonicalKvStr(&out, allocator, &sf, "combined_target_sha256", &s.combined_target_sha256);
        try appendCanonicalKvStr(&out, allocator, &sf, "combined_window_sha256", &s.combined_window_sha256);
        try appendCanonicalKvInt(&out, allocator, &sf, "cont_len", s.cont_len);
        try appendCanonicalKvInt(&out, allocator, &sf, "prompt_len", s.prompt_len);
        try appendCanonicalKvBool(&out, allocator, &sf, "require_full_suite", s.require_full_suite);
        try appendCanonicalKvStr(&out, allocator, &sf, "role_mask_sha256", &s.role_mask_sha256);
        try appendCanonicalKvStr(&out, allocator, &sf, "suite_name", s.suite_name);
        try appendCanonicalKvInt(&out, allocator, &sf, "window_count", s.window_count);
        try out.append(allocator, '}');
    }
    try out.append(allocator, ']');

    try appendCanonicalKvStr(&out, allocator, &f, "role_masks_bin_sha256", &spec.role_masks_bin_sha256);
    try appendCanonicalKvInt(&out, allocator, &f, "schema_version", spec.schema_version);
    try appendCanonicalKvStr(&out, allocator, &f, "source_manifest_sha256", &spec.source_manifest_sha256);
    try appendCanonicalKvStr(&out, allocator, &f, "tokenizer_config_sha256", &spec.tokenizer_config_sha256);
    try appendCanonicalKvStr(&out, allocator, &f, "tokenizer_sha256", &spec.tokenizer_sha256);
    try appendCanonicalKvStr(&out, allocator, &f, "tokens_bin_sha256", &spec.tokens_bin_sha256);
    try out.append(allocator, '}');

    const json = try out.toOwnedSlice(allocator);
    const sha = phase3_eval.hashBytesHex(json);
    return .{ .json = json, .sha256 = sha };
}

/// Atomically writes `phase5_promotion_lock.json` containing the canonical `spec` and its `canonical_sha256`.
pub fn writePromotionLockFile(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    spec: *const PromotionLockSpec,
) ![64]u8 {
    const canon = try encodeCanonicalSpecJson(allocator, spec);
    defer allocator.free(canon.json);

    var doc: std.ArrayList(u8) = .empty;
    defer doc.deinit(allocator);
    try doc.print(allocator,
        "{{\"canonical_sha256\":\"{s}\",\"schema_version\":{d},\"spec\":{s}}}\n",
        .{ canon.sha256, spec.schema_version, canon.json },
    );

    if (std.fs.path.dirname(out_path)) |parent| {
        try Io.Dir.cwd().createDirPath(io, parent);
    }
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp", .{out_path});
    defer allocator.free(tmp_path);
    {
        var f = try Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, doc.items, 0);
        try f.sync(io);
    }
    try Io.Dir.cwd().rename(tmp_path, Io.Dir.cwd(), out_path, io);
    return canon.sha256;
}

pub const LoadedPromotionLock = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    spec: PromotionLockSpec,
    canonical_sha256: [64]u8,
    file_sha256: [64]u8,

    pub fn deinit(self: *LoadedPromotionLock) void {
        self.arena.deinit();
    }

    pub fn findSuite(self: *const LoadedPromotionLock, suite_name: []const u8) ?SuiteLockEntry {
        for (self.spec.required_suites) |s| {
            if (std.mem.eql(u8, s.suite_name, suite_name)) return s;
        }
        return null;
    }
};

fn reqObj(val: std.json.Value) LockError!std.json.ObjectMap {
    return switch (val) {
        .object => |o| o,
        else => error.InvalidPromotionLock,
    };
}

fn reqStr(obj: std.json.ObjectMap, key: []const u8) LockError![]const u8 {
    const v = obj.get(key) orelse return error.InvalidPromotionLock;
    return switch (v) {
        .string => |s| s,
        else => error.InvalidPromotionLock,
    };
}

fn reqBool(obj: std.json.ObjectMap, key: []const u8) LockError!bool {
    const v = obj.get(key) orelse return error.InvalidPromotionLock;
    return switch (v) {
        .bool => |b| b,
        else => error.InvalidPromotionLock,
    };
}

fn reqU32(obj: std.json.ObjectMap, key: []const u8) LockError!u32 {
    const v = obj.get(key) orelse return error.InvalidPromotionLock;
    return switch (v) {
        .integer => |iv| std.math.cast(u32, iv) orelse return error.InvalidPromotionLock,
        else => error.InvalidPromotionLock,
    };
}

fn reqI32(obj: std.json.ObjectMap, key: []const u8) LockError!i32 {
    const v = obj.get(key) orelse return error.InvalidPromotionLock;
    return switch (v) {
        .integer => |iv| std.math.cast(i32, iv) orelse return error.InvalidPromotionLock,
        else => error.InvalidPromotionLock,
    };
}

fn reqU64(obj: std.json.ObjectMap, key: []const u8) LockError!u64 {
    const v = obj.get(key) orelse return error.InvalidPromotionLock;
    return switch (v) {
        .integer => |iv| std.math.cast(u64, iv) orelse return error.InvalidPromotionLock,
        else => error.InvalidPromotionLock,
    };
}

fn reqUsize(obj: std.json.ObjectMap, key: []const u8) LockError!usize {
    const v = obj.get(key) orelse return error.InvalidPromotionLock;
    return switch (v) {
        .integer => |iv| std.math.cast(usize, iv) orelse return error.InvalidPromotionLock,
        else => error.InvalidPromotionLock,
    };
}

/// Loads `phase5_promotion_lock.json` from disk, fails closed if missing/corrupt,
/// re-canonicalizes `spec`, and verifies its SHA-256 against `canonical_sha256`.
pub fn loadAndVerifyPromotionLockFile(
    allocator: std.mem.Allocator,
    io: Io,
    lock_path: []const u8,
) !LoadedPromotionLock {
    const bytes = Io.Dir.cwd().readFileAlloc(io, lock_path, allocator, .limited(4 * 1024 * 1024)) catch |err| switch (err) {
        error.FileNotFound => return error.PromotionLockMissing,
        else => return err,
    };
    defer allocator.free(bytes);

    return parseAndVerifyPromotionLockBytes(allocator, bytes);
}

pub fn parseAndVerifyPromotionLockBytes(
    allocator: std.mem.Allocator,
    bytes: []const u8,
) !LoadedPromotionLock {
    const file_sha = phase3_eval.hashBytesHex(bytes);

    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();

    const parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{
        .duplicate_field_behavior = .@"error",
    }) catch return error.InvalidPromotionLock;

    const root = try reqObj(parsed.value);
    const declared_canon = try parseSha256Hex(try reqStr(root, "canonical_sha256"));
    const outer_ver = try reqU32(root, "schema_version");
    if (outer_ver != PROMOTION_LOCK_SCHEMA_VERSION) return error.InvalidPromotionLock;

    const sp_obj = try reqObj(root.get("spec") orelse return error.InvalidPromotionLock);
    const op_obj = try reqObj(sp_obj.get("op") orelse return error.InvalidPromotionLock);

    const suites_v = sp_obj.get("required_suites") orelse return error.InvalidPromotionLock;
    const suites_arr = switch (suites_v) {
        .array => |arr| arr.items,
        else => return error.InvalidPromotionLock,
    };
    if (suites_arr.len == 0) return error.EmptySuiteBinding;

    const suites = try a.alloc(SuiteLockEntry, suites_arr.len);
    for (suites_arr, 0..) |item, i| {
        const so = try reqObj(item);
        suites[i] = .{
            .suite_name = try a.dupe(u8, try reqStr(so, "suite_name")),
            .window_count = try reqUsize(so, "window_count"),
            .prompt_len = try reqUsize(so, "prompt_len"),
            .cont_len = try reqUsize(so, "cont_len"),
            .role_mask_sha256 = try parseSha256Hex(try reqStr(so, "role_mask_sha256")),
            .combined_window_sha256 = try parseSha256Hex(try reqStr(so, "combined_window_sha256")),
            .combined_prompt_sha256 = try parseSha256Hex(try reqStr(so, "combined_prompt_sha256")),
            .combined_target_sha256 = try parseSha256Hex(try reqStr(so, "combined_target_sha256")),
            .require_full_suite = try reqBool(so, "require_full_suite"),
        };
    }

    const spec = PromotionLockSpec{
        .schema_version = try reqU32(sp_obj, "schema_version"),
        .build_git_sha = try a.dupe(u8, try reqStr(sp_obj, "build_git_sha")),
        .build_flags = try a.dupe(u8, try reqStr(sp_obj, "build_flags")),
        .binary_sha256 = try parseSha256Hex(try reqStr(sp_obj, "binary_sha256")),
        .native_rfrt_full_sha256 = try parseSha256Hex(try reqStr(sp_obj, "native_rfrt_full_sha256")),
        .native_rfrt_manifest_sha256 = try parseSha256Hex(try reqStr(sp_obj, "native_rfrt_manifest_sha256")),
        .candidate_rfrt_full_sha256 = try parseSha256Hex(try reqStr(sp_obj, "candidate_rfrt_full_sha256")),
        .candidate_rfrt_manifest_sha256 = try parseSha256Hex(try reqStr(sp_obj, "candidate_rfrt_manifest_sha256")),
        .tokenizer_sha256 = try parseSha256Hex(try reqStr(sp_obj, "tokenizer_sha256")),
        .tokenizer_config_sha256 = try parseSha256Hex(try reqStr(sp_obj, "tokenizer_config_sha256")),
        .chat_template_sha256 = try parseSha256Hex(try reqStr(sp_obj, "chat_template_sha256")),
        .chat_format_version = try a.dupe(u8, try reqStr(sp_obj, "chat_format_version")),
        .dev_selection_criterion = try a.dupe(u8, try reqStr(sp_obj, "dev_selection_criterion")),
        .source_manifest_sha256 = try parseSha256Hex(try reqStr(sp_obj, "source_manifest_sha256")),
        .confirm_manifest_sha256 = try parseSha256Hex(try reqStr(sp_obj, "confirm_manifest_sha256")),
        .tokens_bin_sha256 = try parseSha256Hex(try reqStr(sp_obj, "tokens_bin_sha256")),
        .role_masks_bin_sha256 = try parseSha256Hex(try reqStr(sp_obj, "role_masks_bin_sha256")),
        .required_suites = suites,
        .op = .{
            .prefill_mode = try a.dupe(u8, try reqStr(op_obj, "prefill_mode")),
            .decode_mode = try a.dupe(u8, try reqStr(op_obj, "decode_mode")),
            .swa_window = try reqU32(op_obj, "swa_window"),
            .block_size = try reqU32(op_obj, "block_size"),
            .recall_k = try reqU32(op_obj, "recall_k"),
            .adaptive_policy = try a.dupe(u8, try reqStr(op_obj, "adaptive_policy")),
            .router_mode = try a.dupe(u8, try reqStr(op_obj, "router_mode")),
            .router_refresh_interval = try reqU32(op_obj, "router_refresh_interval"),
            .router_inv_temp_milli = try reqI32(op_obj, "router_inv_temp_milli"),
            .router_min_layer_frac_milli = try reqI32(op_obj, "router_min_layer_frac_milli"),
            .bg_mode = try a.dupe(u8, try reqStr(op_obj, "bg_mode")),
            .bg_adaptive_top_m = try reqU32(op_obj, "bg_adaptive_top_m"),
            .bg_log_w_bias_milli = try reqI32(op_obj, "bg_log_w_bias_milli"),
            .recall_repr_mode = try a.dupe(u8, try reqStr(op_obj, "recall_repr_mode")),
            .recall_halo_blocks = try reqU32(op_obj, "recall_halo_blocks"),
            .recall_kv_cache_cap_mib = try reqU32(op_obj, "recall_kv_cache_cap_mib"),
            .native_kv_precision = try a.dupe(u8, try reqStr(op_obj, "native_kv_precision")),
            .weight_quantization = try a.dupe(u8, try reqStr(op_obj, "weight_quantization")),
            .use_fused_hint8_decode = try reqBool(op_obj, "use_fused_hint8_decode"),
            .recgen_cadence = try reqU32(op_obj, "recgen_cadence"),
            .seed = try reqU64(op_obj, "seed"),
            .measurement_mode = try a.dupe(u8, try reqStr(op_obj, "measurement_mode")),
            .load_drafter = try reqBool(op_obj, "load_drafter"),
            .p5_group_q = try reqU32(op_obj, "p5_group_q"),
            .p5_router_mode = try a.dupe(u8, try reqStr(op_obj, "p5_router_mode")),
            .p5_cache_policy = try a.dupe(u8, try reqStr(op_obj, "p5_cache_policy")),
            .p5_miss_policy = try a.dupe(u8, try reqStr(op_obj, "p5_miss_policy")),
            .release_lower_enc_weights = try reqBool(op_obj, "release_lower_enc_weights"),
        },
        .expected_run_id = try a.dupe(u8, try reqStr(sp_obj, "expected_run_id")),
        .expected_ledger_path = try a.dupe(u8, try reqStr(sp_obj, "expected_ledger_path")),
    };

    try validateSpecInvariants(&spec);

    const recanon = try encodeCanonicalSpecJson(allocator, &spec);
    defer allocator.free(recanon.json);
    if (!std.mem.eql(u8, &recanon.sha256, &declared_canon)) {
        return error.LockCanonicalHashMismatch;
    }

    return .{
        .allocator = allocator,
        .arena = arena,
        .spec = spec,
        .canonical_sha256 = declared_canon,
        .file_sha256 = file_sha,
    };
}

pub const ConfirmationRuntimeContext = struct {
    phase: ExecutionPhase = .confirmation_eval,
    partition: phase4_corpus.PartitionKind = .confirmation,
    build_git_sha: []const u8,
    build_flags: []const u8,
    binary_sha256: [64]u8,
    native_rfrt_full_sha256: [64]u8,
    native_rfrt_manifest_sha256: [64]u8,
    candidate_rfrt_full_sha256: [64]u8,
    candidate_rfrt_manifest_sha256: [64]u8,
    tokenizer_sha256: [64]u8,
    tokenizer_config_sha256: [64]u8,
    chat_template_sha256: [64]u8,
    chat_format_version: []const u8,
    dev_selection_criterion: []const u8,
    source_manifest_sha256: [64]u8,
    confirm_manifest_sha256: [64]u8,
    tokens_bin_sha256: [64]u8,
    role_masks_bin_sha256: [64]u8,
    suite_name: []const u8,
    actual_window_count: usize,
    actual_prompt_len: usize,
    actual_cont_len: usize,
    eval_windows_limit: usize = 0,
    per_domain_limit: usize = 0,
    actual_role_mask_sha256: [64]u8,
    actual_combined_window_sha256: [64]u8,
    actual_combined_prompt_sha256: [64]u8,
    actual_combined_target_sha256: [64]u8,
    op: OperatingPointLock,
    run_id: []const u8,
    ledger_path: []const u8,
};

pub const VerifiedConfirmationTicket = struct {
    lock_canonical_sha256: [64]u8,
    confirm_manifest_sha256: [64]u8,
    suite_name: []const u8,
    window_count: usize,
    role_mask_sha256: [64]u8,
    combined_window_sha256: [64]u8,
    combined_prompt_sha256: [64]u8,
    combined_target_sha256: [64]u8,
    run_id: []const u8,
};

/// Verifies every single bound field of `lock` against `ctx` and verifies that
/// `ctx.run_id` has not already been recorded in `ctx.ledger_path`.
/// Fails closed on ANY mismatch or subset attempt.
pub fn verifyConfirmationRuntime(
    allocator: std.mem.Allocator,
    io: Io,
    lock: *const LoadedPromotionLock,
    ctx: *const ConfirmationRuntimeContext,
) !VerifiedConfirmationTicket {
    try enforcePartitionAccess(ctx.phase, ctx.partition);
    if (ctx.partition != .confirmation) return error.InvalidPromotionLock;

    const spec = &lock.spec;
    try validateSpecInvariants(spec);

    // 1. Strictly enforce load_drafter = false in both lock and runtime
    if (spec.op.load_drafter or ctx.op.load_drafter) return error.DrafterMustBeDisabled;

    // 2. Build identity (git SHA + flags + binary SHA-256)
    if (!std.mem.eql(u8, spec.build_git_sha, ctx.build_git_sha) or
        !std.mem.eql(u8, spec.build_flags, ctx.build_flags) or
        !std.mem.eql(u8, &spec.binary_sha256, &ctx.binary_sha256))
    {
        return error.BuildIdentityMismatch;
    }

    // 3. Native and candidate RFRT FULL file SHA-256 AND header/manifest SHA-256
    if (!std.mem.eql(u8, &spec.native_rfrt_full_sha256, &ctx.native_rfrt_full_sha256)) {
        return error.NativeCheckpointFullShaMismatch;
    }
    if (!std.mem.eql(u8, &spec.native_rfrt_manifest_sha256, &ctx.native_rfrt_manifest_sha256)) {
        return error.NativeCheckpointManifestShaMismatch;
    }
    if (!std.mem.eql(u8, &spec.candidate_rfrt_full_sha256, &ctx.candidate_rfrt_full_sha256)) {
        return error.CandidateCheckpointFullShaMismatch;
    }
    if (!std.mem.eql(u8, &spec.candidate_rfrt_manifest_sha256, &ctx.candidate_rfrt_manifest_sha256)) {
        return error.CandidateCheckpointManifestShaMismatch;
    }

    // 4. Tokenizer, tokenizer_config, chat_template, chat format version
    if (!std.mem.eql(u8, &spec.tokenizer_sha256, &ctx.tokenizer_sha256)) return error.TokenizerHashMismatch;
    if (!std.mem.eql(u8, &spec.tokenizer_config_sha256, &ctx.tokenizer_config_sha256)) return error.TokenizerConfigHashMismatch;
    if (!std.mem.eql(u8, &spec.chat_template_sha256, &ctx.chat_template_sha256)) return error.ChatTemplateHashMismatch;
    if (!std.mem.eql(u8, spec.chat_format_version, ctx.chat_format_version)) return error.ChatFormatVersionMismatch;

    // 5. Dev selection criterion & corpus/manifest hashes
    if (ctx.dev_selection_criterion.len == 0) return error.DevSelectionCriterionMissing;
    if (!std.mem.eql(u8, spec.dev_selection_criterion, ctx.dev_selection_criterion)) return error.DevSelectionCriterionMismatch;
    if (!std.mem.eql(u8, &spec.source_manifest_sha256, &ctx.source_manifest_sha256)) return error.SourceManifestHashMismatch;
    if (!std.mem.eql(u8, &spec.confirm_manifest_sha256, &ctx.confirm_manifest_sha256)) return error.ConfirmManifestHashMismatch;
    if (!std.mem.eql(u8, &spec.tokens_bin_sha256, &ctx.tokens_bin_sha256)) return error.TokenBufferHashMismatch;
    if (!std.mem.eql(u8, &spec.role_masks_bin_sha256, &ctx.role_masks_bin_sha256)) return error.RoleMasksBufferHashMismatch;

    // 6. Suite binding & full-suite enforcement (subsets unconditionally forbidden)
    const bound_suite = lock.findSuite(ctx.suite_name) orelse return error.SuiteNotBoundInLock;
    if (ctx.eval_windows_limit != 0 or ctx.per_domain_limit != 0 or
        ctx.actual_window_count != bound_suite.window_count or
        ctx.actual_prompt_len != bound_suite.prompt_len or
        ctx.actual_cont_len != bound_suite.cont_len)
    {
        return error.IncompleteConfirmationSubsetForbidden;
    }
    if (!std.mem.eql(u8, &bound_suite.role_mask_sha256, &ctx.actual_role_mask_sha256)) return error.RoleMaskHashMismatch;
    if (!std.mem.eql(u8, &bound_suite.combined_window_sha256, &ctx.actual_combined_window_sha256)) return error.WindowHashMismatch;
    if (!std.mem.eql(u8, &bound_suite.combined_prompt_sha256, &ctx.actual_combined_prompt_sha256)) return error.PromptHashMismatch;
    if (!std.mem.eql(u8, &bound_suite.combined_target_sha256, &ctx.actual_combined_target_sha256)) return error.TargetHashMismatch;

    // 7. Operating point settings
    if (!spec.op.eql(ctx.op)) return error.OperatingPointMismatch;

    // 8. Run ID & ledger path binding + duplicate run ID rejection
    try validatePhase5LedgerPath(ctx.ledger_path);
    if (!matchesExpectedRunId(spec.expected_run_id, ctx.run_id)) return error.RunIdMismatch;
    if (!std.mem.eql(u8, spec.expected_ledger_path, ctx.ledger_path)) return error.LedgerPathMismatch;
    if (try ledgerContainsRunId(allocator, io, ctx.ledger_path, ctx.run_id)) {
        return error.DuplicateLedgerRunId;
    }

    return .{
        .lock_canonical_sha256 = lock.canonical_sha256,
        .confirm_manifest_sha256 = spec.confirm_manifest_sha256,
        .suite_name = bound_suite.suite_name,
        .window_count = bound_suite.window_count,
        .role_mask_sha256 = bound_suite.role_mask_sha256,
        .combined_window_sha256 = bound_suite.combined_window_sha256,
        .combined_prompt_sha256 = bound_suite.combined_prompt_sha256,
        .combined_target_sha256 = bound_suite.combined_target_sha256,
        .run_id = ctx.run_id,
    };
}

/// Scans an existing JSONL ledger file (if present) for `run_id` and checks newline integrity.
pub fn ledgerContainsRunId(
    allocator: std.mem.Allocator,
    io: Io,
    ledger_path: []const u8,
    run_id: []const u8,
) !bool {
    const existing = Io.Dir.cwd().readFileAlloc(io, ledger_path, allocator, .unlimited) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    defer allocator.free(existing);
    if (existing.len == 0) return false;
    if (existing[existing.len - 1] != '\n') return error.CorruptLedgerTrailingNewline;

    var lit = std.mem.splitScalar(u8, existing, '\n');
    while (lit.next()) |raw_line| {
        if (raw_line.len == 0) continue;
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw_line, .{}) catch return error.InvalidLedgerRecord;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidLedgerRecord;
        if (parsed.value.object.get("run_id")) |rv| {
            if (rv == .string and std.mem.eql(u8, rv.string, run_id)) return true;
        }
    }
    return false;
}

/// Atomic append-only JSONL ledger writer:
/// - Validates `record_json` is a single-line JSON object containing `"run_id"`.
/// - Rejects duplicate `run_id` when `reject_duplicate_run_id` is true.
/// - Preserves every existing byte verbatim (never overwrites or deletes prior records).
/// - Writes via sibling `.tmp` + `fsync` + atomic `rename`.
pub fn appendLedgerLineAtomic(
    allocator: std.mem.Allocator,
    io: Io,
    ledger_path: []const u8,
    record_json: []const u8,
    reject_duplicate_run_id: bool,
) !void {
    if (record_json.len == 0 or
        std.mem.indexOfScalar(u8, record_json, '\n') != null or
        std.mem.indexOfScalar(u8, record_json, '\r') != null)
    {
        return error.InvalidLedgerRecord;
    }

    var parsed_new = std.json.parseFromSlice(std.json.Value, allocator, record_json, .{}) catch return error.InvalidLedgerRecord;
    defer parsed_new.deinit();
    if (parsed_new.value != .object) return error.InvalidLedgerRecord;
    const new_run_id = switch (parsed_new.value.object.get("run_id") orelse return error.InvalidLedgerRecord) {
        .string => |s| if (s.len > 0) s else return error.InvalidLedgerRecord,
        else => return error.InvalidLedgerRecord,
    };

    const existing = Io.Dir.cwd().readFileAlloc(io, ledger_path, allocator, .unlimited) catch |err| switch (err) {
        error.FileNotFound => try allocator.alloc(u8, 0),
        else => return err,
    };
    defer allocator.free(existing);

    if (existing.len > 0) {
        if (existing[existing.len - 1] != '\n') return error.CorruptLedgerTrailingNewline;
        if (reject_duplicate_run_id) {
            var lit = std.mem.splitScalar(u8, existing, '\n');
            while (lit.next()) |raw_line| {
                if (raw_line.len == 0) continue;
                var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw_line, .{}) catch return error.InvalidLedgerRecord;
                defer parsed.deinit();
                if (parsed.value != .object) return error.InvalidLedgerRecord;
                if (parsed.value.object.get("run_id")) |rv| {
                    if (rv == .string and std.mem.eql(u8, rv.string, new_run_id)) {
                        return error.DuplicateLedgerRunId;
                    }
                }
            }
        }
    }

    if (std.fs.path.dirname(ledger_path)) |parent| {
        try Io.Dir.cwd().createDirPath(io, parent);
    }

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, existing.len + record_json.len + 1);
    out.appendSliceAssumeCapacity(existing);
    out.appendSliceAssumeCapacity(record_json);
    out.appendAssumeCapacity('\n');

    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.append.tmp", .{ledger_path});
    defer allocator.free(tmp_path);
    {
        var f = try Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, out.items, 0);
        try f.sync(io);
    }
    try Io.Dir.cwd().rename(tmp_path, Io.Dir.cwd(), ledger_path, io);
}
