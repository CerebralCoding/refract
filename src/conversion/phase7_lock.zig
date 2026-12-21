const std = @import("std");
const Io = std.Io;
const generation = @import("../generation/mod.zig");
const phase3_eval = @import("phase3_eval.zig");
const phase5_lock = @import("phase5_lock.zig");

pub const PHASE7_LOCK_SCHEMA: []const u8 = "phase7_promotion_lock_v1";
pub const PHASE7_LOCK_SCHEMA_VERSION: u32 = 1;
pub const PHASE7_LOCK_VERIFIER_VERSION: []const u8 = "phase7_lock_verifier_v1";
pub const PHASE7_LEDGER_ENVELOPE_SCHEMA: []const u8 = "phase7_ledger_envelope_v1";
pub const MIN_CLUSTER_BOOTSTRAP_REPLICATES: u32 = 10_000;

pub const ROOT_V7_FIELD_COUNT: usize = 4;
pub const SPEC_V7_FIELD_COUNT: usize = @typeInfo(Phase7PromotionLockSpec).@"struct".field_names.len;
pub const OP_V7_FIELD_COUNT: usize = @typeInfo(OperatingPointLockV7).@"struct".field_names.len;
pub const ALLOC_SCOPE_V7_FIELD_COUNT: usize = @typeInfo(AllocationScopeEntryV7).@"struct".field_names.len;
pub const COMPARATOR_V7_FIELD_COUNT: usize = @typeInfo(ComparatorLockV7).@"struct".field_names.len;
pub const SUITE_V7_FIELD_COUNT: usize = @typeInfo(SuiteLockEntryV7).@"struct".field_names.len;
pub const STATS_V7_FIELD_COUNT: usize = @typeInfo(StatisticalMethodLockV7).@"struct".field_names.len;
pub const VERIFIERS_V7_FIELD_COUNT: usize = @typeInfo(VerifierVersionsLockV7).@"struct".field_names.len;
pub const STOPPING_V7_FIELD_COUNT: usize = @typeInfo(StoppingRulesLockV7).@"struct".field_names.len;
pub const LEDGER_ENVELOPE_V7_FIELD_COUNT: usize = @typeInfo(Phase7LedgerEnvelope).@"struct".field_names.len + 2;

pub const LockV7Error = error{
    InvalidPromotionLock,
    UnsupportedSchema,
    CanonicalHashMismatch,
    ProtectedHistoricalPath,
    MissingBuildIdentity,
    InvalidArtifactHash,
    InvalidOperatingPoint,
    InvalidAllocationScope,
    InvalidComparator,
    EmptySuiteBinding,
    InvalidStatisticalMethod,
    InvalidStoppingRules,
    InvalidVerifierVersions,
    OperatingPointMismatch,
    AllocationScopeMismatch,
    ComparatorMismatch,
    BuildIdentityMismatch,
    CheckpointIdentityMismatch,
    CorpusIdentityMismatch,
    RoleMaskMismatch,
    SuiteNotBoundInLock,
    SuiteBindingMismatch,
    RunIdMismatch,
    InvalidLedgerRow,
    LockHashMismatch,
    DuplicateJobReplay,
    LedgerRowOrderViolation,
    JobDigestMismatch,
    MissingRequiredField,
    InvalidEnumValue,
};

pub fn validatePhase7OutputPath(path: []const u8) LockV7Error!void {
    if (path.len == 0) return error.InvalidPromotionLock;
    const protected = [_][]const u8{
        "phase2_ledger.jsonl",
        "phase3_ledger.jsonl",
        "phase4_ledger.jsonl",
        "phase5_ledger.jsonl",
        "phase6_ledger.jsonl",
        "phase5_promotion_lock.json",
        "phase6_promotion_lock.json",
        "phase5_corpus_manifest.json",
        "phase6_corpus_manifest.json",
        "phase5_control_manifest.json",
        "phase6_control_manifest.json",
        "PHASE5_REPORT.md",
        "PHASE5_SPEC.md",
        "PHASE6_SPEC.md",
        "phase6_holdout_manifest.json",
    };
    for (protected) |frag| {
        if (std.mem.indexOf(u8, path, frag) != null) return error.ProtectedHistoricalPath;
    }
}

pub fn sha256Hex(bytes: []const u8) [64]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(bytes);
    var dig: [32]u8 = undefined;
    hasher.final(&dig);
    const digits = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (dig, 0..) |b, i| {
        out[i * 2] = digits[b >> 4];
        out[i * 2 + 1] = digits[b & 0x0f];
    }
    return out;
}

pub fn isNonZeroSha256Hex(s: []const u8) bool {
    return phase5_lock.isNonZeroSha256Hex(s);
}

pub fn isValidSha256Hex(s: []const u8) bool {
    return phase5_lock.isValidSha256Hex(s);
}

fn parseNonZeroSha256(s: []const u8) LockV7Error![64]u8 {
    if (!isNonZeroSha256Hex(s)) return error.InvalidArtifactHash;
    var out: [64]u8 = undefined;
    @memcpy(&out, s);
    return out;
}

fn parseAnySha256(s: []const u8) LockV7Error![64]u8 {
    if (!isValidSha256Hex(s)) return error.InvalidArtifactHash;
    var out: [64]u8 = undefined;
    @memcpy(&out, s);
    return out;
}

pub const OperatingPointLockV7 = struct {
    ablation: []const u8 = "r11",
    retention: []const u8 = "normalized_all_layer",
    sdpa_opt_stage: u8 = 3,
    bg_expand_budget: u32 = 120,
    fast_prefill: bool = true,
    prefill_group_q: u32 = 256,
    p6_prefill_route_q: u32 = 16,
    p6_decode_router_refresh: u32 = 1,
    cap_mib: u32 = 1024,
    kv_prec: []const u8 = "compressed_kv_int8",
    exact_k: u32 = 32,
    shortlist: u32 = 128,
    sub_blocks: u32 = 2,
    pinned_sink: u32 = 1,
    recgen_cadence: u32 = 4,
    swa_window: u32 = 512,
    sticky_gamma_milli: i32 = 850,
    sticky_beta_milli: i32 = 250,
    xlayer_alpha_milli: i32 = 500,
    sticky_resident_only: bool = false,
    strict_causal_invariance: bool = true,

    pub fn validate(self: OperatingPointLockV7) LockV7Error!void {
        if (!self.strict_causal_invariance) return error.InvalidOperatingPoint;
        if (generation.session.P6AblationArm.parse(self.ablation) == null) return error.InvalidEnumValue;
        if (generation.session.P6RetentionPolicy.parse(self.retention) == null) return error.InvalidEnumValue;
        if (self.sdpa_opt_stage > 3) return error.InvalidOperatingPoint;
        if (!generation.session.Phase5PrefillMode.isValidGroupQ(self.prefill_group_q)) return error.InvalidOperatingPoint;
        if (self.p6_prefill_route_q != 0 and (self.prefill_group_q % self.p6_prefill_route_q) != 0) return error.InvalidOperatingPoint;
        if (self.p6_decode_router_refresh == 0) return error.InvalidOperatingPoint;
        if (self.cap_mib == 0 or self.exact_k == 0 or self.shortlist < self.exact_k) return error.InvalidOperatingPoint;
        if (self.sub_blocks != 1 and self.sub_blocks != 2) return error.InvalidOperatingPoint;
        if (self.recgen_cadence == 0 or self.swa_window == 0) return error.InvalidOperatingPoint;
        if (self.prefill_group_q > self.swa_window) return error.InvalidOperatingPoint;
        if (!std.mem.eql(u8, self.kv_prec, "compressed_kv_int8")) return error.InvalidEnumValue;
        if (self.sticky_gamma_milli < 0 or self.sticky_gamma_milli > 1000) return error.InvalidOperatingPoint;
        if (self.sticky_beta_milli < 0) return error.InvalidOperatingPoint;
        if (self.xlayer_alpha_milli < 0 or self.xlayer_alpha_milli > 1000) return error.InvalidOperatingPoint;
    }

    pub fn eql(a: OperatingPointLockV7, b: OperatingPointLockV7) bool {
        return std.mem.eql(u8, a.ablation, b.ablation) and
            std.mem.eql(u8, a.retention, b.retention) and
            a.sdpa_opt_stage == b.sdpa_opt_stage and
            a.bg_expand_budget == b.bg_expand_budget and
            a.fast_prefill == b.fast_prefill and
            a.prefill_group_q == b.prefill_group_q and
            a.p6_prefill_route_q == b.p6_prefill_route_q and
            a.p6_decode_router_refresh == b.p6_decode_router_refresh and
            a.cap_mib == b.cap_mib and
            std.mem.eql(u8, a.kv_prec, b.kv_prec) and
            a.exact_k == b.exact_k and
            a.shortlist == b.shortlist and
            a.sub_blocks == b.sub_blocks and
            a.pinned_sink == b.pinned_sink and
            a.recgen_cadence == b.recgen_cadence and
            a.swa_window == b.swa_window and
            a.sticky_gamma_milli == b.sticky_gamma_milli and
            a.sticky_beta_milli == b.sticky_beta_milli and
            a.xlayer_alpha_milli == b.xlayer_alpha_milli and
            a.sticky_resident_only == b.sticky_resident_only and
            a.strict_causal_invariance == b.strict_causal_invariance;
    }
};

pub const AllocationScopeEntryV7 = struct {
    suite_name: []const u8,
    prompt_len: usize,
    cont_len: usize,
    scored_len: usize,
    last_pos_consumed: usize,
    session_capacity: usize,
    rfrt_limit: usize,
    alloc_padding: usize,

    pub fn validate(self: AllocationScopeEntryV7) LockV7Error!void {
        if (self.suite_name.len == 0) return error.InvalidAllocationScope;
        if (self.prompt_len == 0 or self.cont_len == 0) return error.InvalidAllocationScope;
        const expected_scored = std.math.add(usize, self.prompt_len, self.cont_len) catch return error.InvalidAllocationScope;
        if (self.scored_len != expected_scored) return error.InvalidAllocationScope;
        if (self.last_pos_consumed != expected_scored - 1) return error.InvalidAllocationScope;
        const expected_cap = std.math.add(usize, expected_scored, self.alloc_padding) catch return error.InvalidAllocationScope;
        if (self.session_capacity != expected_cap) return error.InvalidAllocationScope;
        if (self.session_capacity < self.scored_len or self.session_capacity > self.rfrt_limit) return error.InvalidAllocationScope;
        _ = phase3_eval.AllocationScope.resolve(
            self.prompt_len,
            self.cont_len,
            self.session_capacity,
            self.alloc_padding,
            self.rfrt_limit,
            true,
        ) catch return error.InvalidAllocationScope;
    }

    pub fn eql(a: AllocationScopeEntryV7, b: AllocationScopeEntryV7) bool {
        return std.mem.eql(u8, a.suite_name, b.suite_name) and
            a.prompt_len == b.prompt_len and
            a.cont_len == b.cont_len and
            a.scored_len == b.scored_len and
            a.last_pos_consumed == b.last_pos_consumed and
            a.session_capacity == b.session_capacity and
            a.rfrt_limit == b.rfrt_limit and
            a.alloc_padding == b.alloc_padding;
    }
};

pub const ComparatorLockV7 = struct {
    arm_name: []const u8,
    kv_precision: []const u8,
    recall_mode: []const u8,
    recall_top_k: u32,
    prefill_chunk: u32,
    batch_size: u32 = 1,
    load_drafter: bool = false,
    load_mtp: bool = false,
    max_verify_tokens: u32 = 1,
    no_suffix_speculation: bool = true,

    pub fn validate(self: ComparatorLockV7) LockV7Error!void {
        if (self.arm_name.len == 0) return error.InvalidComparator;
        if (!std.mem.eql(u8, self.kv_precision, "i8") and !std.mem.eql(u8, self.kv_precision, "f32")) return error.InvalidComparator;
        if (!std.mem.eql(u8, self.recall_mode, "exact") and !std.mem.eql(u8, self.recall_mode, "dense_vanilla")) return error.InvalidComparator;
        if (self.prefill_chunk == 0) return error.InvalidComparator;
        if (self.batch_size != 1) return error.InvalidComparator;
        if (self.load_drafter or self.load_mtp) return error.InvalidComparator;
        if (self.max_verify_tokens != 1) return error.InvalidComparator;
        if (!self.no_suffix_speculation) return error.InvalidComparator;
    }

    pub fn eql(a: ComparatorLockV7, b: ComparatorLockV7) bool {
        return std.mem.eql(u8, a.arm_name, b.arm_name) and
            std.mem.eql(u8, a.kv_precision, b.kv_precision) and
            std.mem.eql(u8, a.recall_mode, b.recall_mode) and
            a.recall_top_k == b.recall_top_k and
            a.prefill_chunk == b.prefill_chunk and
            a.batch_size == b.batch_size and
            a.load_drafter == b.load_drafter and
            a.load_mtp == b.load_mtp and
            a.max_verify_tokens == b.max_verify_tokens and
            a.no_suffix_speculation == b.no_suffix_speculation;
    }
};

pub const SuiteLockEntryV7 = struct {
    suite_name: []const u8,
    prompt_len: usize,
    cont_len: usize,
    window_count: usize,
    group_count: usize,
    combined_target_sha256: [64]u8,
    role_mask_sha256: [64]u8,
    claimed_scope: []const u8,

    pub fn validate(self: SuiteLockEntryV7) LockV7Error!void {
        if (self.suite_name.len == 0 or self.prompt_len == 0 or self.cont_len == 0) return error.SuiteBindingMismatch;
        if (self.window_count == 0 or self.group_count == 0 or self.group_count > self.window_count) return error.SuiteBindingMismatch;
        if (!isNonZeroSha256Hex(&self.combined_target_sha256)) return error.InvalidArtifactHash;
        if (!isNonZeroSha256Hex(&self.role_mask_sha256)) return error.InvalidArtifactHash;
        if (!std.mem.eql(u8, self.claimed_scope, "confirmatory") and !std.mem.eql(u8, self.claimed_scope, "diagnostic_underpowered")) {
            return error.InvalidEnumValue;
        }
        if (std.mem.eql(u8, self.claimed_scope, "confirmatory") and self.group_count < 8) {
            return error.SuiteBindingMismatch;
        }
    }
};

pub const StatisticalMethodLockV7 = struct {
    name: []const u8 = "cluster_bootstrap_group",
    replicates: u32 = MIN_CLUSTER_BOOTSTRAP_REPLICATES,
    seed: u64 = 2026_1221_0701,

    pub fn validate(self: StatisticalMethodLockV7) LockV7Error!void {
        if (!std.mem.eql(u8, self.name, "cluster_bootstrap_group")) return error.InvalidStatisticalMethod;
        if (self.replicates < MIN_CLUSTER_BOOTSTRAP_REPLICATES) return error.InvalidStatisticalMethod;
    }
};

pub const VerifierVersionsLockV7 = struct {
    needle_generator_version: []const u8 = "phase6_hard_needles_v1",
    capability_verifier_version: []const u8 = "phase6_cap_verifier_v2",
    lock_verifier_version: []const u8 = PHASE7_LOCK_VERIFIER_VERSION,

    pub fn validate(self: VerifierVersionsLockV7) LockV7Error!void {
        if (self.needle_generator_version.len == 0 or self.capability_verifier_version.len == 0) {
            return error.InvalidVerifierVersions;
        }
        if (!std.mem.eql(u8, self.lock_verifier_version, PHASE7_LOCK_VERIFIER_VERSION)) {
            return error.InvalidVerifierVersions;
        }
    }
};

pub const StoppingRulesLockV7 = struct {
    max_confirmatory_runs: u32 = 1,
    no_post_hoc_retuning: bool = true,
    no_subsetting_allowed: bool = true,
    expected_run_id: []const u8,
    expected_ledger_path: []const u8,

    pub fn validate(self: StoppingRulesLockV7) LockV7Error!void {
        if (self.max_confirmatory_runs != 1 or !self.no_post_hoc_retuning or !self.no_subsetting_allowed) {
            return error.InvalidStoppingRules;
        }
        if (self.expected_run_id.len == 0 or self.expected_ledger_path.len == 0) {
            return error.InvalidStoppingRules;
        }
        try validatePhase7OutputPath(self.expected_ledger_path);
    }
};

pub const Phase7PromotionLockSpec = struct {
    operating_point_name: []const u8,
    op: OperatingPointLockV7,
    allocation_scopes: []const AllocationScopeEntryV7,
    native_hybrid_exact: ComparatorLockV7,
    native_vanilla: ComparatorLockV7,
    build_git_sha: []const u8,
    build_flags: []const u8,
    binary_sha256: [64]u8,
    native_rfrt_sha256: [64]u8,
    candidate_rfrt_sha256: [64]u8,
    corpus_manifest_sha256: [64]u8,
    role_masks_bin_sha256: [64]u8,
    tokens_bin_sha256: [64]u8,
    required_suites: []const SuiteLockEntryV7,
    timing_repeats: u32 = 3,
    statistical_method: StatisticalMethodLockV7 = .{},
    verifier_versions: VerifierVersionsLockV7 = .{},
    stopping_rules: StoppingRulesLockV7,

    pub fn validate(self: *const Phase7PromotionLockSpec) LockV7Error!void {
        if (self.operating_point_name.len == 0) return error.InvalidOperatingPoint;
        try self.op.validate();
        try self.native_hybrid_exact.validate();
        try self.native_vanilla.validate();
        if (self.build_git_sha.len < 7 or self.build_flags.len == 0) return error.MissingBuildIdentity;
        if (!isNonZeroSha256Hex(&self.binary_sha256)) return error.InvalidArtifactHash;
        if (!isNonZeroSha256Hex(&self.native_rfrt_sha256)) return error.InvalidArtifactHash;
        if (!isNonZeroSha256Hex(&self.candidate_rfrt_sha256)) return error.InvalidArtifactHash;
        if (!isNonZeroSha256Hex(&self.corpus_manifest_sha256)) return error.InvalidArtifactHash;
        if (!isNonZeroSha256Hex(&self.role_masks_bin_sha256)) return error.InvalidArtifactHash;
        if (!isNonZeroSha256Hex(&self.tokens_bin_sha256)) return error.InvalidArtifactHash;
        if (self.required_suites.len == 0 or self.allocation_scopes.len == 0) return error.EmptySuiteBinding;
        if (self.timing_repeats == 0) return error.InvalidPromotionLock;
        try self.statistical_method.validate();
        try self.verifier_versions.validate();
        try self.stopping_rules.validate();

        for (self.allocation_scopes) |asc| try asc.validate();
        for (self.required_suites) |su| {
            try su.validate();
            var matched = false;
            for (self.allocation_scopes) |asc| {
                if (std.mem.eql(u8, asc.suite_name, su.suite_name) and
                    asc.prompt_len == su.prompt_len and
                    asc.cont_len == su.cont_len)
                {
                    matched = true;
                    break;
                }
            }
            if (!matched) return error.AllocationScopeMismatch;
        }
    }

    pub fn findSuite(self: *const Phase7PromotionLockSpec, name: []const u8) ?SuiteLockEntryV7 {
        for (self.required_suites) |su| {
            if (std.mem.eql(u8, su.suite_name, name)) return su;
        }
        return null;
    }

    pub fn findAllocationScope(self: *const Phase7PromotionLockSpec, name: []const u8) ?AllocationScopeEntryV7 {
        for (self.allocation_scopes) |asc| {
            if (std.mem.eql(u8, asc.suite_name, name)) return asc;
        }
        return null;
    }
};

pub const LoadedPhase7Lock = struct {
    arena: std.heap.ArenaAllocator,
    schema_version: u32,
    canonical_sha256: [64]u8,
    file_sha256: [64]u8,
    spec: Phase7PromotionLockSpec,

    pub fn deinit(self: *LoadedPhase7Lock) void {
        self.arena.deinit();
    }
};

fn appendJsonEscaped(out: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => {
                if (ch < 0x20) {
                    try out.print(allocator, "\\u{x:0>4}", .{@as(u16, ch)});
                } else {
                    try out.append(allocator, ch);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

fn formatComparatorJson(out: *std.ArrayList(u8), allocator: std.mem.Allocator, c: ComparatorLockV7) !void {
    try out.appendSlice(allocator, "{\"arm_name\":");
    try appendJsonEscaped(out, allocator, c.arm_name);
    try out.appendSlice(allocator, ",\"kv_precision\":");
    try appendJsonEscaped(out, allocator, c.kv_precision);
    try out.appendSlice(allocator, ",\"recall_mode\":");
    try appendJsonEscaped(out, allocator, c.recall_mode);
    try out.print(
        allocator,
        ",\"recall_top_k\":{d},\"prefill_chunk\":{d},\"batch_size\":{d},\"load_drafter\":{},\"load_mtp\":{},\"max_verify_tokens\":{d},\"no_suffix_speculation\":{}}}",
        .{
            c.recall_top_k,
            c.prefill_chunk,
            c.batch_size,
            c.load_drafter,
            c.load_mtp,
            c.max_verify_tokens,
            c.no_suffix_speculation,
        },
    );
}

pub fn formatCanonicalSpecJson(allocator: std.mem.Allocator, spec: *const Phase7PromotionLockSpec) ![]u8 {
    try spec.validate();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, "{\"operating_point_name\":");
    try appendJsonEscaped(&out, allocator, spec.operating_point_name);

    const op = spec.op;
    try out.appendSlice(allocator, ",\"op\":{\"ablation\":");
    try appendJsonEscaped(&out, allocator, op.ablation);
    try out.appendSlice(allocator, ",\"retention\":");
    try appendJsonEscaped(&out, allocator, op.retention);
    try out.print(
        allocator,
        ",\"sdpa_opt_stage\":{d},\"bg_expand_budget\":{d},\"fast_prefill\":{},\"prefill_group_q\":{d},\"p6_prefill_route_q\":{d},\"p6_decode_router_refresh\":{d},\"cap_mib\":{d},\"kv_prec\":",
        .{
            op.sdpa_opt_stage,
            op.bg_expand_budget,
            op.fast_prefill,
            op.prefill_group_q,
            op.p6_prefill_route_q,
            op.p6_decode_router_refresh,
            op.cap_mib,
        },
    );
    try appendJsonEscaped(&out, allocator, op.kv_prec);
    try out.print(
        allocator,
        ",\"exact_k\":{d},\"shortlist\":{d},\"sub_blocks\":{d},\"pinned_sink\":{d},\"recgen_cadence\":{d},\"swa_window\":{d},\"sticky_gamma_milli\":{d},\"sticky_beta_milli\":{d},\"xlayer_alpha_milli\":{d},\"sticky_resident_only\":{},\"strict_causal_invariance\":{}}}",
        .{
            op.exact_k,
            op.shortlist,
            op.sub_blocks,
            op.pinned_sink,
            op.recgen_cadence,
            op.swa_window,
            op.sticky_gamma_milli,
            op.sticky_beta_milli,
            op.xlayer_alpha_milli,
            op.sticky_resident_only,
            op.strict_causal_invariance,
        },
    );

    try out.appendSlice(allocator, ",\"allocation_scopes\":[");
    for (spec.allocation_scopes, 0..) |asc, i| {
        if (i > 0) try out.append(allocator, ',');
        try out.appendSlice(allocator, "{\"suite_name\":");
        try appendJsonEscaped(&out, allocator, asc.suite_name);
        try out.print(
            allocator,
            ",\"prompt_len\":{d},\"cont_len\":{d},\"scored_len\":{d},\"last_pos_consumed\":{d},\"session_capacity\":{d},\"rfrt_limit\":{d},\"alloc_padding\":{d}}}",
            .{
                asc.prompt_len,
                asc.cont_len,
                asc.scored_len,
                asc.last_pos_consumed,
                asc.session_capacity,
                asc.rfrt_limit,
                asc.alloc_padding,
            },
        );
    }
    try out.appendSlice(allocator, "],\"native_hybrid_exact\":");
    try formatComparatorJson(&out, allocator, spec.native_hybrid_exact);
    try out.appendSlice(allocator, ",\"native_vanilla\":");
    try formatComparatorJson(&out, allocator, spec.native_vanilla);

    try out.appendSlice(allocator, ",\"build_git_sha\":");
    try appendJsonEscaped(&out, allocator, spec.build_git_sha);
    try out.appendSlice(allocator, ",\"build_flags\":");
    try appendJsonEscaped(&out, allocator, spec.build_flags);
    try out.print(
        allocator,
        ",\"binary_sha256\":\"{s}\",\"native_rfrt_sha256\":\"{s}\",\"candidate_rfrt_sha256\":\"{s}\",\"corpus_manifest_sha256\":\"{s}\",\"role_masks_bin_sha256\":\"{s}\",\"tokens_bin_sha256\":\"{s}\"",
        .{
            spec.binary_sha256,
            spec.native_rfrt_sha256,
            spec.candidate_rfrt_sha256,
            spec.corpus_manifest_sha256,
            spec.role_masks_bin_sha256,
            spec.tokens_bin_sha256,
        },
    );

    try out.appendSlice(allocator, ",\"required_suites\":[");
    for (spec.required_suites, 0..) |su, i| {
        if (i > 0) try out.append(allocator, ',');
        try out.appendSlice(allocator, "{\"suite_name\":");
        try appendJsonEscaped(&out, allocator, su.suite_name);
        try out.print(
            allocator,
            ",\"prompt_len\":{d},\"cont_len\":{d},\"window_count\":{d},\"group_count\":{d},\"combined_target_sha256\":\"{s}\",\"role_mask_sha256\":\"{s}\",\"claimed_scope\":",
            .{
                su.prompt_len,
                su.cont_len,
                su.window_count,
                su.group_count,
                su.combined_target_sha256,
                su.role_mask_sha256,
            },
        );
        try appendJsonEscaped(&out, allocator, su.claimed_scope);
        try out.append(allocator, '}');
    }

    try out.print(allocator, "],\"timing_repeats\":{d},\"statistical_method\":{{\"name\":", .{spec.timing_repeats});
    try appendJsonEscaped(&out, allocator, spec.statistical_method.name);
    try out.print(
        allocator,
        ",\"replicates\":{d},\"seed\":{d}}},\"verifier_versions\":{{\"needle_generator_version\":",
        .{ spec.statistical_method.replicates, spec.statistical_method.seed },
    );
    try appendJsonEscaped(&out, allocator, spec.verifier_versions.needle_generator_version);
    try out.appendSlice(allocator, ",\"capability_verifier_version\":");
    try appendJsonEscaped(&out, allocator, spec.verifier_versions.capability_verifier_version);
    try out.appendSlice(allocator, ",\"lock_verifier_version\":");
    try appendJsonEscaped(&out, allocator, spec.verifier_versions.lock_verifier_version);

    try out.print(
        allocator,
        "}},\"stopping_rules\":{{\"max_confirmatory_runs\":{d},\"no_post_hoc_retuning\":{},\"no_subsetting_allowed\":{},\"expected_run_id\":",
        .{
            spec.stopping_rules.max_confirmatory_runs,
            spec.stopping_rules.no_post_hoc_retuning,
            spec.stopping_rules.no_subsetting_allowed,
        },
    );
    try appendJsonEscaped(&out, allocator, spec.stopping_rules.expected_run_id);
    try out.appendSlice(allocator, ",\"expected_ledger_path\":");
    try appendJsonEscaped(&out, allocator, spec.stopping_rules.expected_ledger_path);
    try out.appendSlice(allocator, "}}");

    return try out.toOwnedSlice(allocator);
}

pub fn computeCanonicalSpecSha256(allocator: std.mem.Allocator, spec: *const Phase7PromotionLockSpec) ![64]u8 {
    const canon = try formatCanonicalSpecJson(allocator, spec);
    defer allocator.free(canon);
    return sha256Hex(canon);
}

pub fn formatSealedLockJson(allocator: std.mem.Allocator, spec: *const Phase7PromotionLockSpec) ![]u8 {
    const canon = try formatCanonicalSpecJson(allocator, spec);
    defer allocator.free(canon);
    const digest = sha256Hex(canon);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.print(
        allocator,
        "{{\"schema\":\"{s}\",\"schema_version\":{d},\"canonical_sha256\":\"{s}\",\"spec\":{s}}}\n",
        .{ PHASE7_LOCK_SCHEMA, PHASE7_LOCK_SCHEMA_VERSION, digest, canon },
    );
    return try out.toOwnedSlice(allocator);
}

// ============================================================================
// Fail-Closed JSON Parsers
// ============================================================================

fn reqObj(v: std.json.Value) LockV7Error!std.json.ObjectMap {
    return switch (v) {
        .object => |o| o,
        else => error.InvalidPromotionLock,
    };
}

fn reqArr(o: std.json.ObjectMap, key: []const u8) LockV7Error![]const std.json.Value {
    const v = o.get(key) orelse return error.MissingRequiredField;
    return switch (v) {
        .array => |a| a.items,
        else => error.InvalidPromotionLock,
    };
}

fn reqStr(o: std.json.ObjectMap, key: []const u8) LockV7Error![]const u8 {
    const v = o.get(key) orelse return error.MissingRequiredField;
    return switch (v) {
        .string => |s| s,
        else => error.InvalidPromotionLock,
    };
}

fn reqBool(o: std.json.ObjectMap, key: []const u8) LockV7Error!bool {
    const v = o.get(key) orelse return error.MissingRequiredField;
    return switch (v) {
        .bool => |b| b,
        else => error.InvalidPromotionLock,
    };
}

fn reqU64(o: std.json.ObjectMap, key: []const u8) LockV7Error!u64 {
    const v = o.get(key) orelse return error.MissingRequiredField;
    return switch (v) {
        .integer => |n| std.math.cast(u64, n) orelse error.InvalidPromotionLock,
        else => error.InvalidPromotionLock,
    };
}

fn reqU32(o: std.json.ObjectMap, key: []const u8) LockV7Error!u32 {
    const n = try reqU64(o, key);
    return std.math.cast(u32, n) orelse error.InvalidPromotionLock;
}

fn reqU8(o: std.json.ObjectMap, key: []const u8) LockV7Error!u8 {
    const n = try reqU64(o, key);
    return std.math.cast(u8, n) orelse error.InvalidPromotionLock;
}

fn reqI32(o: std.json.ObjectMap, key: []const u8) LockV7Error!i32 {
    const v = o.get(key) orelse return error.MissingRequiredField;
    return switch (v) {
        .integer => |n| std.math.cast(i32, n) orelse error.InvalidPromotionLock,
        else => error.InvalidPromotionLock,
    };
}

fn reqUsize(o: std.json.ObjectMap, key: []const u8) LockV7Error!usize {
    const n = try reqU64(o, key);
    return std.math.cast(usize, n) orelse error.InvalidPromotionLock;
}

fn parseComparator(arena: std.mem.Allocator, v: std.json.Value) !ComparatorLockV7 {
    const o = try reqObj(v);
    if (o.count() != COMPARATOR_V7_FIELD_COUNT) return error.InvalidComparator;
    return .{
        .arm_name = try arena.dupe(u8, try reqStr(o, "arm_name")),
        .kv_precision = try arena.dupe(u8, try reqStr(o, "kv_precision")),
        .recall_mode = try arena.dupe(u8, try reqStr(o, "recall_mode")),
        .recall_top_k = try reqU32(o, "recall_top_k"),
        .prefill_chunk = try reqU32(o, "prefill_chunk"),
        .batch_size = try reqU32(o, "batch_size"),
        .load_drafter = try reqBool(o, "load_drafter"),
        .load_mtp = try reqBool(o, "load_mtp"),
        .max_verify_tokens = try reqU32(o, "max_verify_tokens"),
        .no_suffix_speculation = try reqBool(o, "no_suffix_speculation"),
    };
}

pub fn verifyPhase7LockJson(allocator: std.mem.Allocator, bytes: []const u8) !LoadedPhase7Lock {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const aa = arena.allocator();

    const parsed = std.json.parseFromSlice(std.json.Value, aa, bytes, .{
        .duplicate_field_behavior = .@"error",
    }) catch return error.InvalidPromotionLock;

    const root = try reqObj(parsed.value);
    if (root.count() != ROOT_V7_FIELD_COUNT) return error.InvalidPromotionLock;

    const schema_s = try reqStr(root, "schema");
    const ver = try reqU32(root, "schema_version");
    if (!std.mem.eql(u8, schema_s, PHASE7_LOCK_SCHEMA) or ver != PHASE7_LOCK_SCHEMA_VERSION) {
        return error.UnsupportedSchema;
    }
    const claimed_sha = try parseNonZeroSha256(try reqStr(root, "canonical_sha256"));
    const spec_obj = try reqObj(root.get("spec") orelse return error.MissingRequiredField);
    if (spec_obj.count() != SPEC_V7_FIELD_COUNT) return error.InvalidPromotionLock;

    const op_obj = try reqObj(spec_obj.get("op") orelse return error.MissingRequiredField);
    if (op_obj.count() != OP_V7_FIELD_COUNT) return error.InvalidOperatingPoint;

    const op = OperatingPointLockV7{
        .ablation = try aa.dupe(u8, try reqStr(op_obj, "ablation")),
        .retention = try aa.dupe(u8, try reqStr(op_obj, "retention")),
        .sdpa_opt_stage = try reqU8(op_obj, "sdpa_opt_stage"),
        .bg_expand_budget = try reqU32(op_obj, "bg_expand_budget"),
        .fast_prefill = try reqBool(op_obj, "fast_prefill"),
        .prefill_group_q = try reqU32(op_obj, "prefill_group_q"),
        .p6_prefill_route_q = try reqU32(op_obj, "p6_prefill_route_q"),
        .p6_decode_router_refresh = try reqU32(op_obj, "p6_decode_router_refresh"),
        .cap_mib = try reqU32(op_obj, "cap_mib"),
        .kv_prec = try aa.dupe(u8, try reqStr(op_obj, "kv_prec")),
        .exact_k = try reqU32(op_obj, "exact_k"),
        .shortlist = try reqU32(op_obj, "shortlist"),
        .sub_blocks = try reqU32(op_obj, "sub_blocks"),
        .pinned_sink = try reqU32(op_obj, "pinned_sink"),
        .recgen_cadence = try reqU32(op_obj, "recgen_cadence"),
        .swa_window = try reqU32(op_obj, "swa_window"),
        .sticky_gamma_milli = try reqI32(op_obj, "sticky_gamma_milli"),
        .sticky_beta_milli = try reqI32(op_obj, "sticky_beta_milli"),
        .xlayer_alpha_milli = try reqI32(op_obj, "xlayer_alpha_milli"),
        .sticky_resident_only = try reqBool(op_obj, "sticky_resident_only"),
        .strict_causal_invariance = try reqBool(op_obj, "strict_causal_invariance"),
    };

    const alloc_arr = try reqArr(spec_obj, "allocation_scopes");
    const alloc_scopes = try aa.alloc(AllocationScopeEntryV7, alloc_arr.len);
    for (alloc_arr, 0..) |item, i| {
        const ao = try reqObj(item);
        if (ao.count() != ALLOC_SCOPE_V7_FIELD_COUNT) return error.InvalidAllocationScope;
        alloc_scopes[i] = .{
            .suite_name = try aa.dupe(u8, try reqStr(ao, "suite_name")),
            .prompt_len = try reqUsize(ao, "prompt_len"),
            .cont_len = try reqUsize(ao, "cont_len"),
            .scored_len = try reqUsize(ao, "scored_len"),
            .last_pos_consumed = try reqUsize(ao, "last_pos_consumed"),
            .session_capacity = try reqUsize(ao, "session_capacity"),
            .rfrt_limit = try reqUsize(ao, "rfrt_limit"),
            .alloc_padding = try reqUsize(ao, "alloc_padding"),
        };
    }

    const nat_hyb = try parseComparator(aa, spec_obj.get("native_hybrid_exact") orelse return error.MissingRequiredField);
    const nat_van = try parseComparator(aa, spec_obj.get("native_vanilla") orelse return error.MissingRequiredField);

    const su_arr = try reqArr(spec_obj, "required_suites");
    const suites = try aa.alloc(SuiteLockEntryV7, su_arr.len);
    for (su_arr, 0..) |item, i| {
        const so = try reqObj(item);
        if (so.count() != SUITE_V7_FIELD_COUNT) return error.SuiteBindingMismatch;
        suites[i] = .{
            .suite_name = try aa.dupe(u8, try reqStr(so, "suite_name")),
            .prompt_len = try reqUsize(so, "prompt_len"),
            .cont_len = try reqUsize(so, "cont_len"),
            .window_count = try reqUsize(so, "window_count"),
            .group_count = try reqUsize(so, "group_count"),
            .combined_target_sha256 = try parseNonZeroSha256(try reqStr(so, "combined_target_sha256")),
            .role_mask_sha256 = try parseNonZeroSha256(try reqStr(so, "role_mask_sha256")),
            .claimed_scope = try aa.dupe(u8, try reqStr(so, "claimed_scope")),
        };
    }

    const st_obj = try reqObj(spec_obj.get("statistical_method") orelse return error.MissingRequiredField);
    if (st_obj.count() != STATS_V7_FIELD_COUNT) return error.InvalidStatisticalMethod;
    const vv_obj = try reqObj(spec_obj.get("verifier_versions") orelse return error.MissingRequiredField);
    if (vv_obj.count() != VERIFIERS_V7_FIELD_COUNT) return error.InvalidVerifierVersions;
    const sr_obj = try reqObj(spec_obj.get("stopping_rules") orelse return error.MissingRequiredField);
    if (sr_obj.count() != STOPPING_V7_FIELD_COUNT) return error.InvalidStoppingRules;

    const spec = Phase7PromotionLockSpec{
        .operating_point_name = try aa.dupe(u8, try reqStr(spec_obj, "operating_point_name")),
        .op = op,
        .allocation_scopes = alloc_scopes,
        .native_hybrid_exact = nat_hyb,
        .native_vanilla = nat_van,
        .build_git_sha = try aa.dupe(u8, try reqStr(spec_obj, "build_git_sha")),
        .build_flags = try aa.dupe(u8, try reqStr(spec_obj, "build_flags")),
        .binary_sha256 = try parseNonZeroSha256(try reqStr(spec_obj, "binary_sha256")),
        .native_rfrt_sha256 = try parseNonZeroSha256(try reqStr(spec_obj, "native_rfrt_sha256")),
        .candidate_rfrt_sha256 = try parseNonZeroSha256(try reqStr(spec_obj, "candidate_rfrt_sha256")),
        .corpus_manifest_sha256 = try parseNonZeroSha256(try reqStr(spec_obj, "corpus_manifest_sha256")),
        .role_masks_bin_sha256 = try parseNonZeroSha256(try reqStr(spec_obj, "role_masks_bin_sha256")),
        .tokens_bin_sha256 = try parseNonZeroSha256(try reqStr(spec_obj, "tokens_bin_sha256")),
        .required_suites = suites,
        .timing_repeats = try reqU32(spec_obj, "timing_repeats"),
        .statistical_method = .{
            .name = try aa.dupe(u8, try reqStr(st_obj, "name")),
            .replicates = try reqU32(st_obj, "replicates"),
            .seed = try reqU64(st_obj, "seed"),
        },
        .verifier_versions = .{
            .needle_generator_version = try aa.dupe(u8, try reqStr(vv_obj, "needle_generator_version")),
            .capability_verifier_version = try aa.dupe(u8, try reqStr(vv_obj, "capability_verifier_version")),
            .lock_verifier_version = try aa.dupe(u8, try reqStr(vv_obj, "lock_verifier_version")),
        },
        .stopping_rules = .{
            .max_confirmatory_runs = try reqU32(sr_obj, "max_confirmatory_runs"),
            .no_post_hoc_retuning = try reqBool(sr_obj, "no_post_hoc_retuning"),
            .no_subsetting_allowed = try reqBool(sr_obj, "no_subsetting_allowed"),
            .expected_run_id = try aa.dupe(u8, try reqStr(sr_obj, "expected_run_id")),
            .expected_ledger_path = try aa.dupe(u8, try reqStr(sr_obj, "expected_ledger_path")),
        },
    };

    try spec.validate();
    const computed_sha = try computeCanonicalSpecSha256(allocator, &spec);
    if (!std.mem.eql(u8, &computed_sha, &claimed_sha)) {
        return error.CanonicalHashMismatch;
    }

    return .{
        .arena = arena,
        .schema_version = ver,
        .canonical_sha256 = computed_sha,
        .file_sha256 = sha256Hex(bytes),
        .spec = spec,
    };
}

pub fn loadAndVerifyPhase7LockFile(allocator: std.mem.Allocator, io: Io, path: []const u8) !LoadedPhase7Lock {
    const bytes = try Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(bytes);
    return try verifyPhase7LockJson(allocator, bytes);
}

// ============================================================================
// Live Runtime Context Verification Against Lock v1
// ============================================================================

pub const Phase7RuntimeContext = struct {
    op: OperatingPointLockV7,
    allocation_scope: AllocationScopeEntryV7,
    active_comparator: ComparatorLockV7,
    build_git_sha: []const u8,
    binary_sha256: [64]u8,
    native_rfrt_sha256: [64]u8,
    candidate_rfrt_sha256: [64]u8,
    corpus_manifest_sha256: [64]u8,
    role_masks_bin_sha256: [64]u8,
    tokens_bin_sha256: [64]u8,
    suite_name: []const u8,
    window_count: usize,
    group_count: usize,
    combined_target_sha256: [64]u8,
    role_mask_sha256: [64]u8,
    run_id: []const u8,
};

pub fn verifyPhase7RuntimeContext(
    lock: *const LoadedPhase7Lock,
    ctx: *const Phase7RuntimeContext,
) LockV7Error!void {
    const s = &lock.spec;
    if (!s.op.eql(ctx.op)) return error.OperatingPointMismatch;
    if (!std.mem.eql(u8, s.build_git_sha, ctx.build_git_sha)) return error.BuildIdentityMismatch;
    if (!std.mem.eql(u8, &s.binary_sha256, &ctx.binary_sha256)) return error.BuildIdentityMismatch;
    if (!std.mem.eql(u8, &s.native_rfrt_sha256, &ctx.native_rfrt_sha256)) return error.CheckpointIdentityMismatch;
    if (!std.mem.eql(u8, &s.candidate_rfrt_sha256, &ctx.candidate_rfrt_sha256)) return error.CheckpointIdentityMismatch;
    if (!std.mem.eql(u8, &s.corpus_manifest_sha256, &ctx.corpus_manifest_sha256)) return error.CorpusIdentityMismatch;
    if (!std.mem.eql(u8, &s.tokens_bin_sha256, &ctx.tokens_bin_sha256)) return error.CorpusIdentityMismatch;
    if (!std.mem.eql(u8, &s.role_masks_bin_sha256, &ctx.role_masks_bin_sha256)) return error.RoleMaskMismatch;
    if (!std.mem.eql(u8, s.stopping_rules.expected_run_id, ctx.run_id)) return error.RunIdMismatch;

    const comp_ok = s.native_hybrid_exact.eql(ctx.active_comparator) or s.native_vanilla.eql(ctx.active_comparator);
    if (!comp_ok) return error.ComparatorMismatch;

    const su = s.findSuite(ctx.suite_name) orelse return error.SuiteNotBoundInLock;
    if (ctx.window_count != su.window_count or ctx.group_count != su.group_count) return error.SuiteBindingMismatch;
    if (!std.mem.eql(u8, &ctx.combined_target_sha256, &su.combined_target_sha256)) return error.SuiteBindingMismatch;
    if (!std.mem.eql(u8, &ctx.role_mask_sha256, &su.role_mask_sha256)) return error.RoleMaskMismatch;

    const asc = s.findAllocationScope(ctx.suite_name) orelse return error.AllocationScopeMismatch;
    if (!asc.eql(ctx.allocation_scope)) return error.AllocationScopeMismatch;
}

// ============================================================================
// Unified Phase VII Ledger Envelope & Append-Only Chain Verifier
// ============================================================================

pub const ZERO_SHA256_HEX: [64]u8 = @splat('0');

pub const Phase7LedgerEnvelope = struct {
    row_index: usize,
    prev_row_sha256: [64]u8 = ZERO_SHA256_HEX,
    run_id: []const u8,
    job_id: []const u8,
    gate: []const u8,
    utc: []const u8,
    arm: []const u8,
    suite: []const u8,
    group_ids_sha256: [64]u8,
    role_mask_sha256: [64]u8,
    lock_sha256: [64]u8,
    platform: []const u8,
    m_init_bytes: u64,
    m_prefill_bytes: u64,
    m_post_release_bytes: u64,
    m_decode_bytes: u64,
    m_peak_bytes: u64,
    m_final_bytes: u64,
    peak_bound_kind: []const u8,
};

pub const VerifiedPhase7LedgerSummary = struct {
    row_count: usize,
    final_chain_sha256: [64]u8,
};

fn formatEnvelopePayloadWithoutJobSha(allocator: std.mem.Allocator, row: *const Phase7LedgerEnvelope) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.print(
        allocator,
        "{{\"schema\":\"{s}\",\"row_index\":{d},\"prev_row_sha256\":\"{s}\",\"run_id\":",
        .{ PHASE7_LEDGER_ENVELOPE_SCHEMA, row.row_index, row.prev_row_sha256 },
    );
    try appendJsonEscaped(&out, allocator, row.run_id);
    try out.appendSlice(allocator, ",\"job_id\":");
    try appendJsonEscaped(&out, allocator, row.job_id);
    try out.appendSlice(allocator, ",\"gate\":");
    try appendJsonEscaped(&out, allocator, row.gate);
    try out.appendSlice(allocator, ",\"utc\":");
    try appendJsonEscaped(&out, allocator, row.utc);
    try out.appendSlice(allocator, ",\"arm\":");
    try appendJsonEscaped(&out, allocator, row.arm);
    try out.appendSlice(allocator, ",\"suite\":");
    try appendJsonEscaped(&out, allocator, row.suite);
    try out.print(
        allocator,
        ",\"group_ids_sha256\":\"{s}\",\"role_mask_sha256\":\"{s}\",\"lock_sha256\":\"{s}\",\"platform\":",
        .{ row.group_ids_sha256, row.role_mask_sha256, row.lock_sha256 },
    );
    try appendJsonEscaped(&out, allocator, row.platform);
    try out.print(
        allocator,
        ",\"m_init_bytes\":{d},\"m_prefill_bytes\":{d},\"m_post_release_bytes\":{d},\"m_decode_bytes\":{d},\"m_peak_bytes\":{d},\"m_final_bytes\":{d},\"peak_bound_kind\":",
        .{
            row.m_init_bytes,
            row.m_prefill_bytes,
            row.m_post_release_bytes,
            row.m_decode_bytes,
            row.m_peak_bytes,
            row.m_final_bytes,
        },
    );
    try appendJsonEscaped(&out, allocator, row.peak_bound_kind);
    return try out.toOwnedSlice(allocator);
}

pub fn formatPhase7LedgerRowJson(
    allocator: std.mem.Allocator,
    row: *const Phase7LedgerEnvelope,
    out_job_sha: ?*[64]u8,
) ![]u8 {
    const prefix = try formatEnvelopePayloadWithoutJobSha(allocator, row);
    defer allocator.free(prefix);
    const jsha = sha256Hex(prefix);
    if (out_job_sha) |dst| dst.* = jsha;
    return try std.fmt.allocPrint(allocator, "{s},\"job_sha256\":\"{s}\"}}", .{ prefix, jsha });
}

/// Fail-closed append-only verifier for a Phase VII JSONL ledger against a sealed lock:
/// checks schema, strict sequential `row_index`, cryptographic `prev_row_sha256` ordering chain,
/// per-row `job_sha256`, `lock_sha256` & `run_id` binding, unique `(run_id, job_id)` replay guard,
/// and bound suite + `role_mask_sha256` match.
pub fn verifyPhase7LedgerAgainstLock(
    allocator: std.mem.Allocator,
    lock: *const LoadedPhase7Lock,
    ledger_jsonl_bytes: []const u8,
) !VerifiedPhase7LedgerSummary {
    var seen_jobs = std.StringHashMap(void).init(allocator);
    defer {
        var it = seen_jobs.keyIterator();
        while (it.next()) |kp| allocator.free(kp.*);
        seen_jobs.deinit();
    }

    var expected_idx: usize = 0;
    var prev_sha: [64]u8 = ZERO_SHA256_HEX;

    var line_it = std.mem.splitScalar(u8, ledger_jsonl_bytes, '\n');
    while (line_it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;

        var row_arena = std.heap.ArenaAllocator.init(allocator);
        defer row_arena.deinit();
        const aa = row_arena.allocator();

        const parsed = std.json.parseFromSlice(std.json.Value, aa, line, .{
            .duplicate_field_behavior = .@"error",
        }) catch return error.InvalidLedgerRow;
        const obj = reqObj(parsed.value) catch return error.InvalidLedgerRow;
        if (obj.count() < LEDGER_ENVELOPE_V7_FIELD_COUNT) return error.InvalidLedgerRow;

        const schema_s = reqStr(obj, "schema") catch return error.InvalidLedgerRow;
        if (!std.mem.eql(u8, schema_s, PHASE7_LEDGER_ENVELOPE_SCHEMA)) return error.UnsupportedSchema;

        const row_idx = reqUsize(obj, "row_index") catch return error.InvalidLedgerRow;
        if (row_idx != expected_idx) return error.LedgerRowOrderViolation;

        const claimed_prev = parseAnySha256(reqStr(obj, "prev_row_sha256") catch return error.InvalidLedgerRow) catch return error.InvalidLedgerRow;
        if (!std.mem.eql(u8, &claimed_prev, &prev_sha)) return error.LedgerRowOrderViolation;

        const run_id = reqStr(obj, "run_id") catch return error.InvalidLedgerRow;
        if (!std.mem.eql(u8, run_id, lock.spec.stopping_rules.expected_run_id)) return error.RunIdMismatch;

        const job_id = reqStr(obj, "job_id") catch return error.InvalidLedgerRow;
        if (job_id.len == 0) return error.InvalidLedgerRow;
        if (seen_jobs.contains(job_id)) return error.DuplicateJobReplay;

        const gate = reqStr(obj, "gate") catch return error.InvalidLedgerRow;
        const utc = reqStr(obj, "utc") catch return error.InvalidLedgerRow;
        const arm = reqStr(obj, "arm") catch return error.InvalidLedgerRow;
        const suite = reqStr(obj, "suite") catch return error.InvalidLedgerRow;
        const platform = reqStr(obj, "platform") catch return error.InvalidLedgerRow;
        const pbk = reqStr(obj, "peak_bound_kind") catch return error.InvalidLedgerRow;
        if (gate.len == 0 or utc.len == 0 or arm.len == 0 or platform.len == 0) return error.InvalidLedgerRow;
        if (!std.mem.eql(u8, pbk, "sampled_lower_bound") and !std.mem.eql(u8, pbk, "os_lifetime_and_sampled")) {
            return error.InvalidEnumValue;
        }

        const lock_sha = parseNonZeroSha256(reqStr(obj, "lock_sha256") catch return error.InvalidLedgerRow) catch return error.LockHashMismatch;
        if (!std.mem.eql(u8, &lock_sha, &lock.canonical_sha256)) return error.LockHashMismatch;

        const su = lock.spec.findSuite(suite) orelse return error.SuiteNotBoundInLock;
        const rmask_sha = parseNonZeroSha256(reqStr(obj, "role_mask_sha256") catch return error.InvalidLedgerRow) catch return error.RoleMaskMismatch;
        if (!std.mem.eql(u8, &rmask_sha, &su.role_mask_sha256)) return error.RoleMaskMismatch;

        const grp_sha = parseNonZeroSha256(reqStr(obj, "group_ids_sha256") catch return error.InvalidLedgerRow) catch return error.InvalidArtifactHash;
        const claimed_job_sha = parseNonZeroSha256(reqStr(obj, "job_sha256") catch return error.InvalidLedgerRow) catch return error.JobDigestMismatch;

        const env = Phase7LedgerEnvelope{
            .row_index = row_idx,
            .prev_row_sha256 = claimed_prev,
            .run_id = run_id,
            .job_id = job_id,
            .gate = gate,
            .utc = utc,
            .arm = arm,
            .suite = suite,
            .group_ids_sha256 = grp_sha,
            .role_mask_sha256 = rmask_sha,
            .lock_sha256 = lock_sha,
            .platform = platform,
            .m_init_bytes = reqU64(obj, "m_init_bytes") catch return error.InvalidLedgerRow,
            .m_prefill_bytes = reqU64(obj, "m_prefill_bytes") catch return error.InvalidLedgerRow,
            .m_post_release_bytes = reqU64(obj, "m_post_release_bytes") catch return error.InvalidLedgerRow,
            .m_decode_bytes = reqU64(obj, "m_decode_bytes") catch return error.InvalidLedgerRow,
            .m_peak_bytes = reqU64(obj, "m_peak_bytes") catch return error.InvalidLedgerRow,
            .m_final_bytes = reqU64(obj, "m_final_bytes") catch return error.InvalidLedgerRow,
            .peak_bound_kind = pbk,
        };
        const recomputed_prefix = try formatEnvelopePayloadWithoutJobSha(aa, &env);
        const recomputed_job_sha = sha256Hex(recomputed_prefix);
        if (!std.mem.eql(u8, &recomputed_job_sha, &claimed_job_sha)) return error.JobDigestMismatch;

        const key_copy = try allocator.dupe(u8, job_id);
        errdefer allocator.free(key_copy);
        try seen_jobs.put(key_copy, {});

        prev_sha = recomputed_job_sha;
        expected_idx += 1;
    }

    return .{
        .row_count = expected_idx,
        .final_chain_sha256 = prev_sha,
    };
}
