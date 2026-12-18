const std = @import("std");
const Io = std.Io;
const generation = @import("../generation/mod.zig");
const serve = @import("../serve/mod.zig");
const phase3_eval = @import("phase3_eval.zig");
const phase4_corpus = @import("phase4_corpus.zig");
const phase5_corpus = @import("phase5_corpus.zig");
const phase5_lock = @import("phase5_lock.zig");
const phase6_corpus = @import("phase6_corpus.zig");
const phase6_capability = @import("phase6_capability.zig");

pub const DEFAULT_NATIVE_F32_MAX_PROMPT_LEN: usize = 32768;

pub const PROMOTION_LOCK_SCHEMA_VERSION_V1: u32 = phase5_lock.PROMOTION_LOCK_SCHEMA_VERSION_V1;
pub const PROMOTION_LOCK_SCHEMA_VERSION_V2: u32 = phase5_lock.PROMOTION_LOCK_SCHEMA_VERSION;
pub const PROMOTION_LOCK_SCHEMA_VERSION_V3: u32 = 3;

pub const ROOT_V3_FIELD_COUNT: usize = 3;
pub const SPEC_V3_FIELD_COUNT: usize = @typeInfo(Phase6PromotionLockSpec).@"struct".field_names.len;
pub const NATIVE_COMPARATOR_FIELD_COUNT: usize = @typeInfo(NativeComparatorLock).@"struct".field_names.len;
pub const CAPABILITY_V3_FIELD_COUNT: usize = @typeInfo(CapabilityBindingV3).@"struct".field_names.len;
pub const NEEDLE_V3_FIELD_COUNT: usize = @typeInfo(NeedleBindingV3).@"struct".field_names.len;
pub const SUITE_V3_FIELD_COUNT: usize = @typeInfo(SuiteLockEntryV3).@"struct".field_names.len;
pub const OP_V3_FIELD_COUNT: usize = @typeInfo(OperatingPointLockV3).@"struct".field_names.len;

pub const LockV3Error = error{
    InvalidPromotionLock,
    UnsupportedPromotionLockSchemaVersion,
    CanonicalHashMismatch,
    ProtectedHistoricalPath,
    EmptySuiteBinding,
    MissingBuildIdentity,
    UnresolvedNativePrefillChunk,
    InvalidNativeComparator,
    NativeComparatorMismatch,
    DrafterMustBeDisabled,
    MtpMustBeDisabled,
    InvalidVerifyTokens,
    InvalidBatchSize,
    RetainEncoderForbidden,
    OracleModeForbiddenInLock,
    StrictCausalInvarianceViolation,
    InvalidRangeOrParameter,
    NonFiniteOrSubMilliFloat,
    InvalidArtifactHash,
    InvalidAdaptivePolicy,
    InvalidCacheOrMissPolicy,
    InvalidEnumValue,
    ConfirmationPhaseRequired,
    HoldoutPartitionRequired,
    ConfirmationSubsetForbidden,
    SuiteNotBoundInLock,
    SuiteBindingMismatch,
    OperatingPointMismatch,
    CapabilityBindingMismatch,
    NeedleBindingMismatch,
    BuildIdentityMismatch,
    CheckpointIdentityMismatch,
    TokenizerIdentityMismatch,
    CorpusIdentityMismatch,
    RunIdMismatch,
    LedgerPathMismatch,
};

pub const Phase6ExecutionPhase = enum {
    fit,
    dev,
    confirmation,
};

pub fn enforcePhase6PartitionAccess(phase: Phase6ExecutionPhase, partition: phase6_corpus.Phase6Partition) LockV3Error!void {
    if (partition == .holdout and phase != .confirmation) return error.ConfirmationPhaseRequired;
    if (phase == .confirmation and partition != .holdout) return error.HoldoutPartitionRequired;
}

/// Protects ALL immutable P1-P5 ledgers, locks, manifests, reports, and the P6-G0 control manifest.
pub fn validatePhase6LedgerPath(path: []const u8) LockV3Error!void {
    if (path.len == 0) return error.InvalidPromotionLock;
    const protected = [_][]const u8{
        "phase2_ledger.jsonl",
        "phase3_ledger.jsonl",
        "phase4_ledger.jsonl",
        "phase5_ledger.jsonl",
        "phase5_promotion_lock.json",
        "phase5_corpus_manifest.json",
        "phase4_corpus_manifest.json",
        "phase5_control_manifest.json",
        "phase6_control_manifest.json",
        "PHASE5_REPORT.md",
        "PHASE5_SPEC.md",
        "phase5-confirm",
        "refract-phase4",
        "refract-phase5",
    };
    for (protected) |frag| {
        if (std.mem.indexOf(u8, path, frag) != null) return error.ProtectedHistoricalPath;
    }
}

/// Strict finite + milli-quantized float conversion (rejects NaN, +-Inf, overflow, and sub-milli drift).
pub fn roundMilliStrict(val: f32) LockV3Error!i32 {
    if (!std.math.isFinite(val)) return error.NonFiniteOrSubMilliFloat;
    const scaled = @as(f64, @floatCast(val)) * 1000.0;
    if (scaled < -2_000_000_000.0 or scaled > 2_000_000_000.0) return error.NonFiniteOrSubMilliFloat;
    const rounded = @round(scaled);
    if (@abs(scaled - rounded) > 1e-3) return error.NonFiniteOrSubMilliFloat;
    return @intFromFloat(rounded);
}

pub fn isValidSha256Hex(s: []const u8) bool {
    return phase5_lock.isValidSha256Hex(s);
}

pub fn isNonZeroSha256Hex(s: []const u8) bool {
    return phase5_lock.isNonZeroSha256Hex(s);
}

pub fn parseNonZeroSha256Hex(s: []const u8) LockV3Error![64]u8 {
    if (!isNonZeroSha256Hex(s)) return error.InvalidArtifactHash;
    var out: [64]u8 = undefined;
    @memcpy(&out, s);
    return out;
}

pub fn isNoneOrValidSha256(s: []const u8) bool {
    return std.mem.eql(u8, s, "none") or isNonZeroSha256Hex(s);
}

fn isValidNativePrecision(s: []const u8) bool {
    return std.mem.eql(u8, s, "f32") or std.mem.eql(u8, s, "i8");
}

fn isValidWeightQuant(s: []const u8) bool {
    return std.mem.eql(u8, s, "hint8_pc") or
        std.mem.eql(u8, s, "hint8") or
        std.mem.eql(u8, s, "f16") or
        std.mem.eql(u8, s, "bf16") or
        std.mem.eql(u8, s, "f32");
}

fn isValidDecodeMode(s: []const u8) bool {
    return std.mem.eql(u8, s, "rec_gen_single_token") or
        std.mem.eql(u8, s, "exact_single_token");
}

fn isValidPrefillMode(s: []const u8) bool {
    return std.mem.eql(u8, s, "causal_group_frontier") or
        std.mem.eql(u8, s, "causal_group_frontier_boundary_exact") or
        std.mem.eql(u8, s, "legacy_swa") or
        std.mem.eql(u8, s, "causal_row_reference");
}

fn isDiagnosticRouterModeName(s: []const u8) bool {
    return std.mem.eql(u8, s, "oracle_exact_kv") or
        std.mem.eql(u8, s, "candidate_exact_mass_oracle") or
        std.mem.eql(u8, s, "needle_oracle") or
        std.mem.eql(u8, s, "fixed_trace") or
        std.mem.eql(u8, s, "random_eligible");
}

fn isValidProductionRouterMode(s: []const u8) bool {
    return std.mem.eql(u8, s, "lightning_indexer") or
        std.mem.eql(u8, s, "mean_key_q") or
        std.mem.eql(u8, s, "quest_minmax") or
        std.mem.eql(u8, s, "quest_hybrid") or
        std.mem.eql(u8, s, "hybrid_mean_q_bg") or
        std.mem.eql(u8, s, "phase6_sketch") or
        std.mem.eql(u8, s, "p6_g2b_ckv_i8");
}

fn isValidP5RouterMode(s: []const u8) bool {
    return std.mem.eql(u8, s, "legacy") or
        std.mem.eql(u8, s, "extrema") or
        std.mem.eql(u8, s, "pool_max_extrema") or
        std.mem.eql(u8, s, "pool_lse_extrema") or
        std.mem.eql(u8, s, "two_stage_rerank") or
        std.mem.eql(u8, s, "pool_max") or
        std.mem.eql(u8, s, "pool_lse") or
        std.mem.eql(u8, s, "two_stage") or
        std.mem.eql(u8, s, "phase6_sketch_v1");
}

fn isValidBgMode(s: []const u8) bool {
    return std.mem.eql(u8, s, "none") or
        std.mem.eql(u8, s, "mean") or
        std.mem.eql(u8, s, "hier_l1") or
        std.mem.eql(u8, s, "hier_l2") or
        std.mem.eql(u8, s, "hier_adaptive");
}

fn isDiagnosticReprModeName(s: []const u8) bool {
    return std.mem.eql(u8, s, "exact_kv") or
        std.mem.eql(u8, s, "exact_kv_oracle") or
        std.mem.eql(u8, s, "dense_exact_kv_oracle");
}

fn isValidProductionReprMode(s: []const u8) bool {
    return std.mem.eql(u8, s, "stateless_halo") or
        std.mem.eql(u8, s, "compressed_kv_int8") or
        std.mem.eql(u8, s, "compressed_kv_int4");
}

fn isValidCachePolicy(s: []const u8) bool {
    return std.mem.eql(u8, s, "recency_ring") or
        std.mem.eql(u8, s, "stratified_coverage") or
        std.mem.eql(u8, s, "causal_salience_coverage") or
        std.mem.eql(u8, s, "causal_salience_hybrid") or
        std.mem.eql(u8, s, "lru") or
        std.mem.eql(u8, s, "frequency_decay") or
        std.mem.eql(u8, s, "hybrid_recency_stratified");
}

fn isValidMissPolicy(s: []const u8) bool {
    return std.mem.eql(u8, s, "demote_to_bg_summary") or
        std.mem.eql(u8, s, "stateless_halo_fallback");
}

fn isValidMeasurementMode(s: []const u8) bool {
    return std.mem.eql(u8, s, "isolated_gpu_lock") or
        std.mem.eql(u8, s, "latch_isolated");
}

fn isValidAdaptivePolicy(s: []const u8) bool {
    return std.mem.eql(u8, s, phase5_lock.ADAPTIVE_POLICY_FIXED) or
        std.mem.eql(u8, s, phase5_lock.ADAPTIVE_POLICY_MASS_UB) or
        std.mem.eql(u8, s, phase5_lock.ADAPTIVE_POLICY_K_BOUNDS);
}

/// Validates a canonical comma-separated list of strictly ascending base-10 `u32` token IDs
/// (no whitespace, no leading zeros unless `"0"`, no duplicates, non-empty).
pub fn isValidCanonicalTokenIdsCsv(csv: []const u8) bool {
    if (csv.len == 0 or std.mem.eql(u8, csv, "none")) return false;
    var prev: u32 = 0;
    var has_prev = false;
    var it = std.mem.splitScalar(u8, csv, ',');
    var count: usize = 0;
    while (it.next()) |part| {
        if (part.len == 0) return false;
        if (part.len > 1 and part[0] == '0') return false;
        for (part) |ch| {
            if (ch < '0' or ch > '9') return false;
        }
        const val = std.fmt.parseInt(u32, part, 10) catch return false;
        if (has_prev and val <= prev) return false;
        prev = val;
        has_prev = true;
        count += 1;
    }
    return count > 0;
}

/// Zero-allocation exact set comparison between runtime trigger token IDs and a canonical Lock v3 CSV.
pub fn tokenIdsMatchCanonicalCsv(ids: []const u32, csv: []const u8) bool {
    if (ids.len == 0) return std.mem.eql(u8, csv, "none");
    if (!isValidCanonicalTokenIdsCsv(csv)) return false;
    var csv_count: usize = 0;
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |part| {
        const val = std.fmt.parseInt(u32, part, 10) catch return false;
        var found = false;
        for (ids) |id| {
            if (id == val) {
                found = true;
                break;
            }
        }
        if (!found) return false;
        csv_count += 1;
    }
    // Every runtime token ID must also appear in the canonical CSV (prevents extra unverified tokens).
    for (ids) |id| {
        var found = false;
        var it2 = std.mem.splitScalar(u8, csv, ',');
        while (it2.next()) |part| {
            const val = std.fmt.parseInt(u32, part, 10) catch return false;
            if (val == id) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return csv_count > 0;
}

/// Formats runtime token IDs into a canonical strictly ascending deduplicated CSV (or `"none"` if empty).
pub fn formatCanonicalTokenIdsCsv(allocator: std.mem.Allocator, token_ids: []const u32) ![]u8 {
    if (token_ids.len == 0) return try allocator.dupe(u8, "none");
    const sorted = try allocator.dupe(u32, token_ids);
    defer allocator.free(sorted);
    std.mem.sort(u32, sorted, {}, std.sort.asc(u32));

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    var last: u32 = 0;
    var has_last = false;
    for (sorted) |tid| {
        if (has_last and tid == last) continue;
        if (has_last) try buf.append(allocator, ',');
        try buf.print(allocator, "{d}", .{tid});
        last = tid;
        has_last = true;
    }
    return try buf.toOwnedSlice(allocator);
}

// ============================================================================
// 1. Phase VI Lock v3 Schema Structs
// ============================================================================

/// Explicit Native comparator contract (bound separately for `native_f32` and `native_i8`).
pub const NativeComparatorLock = struct {
    kv_precision: []const u8,
    prefill_chunk: u32,
    load_drafter: bool = false,
    load_mtp: bool = false,
    max_verify_tokens: u32 = 1,
    batch_size: u32 = 1,
    weight_quantization: []const u8 = "hint8",

    pub fn eql(a: NativeComparatorLock, b: NativeComparatorLock) bool {
        return std.mem.eql(u8, a.kv_precision, b.kv_precision) and
            a.prefill_chunk == b.prefill_chunk and
            a.load_drafter == b.load_drafter and
            a.load_mtp == b.load_mtp and
            a.max_verify_tokens == b.max_verify_tokens and
            a.batch_size == b.batch_size and
            std.mem.eql(u8, a.weight_quantization, b.weight_quantization);
    }
};

pub const CapabilityBindingV3 = struct {
    verifier_version: []const u8,
    thinking_mode: []const u8,
    presence_penalty_milli: u32,
    max_new_tokens_math: u32,
    max_new_tokens_code: u32,
    max_new_tokens_if: u32,
    max_new_tokens_qa: u32,
    stop_tokens_csv: []const u8,
    task_set_sha256: [64]u8,

    pub fn eql(a: CapabilityBindingV3, b: CapabilityBindingV3) bool {
        return std.mem.eql(u8, a.verifier_version, b.verifier_version) and
            std.mem.eql(u8, a.thinking_mode, b.thinking_mode) and
            a.presence_penalty_milli == b.presence_penalty_milli and
            a.max_new_tokens_math == b.max_new_tokens_math and
            a.max_new_tokens_code == b.max_new_tokens_code and
            a.max_new_tokens_if == b.max_new_tokens_if and
            a.max_new_tokens_qa == b.max_new_tokens_qa and
            std.mem.eql(u8, a.stop_tokens_csv, b.stop_tokens_csv) and
            std.mem.eql(u8, &a.task_set_sha256, &b.task_set_sha256);
    }
};

pub const NeedleBindingV3 = struct {
    generator_version: []const u8,
    corpus_manifest_sha256: [64]u8,
    suite_sha256: [64]u8,
    min_trials_per_context: u32,

    pub fn eql(a: NeedleBindingV3, b: NeedleBindingV3) bool {
        return std.mem.eql(u8, a.generator_version, b.generator_version) and
            std.mem.eql(u8, &a.corpus_manifest_sha256, &b.corpus_manifest_sha256) and
            std.mem.eql(u8, &a.suite_sha256, &b.suite_sha256) and
            a.min_trials_per_context == b.min_trials_per_context;
    }
};

pub const SuiteLockEntryV3 = struct {
    suite_name: []const u8,
    window_count: usize,
    prompt_len: usize,
    cont_len: usize,
    primary_native_kv_precision: []const u8,
    include_assistant_eos: bool,
    role_mask_sha256: [64]u8,
    combined_window_sha256: [64]u8,
    combined_prompt_sha256: [64]u8,
    combined_target_sha256: [64]u8,
};

pub const OperatingPointLockV3 = struct {
    adaptive_k_max: u32 = 0,
    adaptive_k_min: u32 = 0,
    adaptive_mass_thresh_milli: i32 = 0,
    adaptive_policy: []const u8 = phase5_lock.ADAPTIVE_POLICY_FIXED,
    batch_size: u32 = 1,
    bg_adaptive_top_m: u32 = 64,
    bg_log_w_bias_milli: i32 = 0,
    bg_mode: []const u8 = "hier_adaptive",
    block_size: u32 = 16,
    decode_mode: []const u8 = "rec_gen_single_token",
    load_drafter: bool = false,
    load_mtp: bool = false,
    max_context: u32 = 131072,
    max_verify_tokens: u32 = 1,
    measurement_mode: []const u8 = "isolated_gpu_lock",
    p5_cache_policy: []const u8 = "stratified_coverage",
    p5_group_q: u32 = 64,
    p5_max_bg_nodes: u32 = 0,
    p5_max_visits: u32 = 0,
    p5_miss_policy: []const u8 = "demote_to_bg_summary",
    p5_pin_sink_blocks: u32 = 1,
    p5_query_pool_len: u32 = 1,
    p5_router_mode: []const u8 = "legacy",
    p6_causal_turn_trigger_enabled: bool = false,
    p6_causal_turn_trigger_tokens_csv: []const u8 = "none",
    p6_prefill_route_q: u32 = 0,
    p6_router_sticky_beta_milli: i32 = 0,
    p6_router_sticky_gamma_milli: i32 = 850,
    p6_router_xlayer_alpha_milli: i32 = 0,
    prefill_mode: []const u8 = "causal_group_frontier",
    recall_halo_blocks: u32 = 1,
    recall_k: u32 = 32,
    recall_kv_cache_cap_mib: u32 = 1024,
    recall_repr_mode: []const u8 = "compressed_kv_int8",
    recgen_cadence: u32 = 4,
    release_lower_enc_weights: bool = true,
    retain_encoder_for_multiturn: bool = false,
    router_artifact_sha256: []const u8 = "none",
    router_inv_temp_milli: i32 = 1000,
    router_min_layer_frac_milli: i32 = 500,
    router_mode: []const u8 = "mean_key_q",
    router_refresh_interval: u32 = 1,
    router_sketch_config: []const u8 = "none",
    router_sketch_version: []const u8 = "none",
    seed: u64 = 2026_1218,
    strict_causal_invariance: bool = true,
    swa_window: u32 = 512,
    use_fused_hint8_decode: bool = true,
    weight_quantization: []const u8 = "hint8_pc",

    pub fn eql(a: OperatingPointLockV3, b: OperatingPointLockV3) bool {
        return a.adaptive_k_max == b.adaptive_k_max and
            a.adaptive_k_min == b.adaptive_k_min and
            a.adaptive_mass_thresh_milli == b.adaptive_mass_thresh_milli and
            std.mem.eql(u8, a.adaptive_policy, b.adaptive_policy) and
            a.batch_size == b.batch_size and
            a.bg_adaptive_top_m == b.bg_adaptive_top_m and
            a.bg_log_w_bias_milli == b.bg_log_w_bias_milli and
            std.mem.eql(u8, a.bg_mode, b.bg_mode) and
            a.block_size == b.block_size and
            std.mem.eql(u8, a.decode_mode, b.decode_mode) and
            a.load_drafter == b.load_drafter and
            a.load_mtp == b.load_mtp and
            a.max_context == b.max_context and
            a.max_verify_tokens == b.max_verify_tokens and
            std.mem.eql(u8, a.measurement_mode, b.measurement_mode) and
            std.mem.eql(u8, a.p5_cache_policy, b.p5_cache_policy) and
            a.p5_group_q == b.p5_group_q and
            a.p5_max_bg_nodes == b.p5_max_bg_nodes and
            a.p5_max_visits == b.p5_max_visits and
            std.mem.eql(u8, a.p5_miss_policy, b.p5_miss_policy) and
            a.p5_pin_sink_blocks == b.p5_pin_sink_blocks and
            a.p5_query_pool_len == b.p5_query_pool_len and
            std.mem.eql(u8, a.p5_router_mode, b.p5_router_mode) and
            a.p6_causal_turn_trigger_enabled == b.p6_causal_turn_trigger_enabled and
            std.mem.eql(u8, a.p6_causal_turn_trigger_tokens_csv, b.p6_causal_turn_trigger_tokens_csv) and
            a.p6_prefill_route_q == b.p6_prefill_route_q and
            a.p6_router_sticky_beta_milli == b.p6_router_sticky_beta_milli and
            a.p6_router_sticky_gamma_milli == b.p6_router_sticky_gamma_milli and
            a.p6_router_xlayer_alpha_milli == b.p6_router_xlayer_alpha_milli and
            std.mem.eql(u8, a.prefill_mode, b.prefill_mode) and
            a.recall_halo_blocks == b.recall_halo_blocks and
            a.recall_k == b.recall_k and
            a.recall_kv_cache_cap_mib == b.recall_kv_cache_cap_mib and
            std.mem.eql(u8, a.recall_repr_mode, b.recall_repr_mode) and
            a.recgen_cadence == b.recgen_cadence and
            a.release_lower_enc_weights == b.release_lower_enc_weights and
            a.retain_encoder_for_multiturn == b.retain_encoder_for_multiturn and
            std.mem.eql(u8, a.router_artifact_sha256, b.router_artifact_sha256) and
            a.router_inv_temp_milli == b.router_inv_temp_milli and
            a.router_min_layer_frac_milli == b.router_min_layer_frac_milli and
            std.mem.eql(u8, a.router_mode, b.router_mode) and
            a.router_refresh_interval == b.router_refresh_interval and
            std.mem.eql(u8, a.router_sketch_config, b.router_sketch_config) and
            std.mem.eql(u8, a.router_sketch_version, b.router_sketch_version) and
            a.seed == b.seed and
            a.strict_causal_invariance == b.strict_causal_invariance and
            a.swa_window == b.swa_window and
            a.use_fused_hint8_decode == b.use_fused_hint8_decode and
            std.mem.eql(u8, a.weight_quantization, b.weight_quantization);
    }
};

comptime {
    if (SPEC_V3_FIELD_COUNT != 25) @compileError("Update canonical encoder when Phase6PromotionLockSpec changes");
    if (NATIVE_COMPARATOR_FIELD_COUNT != 7) @compileError("Update canonical encoder when NativeComparatorLock changes");
    if (CAPABILITY_V3_FIELD_COUNT != 9) @compileError("Update canonical encoder when CapabilityBindingV3 changes");
    if (NEEDLE_V3_FIELD_COUNT != 4) @compileError("Update canonical encoder when NeedleBindingV3 changes");
    if (SUITE_V3_FIELD_COUNT != 10) @compileError("Update canonical encoder when SuiteLockEntryV3 changes");
    if (OP_V3_FIELD_COUNT != 49) @compileError("Update canonical encoder when OperatingPointLockV3 changes");
}

pub const Phase6PromotionLockSpec = struct {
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
    include_assistant_eos: bool = false,
    dev_selection_criterion: []const u8,
    source_manifest_sha256: [64]u8,
    holdout_manifest_sha256: [64]u8,
    tokens_bin_sha256: [64]u8,
    role_masks_bin_sha256: [64]u8,
    native_f32: NativeComparatorLock,
    native_i8: NativeComparatorLock,
    capability: CapabilityBindingV3,
    needle: NeedleBindingV3,
    required_suites: []const SuiteLockEntryV3,
    op: OperatingPointLockV3,
    expected_run_id: []const u8,
    expected_ledger_path: []const u8,
};

// ============================================================================
// 2. Fail-Closed Invariant Validators (Closing All 10 #7 Gaps)
// ============================================================================

pub fn validateNativeComparator(comp: NativeComparatorLock, expected_precision: []const u8) LockV3Error!void {
    if (!isValidNativePrecision(comp.kv_precision) or !std.mem.eql(u8, comp.kv_precision, expected_precision)) {
        return error.InvalidNativeComparator;
    }
    if (comp.prefill_chunk == 0) return error.UnresolvedNativePrefillChunk;
    if (comp.load_drafter) return error.DrafterMustBeDisabled;
    if (comp.load_mtp) return error.MtpMustBeDisabled;
    if (comp.max_verify_tokens != 1) return error.InvalidVerifyTokens;
    if (comp.batch_size != 1) return error.InvalidBatchSize;
    if (!isValidWeightQuant(comp.weight_quantization)) return error.InvalidEnumValue;
}

pub fn validateCapabilityBinding(cap: CapabilityBindingV3) LockV3Error!void {
    if (cap.verifier_version.len == 0) return error.InvalidPromotionLock;
    if (phase6_capability.ThinkingMode.parse(cap.thinking_mode) == null) return error.InvalidEnumValue;
    if (cap.presence_penalty_milli > 5000) return error.InvalidRangeOrParameter;
    if (cap.max_new_tokens_math == 0 or cap.max_new_tokens_code == 0 or
        cap.max_new_tokens_if == 0 or cap.max_new_tokens_qa == 0)
    {
        return error.InvalidRangeOrParameter;
    }
    if (cap.stop_tokens_csv.len == 0) return error.InvalidPromotionLock;
    if (!isNonZeroSha256Hex(&cap.task_set_sha256)) return error.InvalidArtifactHash;
}

pub fn validateNeedleBinding(nb: NeedleBindingV3) LockV3Error!void {
    if (nb.generator_version.len == 0) return error.InvalidPromotionLock;
    if (!isNonZeroSha256Hex(&nb.corpus_manifest_sha256)) return error.InvalidArtifactHash;
    if (!isNonZeroSha256Hex(&nb.suite_sha256)) return error.InvalidArtifactHash;
    if (nb.min_trials_per_context == 0) return error.InvalidRangeOrParameter;
}

pub fn validateOperatingPointV3Invariants(op: *const OperatingPointLockV3) LockV3Error!void {
    // 1. Inference contract (Gap #4)
    if (op.load_drafter) return error.DrafterMustBeDisabled;
    if (op.load_mtp) return error.MtpMustBeDisabled;
    if (op.max_verify_tokens != 1) return error.InvalidVerifyTokens;
    if (op.batch_size != 1) return error.InvalidBatchSize;
    if (op.retain_encoder_for_multiturn) return error.RetainEncoderForbidden;
    if (!isValidDecodeMode(op.decode_mode)) return error.InvalidEnumValue;
    if (!isValidWeightQuant(op.weight_quantization)) return error.InvalidEnumValue;
    if (!isValidMeasurementMode(op.measurement_mode)) return error.InvalidEnumValue;

    // 2. Strict causal invariance separation (Gap #7)
    if (!isValidPrefillMode(op.prefill_mode)) return error.InvalidEnumValue;
    if (op.strict_causal_invariance and !std.mem.eql(u8, op.prefill_mode, "causal_group_frontier")) {
        return error.StrictCausalInvarianceViolation;
    }

    // 3. Oracle & diagnostic mode prohibition (Gap #3)
    if (isDiagnosticRouterModeName(op.router_mode)) return error.OracleModeForbiddenInLock;
    if (!isValidProductionRouterMode(op.router_mode)) return error.InvalidEnumValue;
    if (!isValidP5RouterMode(op.p5_router_mode)) return error.InvalidEnumValue;
    if (isDiagnosticReprModeName(op.recall_repr_mode)) return error.OracleModeForbiddenInLock;
    if (!isValidProductionReprMode(op.recall_repr_mode)) return error.InvalidEnumValue;

    // 4. Range & parameter hardening (Gap #9)
    if (op.swa_window == 0 or op.block_size == 0 or op.recgen_cadence == 0 or
        op.router_refresh_interval == 0 or op.p5_group_q == 0 or op.p5_query_pool_len == 0 or
        op.max_context == 0)
    {
        return error.InvalidRangeOrParameter;
    }
    if (op.router_inv_temp_milli <= 0) return error.InvalidRangeOrParameter;
    if (op.router_min_layer_frac_milli < 0 or op.router_min_layer_frac_milli >= 1000) {
        return error.InvalidRangeOrParameter;
    }
    if (op.p6_router_sticky_gamma_milli < 0 or op.p6_router_sticky_gamma_milli > 1000) {
        return error.InvalidRangeOrParameter;
    }
    if (op.p6_router_sticky_beta_milli < 0) {
        return error.InvalidRangeOrParameter;
    }
    if (op.p6_router_xlayer_alpha_milli < 0 or op.p6_router_xlayer_alpha_milli > 1000) {
        return error.InvalidRangeOrParameter;
    }
    if (op.p6_prefill_route_q != 0 and (op.p5_group_q % op.p6_prefill_route_q != 0)) {
        return error.InvalidRangeOrParameter;
    }
    if (op.p6_causal_turn_trigger_enabled) {
        if (!isValidCanonicalTokenIdsCsv(op.p6_causal_turn_trigger_tokens_csv)) {
            return error.InvalidRangeOrParameter;
        }
    } else {
        if (!std.mem.eql(u8, op.p6_causal_turn_trigger_tokens_csv, "none")) {
            return error.InvalidRangeOrParameter;
        }
    }

    // 5. Router sketch & artifact hash bindings (Gap #6)
    if (op.router_sketch_version.len == 0 or op.router_sketch_config.len == 0) {
        return error.InvalidPromotionLock;
    }
    if (!isNoneOrValidSha256(op.router_artifact_sha256)) return error.InvalidArtifactHash;

    // 6. Background & cache/miss policy allowlists (Gap #6)
    if (!isValidBgMode(op.bg_mode)) return error.InvalidEnumValue;
    if (!isValidCachePolicy(op.p5_cache_policy)) return error.InvalidCacheOrMissPolicy;
    if (!isValidMissPolicy(op.p5_miss_policy)) return error.InvalidCacheOrMissPolicy;
    if (op.strict_causal_invariance and
        std.mem.eql(u8, op.recall_repr_mode, "compressed_kv_int8") and
        std.mem.eql(u8, op.p5_miss_policy, "stateless_halo_fallback"))
    {
        return error.InvalidCacheOrMissPolicy;
    }

    // 7. Adaptive policy consistency
    if (!isValidAdaptivePolicy(op.adaptive_policy)) return error.InvalidAdaptivePolicy;
    const is_fixed = std.mem.eql(u8, op.adaptive_policy, phase5_lock.ADAPTIVE_POLICY_FIXED);
    if (is_fixed) {
        if (op.adaptive_k_min != 0 or op.adaptive_k_max != 0 or op.adaptive_mass_thresh_milli != 0) {
            return error.InvalidAdaptivePolicy;
        }
    } else {
        if (op.adaptive_k_max == 0 or op.adaptive_k_min > op.adaptive_k_max) {
            return error.InvalidAdaptivePolicy;
        }
        if (std.mem.eql(u8, op.adaptive_policy, phase5_lock.ADAPTIVE_POLICY_MASS_UB) and
            (op.adaptive_mass_thresh_milli <= 0 or op.adaptive_mass_thresh_milli > 1000))
        {
            return error.InvalidAdaptivePolicy;
        }
    }
}

pub fn validateSpecV3Invariants(spec: *const Phase6PromotionLockSpec) LockV3Error!void {
    // Mandatory non-empty build identity (Gap #5)
    if (spec.build_git_sha.len < 7 or spec.build_flags.len == 0 or !isNonZeroSha256Hex(&spec.binary_sha256)) {
        return error.MissingBuildIdentity;
    }
    if (!isNonZeroSha256Hex(&spec.native_rfrt_full_sha256) or
        !isNonZeroSha256Hex(&spec.native_rfrt_manifest_sha256) or
        !isNonZeroSha256Hex(&spec.candidate_rfrt_full_sha256) or
        !isNonZeroSha256Hex(&spec.candidate_rfrt_manifest_sha256) or
        !isNonZeroSha256Hex(&spec.tokenizer_sha256) or
        !isNonZeroSha256Hex(&spec.tokenizer_config_sha256) or
        !isNonZeroSha256Hex(&spec.chat_template_sha256) or
        !isNonZeroSha256Hex(&spec.source_manifest_sha256) or
        !isNonZeroSha256Hex(&spec.holdout_manifest_sha256) or
        !isNonZeroSha256Hex(&spec.tokens_bin_sha256) or
        !isNonZeroSha256Hex(&spec.role_masks_bin_sha256))
    {
        return error.InvalidArtifactHash;
    }
    if (spec.chat_format_version.len == 0 or spec.dev_selection_criterion.len == 0 or spec.expected_run_id.len == 0) {
        return error.InvalidPromotionLock;
    }
    try validatePhase6LedgerPath(spec.expected_ledger_path);
    try validateNativeComparator(spec.native_f32, "f32");
    try validateNativeComparator(spec.native_i8, "i8");
    try validateCapabilityBinding(spec.capability);
    try validateNeedleBinding(spec.needle);
    try validateOperatingPointV3Invariants(&spec.op);

    if (spec.required_suites.len == 0) return error.EmptySuiteBinding;
    for (spec.required_suites, 0..) |su, si| {
        if (su.suite_name.len == 0 or su.window_count == 0 or su.prompt_len == 0 or su.cont_len == 0) {
            return error.InvalidPromotionLock;
        }
        for (spec.required_suites[0..si]) |prev| {
            if (std.mem.eql(u8, prev.suite_name, su.suite_name)) return error.InvalidPromotionLock;
        }
        if (!isValidNativePrecision(su.primary_native_kv_precision)) return error.InvalidNativeComparator;
        if (!isNonZeroSha256Hex(&su.role_mask_sha256) or
            !isNonZeroSha256Hex(&su.combined_window_sha256) or
            !isNonZeroSha256Hex(&su.combined_prompt_sha256) or
            !isNonZeroSha256Hex(&su.combined_target_sha256))
        {
            return error.InvalidArtifactHash;
        }
    }
}

// ============================================================================
// 3. Canonical JSON Encoder & SHA-256 Computation
// ============================================================================

pub const CanonicalSpecJsonV3 = struct {
    json: []u8,
    sha256: [64]u8,

    pub fn deinit(self: *CanonicalSpecJsonV3, allocator: std.mem.Allocator) void {
        allocator.free(self.json);
    }
};

fn appendJsonStrField(js: *std.ArrayList(u8), a: std.mem.Allocator, k: []const u8, v: []const u8, comma: bool) !void {
    try js.print(a, "\"{s}\":", .{k});
    try serve.template.appendJsonQuotedString(js, a, v);
    if (comma) try js.append(a, ',');
}

fn encodeNativeComparatorCanonical(js: *std.ArrayList(u8), a: std.mem.Allocator, c: NativeComparatorLock) !void {
    try js.append(a, '{');
    try js.print(a, "\"batch_size\":{d},", .{c.batch_size});
    try appendJsonStrField(js, a, "kv_precision", c.kv_precision, true);
    try js.print(a, "\"load_drafter\":{},", .{c.load_drafter});
    try js.print(a, "\"load_mtp\":{},", .{c.load_mtp});
    try js.print(a, "\"max_verify_tokens\":{d},", .{c.max_verify_tokens});
    try js.print(a, "\"prefill_chunk\":{d},", .{c.prefill_chunk});
    try appendJsonStrField(js, a, "weight_quantization", c.weight_quantization, false);
    try js.append(a, '}');
}

pub fn encodeCanonicalSpecV3Json(allocator: std.mem.Allocator, spec: *const Phase6PromotionLockSpec) !CanonicalSpecJsonV3 {
    try validateSpecV3Invariants(spec);

    var js: std.ArrayList(u8) = .empty;
    errdefer js.deinit(allocator);

    try js.append(allocator, '{');
    try appendJsonStrField(&js, allocator, "binary_sha256", &spec.binary_sha256, true);
    try appendJsonStrField(&js, allocator, "build_flags", spec.build_flags, true);
    try appendJsonStrField(&js, allocator, "build_git_sha", spec.build_git_sha, true);
    try appendJsonStrField(&js, allocator, "candidate_rfrt_full_sha256", &spec.candidate_rfrt_full_sha256, true);
    try appendJsonStrField(&js, allocator, "candidate_rfrt_manifest_sha256", &spec.candidate_rfrt_manifest_sha256, true);

    try js.appendSlice(allocator, "\"capability\":{");
    try js.print(allocator, "\"max_new_tokens_code\":{d},", .{spec.capability.max_new_tokens_code});
    try js.print(allocator, "\"max_new_tokens_if\":{d},", .{spec.capability.max_new_tokens_if});
    try js.print(allocator, "\"max_new_tokens_math\":{d},", .{spec.capability.max_new_tokens_math});
    try js.print(allocator, "\"max_new_tokens_qa\":{d},", .{spec.capability.max_new_tokens_qa});
    try js.print(allocator, "\"presence_penalty_milli\":{d},", .{spec.capability.presence_penalty_milli});
    try appendJsonStrField(&js, allocator, "stop_tokens_csv", spec.capability.stop_tokens_csv, true);
    try appendJsonStrField(&js, allocator, "task_set_sha256", &spec.capability.task_set_sha256, true);
    try appendJsonStrField(&js, allocator, "thinking_mode", spec.capability.thinking_mode, true);
    try appendJsonStrField(&js, allocator, "verifier_version", spec.capability.verifier_version, false);
    try js.appendSlice(allocator, "},");

    try appendJsonStrField(&js, allocator, "chat_format_version", spec.chat_format_version, true);
    try appendJsonStrField(&js, allocator, "chat_template_sha256", &spec.chat_template_sha256, true);
    try appendJsonStrField(&js, allocator, "dev_selection_criterion", spec.dev_selection_criterion, true);
    try appendJsonStrField(&js, allocator, "expected_ledger_path", spec.expected_ledger_path, true);
    try appendJsonStrField(&js, allocator, "expected_run_id", spec.expected_run_id, true);
    try appendJsonStrField(&js, allocator, "holdout_manifest_sha256", &spec.holdout_manifest_sha256, true);
    try js.print(allocator, "\"include_assistant_eos\":{},", .{spec.include_assistant_eos});

    try js.appendSlice(allocator, "\"native_f32\":");
    try encodeNativeComparatorCanonical(&js, allocator, spec.native_f32);
    try js.appendSlice(allocator, ",\"native_i8\":");
    try encodeNativeComparatorCanonical(&js, allocator, spec.native_i8);
    try js.append(allocator, ',');

    try appendJsonStrField(&js, allocator, "native_rfrt_full_sha256", &spec.native_rfrt_full_sha256, true);
    try appendJsonStrField(&js, allocator, "native_rfrt_manifest_sha256", &spec.native_rfrt_manifest_sha256, true);

    try js.appendSlice(allocator, "\"needle\":{");
    try appendJsonStrField(&js, allocator, "corpus_manifest_sha256", &spec.needle.corpus_manifest_sha256, true);
    try appendJsonStrField(&js, allocator, "generator_version", spec.needle.generator_version, true);
    try js.print(allocator, "\"min_trials_per_context\":{d},", .{spec.needle.min_trials_per_context});
    try appendJsonStrField(&js, allocator, "suite_sha256", &spec.needle.suite_sha256, false);
    try js.appendSlice(allocator, "},");

    // Operating point (exact 49 sorted fields)
    const op = spec.op;
    try js.appendSlice(allocator, "\"op\":{");
    try js.print(allocator, "\"adaptive_k_max\":{d},", .{op.adaptive_k_max});
    try js.print(allocator, "\"adaptive_k_min\":{d},", .{op.adaptive_k_min});
    try js.print(allocator, "\"adaptive_mass_thresh_milli\":{d},", .{op.adaptive_mass_thresh_milli});
    try appendJsonStrField(&js, allocator, "adaptive_policy", op.adaptive_policy, true);
    try js.print(allocator, "\"batch_size\":{d},", .{op.batch_size});
    try js.print(allocator, "\"bg_adaptive_top_m\":{d},", .{op.bg_adaptive_top_m});
    try js.print(allocator, "\"bg_log_w_bias_milli\":{d},", .{op.bg_log_w_bias_milli});
    try appendJsonStrField(&js, allocator, "bg_mode", op.bg_mode, true);
    try js.print(allocator, "\"block_size\":{d},", .{op.block_size});
    try appendJsonStrField(&js, allocator, "decode_mode", op.decode_mode, true);
    try js.print(allocator, "\"load_drafter\":{},", .{op.load_drafter});
    try js.print(allocator, "\"load_mtp\":{},", .{op.load_mtp});
    try js.print(allocator, "\"max_context\":{d},", .{op.max_context});
    try js.print(allocator, "\"max_verify_tokens\":{d},", .{op.max_verify_tokens});
    try appendJsonStrField(&js, allocator, "measurement_mode", op.measurement_mode, true);
    try appendJsonStrField(&js, allocator, "p5_cache_policy", op.p5_cache_policy, true);
    try js.print(allocator, "\"p5_group_q\":{d},", .{op.p5_group_q});
    try js.print(allocator, "\"p5_max_bg_nodes\":{d},", .{op.p5_max_bg_nodes});
    try js.print(allocator, "\"p5_max_visits\":{d},", .{op.p5_max_visits});
    try appendJsonStrField(&js, allocator, "p5_miss_policy", op.p5_miss_policy, true);
    try js.print(allocator, "\"p5_pin_sink_blocks\":{d},", .{op.p5_pin_sink_blocks});
    try js.print(allocator, "\"p5_query_pool_len\":{d},", .{op.p5_query_pool_len});
    try appendJsonStrField(&js, allocator, "p5_router_mode", op.p5_router_mode, true);
    try js.print(allocator, "\"p6_causal_turn_trigger_enabled\":{},", .{op.p6_causal_turn_trigger_enabled});
    try appendJsonStrField(&js, allocator, "p6_causal_turn_trigger_tokens_csv", op.p6_causal_turn_trigger_tokens_csv, true);
    try js.print(allocator, "\"p6_prefill_route_q\":{d},", .{op.p6_prefill_route_q});
    try js.print(allocator, "\"p6_router_sticky_beta_milli\":{d},", .{op.p6_router_sticky_beta_milli});
    try js.print(allocator, "\"p6_router_sticky_gamma_milli\":{d},", .{op.p6_router_sticky_gamma_milli});
    try js.print(allocator, "\"p6_router_xlayer_alpha_milli\":{d},", .{op.p6_router_xlayer_alpha_milli});
    try appendJsonStrField(&js, allocator, "prefill_mode", op.prefill_mode, true);
    try js.print(allocator, "\"recall_halo_blocks\":{d},", .{op.recall_halo_blocks});
    try js.print(allocator, "\"recall_k\":{d},", .{op.recall_k});
    try js.print(allocator, "\"recall_kv_cache_cap_mib\":{d},", .{op.recall_kv_cache_cap_mib});
    try appendJsonStrField(&js, allocator, "recall_repr_mode", op.recall_repr_mode, true);
    try js.print(allocator, "\"recgen_cadence\":{d},", .{op.recgen_cadence});
    try js.print(allocator, "\"release_lower_enc_weights\":{},", .{op.release_lower_enc_weights});
    try js.print(allocator, "\"retain_encoder_for_multiturn\":{},", .{op.retain_encoder_for_multiturn});
    try appendJsonStrField(&js, allocator, "router_artifact_sha256", op.router_artifact_sha256, true);
    try js.print(allocator, "\"router_inv_temp_milli\":{d},", .{op.router_inv_temp_milli});
    try js.print(allocator, "\"router_min_layer_frac_milli\":{d},", .{op.router_min_layer_frac_milli});
    try appendJsonStrField(&js, allocator, "router_mode", op.router_mode, true);
    try js.print(allocator, "\"router_refresh_interval\":{d},", .{op.router_refresh_interval});
    try appendJsonStrField(&js, allocator, "router_sketch_config", op.router_sketch_config, true);
    try appendJsonStrField(&js, allocator, "router_sketch_version", op.router_sketch_version, true);
    try js.print(allocator, "\"seed\":{d},", .{op.seed});
    try js.print(allocator, "\"strict_causal_invariance\":{},", .{op.strict_causal_invariance});
    try js.print(allocator, "\"swa_window\":{d},", .{op.swa_window});
    try js.print(allocator, "\"use_fused_hint8_decode\":{},", .{op.use_fused_hint8_decode});
    try appendJsonStrField(&js, allocator, "weight_quantization", op.weight_quantization, false);
    try js.appendSlice(allocator, "},");

    // Required suites (exact 10 fields per suite)
    try js.appendSlice(allocator, "\"required_suites\":[");
    for (spec.required_suites, 0..) |su, si| {
        if (si > 0) try js.append(allocator, ',');
        try js.append(allocator, '{');
        try appendJsonStrField(&js, allocator, "combined_prompt_sha256", &su.combined_prompt_sha256, true);
        try appendJsonStrField(&js, allocator, "combined_target_sha256", &su.combined_target_sha256, true);
        try appendJsonStrField(&js, allocator, "combined_window_sha256", &su.combined_window_sha256, true);
        try js.print(allocator, "\"cont_len\":{d},", .{su.cont_len});
        try js.print(allocator, "\"include_assistant_eos\":{},", .{su.include_assistant_eos});
        try appendJsonStrField(&js, allocator, "primary_native_kv_precision", su.primary_native_kv_precision, true);
        try js.print(allocator, "\"prompt_len\":{d},", .{su.prompt_len});
        try appendJsonStrField(&js, allocator, "role_mask_sha256", &su.role_mask_sha256, true);
        try appendJsonStrField(&js, allocator, "suite_name", su.suite_name, true);
        try js.print(allocator, "\"window_count\":{d}", .{su.window_count});
        try js.append(allocator, '}');
    }
    try js.appendSlice(allocator, "],");

    try appendJsonStrField(&js, allocator, "role_masks_bin_sha256", &spec.role_masks_bin_sha256, true);
    try js.print(allocator, "\"schema_version\":{d},", .{PROMOTION_LOCK_SCHEMA_VERSION_V3});
    try appendJsonStrField(&js, allocator, "source_manifest_sha256", &spec.source_manifest_sha256, true);
    try appendJsonStrField(&js, allocator, "tokenizer_config_sha256", &spec.tokenizer_config_sha256, true);
    try appendJsonStrField(&js, allocator, "tokenizer_sha256", &spec.tokenizer_sha256, true);
    try appendJsonStrField(&js, allocator, "tokens_bin_sha256", &spec.tokens_bin_sha256, false);
    try js.append(allocator, '}');

    const bytes = try js.toOwnedSlice(allocator);
    return .{
        .json = bytes,
        .sha256 = phase3_eval.hashBytesHex(bytes),
    };
}

pub fn encodePromotionLockV3FileBytes(allocator: std.mem.Allocator, spec: *const Phase6PromotionLockSpec) !struct {
    bytes: []u8,
    canonical_sha256: [64]u8,
    file_sha256: [64]u8,
} {
    var canon = try encodeCanonicalSpecV3Json(allocator, spec);
    defer canon.deinit(allocator);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.print(allocator, "{{\"schema_version\":{d},\"canonical_sha256\":\"{s}\",\"spec\":{s}}}\n", .{
        PROMOTION_LOCK_SCHEMA_VERSION_V3,
        canon.sha256,
        canon.json,
    });
    const bytes = try out.toOwnedSlice(allocator);
    return .{
        .bytes = bytes,
        .canonical_sha256 = canon.sha256,
        .file_sha256 = phase3_eval.hashBytesHex(bytes),
    };
}

pub fn writePromotionLockV3File(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    spec: *const Phase6PromotionLockSpec,
) !struct { canonical_sha256: [64]u8, file_sha256: [64]u8 } {
    try validatePhase6LedgerPath(out_path);
    const enc = try encodePromotionLockV3FileBytes(allocator, spec);
    defer allocator.free(enc.bytes);
    if (std.fs.path.dirname(out_path)) |parent| {
        try Io.Dir.cwd().createDirPath(io, parent);
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = enc.bytes });
    return .{ .canonical_sha256 = enc.canonical_sha256, .file_sha256 = enc.file_sha256 };
}

// ============================================================================
// 4. Fail-Closed Parser (Exact Key Counts + Duplicate-Key Rejection + Historical Audit)
// ============================================================================

pub const LoadedPhase6Lock = struct {
    arena: std.heap.ArenaAllocator,
    schema_version: u32,
    canonical_sha256: [64]u8,
    file_sha256: [64]u8,
    spec: Phase6PromotionLockSpec,

    pub fn deinit(self: *LoadedPhase6Lock) void {
        self.arena.deinit();
    }
};

pub const AuditedHistoricalLock = union(enum) {
    historical_v1_or_v2: phase5_lock.LoadedPromotionLock,
    current_v3: LoadedPhase6Lock,

    pub fn deinit(self: *AuditedHistoricalLock) void {
        switch (self.*) {
            .historical_v1_or_v2 => |*h| h.deinit(),
            .current_v3 => |*c| c.deinit(),
        }
    }
};

fn reqObj(v: std.json.Value) LockV3Error!std.json.ObjectMap {
    return switch (v) {
        .object => |o| o,
        else => error.InvalidPromotionLock,
    };
}

fn reqStr(o: std.json.ObjectMap, k: []const u8) LockV3Error![]const u8 {
    const v = o.get(k) orelse return error.InvalidPromotionLock;
    return switch (v) {
        .string => |s| s,
        else => error.InvalidPromotionLock,
    };
}

fn reqBool(o: std.json.ObjectMap, k: []const u8) LockV3Error!bool {
    const v = o.get(k) orelse return error.InvalidPromotionLock;
    return switch (v) {
        .bool => |b| b,
        else => error.InvalidPromotionLock,
    };
}

fn reqI32(o: std.json.ObjectMap, k: []const u8) LockV3Error!i32 {
    const v = o.get(k) orelse return error.InvalidPromotionLock;
    return switch (v) {
        .integer => |n| std.math.cast(i32, n) orelse error.InvalidRangeOrParameter,
        else => error.InvalidPromotionLock,
    };
}

fn reqU32(o: std.json.ObjectMap, k: []const u8) LockV3Error!u32 {
    const v = o.get(k) orelse return error.InvalidPromotionLock;
    return switch (v) {
        .integer => |n| std.math.cast(u32, n) orelse error.InvalidRangeOrParameter,
        else => error.InvalidPromotionLock,
    };
}

fn reqU64(o: std.json.ObjectMap, k: []const u8) LockV3Error!u64 {
    const v = o.get(k) orelse return error.InvalidPromotionLock;
    return switch (v) {
        .integer => |n| std.math.cast(u64, n) orelse error.InvalidRangeOrParameter,
        else => error.InvalidPromotionLock,
    };
}

fn reqUsize(o: std.json.ObjectMap, k: []const u8) LockV3Error!usize {
    const v = o.get(k) orelse return error.InvalidPromotionLock;
    return switch (v) {
        .integer => |n| std.math.cast(usize, n) orelse error.InvalidRangeOrParameter,
        else => error.InvalidPromotionLock,
    };
}

fn parseNativeComparatorObj(a: std.mem.Allocator, o: std.json.ObjectMap) !NativeComparatorLock {
    if (o.count() != NATIVE_COMPARATOR_FIELD_COUNT) return error.InvalidPromotionLock;
    return .{
        .kv_precision = try a.dupe(u8, try reqStr(o, "kv_precision")),
        .prefill_chunk = try reqU32(o, "prefill_chunk"),
        .load_drafter = try reqBool(o, "load_drafter"),
        .load_mtp = try reqBool(o, "load_mtp"),
        .max_verify_tokens = try reqU32(o, "max_verify_tokens"),
        .batch_size = try reqU32(o, "batch_size"),
        .weight_quantization = try a.dupe(u8, try reqStr(o, "weight_quantization")),
    };
}

/// Strictly parses and verifies a Phase VI v3 promotion lock (rejects v1/v2, duplicate keys,
/// unknown extra keys on EVERY nested object, canonical SHA-256 mismatch, and any invariant violation).
pub fn parseAndVerifyPhase6LockBytes(allocator: std.mem.Allocator, bytes: []const u8) !LoadedPhase6Lock {
    const file_sha = phase3_eval.hashBytesHex(bytes);

    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();

    const parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{
        .duplicate_field_behavior = .@"error",
    }) catch return error.InvalidPromotionLock;

    const root = try reqObj(parsed.value);
    if (root.count() != ROOT_V3_FIELD_COUNT) return error.InvalidPromotionLock;

    const outer_ver = try reqU32(root, "schema_version");
    if (outer_ver != PROMOTION_LOCK_SCHEMA_VERSION_V3) {
        return error.UnsupportedPromotionLockSchemaVersion;
    }
    const declared_canon = try parseNonZeroSha256Hex(try reqStr(root, "canonical_sha256"));

    const sp_obj = try reqObj(root.get("spec") orelse return error.InvalidPromotionLock);
    // 25 struct fields + `schema_version` = 26 JSON keys inside `spec`
    if (sp_obj.count() != SPEC_V3_FIELD_COUNT + 1) return error.InvalidPromotionLock;
    if ((try reqU32(sp_obj, "schema_version")) != PROMOTION_LOCK_SCHEMA_VERSION_V3) {
        return error.InvalidPromotionLock;
    }

    const nat_f32_obj = try reqObj(sp_obj.get("native_f32") orelse return error.InvalidPromotionLock);
    const nat_i8_obj = try reqObj(sp_obj.get("native_i8") orelse return error.InvalidPromotionLock);
    const cap_obj = try reqObj(sp_obj.get("capability") orelse return error.InvalidPromotionLock);
    if (cap_obj.count() != CAPABILITY_V3_FIELD_COUNT) return error.InvalidPromotionLock;
    const nd_obj = try reqObj(sp_obj.get("needle") orelse return error.InvalidPromotionLock);
    if (nd_obj.count() != NEEDLE_V3_FIELD_COUNT) return error.InvalidPromotionLock;
    const op_obj = try reqObj(sp_obj.get("op") orelse return error.InvalidPromotionLock);
    if (op_obj.count() != OP_V3_FIELD_COUNT) return error.InvalidPromotionLock;

    const suites_v = sp_obj.get("required_suites") orelse return error.InvalidPromotionLock;
    const suites_arr = switch (suites_v) {
        .array => |arr| arr.items,
        else => return error.InvalidPromotionLock,
    };
    if (suites_arr.len == 0) return error.EmptySuiteBinding;

    const suites = try a.alloc(SuiteLockEntryV3, suites_arr.len);
    for (suites_arr, 0..) |item, i| {
        const so = try reqObj(item);
        if (so.count() != SUITE_V3_FIELD_COUNT) return error.InvalidPromotionLock;
        suites[i] = .{
            .suite_name = try a.dupe(u8, try reqStr(so, "suite_name")),
            .window_count = try reqUsize(so, "window_count"),
            .prompt_len = try reqUsize(so, "prompt_len"),
            .cont_len = try reqUsize(so, "cont_len"),
            .primary_native_kv_precision = try a.dupe(u8, try reqStr(so, "primary_native_kv_precision")),
            .include_assistant_eos = try reqBool(so, "include_assistant_eos"),
            .role_mask_sha256 = try parseNonZeroSha256Hex(try reqStr(so, "role_mask_sha256")),
            .combined_window_sha256 = try parseNonZeroSha256Hex(try reqStr(so, "combined_window_sha256")),
            .combined_prompt_sha256 = try parseNonZeroSha256Hex(try reqStr(so, "combined_prompt_sha256")),
            .combined_target_sha256 = try parseNonZeroSha256Hex(try reqStr(so, "combined_target_sha256")),
        };
    }

    const spec = Phase6PromotionLockSpec{
        .build_git_sha = try a.dupe(u8, try reqStr(sp_obj, "build_git_sha")),
        .build_flags = try a.dupe(u8, try reqStr(sp_obj, "build_flags")),
        .binary_sha256 = try parseNonZeroSha256Hex(try reqStr(sp_obj, "binary_sha256")),
        .native_rfrt_full_sha256 = try parseNonZeroSha256Hex(try reqStr(sp_obj, "native_rfrt_full_sha256")),
        .native_rfrt_manifest_sha256 = try parseNonZeroSha256Hex(try reqStr(sp_obj, "native_rfrt_manifest_sha256")),
        .candidate_rfrt_full_sha256 = try parseNonZeroSha256Hex(try reqStr(sp_obj, "candidate_rfrt_full_sha256")),
        .candidate_rfrt_manifest_sha256 = try parseNonZeroSha256Hex(try reqStr(sp_obj, "candidate_rfrt_manifest_sha256")),
        .tokenizer_sha256 = try parseNonZeroSha256Hex(try reqStr(sp_obj, "tokenizer_sha256")),
        .tokenizer_config_sha256 = try parseNonZeroSha256Hex(try reqStr(sp_obj, "tokenizer_config_sha256")),
        .chat_template_sha256 = try parseNonZeroSha256Hex(try reqStr(sp_obj, "chat_template_sha256")),
        .chat_format_version = try a.dupe(u8, try reqStr(sp_obj, "chat_format_version")),
        .include_assistant_eos = try reqBool(sp_obj, "include_assistant_eos"),
        .dev_selection_criterion = try a.dupe(u8, try reqStr(sp_obj, "dev_selection_criterion")),
        .source_manifest_sha256 = try parseNonZeroSha256Hex(try reqStr(sp_obj, "source_manifest_sha256")),
        .holdout_manifest_sha256 = try parseNonZeroSha256Hex(try reqStr(sp_obj, "holdout_manifest_sha256")),
        .tokens_bin_sha256 = try parseNonZeroSha256Hex(try reqStr(sp_obj, "tokens_bin_sha256")),
        .role_masks_bin_sha256 = try parseNonZeroSha256Hex(try reqStr(sp_obj, "role_masks_bin_sha256")),
        .native_f32 = try parseNativeComparatorObj(a, nat_f32_obj),
        .native_i8 = try parseNativeComparatorObj(a, nat_i8_obj),
        .capability = .{
            .verifier_version = try a.dupe(u8, try reqStr(cap_obj, "verifier_version")),
            .thinking_mode = try a.dupe(u8, try reqStr(cap_obj, "thinking_mode")),
            .presence_penalty_milli = try reqU32(cap_obj, "presence_penalty_milli"),
            .max_new_tokens_math = try reqU32(cap_obj, "max_new_tokens_math"),
            .max_new_tokens_code = try reqU32(cap_obj, "max_new_tokens_code"),
            .max_new_tokens_if = try reqU32(cap_obj, "max_new_tokens_if"),
            .max_new_tokens_qa = try reqU32(cap_obj, "max_new_tokens_qa"),
            .stop_tokens_csv = try a.dupe(u8, try reqStr(cap_obj, "stop_tokens_csv")),
            .task_set_sha256 = try parseNonZeroSha256Hex(try reqStr(cap_obj, "task_set_sha256")),
        },
        .needle = .{
            .generator_version = try a.dupe(u8, try reqStr(nd_obj, "generator_version")),
            .corpus_manifest_sha256 = try parseNonZeroSha256Hex(try reqStr(nd_obj, "corpus_manifest_sha256")),
            .suite_sha256 = try parseNonZeroSha256Hex(try reqStr(nd_obj, "suite_sha256")),
            .min_trials_per_context = try reqU32(nd_obj, "min_trials_per_context"),
        },
        .required_suites = suites,
        .op = .{
            .adaptive_k_max = try reqU32(op_obj, "adaptive_k_max"),
            .adaptive_k_min = try reqU32(op_obj, "adaptive_k_min"),
            .adaptive_mass_thresh_milli = try reqI32(op_obj, "adaptive_mass_thresh_milli"),
            .adaptive_policy = try a.dupe(u8, try reqStr(op_obj, "adaptive_policy")),
            .batch_size = try reqU32(op_obj, "batch_size"),
            .bg_adaptive_top_m = try reqU32(op_obj, "bg_adaptive_top_m"),
            .bg_log_w_bias_milli = try reqI32(op_obj, "bg_log_w_bias_milli"),
            .bg_mode = try a.dupe(u8, try reqStr(op_obj, "bg_mode")),
            .block_size = try reqU32(op_obj, "block_size"),
            .decode_mode = try a.dupe(u8, try reqStr(op_obj, "decode_mode")),
            .load_drafter = try reqBool(op_obj, "load_drafter"),
            .load_mtp = try reqBool(op_obj, "load_mtp"),
            .max_context = try reqU32(op_obj, "max_context"),
            .max_verify_tokens = try reqU32(op_obj, "max_verify_tokens"),
            .measurement_mode = try a.dupe(u8, try reqStr(op_obj, "measurement_mode")),
            .p5_cache_policy = try a.dupe(u8, try reqStr(op_obj, "p5_cache_policy")),
            .p5_group_q = try reqU32(op_obj, "p5_group_q"),
            .p5_max_bg_nodes = try reqU32(op_obj, "p5_max_bg_nodes"),
            .p5_max_visits = try reqU32(op_obj, "p5_max_visits"),
            .p5_miss_policy = try a.dupe(u8, try reqStr(op_obj, "p5_miss_policy")),
            .p5_pin_sink_blocks = try reqU32(op_obj, "p5_pin_sink_blocks"),
            .p5_query_pool_len = try reqU32(op_obj, "p5_query_pool_len"),
            .p5_router_mode = try a.dupe(u8, try reqStr(op_obj, "p5_router_mode")),
            .p6_causal_turn_trigger_enabled = try reqBool(op_obj, "p6_causal_turn_trigger_enabled"),
            .p6_causal_turn_trigger_tokens_csv = try a.dupe(u8, try reqStr(op_obj, "p6_causal_turn_trigger_tokens_csv")),
            .p6_prefill_route_q = try reqU32(op_obj, "p6_prefill_route_q"),
            .p6_router_sticky_beta_milli = try reqI32(op_obj, "p6_router_sticky_beta_milli"),
            .p6_router_sticky_gamma_milli = try reqI32(op_obj, "p6_router_sticky_gamma_milli"),
            .p6_router_xlayer_alpha_milli = try reqI32(op_obj, "p6_router_xlayer_alpha_milli"),
            .prefill_mode = try a.dupe(u8, try reqStr(op_obj, "prefill_mode")),
            .recall_halo_blocks = try reqU32(op_obj, "recall_halo_blocks"),
            .recall_k = try reqU32(op_obj, "recall_k"),
            .recall_kv_cache_cap_mib = try reqU32(op_obj, "recall_kv_cache_cap_mib"),
            .recall_repr_mode = try a.dupe(u8, try reqStr(op_obj, "recall_repr_mode")),
            .recgen_cadence = try reqU32(op_obj, "recgen_cadence"),
            .release_lower_enc_weights = try reqBool(op_obj, "release_lower_enc_weights"),
            .retain_encoder_for_multiturn = try reqBool(op_obj, "retain_encoder_for_multiturn"),
            .router_artifact_sha256 = try a.dupe(u8, try reqStr(op_obj, "router_artifact_sha256")),
            .router_inv_temp_milli = try reqI32(op_obj, "router_inv_temp_milli"),
            .router_min_layer_frac_milli = try reqI32(op_obj, "router_min_layer_frac_milli"),
            .router_mode = try a.dupe(u8, try reqStr(op_obj, "router_mode")),
            .router_refresh_interval = try reqU32(op_obj, "router_refresh_interval"),
            .router_sketch_config = try a.dupe(u8, try reqStr(op_obj, "router_sketch_config")),
            .router_sketch_version = try a.dupe(u8, try reqStr(op_obj, "router_sketch_version")),
            .seed = try reqU64(op_obj, "seed"),
            .strict_causal_invariance = try reqBool(op_obj, "strict_causal_invariance"),
            .swa_window = try reqU32(op_obj, "swa_window"),
            .use_fused_hint8_decode = try reqBool(op_obj, "use_fused_hint8_decode"),
            .weight_quantization = try a.dupe(u8, try reqStr(op_obj, "weight_quantization")),
        },
        .expected_run_id = try a.dupe(u8, try reqStr(sp_obj, "expected_run_id")),
        .expected_ledger_path = try a.dupe(u8, try reqStr(sp_obj, "expected_ledger_path")),
    };

    var canon = try encodeCanonicalSpecV3Json(a, &spec);
    defer canon.deinit(a);
    if (!std.mem.eql(u8, &canon.sha256, &declared_canon)) {
        return error.CanonicalHashMismatch;
    }

    return .{
        .arena = arena,
        .schema_version = PROMOTION_LOCK_SCHEMA_VERSION_V3,
        .canonical_sha256 = canon.sha256,
        .file_sha256 = file_sha,
        .spec = spec,
    };
}

pub fn loadAndVerifyPhase6LockFile(allocator: std.mem.Allocator, io: Io, path: []const u8) !LoadedPhase6Lock {
    const bytes = try Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(bytes);
    return try parseAndVerifyPhase6LockBytes(allocator, bytes);
}

pub fn loadHistoricalLockFileForAudit(allocator: std.mem.Allocator, io: Io, path: []const u8) !AuditedHistoricalLock {
    const bytes = try Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(bytes);
    return try parseHistoricalLockBytesForAudit(allocator, bytes);
}

/// Read-only audit loader supporting immutable historical v1 (`a63d7831...`), v2, AND current v3 locks.
/// Cannot be used to mint a Phase VI confirmation ticket!
pub fn parseHistoricalLockBytesForAudit(allocator: std.mem.Allocator, bytes: []const u8) !AuditedHistoricalLock {
    var probe_arena = std.heap.ArenaAllocator.init(allocator);
    defer probe_arena.deinit();
    const parsed = std.json.parseFromSlice(std.json.Value, probe_arena.allocator(), bytes, .{
        .duplicate_field_behavior = .@"error",
    }) catch return error.InvalidPromotionLock;
    const root = try reqObj(parsed.value);
    const ver = try reqU32(root, "schema_version");
    if (ver == PROMOTION_LOCK_SCHEMA_VERSION_V3) {
        return .{ .current_v3 = try parseAndVerifyPhase6LockBytes(allocator, bytes) };
    }
    if (ver == PROMOTION_LOCK_SCHEMA_VERSION_V1 or ver == PROMOTION_LOCK_SCHEMA_VERSION_V2) {
        return .{ .historical_v1_or_v2 = try phase5_lock.parseAndVerifyPromotionLockBytesForAudit(allocator, bytes) };
    }
    return error.UnsupportedPromotionLockSchemaVersion;
}

// ============================================================================
// 5. Live Confirmation Runtime Verification (Zero Hardcoded Oracle/Bypass Holes)
// ============================================================================

pub const Phase6ConfirmationRuntimeContext = struct {
    phase: Phase6ExecutionPhase,
    partition: phase6_corpus.Phase6Partition,
    /// Mandatory live `OracleAuditState` extracted directly from `SessionConfig` / `MetalSession`!
    oracle_audit: generation.session.OracleAuditState,
    /// Mandatory non-empty build identity (NO optional skip allowed in v3!).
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
    include_assistant_eos: bool,
    dev_selection_criterion: []const u8,
    source_manifest_sha256: [64]u8,
    holdout_manifest_sha256: [64]u8,
    tokens_bin_sha256: [64]u8,
    role_masks_bin_sha256: [64]u8,
    /// Active native comparator actually executed for this suite (closes v2 KV precision bypass!).
    active_native_comparator: NativeComparatorLock,
    capability: CapabilityBindingV3,
    needle: NeedleBindingV3,
    suite_name: []const u8,
    actual_window_count: usize,
    actual_prompt_len: usize,
    actual_cont_len: usize,
    actual_suite_include_assistant_eos: bool,
    eval_windows_limit: usize,
    per_domain_limit: usize,
    actual_role_mask_sha256: [64]u8,
    actual_combined_window_sha256: [64]u8,
    actual_combined_prompt_sha256: [64]u8,
    actual_combined_target_sha256: [64]u8,
    op: OperatingPointLockV3,
    run_id: []const u8,
    ledger_path: []const u8,
};

pub const VerifiedPhase6Ticket = struct {
    lock_canonical_sha256: [64]u8,
    lock_file_sha256: [64]u8,
    suite_name: []const u8,
    primary_native_kv_precision: []const u8,
};

/// Fail-closed Phase VI confirmation gate verifying every single live runtime binding against v3 lock.
pub fn verifyPhase6ConfirmationRuntime(
    lock: *const LoadedPhase6Lock,
    ctx: *const Phase6ConfirmationRuntimeContext,
) LockV3Error!VerifiedPhase6Ticket {
    if (lock.schema_version != PROMOTION_LOCK_SCHEMA_VERSION_V3) {
        return error.UnsupportedPromotionLockSchemaVersion;
    }

    // 1. Fail closed on ANY live oracle/diagnostic hook first!
    if (ctx.oracle_audit.hasAnyDiagnosticOrOracle()) {
        return error.OracleModeForbiddenInLock;
    }

    // 2. Partition & phase discipline + zero subsetting
    try enforcePhase6PartitionAccess(ctx.phase, ctx.partition);
    if (ctx.eval_windows_limit != 0 or ctx.per_domain_limit != 0) {
        return error.ConfirmationSubsetForbidden;
    }

    // 3. Mandatory build identity (zero optional skip!)
    const sp = &lock.spec;
    if (ctx.build_git_sha.len < 7 or ctx.build_flags.len == 0 or !isNonZeroSha256Hex(&ctx.binary_sha256)) {
        return error.MissingBuildIdentity;
    }
    if (!std.mem.eql(u8, ctx.build_git_sha, sp.build_git_sha) or
        !std.mem.eql(u8, ctx.build_flags, sp.build_flags) or
        !std.mem.eql(u8, &ctx.binary_sha256, &sp.binary_sha256))
    {
        return error.BuildIdentityMismatch;
    }

    // 4. Checkpoint, tokenizer & corpus identities
    if (!std.mem.eql(u8, &ctx.native_rfrt_full_sha256, &sp.native_rfrt_full_sha256) or
        !std.mem.eql(u8, &ctx.native_rfrt_manifest_sha256, &sp.native_rfrt_manifest_sha256) or
        !std.mem.eql(u8, &ctx.candidate_rfrt_full_sha256, &sp.candidate_rfrt_full_sha256) or
        !std.mem.eql(u8, &ctx.candidate_rfrt_manifest_sha256, &sp.candidate_rfrt_manifest_sha256))
    {
        return error.CheckpointIdentityMismatch;
    }
    if (!std.mem.eql(u8, &ctx.tokenizer_sha256, &sp.tokenizer_sha256) or
        !std.mem.eql(u8, &ctx.tokenizer_config_sha256, &sp.tokenizer_config_sha256) or
        !std.mem.eql(u8, &ctx.chat_template_sha256, &sp.chat_template_sha256) or
        !std.mem.eql(u8, ctx.chat_format_version, sp.chat_format_version) or
        ctx.include_assistant_eos != sp.include_assistant_eos)
    {
        return error.TokenizerIdentityMismatch;
    }
    if (!std.mem.eql(u8, ctx.dev_selection_criterion, sp.dev_selection_criterion) or
        !std.mem.eql(u8, &ctx.source_manifest_sha256, &sp.source_manifest_sha256) or
        !std.mem.eql(u8, &ctx.holdout_manifest_sha256, &sp.holdout_manifest_sha256) or
        !std.mem.eql(u8, &ctx.tokens_bin_sha256, &sp.tokens_bin_sha256) or
        !std.mem.eql(u8, &ctx.role_masks_bin_sha256, &sp.role_masks_bin_sha256))
    {
        return error.CorpusIdentityMismatch;
    }

    // 5. Operating point, capability & needle bindings
    try validateOperatingPointV3Invariants(&ctx.op);
    if (!ctx.op.eql(sp.op)) return error.OperatingPointMismatch;
    if (!ctx.capability.eql(sp.capability)) return error.CapabilityBindingMismatch;
    if (!ctx.needle.eql(sp.needle)) return error.NeedleBindingMismatch;

    // 6. Suite lookup + exact primary Native comparator binding (closes v2 native precision bypass!)
    var found_suite: ?SuiteLockEntryV3 = null;
    for (sp.required_suites) |su| {
        if (std.mem.eql(u8, su.suite_name, ctx.suite_name)) {
            found_suite = su;
            break;
        }
    }
    const su = found_suite orelse return error.SuiteNotBoundInLock;
    if (ctx.actual_window_count != su.window_count or
        ctx.actual_prompt_len != su.prompt_len or
        ctx.actual_cont_len != su.cont_len or
        ctx.actual_suite_include_assistant_eos != su.include_assistant_eos or
        !std.mem.eql(u8, &ctx.actual_role_mask_sha256, &su.role_mask_sha256) or
        !std.mem.eql(u8, &ctx.actual_combined_window_sha256, &su.combined_window_sha256) or
        !std.mem.eql(u8, &ctx.actual_combined_prompt_sha256, &su.combined_prompt_sha256) or
        !std.mem.eql(u8, &ctx.actual_combined_target_sha256, &su.combined_target_sha256))
    {
        return error.SuiteBindingMismatch;
    }

    const expected_comp = if (std.mem.eql(u8, su.primary_native_kv_precision, "f32"))
        sp.native_f32
    else
        sp.native_i8;
    try validateNativeComparator(ctx.active_native_comparator, su.primary_native_kv_precision);
    if (!ctx.active_native_comparator.eql(expected_comp)) {
        return error.NativeComparatorMismatch;
    }

    // 7. Run ID & protected ledger path
    try validatePhase6LedgerPath(ctx.ledger_path);
    if (!phase5_lock.matchesExpectedRunId(sp.expected_run_id, ctx.run_id)) {
        return error.RunIdMismatch;
    }
    if (!std.mem.eql(u8, ctx.ledger_path, sp.expected_ledger_path)) {
        return error.LedgerPathMismatch;
    }

    return .{
        .lock_canonical_sha256 = lock.canonical_sha256,
        .lock_file_sha256 = lock.file_sha256,
        .suite_name = su.suite_name,
        .primary_native_kv_precision = su.primary_native_kv_precision,
    };
}

// ============================================================================
// 6. Schema v4 Holdout Manifest -> Canonical SuiteLockEntryV3 Computation
// ============================================================================

pub const ComputedHoldoutManifestLockData = struct {
    holdout_manifest_sha256: [64]u8,
    tokens_bin_sha256: [64]u8,
    role_masks_bin_sha256: [64]u8,
    entries: []SuiteLockEntryV3,

    pub fn deinit(self: *ComputedHoldoutManifestLockData, allocator: std.mem.Allocator) void {
        for (self.entries) |e| allocator.free(e.suite_name);
        allocator.free(self.entries);
    }
};

/// Computes and cryptographically verifies all `SuiteLockEntryV3` combined hashes from a sealed
/// Schema v4 `phase6_holdout_manifest.json` (pure metadata/hash computation — never evaluates or
/// prints any holdout text; fails closed on non-holdout partition or any file/window hash mismatch).
pub fn computePhase6HoldoutSuiteLockEntries(
    allocator: std.mem.Allocator,
    io: Io,
    holdout_manifest_path: []const u8,
    suite_names: []const []const u8,
    include_assistant_eos: bool,
    native_f32_max_prompt_len: usize,
) !ComputedHoldoutManifestLockData {
    if (suite_names.len == 0) return error.EmptySuiteBinding;

    const man_bytes = try Io.Dir.cwd().readFileAlloc(io, holdout_manifest_path, allocator, .unlimited);
    defer allocator.free(man_bytes);
    const holdout_man_sha = phase3_eval.hashBytesHex(man_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, man_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidPromotionLock;
    const root = parsed.value.object;

    const schema_v = root.get("schema_version") orelse return error.InvalidPromotionLock;
    if (schema_v != .integer or schema_v.integer != phase6_corpus.PHASE6_SCHEMA_VERSION) {
        return error.InvalidPromotionLock;
    }
    const part_s = switch (root.get("partition") orelse return error.InvalidPromotionLock) {
        .string => |s| s,
        else => return error.InvalidPromotionLock,
    };
    if (!std.mem.eql(u8, part_s, "holdout")) return error.HoldoutPartitionRequired;

    const tok_path = switch (root.get("tokens_bin_path") orelse return error.InvalidPromotionLock) {
        .string => |s| s,
        else => return error.InvalidPromotionLock,
    };
    const decl_tok_sha = switch (root.get("tokens_bin_sha256") orelse return error.InvalidPromotionLock) {
        .string => |s| s,
        else => return error.InvalidPromotionLock,
    };
    const role_path = switch (root.get("role_masks_bin_path") orelse return error.InvalidPromotionLock) {
        .string => |s| s,
        else => return error.InvalidPromotionLock,
    };
    const decl_role_sha = switch (root.get("role_masks_bin_sha256") orelse return error.InvalidPromotionLock) {
        .string => |s| s,
        else => return error.InvalidPromotionLock,
    };

    const actual_tok_sha = try phase3_eval.hashFileHex(allocator, io, tok_path);
    const actual_role_sha = try phase3_eval.hashFileHex(allocator, io, role_path);
    if (!std.mem.eql(u8, &actual_tok_sha, decl_tok_sha) or
        !std.mem.eql(u8, &actual_role_sha, decl_role_sha))
    {
        return error.CorpusIdentityMismatch;
    }

    const entries = try allocator.alloc(SuiteLockEntryV3, suite_names.len);
    var built: usize = 0;
    errdefer {
        for (entries[0..built]) |e| allocator.free(e.suite_name);
        allocator.free(entries);
    }

    for (suite_names, 0..) |sname, si| {
        const wins = try phase6_corpus.loadPhase6ManifestSuite(allocator, io, holdout_manifest_path, sname, true);
        defer {
            for (wins) |*w| w.deinit(allocator);
            allocator.free(wins);
        }
        if (wins.len == 0) return error.EmptySuiteBinding;

        var win_hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var prm_hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var tgt_hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var rmk_hasher = std.crypto.hash.sha2.Sha256.init(.{});

        const first_p = wins[0].prompt_len;
        const first_c = wins[0].cont_len;
        for (wins) |w| {
            if (w.prompt_len != first_p or w.cont_len != first_c) return error.SuiteBindingMismatch;
            const r_sha = phase5_corpus.hashRoleSliceHex(w.roles);
            win_hasher.update(&w.window_sha256);
            prm_hasher.update(&w.prompt_sha256);
            tgt_hasher.update(&w.target_sha256);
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

        entries[si] = .{
            .suite_name = try allocator.dupe(u8, sname),
            .window_count = wins.len,
            .prompt_len = first_p,
            .cont_len = first_c,
            .primary_native_kv_precision = if (first_p <= native_f32_max_prompt_len) "f32" else "i8",
            .include_assistant_eos = include_assistant_eos,
            .role_mask_sha256 = phase4_corpus.digestToHex(rd),
            .combined_window_sha256 = phase4_corpus.digestToHex(wd),
            .combined_prompt_sha256 = phase4_corpus.digestToHex(pd),
            .combined_target_sha256 = phase4_corpus.digestToHex(td),
        };
        built += 1;
    }

    return .{
        .holdout_manifest_sha256 = holdout_man_sha,
        .tokens_bin_sha256 = actual_tok_sha,
        .role_masks_bin_sha256 = actual_role_sha,
        .entries = entries,
    };
}
