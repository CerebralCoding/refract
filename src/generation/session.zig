const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const sampler_mod = @import("sampler.zig");

pub const MAX_LEVELS: usize = photon.MAX_LEVELS;

pub const GenerationError = error{
    UnsupportedMode,
    RecGenUnsupportedForDimMismatch,
    LowerEncodersReleased,
    ContextLengthExceeded,
    Cancelled,
    SessionNotPrefilled,
    AlreadyStoppedAtEos,
    KvCacheOverflow,
    InvalidSessionConfig,
    RequiredBlockNotEligible,
    OracleModeForbiddenInLock,
    CompressedKvUnexpectedMiss,
    CounterRegression,
};

pub const Error = GenerationError ||
    sampler_mod.SamplerError ||
    photon.Error ||
    core.CoreError ||
    std.mem.Allocator.Error;

/// Independently selectable PHOTON generation schedule (PHOTON_SPEC §5).
pub const GenerationMode = enum(u8) {
    /// Normative Eager Teacher-Forced HierGen (PHOTON_SPEC §5.2):
    /// advances encoder level `l` strictly when a level-`l` chunk completes (`T % C_{<=l} == 0`).
    hier_gen = 0,
    /// Optional Formal Appendix B.2 Def. B.2 Meta-Context HierGen (diagnostic mode):
    /// decodes hat-fed within a meta-context and re-encodes bottom-up only at meta-context boundaries.
    hier_gen_meta = 1,
    /// Recursive Generation (PHOTON_SPEC §5.3, Theorem B.6):
    /// discards lower encoder KV caches `1..L-1` post-prefill and advances only top-level `KV^(L)`
    /// from decoder-side bottleneck reconstructions `X_hat^(L-1)`.
    rec_gen = 2,
};

/// Opt-in One-Softmax Coarse Background mode for `dec[1]` split-region attention (Phase II P2-G6 & Phase IV P4-G4).
pub const OneSoftmaxBgMode = enum(u8) {
    none = 0,
    mean = 1,
    /// Disjoint hierarchical tree at Level 1 (256-tok parents) + exact L0 descent around recalled blocks/tail.
    hier_l1 = 2,
    /// Disjoint hierarchical tree at Level 2 (4096-tok grandparents) + exact L1/L0 descent around recalled blocks/tail.
    hier_l2 = 3,
    /// Adaptive disjoint tree: top-M highest-score unrefined leaves kept at L0 resolution + residual L1/L2 parents for all remaining history.
    hier_adaptive = 4,

    pub fn parse(s: []const u8) ?OneSoftmaxBgMode {
        if (std.mem.eql(u8, s, "none")) return .none;
        if (std.mem.eql(u8, s, "mean")) return .mean;
        if (std.mem.eql(u8, s, "hier_l1")) return .hier_l1;
        if (std.mem.eql(u8, s, "hier_l2")) return .hier_l2;
        if (std.mem.eql(u8, s, "hier_adaptive")) return .hier_adaptive;
        return null;
    }

    pub fn isHierarchical(self: OneSoftmaxBgMode) bool {
        return self == .hier_l1 or self == .hier_l2 or self == .hier_adaptive;
    }
};

/// Opt-in Phase IV recall representation policy (P4-G3).
/// Default `.stateless_halo` preserves 100% canonical Phase III behavior.
pub const RecallRepresentationMode = enum(u8) {
    /// Canonical stateless GDN rematerialization with causal halo (`H = recall_halo_blocks * B`).
    stateless_halo = 0,
    /// Diagnostic ONLY (P4-G3 Modes C/D): copy exact stored candidate post-RoPE K & V from causal forward.
    exact_kv_oracle = 1,
    /// Diagnostic ONLY (P4-G3 Mode E): dense exact candidate post-RoPE K & V over ALL eligible historical tokens.
    dense_exact_kv_oracle = 2,
    /// Deployable causal state-aware recall: bounded-cap per-head-token INT8 quantized historical K/V cache
    /// with deterministic sink+recency retention and transparent `.stateless_halo` fallback on cache miss.
    compressed_kv_int8 = 3,

    pub fn parse(s: []const u8) ?RecallRepresentationMode {
        if (std.mem.eql(u8, s, "stateless_halo")) return .stateless_halo;
        if (std.mem.eql(u8, s, "exact_kv_oracle")) return .exact_kv_oracle;
        if (std.mem.eql(u8, s, "dense_exact_kv_oracle")) return .dense_exact_kv_oracle;
        if (std.mem.eql(u8, s, "compressed_kv_int8")) return .compressed_kv_int8;
        return null;
    }

    pub fn isDiagnosticOracle(self: RecallRepresentationMode) bool {
        return self == .exact_kv_oracle or self == .dense_exact_kv_oracle;
    }
};

/// Opt-in Phase V 2x2+ diagnostic prefill x decode factorial oracle mode (P5-G1 / P5-G2).
/// Default `.none` preserves 100% canonical production behavior (never a silent fallback).
/// Strictly gated non-production diagnostic switch; `.hd` and `.hs` are reserved for P5-G2.
pub const Phase5OracleMode = enum(u8) {
    /// Production / canonical behavior (default).
    none = 0,
    /// Diagnostic ONLY (P5-G1): Candidate full causal dense exact attention during preceding prompt
    /// rows AND final prompt row + continuation decode.
    dd = 1,
    /// Diagnostic ONLY (P5-G1): Candidate SWA-only (Phase IV Stage 1) during preceding prompt rows;
    /// candidate dense exact attention on final prompt row + continuation decode (reproducing Phase IV Mode E).
    sd = 2,
    /// Diagnostic ONLY (P5-G1): Candidate full causal dense exact attention during preceding prompt rows;
    /// Phase IV deployable sparse + hierarchical decode on final prompt row + continuation.
    ds = 3,
    /// Diagnostic ONLY (P5-G1): Candidate SWA-only during preceding prompt rows;
    /// Phase IV deployable sparse + hierarchical decode on final prompt row + continuation (OP-A/OP-B).
    ss = 4,
    /// Reserved for P5-G2: Hierarchical prefill + dense exact decode.
    hd = 5,
    /// Reserved for P5-G2: Hierarchical prefill + deployable sparse/hierarchical decode.
    hs = 6,

    pub fn parse(s: []const u8) ?Phase5OracleMode {
        if (std.mem.eql(u8, s, "none")) return .none;
        if (std.mem.eql(u8, s, "dd") or std.mem.eql(u8, s, "DD")) return .dd;
        if (std.mem.eql(u8, s, "sd") or std.mem.eql(u8, s, "SD")) return .sd;
        if (std.mem.eql(u8, s, "ds") or std.mem.eql(u8, s, "DS")) return .ds;
        if (std.mem.eql(u8, s, "ss") or std.mem.eql(u8, s, "SS")) return .ss;
        if (std.mem.eql(u8, s, "hd") or std.mem.eql(u8, s, "HD")) return .hd;
        if (std.mem.eql(u8, s, "hs") or std.mem.eql(u8, s, "HS")) return .hs;
        return null;
    }

    pub fn name(self: Phase5OracleMode) []const u8 {
        return switch (self) {
            .none => "none",
            .dd => "DD",
            .sd => "SD",
            .ds => "DS",
            .ss => "SS",
            .hd => "HD",
            .hs => "HS",
        };
    }

    pub fn isDiagnosticOracle(self: Phase5OracleMode) bool {
        return self != .none;
    }

    pub fn isReservedG2(self: Phase5OracleMode) bool {
        return self == .hd or self == .hs;
    }

    pub fn usesCausalHierPrefill(self: Phase5OracleMode) bool {
        return self == .hd or self == .hs;
    }

    pub fn usesDenseExactPrefill(self: Phase5OracleMode) bool {
        return self == .dd or self == .ds;
    }

    pub fn usesSwaOnlyPrefill(self: Phase5OracleMode) bool {
        return self == .sd or self == .ss;
    }

    pub fn usesDenseExactDecode(self: Phase5OracleMode) bool {
        return self == .dd or self == .sd or self == .hd;
    }

    pub fn usesSparseHierDecode(self: Phase5OracleMode) bool {
        return self == .ds or self == .ss or self == .hs;
    }
};

/// Opt-in Phase VI (P6-G1) diagnostic retrieval intervention / exact-mass decode oracle mode.
/// Default `.none` preserves 100% canonical production behavior and MUST fail closed in locked mode.
pub const Phase6OracleIntervention = enum(u8) {
    /// Production / canonical behavior (default).
    none = 0,
    /// Diagnostic ONLY (P6-G1 `FF`/`BF`): equal-K replacement of the lowest-ranked non-required
    /// eligible router blocks with missing causal required blocks `R_i \ S_router`.
    required_block_replace = 1,
    /// Diagnostic ONLY (P6-G1 `FO-shared-lag0`): 0-lag shared-layer exact-mass oracle during decode
    /// (two-pass GDN-preserving query probe on current `q_t` over `oracle_exact_k`).
    exact_mass_shared_lag0 = 2,
    /// Diagnostic ONLY (P6-G1 `FO-perlayer-lag0`): 0-lag per-layer exact-mass oracle during decode
    /// (each full-attention layer independently selects and attends to its own top-K exact-mass blocks).
    exact_mass_perlayer_lag0 = 3,

    pub fn parse(s: []const u8) ?Phase6OracleIntervention {
        if (std.mem.eql(u8, s, "none")) return .none;
        if (std.mem.eql(u8, s, "required_block_replace")) return .required_block_replace;
        if (std.mem.eql(u8, s, "exact_mass_shared_lag0")) return .exact_mass_shared_lag0;
        if (std.mem.eql(u8, s, "exact_mass_perlayer_lag0")) return .exact_mass_perlayer_lag0;
        return null;
    }

    pub fn isDiagnosticOracle(self: Phase6OracleIntervention) bool {
        return self != .none;
    }

    pub fn needsExactKvCapture(self: Phase6OracleIntervention) bool {
        return self == .exact_mass_shared_lag0 or self == .exact_mass_perlayer_lag0;
    }
};

/// Live runtime audit snapshot derived directly from `SessionConfig` + attached GPU probes.
/// Passed to Phase V/VI lock validators (never hardcoded literals) so locked confirmation runs
/// fail closed with `error.OracleModeForbiddenInLock` whenever ANY diagnostic or oracle hook is active.
pub const OracleAuditState = struct {
    phase5_oracle_mode: Phase5OracleMode = .none,
    phase6_oracle_intervention: Phase6OracleIntervention = .none,
    sparse_router_mode: SparseRouterMode = .lightning_indexer,
    recall_repr_mode: RecallRepresentationMode = .stateless_halo,
    has_oracle_target_blocks: bool = false,
    has_oracle_required_blocks: bool = false,
    has_fixed_recall_blocks: bool = false,
    has_fixed_step_trace: bool = false,
    capture_exact_kv_diagnostic: bool = false,
    has_g1_step_probe: bool = false,
    has_state_probe: bool = false,

    pub fn hasAnyDiagnosticOrOracle(self: OracleAuditState) bool {
        return self.phase5_oracle_mode.isDiagnosticOracle() or
            self.phase6_oracle_intervention.isDiagnosticOracle() or
            self.sparse_router_mode.isDiagnosticOracle() or
            self.sparse_router_mode == .random_eligible or
            self.recall_repr_mode.isDiagnosticOracle() or
            self.has_oracle_target_blocks or
            self.has_oracle_required_blocks or
            self.has_fixed_recall_blocks or
            self.has_fixed_step_trace or
            self.capture_exact_kv_diagnostic or
            self.has_g1_step_probe or
            self.has_state_probe;
    }

    pub fn enforceLockedMode(self: OracleAuditState) GenerationError!void {
        if (self.hasAnyDiagnosticOrOracle()) {
            return error.OracleModeForbiddenInLock;
        }
    }
};

/// Opt-in Phase V (P5-G2) causal hierarchical/sparse tiled prefill policy.
/// Default `.legacy_swa` preserves 100% existing P1-P4 behavior and reproductions.
pub const Phase5PrefillMode = enum(u8) {
    /// Legacy Phase I-IV SWA-only tiled prefill (default).
    legacy_swa = 0,
    /// Strict prefix- and chunk-invariant causal microgroup frontier prefill (`g = [a, b)` of length `Q`
    /// on the absolute position grid). Every prompt token `t` — including the final prefill token `T-1` —
    /// routes strictly on its absolute group-start frontier (`group_idx = t / Q`, anchored at `g * Q`)
    /// with zero prompt-boundary special-casing.
    causal_group_frontier = 1,
    /// Exact decode-policy parity reference (`Q = 1` per-token causal routing).
    causal_row_reference = 2,
    /// Boundary-aware causal microgroup frontier prefill: identical to `.causal_group_frontier` on
    /// `[0, T-1)`, then executes the final prefill token `T-1` as an isolated 1-token exact-`q_{T-1}`
    /// multi-layer consensus step (preserves sealed-G7 `9d5c8d07` / `e8c9b3d9` behavior; state on `T-1`
    /// is boundary-dependent).
    causal_group_frontier_boundary_exact = 3,

    pub fn parse(s: []const u8) ?Phase5PrefillMode {
        if (std.mem.eql(u8, s, "legacy_swa")) return .legacy_swa;
        if (std.mem.eql(u8, s, "causal_group_frontier")) return .causal_group_frontier;
        if (std.mem.eql(u8, s, "causal_row_reference")) return .causal_row_reference;
        if (std.mem.eql(u8, s, "causal_group_frontier_boundary_exact")) return .causal_group_frontier_boundary_exact;
        return null;
    }

    pub fn isCausalHierarchical(self: Phase5PrefillMode) bool {
        return self == .causal_group_frontier or
            self == .causal_group_frontier_boundary_exact or
            self == .causal_row_reference;
    }

    pub fn usesBoundaryExactFinalToken(self: Phase5PrefillMode) bool {
        return self == .causal_group_frontier_boundary_exact;
    }

    pub fn isValidGroupQ(q: u32) bool {
        return q == 1 or q == 16 or q == 32 or q == 64 or q == 128 or q == 256 or q == 512;
    }
};

/// Opt-in Phase V (P5-G3) hierarchical extrema upper-bound router policy.
/// Default `.legacy` keeps existing Phase III/IV `sparse_router_mode` with zero P5 extrema overhead.
pub const Phase5RouterMode = enum(u8) {
    legacy = 0,
    extrema = 1,
    pool_max_extrema = 2,
    pool_lse_extrema = 3,
    two_stage_rerank = 4,

    pub fn parse(s: []const u8) ?Phase5RouterMode {
        if (std.mem.eql(u8, s, "legacy")) return .legacy;
        if (std.mem.eql(u8, s, "extrema")) return .extrema;
        if (std.mem.eql(u8, s, "pool_max_extrema")) return .pool_max_extrema;
        if (std.mem.eql(u8, s, "pool_lse_extrema")) return .pool_lse_extrema;
        if (std.mem.eql(u8, s, "two_stage_rerank")) return .two_stage_rerank;
        return null;
    }

    pub fn isExtrema(self: Phase5RouterMode) bool {
        return self != .legacy;
    }
};

/// Opt-in Phase V (P5-G3) bounded compressed-KV historical cache retention policy under matched slot/byte cap.
/// Default `.recency_ring` preserves Phase IV sink+recency ring behavior.
pub const Phase5CachePolicy = enum(u8) {
    recency_ring = 0,
    stratified_coverage = 1,
    causal_salience_coverage = 2,
    causal_salience_hybrid = 3,

    pub fn parse(s: []const u8) ?Phase5CachePolicy {
        if (std.mem.eql(u8, s, "recency_ring")) return .recency_ring;
        if (std.mem.eql(u8, s, "stratified_coverage")) return .stratified_coverage;
        if (std.mem.eql(u8, s, "causal_salience_coverage")) return .causal_salience_coverage;
        if (std.mem.eql(u8, s, "causal_salience_hybrid")) return .causal_salience_hybrid;
        return null;
    }
};

/// Opt-in Phase VII (G3 §5.1) 2x2 eviction-routing ablation arm.
pub const P6AblationArm = enum(u8) {
    r00 = 0,
    r01 = 1,
    r10 = 2,
    r11 = 3,

    pub fn parse(s: []const u8) ?P6AblationArm {
        if (std.mem.eql(u8, s, "r00") or std.mem.eql(u8, s, "R00")) return .r00;
        if (std.mem.eql(u8, s, "r01") or std.mem.eql(u8, s, "R01")) return .r01;
        if (std.mem.eql(u8, s, "r10") or std.mem.eql(u8, s, "R10")) return .r10;
        if (std.mem.eql(u8, s, "r11") or std.mem.eql(u8, s, "R11")) return .r11;
        return null;
    }

    pub fn name(self: P6AblationArm) []const u8 {
        return switch (self) {
            .r00 => "R00",
            .r01 => "R01",
            .r10 => "R10",
            .r11 => "R11",
        };
    }

    pub fn shortlistResidentBackfill(self: P6AblationArm) bool {
        return self == .r10 or self == .r11;
    }

    pub fn normResidentOnly(self: P6AblationArm) bool {
        return self == .r01 or self == .r11;
    }

    pub fn applyTo(self: P6AblationArm, cfg: *SessionConfig) void {
        cfg.p6_shortlist_resident_backfill = self.shortlistResidentBackfill();
        cfg.p6_norm_resident_only = self.normResidentOnly();
    }
};

/// Opt-in Phase VII (G3 §5.2) matched-byte bounded historical KV retention policy.
pub const P6RetentionPolicy = enum(u8) {
    /// Existing Phase VI OP-P6-Bal policy (default when null on OP-P6-Bal).
    causal_salience_hybrid = 0,
    /// Pinned sink + modulo recency ring under identical matched slot/byte cap.
    recency_only = 1,
    /// Pinned sink + protected recent window + logarithmic-age stratified coverage backbone.
    age_stratified = 2,
    /// Per-layer normalized salience across ALL full-attention layers + peak importance + age diversity.
    normalized_all_layer_salience = 3,

    pub fn parse(s: []const u8) ?P6RetentionPolicy {
        if (std.mem.eql(u8, s, "hybrid") or std.mem.eql(u8, s, "causal_salience_hybrid")) return .causal_salience_hybrid;
        if (std.mem.eql(u8, s, "recency") or std.mem.eql(u8, s, "recency_only") or std.mem.eql(u8, s, "recency_ring")) return .recency_only;
        if (std.mem.eql(u8, s, "age_stratified") or std.mem.eql(u8, s, "stratified_coverage")) return .age_stratified;
        if (std.mem.eql(u8, s, "normalized_all_layer") or std.mem.eql(u8, s, "normalized_all_layer_salience")) return .normalized_all_layer_salience;
        return null;
    }

    pub fn name(self: P6RetentionPolicy) []const u8 {
        return switch (self) {
            .causal_salience_hybrid => "causal_salience_hybrid",
            .recency_only => "recency_only",
            .age_stratified => "age_stratified",
            .normalized_all_layer_salience => "normalized_all_layer_salience",
        };
    }
};

/// Policy when a routed exact-recall block is evicted/missing from the bounded `compressed_kv_int8` store.
/// Directive §5.2: never misrepresent approximate stateless K/V as captured exact KV; retain background
/// summary coverage on miss when background summaries are enabled.
pub const CompressedKvMissPolicy = enum(u8) {
    /// Zero-cost strictly-once background demotion: exclude ONLY resident exact blocks from the disjoint
    /// background summary frontier so evicted blocks stay covered strictly once in `bg_summary_kv`.
    demote_to_bg_summary = 0,
    /// Legacy Phase IV stateless-halo fallback: re-materialize missed blocks via causal halo replay.
    stateless_halo_fallback = 1,

    pub fn parse(s: []const u8) ?CompressedKvMissPolicy {
        if (std.mem.eql(u8, s, "demote_to_bg") or std.mem.eql(u8, s, "demote_to_bg_summary")) return .demote_to_bg_summary;
        if (std.mem.eql(u8, s, "stateless_halo") or std.mem.eql(u8, s, "stateless_halo_fallback")) return .stateless_halo_fallback;
        return null;
    }
};

/// Opt-in sparse fine-block router policy for Phase III (P3-G1 diagnostics & P3-G2 causal query-aware routing).
/// Default `.lightning_indexer` preserves 100% canonical ADR-0007 behavior.
pub const SparseRouterMode = enum(u8) {
    /// Default ADR-0007 Lightning Indexer on top-level completed meta-contexts `X_{g-1}^(L)`.
    lightning_indexer = 0,
    /// Control: deterministic most-recent `K` eligible historical blocks `[E-K .. E-1]`.
    recent_eligible = 1,
    /// Control: deterministic seeded random `K` eligible historical blocks from `[0 .. E-1]`.
    random_eligible = 2,
    /// Diagnostic ONLY (P3-G1): selects annotated `oracle_target_blocks` (if `< E`), padded up to `K` with recent eligible blocks.
    needle_oracle = 3,
    /// Causal query-aware (P3-G2 Family D): live post-RoPE `q` scored against completed block key means `mu_{k,m}`.
    mean_key_q = 4,
    /// Causal query-aware (P3-G2 Family E / QUEST): live post-RoPE `q` scored via exact coordinate-extrema upper bound `[k_min, k_max]`.
    quest_minmax = 5,
    /// Causal query-aware hybrid: convex combination of QUEST upper bound and midpoint estimate.
    quest_hybrid = 6,
    /// Diagnostic ONLY (P3-G1): exact candidate-mass oracle `logsumexp_{i in B_m} (q^T k_i / sqrt(d))` over retained exact fine keys.
    candidate_exact_mass_oracle = 7,
    /// Diagnostic ONLY (P4-G3 Mode C): replays exact externally provided `fixed_recall_blocks` trace without altering selection IDs.
    fixed_trace = 8,
    /// Phase VI (P6-G2 Option G2-B): lag-0 per-layer two-stage GPU-native router (certified outward-INT8
    /// extrema Stage-1 shortlist -> exact token-level LSE over resident `compressed_kv_i8` -> head-normalized
    /// capped-submodular `F_tau(S)` top-K -> slot-indirect INT8 recall + bitset-disjoint background SDPA).
    p6_g2b_ckv_i8 = 9,

    pub fn parse(s: []const u8) ?SparseRouterMode {
        if (std.mem.eql(u8, s, "lightning_indexer")) return .lightning_indexer;
        if (std.mem.eql(u8, s, "recent_eligible")) return .recent_eligible;
        if (std.mem.eql(u8, s, "random_eligible")) return .random_eligible;
        if (std.mem.eql(u8, s, "needle_oracle")) return .needle_oracle;
        if (std.mem.eql(u8, s, "mean_key_q")) return .mean_key_q;
        if (std.mem.eql(u8, s, "quest_minmax")) return .quest_minmax;
        if (std.mem.eql(u8, s, "quest_hybrid")) return .quest_hybrid;
        if (std.mem.eql(u8, s, "candidate_exact_mass_oracle")) return .candidate_exact_mass_oracle;
        if (std.mem.eql(u8, s, "fixed_trace")) return .fixed_trace;
        if (std.mem.eql(u8, s, "p6_g2b_ckv_i8")) return .p6_g2b_ckv_i8;
        return null;
    }

    pub fn isQueryAware(self: SparseRouterMode) bool {
        return self == .mean_key_q or self == .quest_minmax or self == .quest_hybrid or
            self == .candidate_exact_mass_oracle or self == .p6_g2b_ckv_i8;
    }

    pub fn isDiagnosticOracle(self: SparseRouterMode) bool {
        return self == .needle_oracle or self == .candidate_exact_mass_oracle or self == .fixed_trace;
    }
};

pub const RouterMode = SparseRouterMode;

/// Explicit fallback classification (PHOTON_SPEC §5.5–§5.6; always `.none` during normal decode).
pub const FallbackReason = enum(u8) {
    none = 0,
    multiturn_append = 1,
    explicit_partial_align = 2,
};

/// Exact per-session instrumentation counters (PHOTON_SPEC §5.5 & Gate G2/G3 contracts).
pub const GenerationCounters = struct {
    /// Total bottom-up encoder chunk invocations per level (0-based `lvl = l - 1`).
    /// Invariant in eager `.hier_gen`: `encoder_invocations[lvl] == floor(tokens_ingested / C_{<=l})`.
    encoder_invocations: [MAX_LEVELS]u64 = @splat(0),
    /// Encoder chunk invocations executed during prefill / incremental prompt append.
    enc_prefill_invocations: [MAX_LEVELS]u64 = @splat(0),
    /// Encoder chunk invocations executed during autoregressive decode steps.
    /// MUST be strictly 0 for `lvl < L - 1` during ordinary `.rec_gen` decode!
    enc_decode_invocations: [MAX_LEVELS]u64 = @splat(0),

    /// Context chunker `C^(l)` chunk invocations per level (total = prefill + decode).
    chunker_invocations: [MAX_LEVELS]u64 = @splat(0),
    /// Context chunker `C^(l)` invocations during prefill / incremental prompt append.
    chunker_prefill_invocations: [MAX_LEVELS]u64 = @splat(0),
    /// Context chunker `C^(l)` invocations during autoregressive decode steps.
    /// MUST be strictly 0 for `lvl < L - 1` during ordinary `.rec_gen` decode!
    chunker_decode_invocations: [MAX_LEVELS]u64 = @splat(0),

    /// Context converter `U^(l)` invocations per level.
    converter_invocations: [MAX_LEVELS]u64 = @splat(0),
    /// Local decoder `G^(l)` vector steps executed per level (`R_l` on prefix + 1 per local step).
    decoder_local_steps: [MAX_LEVELS]u64 = @splat(0),
    /// Encoder KV cache entry updates per level.
    cache_updates: [MAX_LEVELS]u64 = @splat(0),
    /// Local decoder KV cache resets/rewinds on chunk rollover per level.
    dec_kv_resets: [MAX_LEVELS]u64 = @splat(0),

    /// Total tokens ingested into session state (prompt + appended + non-EOS emitted tokens).
    tokens_ingested: u64 = 0,
    /// Prompt tokens ingested via `prefill` / `appendTokens`.
    tokens_prefilled: u64 = 0,
    /// Total tokens emitted by `stepToken` / `generate` (including terminating EOS if hit).
    tokens_emitted: u64 = 0,
    /// Set to `true` when EOS is sampled and `!ignore_eos`.
    eos_hit: bool = false,

    /// RecGen top-level bottleneck advances `C^(L)(X_hat^(L-1)) -> F^(L)`.
    recgen_bottleneck_updates: u64 = 0,
    speculative_tokens_discarded_on_eos: u64 = 0,
    /// Explicit counted fallback re-encode invocations (e.g., multi-turn external `appendTokens`
    /// in RecGen when `retain_encoder_for_multiturn = true`). MUST stay 0 during normal decode.
    fallback_reencode_count: u64 = 0,
    fallback_to_hiergen_count: u64 = 0,
    fallback_reason: FallbackReason = .none,

    /// Lightning-Indexer-routed sparse fine-block recall materialization count (ADR-0007).
    recall_materializations: u64 = 0,

    pub fn reset(self: *GenerationCounters) void {
        self.* = .{};
    }
};

pub const SessionConfig = struct {
    mode: GenerationMode = .hier_gen,
    /// Hard upper bound on total tokens (prompt + generated) for this session.
    /// Encoder KV cache at level `l` is bounded to `floor(max_context_tokens / C_{<=l})`.
    max_context_tokens: usize = 2048,
    /// Optional EOS token ID. When sampled with `ignore_eos == false`, generation halts cleanly mid-chunk.
    eos_token_id: ?u32 = null,
    /// If `true`, EOS token is treated as an ordinary token and does not stop generation.
    ignore_eos: bool = false,
    /// RecGen multi-turn policy (PHOTON_SPEC §5.6 & §6.2):
    /// - `false` (default): automatically releases lower encoder KV caches `1..L-1` immediately
    ///   after prefill; external `appendTokens` fails explicitly with `error.LowerEncodersReleased`.
    /// - `true`: retains lower encoder KV caches so external `appendTokens` can perform an explicit
    ///   counted fallback (or caller can invoke `releaseLowerEncoders()` manually later).
    retain_encoder_for_multiturn: bool = false,
    /// Optional runtime override for Lightning-Indexer-routed sparse fine-block recall top-K (ADR-0007).
    /// `null` uses `model.config.sparse_recall_top_k`. `> 0` requires `local_swa_window > 0` and `lightning_indexer_dim > 0`.
    sparse_recall_top_k_override: ?u32 = null,
    /// Deterministic sampling configuration.
    sampling: sampler_mod.SamplingConfig = .{},
    /// When `true`, computes raw pre-temperature/pre-penalty `TokenLogprob` on each decode step.
    return_logprobs: bool = false,
    /// Number of top logprob alternatives (`0..20`) to record when `return_logprobs == true`.
    top_logprobs: u8 = 0,
    /// Opt-in 4-region One-Softmax Coarse Background mode (`.none` preserves canonical 3-region behavior).
    one_softmax_bg_mode: OneSoftmaxBgMode = .none,
    /// Opt-in additive log-weight calibration bias for approximate coarse background blocks (`0.0` = exact `log(B)`).
    bg_log_w_bias: f32 = 0.0,
    /// Opt-in Phase III sparse recall router mode (default `.lightning_indexer` = 100% legacy behavior).
    sparse_router_mode: SparseRouterMode = .lightning_indexer,
    /// Deterministic PRNG seed for `.random_eligible` control.
    router_seed: u64 = 20261215,
    /// Query-aware decode refresh interval in tokens (`16` = meta-boundary, `4` = chunk-boundary, `1` = every token).
    router_refresh_interval: u32 = 16,
    /// Temperature inverse for per-head softmax aggregation in query-aware routing (`1.0` default).
    router_inv_temp: f32 = 1.0,
    /// Blend weight for `.quest_hybrid` (`0.5` = 50% upper bound + 50% midpoint).
    router_hybrid_alpha: f32 = 0.5,
    /// Minimum full-attention layer fraction `[0.0 .. 1.0)` included in query-aware routing aggregation (e.g. `0.25` skips earliest local layers).
    router_min_layer_frac: f32 = 0.0,
    /// Diagnostic ONLY: annotated target block IDs for `.needle_oracle` (ignored in all other modes).
    oracle_target_blocks: []const u32 = &.{},
    /// Opt-in Phase III P3-G4 fused HINT8-PC decode path (pre-rotated x_rot + fused SwiGLU + fused AddResidual + stacked projections).
    use_fused_hint8_decode: bool = false,
    /// Opt-in Phase IV (P4-G3) recall representation mode (default `.stateless_halo`).
    recall_repr_mode: RecallRepresentationMode = .stateless_halo,
    /// Number of preceding causal halo blocks (`H = recall_halo_blocks * B`, default `1` -> `H = 16`).
    recall_halo_blocks: u32 = 1,
    /// Explicit per-session byte cap in MiB for `.compressed_kv_int8` historical KV store (e.g. `64`, `256`, `512`, `1024`).
    recall_kv_cache_cap_mib: u32 = 256,
    /// Diagnostic ONLY (P4-G3 Mode C): fixed recalled block IDs replayed under `.fixed_trace` router mode.
    fixed_recall_blocks: []const u32 = &.{},
    /// Number of highest-router-score unrefined leaf blocks kept at L0 resolution in `.hier_adaptive` background mode.
    bg_adaptive_top_m: u32 = 32,
    /// Diagnostic ONLY (P4-G3): capture exact causal candidate K/V even in stateless/compressed modes to measure K/V fidelity.
    capture_exact_kv_diagnostic: bool = false,
    /// Diagnostic ONLY (P5-G1 / P5-G2): opt-in 2x2+ factorial prefill x decode oracle mode.
    /// Default `.none` preserves 100% production behavior and never activates silently.
    phase5_oracle_mode: Phase5OracleMode = .none,
    /// Opt-in Phase V (P5-G2) causal hierarchical/sparse prefill policy.
    /// Default `.legacy_swa` preserves 100% P1-P4 behavior.
    phase5_prefill_mode: Phase5PrefillMode = .legacy_swa,
    /// Microgroup length `Q` for `.causal_group_frontier` / `.causal_group_frontier_boundary_exact` prefill
    /// (default 32; supported: 1, 16, 32, 64, 128).
    /// Ignored when `.causal_row_reference` is selected (forces `Q = 1`).
    prefill_group_q: u32 = 32,
    /// Optional runtime override for `dec[1]` local SWA window `W` (e.g. 128, 256, 512).
    /// `null` uses `model.config.local_swa_window`.
    local_swa_window_override: ?u32 = null,
    /// Number of initial sink blocks pinned as exact recalls in causal hierarchical prefill (`[0 .. pin)`).
    p5_pin_sink_blocks: u32 = 1,
    /// Opt-in Phase V (P5-G3) hierarchical extrema upper-bound router policy (default `.legacy` = Phase IV router).
    p5_router_mode: Phase5RouterMode = .legacy,
    /// Opt-in Phase V (P5-G3) bounded compressed-KV retention policy under matched slot/byte cap.
    p5_cache_policy: Phase5CachePolicy = .recency_ring,
    /// Hard budget `V_max` on visited/scored tree nodes per P5-G3 extrema refinement call.
    p5_max_visited_nodes: u32 = 256,
    /// Minimum exact recalled blocks before conservative adaptive-K early stopping may trigger.
    p5_adaptive_k_min: u32 = 0,
    /// Optional upper bound `K_max` on exact recalled blocks for adaptive-K (`0` = use `effective_sparse_recall_k`).
    p5_adaptive_k_max: u32 = 0,
    /// Conservative upper-mass-fraction stopping threshold `Z_F_ub / (Z_E + Z_F_ub)` in `(0, 1)`; `<= 0` disables early stop.
    p5_adaptive_mass_thresh: f32 = 0.0,
    /// Rolling causal query pool length `|Q_t|` for `.pool_max_extrema` / `.pool_lse_extrema` / `.two_stage_rerank`.
    p5_query_pool_len: u32 = 8,
    /// Hard budget `M_max` on emitted disjoint background summary frontier nodes for P5-G3 extrema routing.
    p5_max_bg_nodes: u32 = 64,
    /// Policy on `compressed_kv_int8` cache miss. `null` auto-selects `.demote_to_bg_summary` for all
    /// Phase V modes (`phase5_prefill_mode != .legacy_swa`, `phase5_oracle_mode.usesCausalHierPrefill()`,
    /// `p5_router_mode != .legacy`, or `p5_cache_policy != .recency_ring`) and preserves
    /// `.stateless_halo_fallback` for legacy Phase IV / P5-G0 regression tests.
    compressed_kv_miss_policy: ?CompressedKvMissPolicy = null,
    /// Diagnostic ONLY (Phase VII G1 `FI_INT8_ALLHIT`): when `true`, any `compressed_kv_int8` cache miss
    /// fails closed with `error.CompressedKvUnexpectedMiss` instead of demoting to bg or falling back to halo.
    fail_closed_on_compressed_miss: bool = false,
    /// Diagnostic ONLY (P6-G1): opt-in causal retrieval intervention or 0-lag/per-layer exact-mass decode oracle.
    /// Default `.none` preserves 100% production behavior and fails closed in locked confirmation mode.
    phase6_oracle_intervention: Phase6OracleIntervention = .none,
    /// Diagnostic ONLY (P6-G1 `FF`/`BF`): required historical block IDs `R_i` for equal-K lowest-ranked replacement.
    oracle_required_blocks: []const u32 = &.{},
    /// When `true` (default), `required_block_replace` fails closed with `error.RequiredBlockNotEligible`
    /// if any `b in oracle_required_blocks` has `b >= elig_blocks` on a query/decode intervention step.
    oracle_strict_required_eligibility: bool = true,
    /// Diagnostic ONLY (P6-G1 open-loop trace replay): optional per-step block trace `fixed_step_trace[step_idx]`
    /// replayed verbatim under `.fixed_trace` across multi-step decode (index 0 = final prefill / first target,
    /// index `s` = decode step `s`).
    fixed_step_trace: ?[]const []const u32 = null,
    /// Phase VI (P6-G2 Option G2-B): certified outward-INT8 extrema sub-blocks per block (`1` => `B_sub=16`, `2` => `B_sub=8`).
    p6_router_subblock_count: u32 = 1,
    /// Phase VI (P6-G2 Option G2-B): Stage-1 shortlist multiplier `alpha` (`L = min(elig, alpha * K, 256)`).
    p6_router_shortlist_alpha: u32 = 4,
    /// Phase VI (P6-G2 Option G2-B): capped-submodular per-head coverage cap `tau in (0, 1]`.
    p6_router_submodular_tau: f32 = 0.75,
    /// Phase VI (P6-G2 Option G2-B): normalized coverage threshold in `(0, 1]` for budgeted adaptive-K (`0.0` = fixed `K`).
    p6_router_adaptive_cov_thresh: f32 = 0.0,
    /// Phase VI (P6-G2 Option G2-B): minimum exact recall blocks before adaptive-K early stopping may trigger.
    p6_router_k_min: u32 = 16,
    /// Phase VI (P6-G2 Option G2-B): non-negative slack bias subtracted from Stage-1 bound for evicted blocks (0 hidden replay).
    p6_router_evicted_slack_bias: f32 = 0.0,
    /// Phase VI (P6-G2 Wave 7C): opt-in strictly causal turn/chat trigger token IDs (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`)
    /// resolved from the tokenizer vocabulary. Empty slice disables token-triggered prefill route anchors (0 overhead).
    p6_causal_turn_trigger_tokens: []const u32 = &.{},
    /// Phase VI (P6-G2 Wave 7C): per-step exponential decay factor `gamma in [0, 1]` for per-layer sticky score persistence.
    p6_router_sticky_gamma: f32 = 0.85,
    /// Phase VI (P6-G2 Wave 7C): non-negative modular sticky bonus weight `beta >= 0` in `F_tau^sticky(S)` (`0.0` = disabled).
    p6_router_sticky_beta: f32 = 0.0,
    /// Phase VI (P6-G2 Wave 8C-H1): strictly causal forward cross-layer sticky propagation gain `alpha in [0, 1]`
    /// (`0.0` = isolated per-layer sticky; `> 0` = layer `l` reads `max(u_layer[l], alpha * u_xlayer)` and updates `u_xlayer` post-loop).
    p6_router_xlayer_alpha: f32 = 0.0,
    /// Phase VI (P6-G2 Wave 9B): decoupled prefill attention sub-routing cadence `Q_route` inside each
    /// weight-batched `prefill_group_q` tile (`0` = default `prefill_group_q`; `> 0` e.g. `16` inside `Q=64`
    /// runs 64-layer linear projections ONCE at `M_tile=64` while sub-routing attention every `Q_route` tokens
    /// with zero host syncs; requires `prefill_group_q % p6_prefill_route_q == 0`).
    p6_prefill_route_q: u32 = 0,
    /// Phase VII (G3 §5.1, Axis A — R10/R11): retain original evicted shortlist entries in a separate
    /// denominator/diagnostic list and backfill exact resident candidates up to L from next highest-scoring
    /// eligible residents (deduplicated). Default `false` preserves exact OP-P6-Bal (`R00`).
    p6_shortlist_resident_backfill: bool = false,
    /// Phase VII (G3 §5.1, Axis B — R01/R11): exclude invalid/evicted shortlist entries before Stage-2
    /// softmax max & sum (emitting empty exact set + complete background cover if zero valid residents exist).
    /// Default `false` preserves exact OP-P6-Bal (`R00`).
    p6_norm_resident_only: bool = false,
    /// Phase VII (G3 §5.1): separate opt-in to restrict post-selection per-layer & xlayer sticky updates
    /// strictly to resident entries (primary 2x2 keeps original-distribution sticky updates).
    p6_sticky_resident_only: bool = false,
    /// Phase VII (G3 §5.2): opt-in matched-byte bounded retention policy override (`null` preserves
    /// existing `p5_cache_policy` behavior bit-for-bit).
    p6_retention_policy: ?P6RetentionPolicy = null,
    /// Phase VII (G5 §7.1): opt-in staged SDPA kernel optimization level for P6 G2-B decode & grouped
    /// prefill (`0` = bit-exact baseline, `1` = single base-2 `exp2`, `2` = single `exp2` + K/V load overlap,
    /// `3` = GQA-6 KV reuse + single `exp2` + K/V overlap with automatic fallback to stage 2 when `head_dim != 256` or `gqa > 8`).
    p7_sdpa_opt_stage: u8 = 0,
    /// Phase VII (G5 §7.1): opt-in 8-bucket per-stage GPU prefill profiler (`false` = zero overhead).
    p7_profile_prefill_stages: bool = false,
    /// Phase VII (G4 §6.1): opt-in incremental entry budget for variance-ranked selective 16-child
    /// background frontier expansion (`p6_expand_bg_frontier_f32`; `0` = disabled bit-exact baseline).
    p6_bg_expand_budget: u32 = 0,
    /// Phase VII (G5.2): opt-in accelerated prefill & decode kernel dispatch (W8A8-PC NAX linear scratch,
    /// fused `[pref_in; tok_in]` single weight-read pass per layer, WY-64 GDN prefill, and fused decode
    /// output-gate + Hadamard rotation). Default `false` preserves exact baseline dispatch.
    p7_fast_prefill: bool = false,
    /// Phase VII (G5.2): opt-in decode router refresh interval for `p6_g2b_ckv_i8` (`1` = route every
    /// decode token, 0 extra bytes; `> 1` allocates per-layer decode route cache and reuses routes between
    /// refreshes with mandatory invalidation on B-boundaries, evictions, and snapshot restores).
    p6_decode_router_refresh: u32 = 1,

    pub fn oracleAuditState(
        self: SessionConfig,
        has_g1_step_probe: bool,
        has_state_probe: bool,
    ) OracleAuditState {
        return .{
            .phase5_oracle_mode = self.phase5_oracle_mode,
            .phase6_oracle_intervention = self.phase6_oracle_intervention,
            .sparse_router_mode = self.sparse_router_mode,
            .recall_repr_mode = self.recall_repr_mode,
            .has_oracle_target_blocks = self.oracle_target_blocks.len > 0,
            .has_oracle_required_blocks = self.oracle_required_blocks.len > 0,
            .has_fixed_recall_blocks = self.fixed_recall_blocks.len > 0,
            .has_fixed_step_trace = self.fixed_step_trace != null,
            .capture_exact_kv_diagnostic = self.capture_exact_kv_diagnostic,
            .has_g1_step_probe = has_g1_step_probe,
            .has_state_probe = has_state_probe,
        };
    }

    pub fn effectiveCompressedKvMissPolicy(self: SessionConfig) CompressedKvMissPolicy {
        if (self.compressed_kv_miss_policy) |pol| return pol;
        if (self.phase5_prefill_mode != .legacy_swa or
            self.phase5_oracle_mode.usesCausalHierPrefill() or
            self.p5_router_mode != .legacy or
            self.p5_cache_policy != .recency_ring or
            self.p6_retention_policy != null or
            self.sparse_router_mode == .p6_g2b_ckv_i8)
        {
            return .demote_to_bg_summary;
        }
        return .stateless_halo_fallback;
    }
};

pub const SessionReleaseReport = struct {
    kv_bytes_released: u64 = 0,
    open_state_bytes_released: u64 = 0,
    gdn_state_bytes_released: u64 = 0,

    pub fn totalBytesReleased(self: SessionReleaseReport) u64 {
        return self.kv_bytes_released + self.open_state_bytes_released + self.gdn_state_bytes_released;
    }
};

pub const ReleaseReport = struct {
    kv_bytes_released: u64 = 0,
    open_state_bytes_released: u64 = 0,
    gdn_state_bytes_released: u64 = 0,
    weight_bytes_released: u64 = 0,

    pub fn totalBytesReleased(self: ReleaseReport) u64 {
        return self.kv_bytes_released + self.open_state_bytes_released + self.gdn_state_bytes_released + self.weight_bytes_released;
    }
};

fn cloneHostTensor(allocator: std.mem.Allocator, src: *const core.HostTensor) Error!core.HostTensor {
    var dst = try core.HostTensor.allocZeroed(allocator, src.desc.dtype, src.desc.shape.slice());
    errdefer dst.deinit();
    const src_bytes = src.rawBytesConst();
    const dst_bytes = try dst.rawBytesMut();
    @memcpy(dst_bytes, src_bytes);
    return dst;
}

fn hostTensorBytes(t: *const core.HostTensor) u64 {
    return @intCast(t.desc.logicalByteSize() catch unreachable);
}

fn chunkerWeightBytes(c: *const photon.ChunkerWeights) u64 {
    return switch (c.*) {
        .concat => 0,
        .rmsnorm_linear => |*w| hostTensorBytes(&w.norm_weight) + hostTensorBytes(&w.proj_weight) + hostTensorBytes(&w.proj_bias),
        .pos_linear => |*w| hostTensorBytes(&w.pos_emb) + hostTensorBytes(&w.proj_weight) + hostTensorBytes(&w.proj_bias),
        .linear => |*w| hostTensorBytes(&w.proj_weight) + hostTensorBytes(&w.proj_bias),
    };
}

fn gdnWeightBytes(g: *const photon.weights.GdnLayerWeights) u64 {
    return hostTensorBytes(&g.in_proj_qkv) +
        hostTensorBytes(&g.in_proj_z) +
        hostTensorBytes(&g.in_proj_b) +
        hostTensorBytes(&g.in_proj_a) +
        hostTensorBytes(&g.conv1d_weight) +
        hostTensorBytes(&g.a_log) +
        hostTensorBytes(&g.dt_bias) +
        hostTensorBytes(&g.norm_weight) +
        hostTensorBytes(&g.out_proj);
}

fn stackWeightBytes(s: *const photon.TransformerStackWeights) u64 {
    var total: u64 = hostTensorBytes(&s.final_norm);
    for (s.layers) |*layer| {
        total += hostTensorBytes(&layer.attn_norm);
        total += hostTensorBytes(&layer.w_q);
        total += hostTensorBytes(&layer.w_k);
        total += hostTensorBytes(&layer.w_v);
        total += hostTensorBytes(&layer.w_o);
        if (layer.q_bias) |*t| total += hostTensorBytes(t);
        if (layer.k_bias) |*t| total += hostTensorBytes(t);
        if (layer.v_bias) |*t| total += hostTensorBytes(t);
        if (layer.q_norm) |*t| total += hostTensorBytes(t);
        if (layer.k_norm) |*t| total += hostTensorBytes(t);
        if (layer.gdn) |*g| total += gdnWeightBytes(g);
        total += hostTensorBytes(&layer.ffn_norm);
        total += hostTensorBytes(&layer.w_gate);
        total += hostTensorBytes(&layer.w_up);
        total += hostTensorBytes(&layer.w_down);
    }
    return total;
}

fn converterWeightBytes(c: *const photon.ConverterWeights) u64 {
    return hostTensorBytes(&c.weight) + hostTensorBytes(&c.bias);
}

/// Owned RecGen weight container implementing physical lower-encoder residency release (PHOTON_SPEC §6.5).
/// Separates the releasable lower-encoder group (`enc_embed`, `chunker[0..L-2]`, `encoder[0..L-2]`)
/// from the permanently resident top encoder (`chunker[L-1]`, `encoder[L-1]`) and decoder/head stacks.
/// Calling `releaseLowerEncoderWeights()` physically frees every lower-encoder tensor buffer and sets
/// their handles to `null`, making accidental runtime access structurally impossible.
pub const RecGenWeights = struct {
    allocator: std.mem.Allocator,
    config: photon.PhotonConfig,
    is_synthetic_fixture: bool,

    // Releasable lower-encoder weight group (PHOTON_SPEC §6.5):
    enc_embed: ?core.HostTensor,
    lower_chunkers: ?[]photon.ChunkerWeights, // length L - 1 (null if L == 1 or released)
    lower_encoders: ?[]photon.TransformerStackWeights, // length L - 1 (null if L == 1 or released)

    // Always-resident top-level encoder group (level L):
    top_chunker: photon.ChunkerWeights,
    top_encoder: photon.TransformerStackWeights,

    // Always-resident decoder & output head group:
    dec_embed: core.HostTensor,
    lm_head: core.HostTensor,
    start_latent: ?core.HostTensor,
    indexer_w_q: core.HostTensor,
    indexer_w_k: core.HostTensor,
    indexer_w_head: core.HostTensor,
    converters: []photon.ConverterWeights, // length L
    decoders: []photon.TransformerStackWeights, // length L

    lower_encoder_bytes_resident: u64,
    lower_encoder_bytes_released: u64,
    lower_encoders_released: bool,

    pub fn fromPhotonWeightsClone(
        allocator: std.mem.Allocator,
        src: *const photon.PhotonWeights,
    ) Error!RecGenWeights {
        try src.config.validate();
        const cfg = src.config;
        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;

        var enc_embed = try cloneHostTensor(allocator, &src.enc_embed);
        errdefer enc_embed.deinit();

        var lower_chunkers: ?[]photon.ChunkerWeights = null;
        var lower_encoders: ?[]photon.TransformerStackWeights = null;
        if (num_levels > 1) {
            const lc = try allocator.alloc(photon.ChunkerWeights, top_lvl);
            var lc_init: usize = 0;
            errdefer {
                for (lc[0..lc_init]) |*c| c.deinit();
                allocator.free(lc);
            }
            for (0..top_lvl) |lvl| {
                lc[lvl] = try src.levels[lvl].chunker.clone(allocator);
                lc_init += 1;
            }
            lower_chunkers = lc;

            const le = try allocator.alloc(photon.TransformerStackWeights, top_lvl);
            var le_init: usize = 0;
            errdefer {
                for (le[0..le_init]) |*e| e.deinit();
                allocator.free(le);
            }
            for (0..top_lvl) |lvl| {
                le[lvl] = try src.levels[lvl].encoder.clone(allocator);
                le_init += 1;
            }
            lower_encoders = le;
        }
        errdefer {
            if (lower_chunkers) |lc| {
                for (lc) |*c| c.deinit();
                allocator.free(lc);
            }
            if (lower_encoders) |le| {
                for (le) |*e| e.deinit();
                allocator.free(le);
            }
        }

        var top_chunker = try src.levels[top_lvl].chunker.clone(allocator);
        errdefer top_chunker.deinit();
        var top_encoder = try src.levels[top_lvl].encoder.clone(allocator);
        errdefer top_encoder.deinit();

        var dec_embed = try cloneHostTensor(allocator, &src.dec_embed);
        errdefer dec_embed.deinit();
        var lm_head = try cloneHostTensor(allocator, &src.lm_head);
        errdefer lm_head.deinit();
        var start_latent: ?core.HostTensor = if (src.start_latent) |*sl|
            try cloneHostTensor(allocator, sl)
        else
            null;
        errdefer if (start_latent) |*sl| sl.deinit();

        var indexer_w_q = try cloneHostTensor(allocator, &src.indexer_w_q);
        errdefer indexer_w_q.deinit();
        var indexer_w_k = try cloneHostTensor(allocator, &src.indexer_w_k);
        errdefer indexer_w_k.deinit();
        var indexer_w_head = try cloneHostTensor(allocator, &src.indexer_w_head);
        errdefer indexer_w_head.deinit();

        const converters = try allocator.alloc(photon.ConverterWeights, num_levels);
        var conv_init: usize = 0;
        errdefer {
            for (converters[0..conv_init]) |*c| c.deinit();
            allocator.free(converters);
        }
        for (0..num_levels) |lvl| {
            converters[lvl] = try src.levels[lvl].converter.clone(allocator);
            conv_init += 1;
        }

        const decoders = try allocator.alloc(photon.TransformerStackWeights, num_levels);
        var dec_init: usize = 0;
        errdefer {
            for (decoders[0..dec_init]) |*d| d.deinit();
            allocator.free(decoders);
        }
        for (0..num_levels) |lvl| {
            decoders[lvl] = try src.levels[lvl].decoder.clone(allocator);
            dec_init += 1;
        }

        var lower_bytes: u64 = hostTensorBytes(&enc_embed);
        if (lower_chunkers) |lc| {
            for (lc) |*c| lower_bytes += chunkerWeightBytes(c);
        }
        if (lower_encoders) |le| {
            for (le) |*e| lower_bytes += stackWeightBytes(e);
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .is_synthetic_fixture = src.is_synthetic_fixture,
            .enc_embed = enc_embed,
            .lower_chunkers = lower_chunkers,
            .lower_encoders = lower_encoders,
            .top_chunker = top_chunker,
            .top_encoder = top_encoder,
            .dec_embed = dec_embed,
            .lm_head = lm_head,
            .start_latent = start_latent,
            .indexer_w_q = indexer_w_q,
            .indexer_w_k = indexer_w_k,
            .indexer_w_head = indexer_w_head,
            .converters = converters,
            .decoders = decoders,
            .lower_encoder_bytes_resident = lower_bytes,
            .lower_encoder_bytes_released = 0,
            .lower_encoders_released = false,
        };
    }

    pub fn deinit(self: *RecGenWeights) void {
        if (self.enc_embed) |*ee| {
            ee.deinit();
            self.enc_embed = null;
        }
        if (self.lower_chunkers) |lc| {
            for (lc) |*c| c.deinit();
            self.allocator.free(lc);
            self.lower_chunkers = null;
        }
        if (self.lower_encoders) |le| {
            for (le) |*e| e.deinit();
            self.allocator.free(le);
            self.lower_encoders = null;
        }
        self.top_chunker.deinit();
        self.top_encoder.deinit();
        self.dec_embed.deinit();
        self.lm_head.deinit();
        if (self.start_latent) |*sl| sl.deinit();
        self.indexer_w_q.deinit();
        self.indexer_w_k.deinit();
        self.indexer_w_head.deinit();
        for (self.converters) |*c| c.deinit();
        self.allocator.free(self.converters);
        for (self.decoders) |*d| d.deinit();
        self.allocator.free(self.decoders);
    }

    /// Physically frees `enc_embed`, `lower_chunkers[0..L-2]`, and `lower_encoders[0..L-2]`,
    /// setting their pointers to `null` and returning the exact weight byte count freed.
    /// Idempotent: subsequent calls return `0`.
    pub fn releaseLowerEncoderWeights(self: *RecGenWeights) u64 {
        var freed: u64 = 0;

        if (self.enc_embed) |*ee| {
            freed += hostTensorBytes(ee);
            ee.deinit();
            self.enc_embed = null;
        }
        if (self.lower_chunkers) |lc| {
            for (lc) |*c| {
                freed += chunkerWeightBytes(c);
                c.deinit();
            }
            self.allocator.free(lc);
            self.lower_chunkers = null;
        }
        if (self.lower_encoders) |le| {
            for (le) |*e| {
                freed += stackWeightBytes(e);
                e.deinit();
            }
            self.allocator.free(le);
            self.lower_encoders = null;
        }

        self.lower_encoder_bytes_resident = 0;
        self.lower_encoder_bytes_released += freed;
        self.lower_encoders_released = true;
        return freed;
    }

    /// Exact total byte footprint of all currently live/resident tensor buffers.
    pub fn totalResidentWeightBytes(self: *const RecGenWeights) u64 {
        var total: u64 = 0;
        if (self.enc_embed) |*ee| total += hostTensorBytes(ee);
        if (self.lower_chunkers) |lc| {
            for (lc) |*c| total += chunkerWeightBytes(c);
        }
        if (self.lower_encoders) |le| {
            for (le) |*e| total += stackWeightBytes(e);
        }
        total += chunkerWeightBytes(&self.top_chunker);
        total += stackWeightBytes(&self.top_encoder);
        total += hostTensorBytes(&self.dec_embed);
        total += hostTensorBytes(&self.lm_head);
        if (self.start_latent) |*sl| total += hostTensorBytes(sl);
        total += hostTensorBytes(&self.indexer_w_q);
        total += hostTensorBytes(&self.indexer_w_k);
        total += hostTensorBytes(&self.indexer_w_head);
        for (self.converters) |*c| total += converterWeightBytes(c);
        for (self.decoders) |*d| total += stackWeightBytes(d);
        return total;
    }
};

/// Non-owning handle abstracting full immutable `PhotonWeights` and releasable `RecGenWeights`.
pub const WeightsRef = union(enum) {
    full: *const photon.PhotonWeights,
    recgen: *RecGenWeights,

    pub fn modelConfig(self: WeightsRef) *const photon.PhotonConfig {
        return switch (self) {
            .full => |w| &w.config,
            .recgen => |rw| &rw.config,
        };
    }

    pub fn lowerEncodersReleased(self: WeightsRef) bool {
        return switch (self) {
            .full => false,
            .recgen => |rw| rw.lower_encoders_released,
        };
    }

    pub fn encEmbed(self: WeightsRef) GenerationError!*const core.HostTensor {
        return switch (self) {
            .full => |w| &w.enc_embed,
            .recgen => |rw| if (rw.enc_embed) |*ee| ee else error.LowerEncodersReleased,
        };
    }

    pub fn decEmbed(self: WeightsRef) *const core.HostTensor {
        return switch (self) {
            .full => |w| &w.dec_embed,
            .recgen => |rw| &rw.dec_embed,
        };
    }

    pub fn lmHead(self: WeightsRef) *const core.HostTensor {
        return switch (self) {
            .full => |w| &w.lm_head,
            .recgen => |rw| &rw.lm_head,
        };
    }

    pub fn startLatent(self: WeightsRef) ?*const core.HostTensor {
        return switch (self) {
            .full => |w| if (w.start_latent) |*sl| sl else null,
            .recgen => |rw| if (rw.start_latent) |*sl| sl else null,
        };
    }

    pub fn chunker(self: WeightsRef, lvl: usize) GenerationError!*const photon.ChunkerWeights {
        const top_lvl = self.modelConfig().num_levels - 1;
        std.debug.assert(lvl <= top_lvl);
        return switch (self) {
            .full => |w| &w.levels[lvl].chunker,
            .recgen => |rw| if (lvl == top_lvl)
                &rw.top_chunker
            else if (rw.lower_chunkers) |lc|
                &lc[lvl]
            else
                error.LowerEncodersReleased,
        };
    }

    pub fn encoder(self: WeightsRef, lvl: usize) GenerationError!*const photon.TransformerStackWeights {
        const top_lvl = self.modelConfig().num_levels - 1;
        std.debug.assert(lvl <= top_lvl);
        return switch (self) {
            .full => |w| &w.levels[lvl].encoder,
            .recgen => |rw| if (lvl == top_lvl)
                &rw.top_encoder
            else if (rw.lower_encoders) |le|
                &le[lvl]
            else
                error.LowerEncodersReleased,
        };
    }

    pub fn topChunker(self: WeightsRef) *const photon.ChunkerWeights {
        const top_lvl = self.modelConfig().num_levels - 1;
        return switch (self) {
            .full => |w| &w.levels[top_lvl].chunker,
            .recgen => |rw| &rw.top_chunker,
        };
    }

    pub fn topEncoder(self: WeightsRef) *const photon.TransformerStackWeights {
        const top_lvl = self.modelConfig().num_levels - 1;
        return switch (self) {
            .full => |w| &w.levels[top_lvl].encoder,
            .recgen => |rw| &rw.top_encoder,
        };
    }

    pub fn converter(self: WeightsRef, lvl: usize) *const photon.ConverterWeights {
        return switch (self) {
            .full => |w| &w.levels[lvl].converter,
            .recgen => |rw| &rw.converters[lvl],
        };
    }

    pub fn decoder(self: WeightsRef, lvl: usize) *const photon.TransformerStackWeights {
        return switch (self) {
            .full => |w| &w.levels[lvl].decoder,
            .recgen => |rw| &rw.decoders[lvl],
        };
    }

    pub fn indexerWQ(self: WeightsRef) *const core.HostTensor {
        return switch (self) {
            .full => |w| &w.indexer_w_q,
            .recgen => |rw| &rw.indexer_w_q,
        };
    }

    pub fn indexerWK(self: WeightsRef) *const core.HostTensor {
        return switch (self) {
            .full => |w| &w.indexer_w_k,
            .recgen => |rw| &rw.indexer_w_k,
        };
    }

    pub fn indexerWHead(self: WeightsRef) *const core.HostTensor {
        return switch (self) {
            .full => |w| &w.indexer_w_head,
            .recgen => |rw| &rw.indexer_w_head,
        };
    }
};

/// Contiguous FP32 KV cache for one Transformer stack (`[n_layers, capacity, n_kv_heads, head_dim]`).
/// Tracks active sequence length `len <= capacity` and provides exact logical/allocated byte accounting.
pub const KvCache = struct {
    allocator: std.mem.Allocator,
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    capacity: usize,
    len: usize,
    dtype: core.DType = .f32,
    k: []f32,
    v: []f32,

    pub fn init(
        allocator: std.mem.Allocator,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
    ) Error!KvCache {
        var cache = KvCache{
            .allocator = allocator,
            .n_layers = n_layers,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .capacity = capacity,
            .len = 0,
            .dtype = .f32,
            .k = &.{},
            .v = &.{},
        };
        try cache.ensureAllocated();
        return cache;
    }

    pub fn ensureAllocated(self: *KvCache) Error!void {
        if (self.capacity == 0 or self.k.len > 0) return;

        const kv_dim = std.math.mul(usize, self.n_kv_heads, self.head_dim) catch return error.ShapeOverflow;
        const per_layer = std.math.mul(usize, self.capacity, kv_dim) catch return error.ShapeOverflow;
        const total = std.math.mul(usize, self.n_layers, per_layer) catch return error.ShapeOverflow;

        const k_buf = try self.allocator.alloc(f32, total);
        errdefer self.allocator.free(k_buf);
        const v_buf = try self.allocator.alloc(f32, total);
        errdefer self.allocator.free(v_buf);

        @memset(k_buf, 0.0);
        @memset(v_buf, 0.0);
        self.k = k_buf;
        self.v = v_buf;
        self.len = 0;
    }

    pub fn release(self: *KvCache) void {
        if (self.k.len > 0) {
            self.allocator.free(self.k);
            self.k = &.{};
        }
        if (self.v.len > 0) {
            self.allocator.free(self.v);
            self.v = &.{};
        }
        self.len = 0;
    }

    pub fn deinit(self: *KvCache) void {
        self.release();
    }

    /// Resets active length to 0 and clears any previously written slots without reallocating.
    pub fn reset(self: *KvCache) void {
        if (self.len > 0 and self.k.len > 0) {
            const kv_dim = self.n_kv_heads * self.head_dim;
            const layer_stride = self.capacity * kv_dim;
            const active_elems = self.len * kv_dim;
            for (0..self.n_layers) |layer| {
                const base = layer * layer_stride;
                @memset(self.k[base .. base + active_elems], 0.0);
                @memset(self.v[base .. base + active_elems], 0.0);
            }
        }
        self.len = 0;
    }

    /// Logical byte footprint of active KV entries per PHOTON_SPEC §3.6 & §6.4:
    /// `2 * n_layers * len * n_kv_heads * head_dim * sizeof(dtype)`.
    pub fn logicalBytes(self: *const KvCache) u64 {
        const layers_u64: u64 = @intCast(self.n_layers);
        const len_u64: u64 = @intCast(self.len);
        const heads_u64: u64 = @intCast(self.n_kv_heads);
        const hd_u64: u64 = @intCast(self.head_dim);
        const dt_bytes: u64 = @intCast(self.dtype.byteSize());
        return 2 * layers_u64 * len_u64 * heads_u64 * hd_u64 * dt_bytes;
    }

    /// Currently allocated backing storage bytes (drops to `0` when released).
    pub fn allocatedBytes(self: *const KvCache) u64 {
        return @as(u64, @intCast(self.k.len + self.v.len)) * @sizeOf(f32);
    }

    pub fn layerStride(self: *const KvCache) usize {
        return self.capacity * self.n_kv_heads * self.head_dim;
    }

    pub fn layerKConst(self: *const KvCache, layer: usize) []const f32 {
        std.debug.assert(layer < self.n_layers);
        const stride = self.layerStride();
        return self.k[layer * stride .. (layer + 1) * stride];
    }

    pub fn layerVConst(self: *const KvCache, layer: usize) []const f32 {
        std.debug.assert(layer < self.n_layers);
        const stride = self.layerStride();
        return self.v[layer * stride .. (layer + 1) * stride];
    }

    pub fn layerKMut(self: *KvCache, layer: usize) []f32 {
        std.debug.assert(layer < self.n_layers);
        const stride = self.layerStride();
        return self.k[layer * stride .. (layer + 1) * stride];
    }

    pub fn layerVMut(self: *KvCache, layer: usize) []f32 {
        std.debug.assert(layer < self.n_layers);
        const stride = self.layerStride();
        return self.v[layer * stride .. (layer + 1) * stride];
    }
};

/// Isolated per-request CPU generation session maintaining separate persistent encoder KV caches,
/// strictly bounded local decoder KV caches (`<= R_l + C_l - 1`), open partial chunk buffers,
/// RecGen top-level bottleneck buffer (`open_bottleneck`), active converter prefixes,
/// active decoder reconstructions, and Convention-P `last_logits`.
pub const GenerationSession = struct {
    allocator: std.mem.Allocator,
    weights_ref: WeightsRef,
    config: SessionConfig,
    sampler: sampler_mod.Sampler,
    penalty_state: sampler_mod.TokenPenaltyState = .{},
    counters: GenerationCounters,

    /// Precomputed cumulative strides `C_{<=l}` for `l = 0..num_levels` (`cum_strides[0] = 1`).
    cum_strides: [MAX_LEVELS + 1]usize,

    /// Persistent coarse encoder KV caches (`capacity = floor(max_context_tokens / C_{<=l})`).
    /// In `.rec_gen`, levels `0..L-2` are physically released post-prefill unless retained for multi-turn.
    enc_kv: []KvCache,
    /// Persistent streaming GDN recurrent states for encoder stacks `enc[0..L-1]`.
    /// In `.rec_gen`, levels `0..L-2` are physically released post-prefill alongside `enc_kv`.
    enc_gdn: []photon.ops.StackGdnState,
    /// Strictly bounded chunk-local decoder KV caches (`R_1` prefix slots at `lvl == 0`, `R_l + C_l - 1` at `lvl >= 1`).
    dec_kv: []KvCache,
    /// Chunk-local GDN recurrent states for higher decoders `dec[1..L-1]` (reset at every chunk boundary).
    dec_gdn: []photon.ops.StackGdnState,
    /// Bounded `O(1)` persistent token KV ring buffer for `dec[1]` split-region SWA (`W + 1` slots).
    swa_kv: KvCache,
    /// Continuous persistent token GDN recurrent state for `dec[1]` GDN layers (never reset at chunk boundaries).
    swa_gdn: photon.ops.StackGdnState,
    /// Total number of tokens written into `swa_kv` (monotonic global token index `p` for next token).
    swa_tokens_written: usize,
    /// Active chunk index `k = floor(p / C_1)` whose ephemeral prefix `U_k` currently resides in `dec_kv[0]`.
    active_dec0_chunk_idx: usize,
    /// Effective sparse fine-block recall top-K (`config.sparse_recall_top_k_override orelse cfg.sparse_recall_top_k`).
    effective_sparse_recall_k: u32,
    /// Ephemeral `O(1)` recalled fine-block KV buffer (`<= K_blk * B` slots per `dec[1]` layer, ADR-0006).
    recall_kv: ?KvCache,
    /// Raw `u32` token history (`O(T)` IDs only; allocated strictly when `effective_sparse_recall_k > 0`).
    /// Preserved across `RecGen` lower-encoder release so `dec[1]` can materialize recalled blocks on demand.
    history_tokens: std.ArrayList(u32),
    /// Pending selected historical meta-context indices for the active meta-context (sorted ascending).
    pending_recall_blocks: [photon.MAX_SPARSE_RECALL_K]u32,
    pending_recall_count: usize,
    recall_kv_dirty: bool,
    /// Cached Lightning Indexer keys `[max_top_seq, D_idx]` (`O(T / B)`, ADR-0007).
    /// Allocated strictly when `effective_sparse_recall_k > 0 and cfg.lightning_indexer_dim > 0`.
    indexer_k: []f32,
    indexer_k_len: usize,

    /// Level-0 trailing partial tokens waiting to form a level-1 chunk (capacity `C_1`).
    open_tokens: []u32,
    open_tokens_len: usize,

    /// Partial encoder states waiting to form a chunk at level `lvl + 1` (`lvl = 1..L-1`).
    /// Index 0 is empty (level 0 uses `open_tokens`); index `lvl >= 1` holds up to `C_{lvl+1}` vectors of width `D`.
    /// Physically freed in `.rec_gen` upon `releaseLowerEncoders()`.
    open_enc_states: [][]f32,
    open_enc_counts: [MAX_LEVELS]usize,

    /// Unencoded tokens inside the open meta-context (allocated only in `.hier_gen_meta`; capacity `B = C_{<=L}`).
    meta_pending_tokens: []u32,
    meta_pending_len: usize,

    /// RecGen top-level bottleneck accumulation buffer (capacity `C_L * bottleneck_dim`).
    /// Holds `r_L` prompt-complete vectors post-prefill, then decoder reconstructions `X_hat^(L-1)`.
    open_bottleneck: []f32,
    open_bottleneck_len: usize,
    /// Last output hidden state `X_hat^(0)` of `dec[0]` (width `D_0_dec`), used as level-0 bottleneck when `L == 1`.
    active_token_rec: []f32,

    /// Active converter prefix `U^(l)` for the currently open chunk at each level (`[R_l * decoderDimAt(lvl)]`).
    active_conv_prefix: [][]f32,
    /// Active conditioning / reconstructed latent at each level (`[d_model]`):
    /// - `active_rec_state[L - 1]` holds the current top-level conditioning latent `Z^(L)` (`start_latent` or `X^(L)[q_L - 1]`).
    /// - `active_rec_state[lvl]` for `lvl < L - 1` holds the active reconstruction `X_hat^(lvl + 1)` emitted by `dec[lvl + 1]`.
    active_rec_state: [][]f32,

    /// Convention-P next-token logits `[V]` predicting `t[tokens_ingested]` given `t[0..tokens_ingested - 1]`.
    last_logits: []f32,

    /// Optional retained token history allocated ONLY when `mode == .rec_gen` and `retain_encoder_for_multiturn == true`
    /// so explicit multi-turn external `appendTokens` can perform a clean counted fallback re-prefill.
    retained_tokens: std.ArrayList(u32),

    /// Residency tracking for RecGen lower-encoder release.
    lower_encoders_released: bool,
    lower_encoder_kv_bytes_released: u64,
    lower_encoder_open_state_bytes_released: u64,
    lower_encoder_gdn_bytes_released: u64,

    /// True once `prefill` has completed (valid `last_logits` ready).
    is_prefilled: bool,
    /// True after `cancel()` has been invoked (until `reset()`).
    cancelled: bool,

    pub fn init(
        allocator: std.mem.Allocator,
        weights: *const photon.PhotonWeights,
        config: SessionConfig,
    ) Error!GenerationSession {
        return initWithWeightsRef(allocator, .{ .full = weights }, config);
    }

    pub fn initWithRecGenWeights(
        allocator: std.mem.Allocator,
        rec_weights: *RecGenWeights,
        config: SessionConfig,
    ) Error!GenerationSession {
        return initWithWeightsRef(allocator, .{ .recgen = rec_weights }, config);
    }

    fn initWithWeightsRef(
        allocator: std.mem.Allocator,
        weights_ref: WeightsRef,
        config: SessionConfig,
    ) Error!GenerationSession {
        const cfg = weights_ref.modelConfig();
        try cfg.validate();

        // PHOTON_SPEC §5.1 Step 3 precondition for RecGen:
        // Require L >= 2, or L == 1 with D_0_enc == D_0_dec.
        if (config.mode == .rec_gen and cfg.num_levels == 1 and cfg.d_0_enc != cfg.d0Dec()) {
            return error.RecGenUnsupportedForDimMismatch;
        }
        if (config.eos_token_id) |eos| {
            if (eos >= cfg.vocab_size) return error.InvalidSessionConfig;
        }
        const effective_recall_k: u32 = config.sparse_recall_top_k_override orelse cfg.sparse_recall_top_k;
        if (effective_recall_k > photon.MAX_SPARSE_RECALL_K) return error.InvalidSessionConfig;
        if (config.top_logprobs > sampler_mod.MAX_TOP_LOGPROBS) return error.InvalidSessionConfig;
        if (config.top_logprobs > 0 and !config.return_logprobs) return error.InvalidSessionConfig;

        const sampler = try sampler_mod.Sampler.init(config.sampling);

        const num_levels = cfg.num_levels;
        const top_lvl = num_levels - 1;
        const d_model = cfg.d_model;
        const d_0_dec = cfg.d0Dec();

        var cum_strides: [MAX_LEVELS + 1]usize = @splat(0);
        cum_strides[0] = 1;
        for (1..num_levels + 1) |l| {
            cum_strides[l] = try cfg.cumStride(l);
        }
        const meta_size = cum_strides[num_levels];

        const enc_kv = try allocator.alloc(KvCache, num_levels);
        var enc_init: usize = 0;
        errdefer {
            for (enc_kv[0..enc_init]) |*c| c.deinit();
            allocator.free(enc_kv);
        }
        for (0..num_levels) |lvl| {
            const cap = config.max_context_tokens / cum_strides[lvl + 1];
            enc_kv[lvl] = try KvCache.init(allocator, cfg.encLayersAt(lvl), cfg.n_kv_heads, cfg.head_dim, cap);
            enc_init += 1;
        }

        const enc_gdn = try allocator.alloc(photon.ops.StackGdnState, num_levels);
        var enc_gdn_init: usize = 0;
        errdefer {
            for (enc_gdn[0..enc_gdn_init]) |*g| g.deinit();
            allocator.free(enc_gdn);
        }
        for (0..num_levels) |lvl| {
            enc_gdn[lvl] = try photon.ops.StackGdnState.init(allocator, cfg, cfg.encLayersAt(lvl), cfg.enc_gdn_mask[lvl]);
            enc_gdn_init += 1;
        }

        const dec_kv = try allocator.alloc(KvCache, num_levels);
        var dec_init: usize = 0;
        errdefer {
            for (dec_kv[0..dec_init]) |*c| c.deinit();
            allocator.free(dec_kv);
        }
        for (0..num_levels) |lvl| {
            const local_cap = if (lvl == 0)
                cfg.prefix_lens[0]
            else
                cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1;
            dec_kv[lvl] = try KvCache.init(allocator, cfg.decLayersAt(lvl), cfg.n_kv_heads, cfg.head_dim, local_cap);
            dec_init += 1;
        }

        const dec_gdn = try allocator.alloc(photon.ops.StackGdnState, num_levels);
        var dec_gdn_init: usize = 0;
        errdefer {
            for (dec_gdn[0..dec_gdn_init]) |*g| g.deinit();
            allocator.free(dec_gdn);
        }
        for (0..num_levels) |lvl| {
            const mask: u64 = if (lvl == 0) 0 else cfg.dec_gdn_mask[lvl];
            dec_gdn[lvl] = try photon.ops.StackGdnState.init(allocator, cfg, cfg.decLayersAt(lvl), mask);
            dec_gdn_init += 1;
        }

        const swa_ring_cap: usize = @as(usize, cfg.local_swa_window) + 1;
        var swa_kv = try KvCache.init(allocator, cfg.decLayersAt(0), cfg.n_kv_heads, cfg.head_dim, swa_ring_cap);
        errdefer swa_kv.deinit();

        var swa_gdn = try photon.ops.StackGdnState.init(allocator, cfg, cfg.decLayersAt(0), cfg.dec_gdn_mask[0]);
        errdefer swa_gdn.deinit();

        const recall_cap: usize = @as(usize, effective_recall_k) * meta_size;
        var recall_kv: ?KvCache = if (effective_recall_k > 0)
            try KvCache.init(allocator, cfg.decLayersAt(0), cfg.n_kv_heads, cfg.head_dim, recall_cap)
        else
            null;
        errdefer if (recall_kv) |*rkv| rkv.deinit();

        const indexer_k_elems: usize = if (effective_recall_k > 0)
            enc_kv[top_lvl].capacity * @as(usize, cfg.lightning_indexer_dim)
        else
            0;
        const indexer_k: []f32 = if (indexer_k_elems > 0) blk: {
            const buf = try allocator.alloc(f32, indexer_k_elems);
            @memset(buf, 0.0);
            break :blk buf;
        } else &.{};
        errdefer if (indexer_k.len > 0) allocator.free(indexer_k);

        const open_tokens = try allocator.alloc(u32, cfg.chunk_sizes[0]);
        errdefer allocator.free(open_tokens);
        @memset(open_tokens, 0);

        const open_enc_states = try allocator.alloc([]f32, num_levels);
        var open_enc_init: usize = 0;
        errdefer {
            for (open_enc_states[0..open_enc_init]) |buf| {
                if (buf.len > 0) allocator.free(buf);
            }
            allocator.free(open_enc_states);
        }
        for (0..num_levels) |lvl| {
            if (lvl == 0) {
                open_enc_states[lvl] = &.{};
            } else {
                const cap_elems = std.math.mul(usize, cfg.chunk_sizes[lvl], d_model) catch return error.ShapeOverflow;
                const buf = try allocator.alloc(f32, cap_elems);
                @memset(buf, 0.0);
                open_enc_states[lvl] = buf;
            }
            open_enc_init += 1;
        }

        const meta_pending_tokens: []u32 = if (config.mode == .hier_gen_meta) blk: {
            const buf = try allocator.alloc(u32, meta_size);
            @memset(buf, 0);
            break :blk buf;
        } else &.{};
        errdefer if (meta_pending_tokens.len > 0) allocator.free(meta_pending_tokens);

        const bottleneck_dim: usize = if (num_levels == 1) d_0_dec else d_model;
        const open_bottleneck: []f32 = if (config.mode == .rec_gen) blk: {
            const cap_elems = std.math.mul(usize, cfg.chunk_sizes[top_lvl], bottleneck_dim) catch return error.ShapeOverflow;
            const buf = try allocator.alloc(f32, cap_elems);
            @memset(buf, 0.0);
            break :blk buf;
        } else &.{};
        errdefer if (open_bottleneck.len > 0) allocator.free(open_bottleneck);

        const active_token_rec = try allocator.alloc(f32, d_0_dec);
        errdefer allocator.free(active_token_rec);
        @memset(active_token_rec, 0.0);

        const active_conv_prefix = try allocator.alloc([]f32, num_levels);
        var conv_init: usize = 0;
        errdefer {
            for (active_conv_prefix[0..conv_init]) |buf| allocator.free(buf);
            allocator.free(active_conv_prefix);
        }
        for (0..num_levels) |lvl| {
            const elems = std.math.mul(usize, cfg.prefix_lens[lvl], cfg.decoderDimAt(lvl)) catch return error.ShapeOverflow;
            const buf = try allocator.alloc(f32, elems);
            @memset(buf, 0.0);
            active_conv_prefix[lvl] = buf;
            conv_init += 1;
        }

        const active_rec_state = try allocator.alloc([]f32, num_levels);
        var rec_init: usize = 0;
        errdefer {
            for (active_rec_state[0..rec_init]) |buf| allocator.free(buf);
            allocator.free(active_rec_state);
        }
        for (0..num_levels) |lvl| {
            const buf = try allocator.alloc(f32, d_model);
            @memset(buf, 0.0);
            active_rec_state[lvl] = buf;
            rec_init += 1;
        }

        const last_logits = try allocator.alloc(f32, cfg.vocab_size);
        errdefer allocator.free(last_logits);
        @memset(last_logits, 0.0);

        return .{
            .allocator = allocator,
            .weights_ref = weights_ref,
            .config = config,
            .sampler = sampler,
            .counters = .{},
            .cum_strides = cum_strides,
            .enc_kv = enc_kv,
            .enc_gdn = enc_gdn,
            .dec_kv = dec_kv,
            .dec_gdn = dec_gdn,
            .swa_kv = swa_kv,
            .swa_gdn = swa_gdn,
            .swa_tokens_written = 0,
            .active_dec0_chunk_idx = 0,
            .effective_sparse_recall_k = effective_recall_k,
            .recall_kv = recall_kv,
            .history_tokens = .empty,
            .pending_recall_blocks = @splat(0),
            .pending_recall_count = 0,
            .recall_kv_dirty = false,
            .indexer_k = indexer_k,
            .indexer_k_len = 0,
            .open_tokens = open_tokens,
            .open_tokens_len = 0,
            .open_enc_states = open_enc_states,
            .open_enc_counts = @splat(0),
            .meta_pending_tokens = meta_pending_tokens,
            .meta_pending_len = 0,
            .open_bottleneck = open_bottleneck,
            .open_bottleneck_len = 0,
            .active_token_rec = active_token_rec,
            .active_conv_prefix = active_conv_prefix,
            .active_rec_state = active_rec_state,
            .last_logits = last_logits,
            .retained_tokens = .empty,
            .lower_encoders_released = false,
            .lower_encoder_kv_bytes_released = 0,
            .lower_encoder_open_state_bytes_released = 0,
            .lower_encoder_gdn_bytes_released = 0,
            .is_prefilled = false,
            .cancelled = false,
        };
    }

    pub fn deinit(self: *GenerationSession) void {
        for (self.enc_kv) |*c| c.deinit();
        self.allocator.free(self.enc_kv);

        for (self.enc_gdn) |*g| g.deinit();
        self.allocator.free(self.enc_gdn);

        for (self.dec_kv) |*c| c.deinit();
        self.allocator.free(self.dec_kv);

        for (self.dec_gdn) |*g| g.deinit();
        self.allocator.free(self.dec_gdn);

        self.swa_kv.deinit();
        self.swa_gdn.deinit();
        if (self.recall_kv) |*rkv| rkv.deinit();
        if (self.indexer_k.len > 0) self.allocator.free(self.indexer_k);
        self.history_tokens.deinit(self.allocator);

        self.allocator.free(self.open_tokens);

        for (self.open_enc_states) |buf| {
            if (buf.len > 0) self.allocator.free(buf);
        }
        self.allocator.free(self.open_enc_states);

        if (self.meta_pending_tokens.len > 0) self.allocator.free(self.meta_pending_tokens);
        if (self.open_bottleneck.len > 0) self.allocator.free(self.open_bottleneck);
        self.allocator.free(self.active_token_rec);

        for (self.active_conv_prefix) |buf| self.allocator.free(buf);
        self.allocator.free(self.active_conv_prefix);

        for (self.active_rec_state) |buf| self.allocator.free(buf);
        self.allocator.free(self.active_rec_state);

        self.allocator.free(self.last_logits);
        self.retained_tokens.deinit(self.allocator);
        self.penalty_state.deinit(self.allocator);
    }

    /// Physically frees lower-level encoder KV caches `enc_kv[0..L-2]` and intermediate encoder
    /// open-state buffers `open_enc_states[1..L-1]` for RecGen (PHOTON_SPEC §5.1 Step 3 & §6.4).
    /// Preserves `enc_kv[L-1]`, `dec_kv[0..L-1]`, `open_bottleneck`, and `active_rec_state`.
    /// Idempotent and isolated to this session (does not mutate shared weights).
    pub fn releaseLowerEncoders(self: *GenerationSession) SessionReleaseReport {
        const num_levels = self.modelConfig().num_levels;
        var report = SessionReleaseReport{};

        if (num_levels > 1) {
            for (0..num_levels - 1) |lvl| {
                report.kv_bytes_released += self.enc_kv[lvl].allocatedBytes();
                self.enc_kv[lvl].release();
                report.gdn_state_bytes_released += self.enc_gdn[lvl].allocatedBytes();
                self.enc_gdn[lvl].release();
            }
            for (1..num_levels) |lvl| {
                if (self.open_enc_states[lvl].len > 0) {
                    report.open_state_bytes_released += @as(u64, @intCast(self.open_enc_states[lvl].len)) * @sizeOf(f32);
                    self.allocator.free(self.open_enc_states[lvl]);
                    self.open_enc_states[lvl] = &.{};
                }
                self.open_enc_counts[lvl] = 0;
            }
        }

        self.retained_tokens.clearAndFree(self.allocator);
        self.lower_encoders_released = true;
        self.lower_encoder_kv_bytes_released += report.kv_bytes_released;
        self.lower_encoder_open_state_bytes_released += report.open_state_bytes_released;
        self.lower_encoder_gdn_bytes_released += report.gdn_state_bytes_released;
        return report;
    }

    /// Releases both session-local lower encoder KV/open-state buffers AND (when backed by
    /// `RecGenWeights`) physically frees the lower-encoder weight tensors (`enc_embed`,
    /// `chunker[0..L-2]`, `encoder[0..L-2]`).
    pub fn releaseLowerEncodersAndWeights(self: *GenerationSession) ReleaseReport {
        const sess_rep = self.releaseLowerEncoders();
        const weight_bytes: u64 = switch (self.weights_ref) {
            .full => 0,
            .recgen => |rw| rw.releaseLowerEncoderWeights(),
        };
        return .{
            .kv_bytes_released = sess_rep.kv_bytes_released,
            .open_state_bytes_released = sess_rep.open_state_bytes_released,
            .gdn_state_bytes_released = sess_rep.gdn_state_bytes_released,
            .weight_bytes_released = weight_bytes,
        };
    }

    /// Resets all KV caches, open chunk buffers, active conditioning states, sampler RNG,
    /// and counters so post-reset execution is bit-identical to a freshly constructed session.
    /// Re-allocates any KV / open-state buffers previously freed by `cancel()` or `releaseLowerEncoders()`.
    pub fn reset(self: *GenerationSession) Error!void {
        const cfg = self.modelConfig();
        const num_levels = cfg.num_levels;
        const d_model = cfg.d_model;

        for (self.enc_kv) |*c| {
            try c.ensureAllocated();
            c.reset();
        }
        for (self.enc_gdn) |*g| {
            try g.ensureAllocated();
            g.reset();
        }
        for (self.dec_kv) |*c| {
            try c.ensureAllocated();
            c.reset();
        }
        for (self.dec_gdn) |*g| {
            try g.ensureAllocated();
            g.reset();
        }
        try self.swa_kv.ensureAllocated();
        if (self.swa_kv.k.len > 0) @memset(self.swa_kv.k, 0.0);
        if (self.swa_kv.v.len > 0) @memset(self.swa_kv.v, 0.0);
        self.swa_kv.len = 0;
        try self.swa_gdn.ensureAllocated();
        self.swa_gdn.reset();
        if (self.recall_kv) |*rkv| {
            try rkv.ensureAllocated();
            rkv.reset();
        }
        self.history_tokens.clearRetainingCapacity();
        self.pending_recall_blocks = @splat(0);
        self.pending_recall_count = 0;
        self.recall_kv_dirty = false;
        if (self.effective_sparse_recall_k > 0) {
            const top_lvl = num_levels - 1;
            const need_elems = self.enc_kv[top_lvl].capacity * @as(usize, cfg.lightning_indexer_dim);
            if (self.indexer_k.len == 0 and need_elems > 0) {
                self.indexer_k = try self.allocator.alloc(f32, need_elems);
            }
            if (self.indexer_k.len > 0) @memset(self.indexer_k, 0.0);
        }
        self.indexer_k_len = 0;
        self.swa_tokens_written = 0;
        self.active_dec0_chunk_idx = 0;

        @memset(self.open_tokens, 0);
        self.open_tokens_len = 0;

        for (1..num_levels) |lvl| {
            if (self.open_enc_states[lvl].len == 0) {
                const cap_elems = std.math.mul(usize, cfg.chunk_sizes[lvl], d_model) catch return error.ShapeOverflow;
                self.open_enc_states[lvl] = try self.allocator.alloc(f32, cap_elems);
            }
            @memset(self.open_enc_states[lvl], 0.0);
        }
        self.open_enc_counts = @splat(0);

        if (self.meta_pending_tokens.len > 0) @memset(self.meta_pending_tokens, 0);
        self.meta_pending_len = 0;

        if (self.open_bottleneck.len > 0) @memset(self.open_bottleneck, 0.0);
        self.open_bottleneck_len = 0;
        @memset(self.active_token_rec, 0.0);

        for (self.active_conv_prefix) |buf| @memset(buf, 0.0);
        for (self.active_rec_state) |buf| @memset(buf, 0.0);
        @memset(self.last_logits, 0.0);

        self.retained_tokens.clearRetainingCapacity();
        self.lower_encoders_released = false;
        self.lower_encoder_kv_bytes_released = 0;
        self.lower_encoder_open_state_bytes_released = 0;
        self.lower_encoder_gdn_bytes_released = 0;

        self.sampler.reset();
        self.penalty_state.clearRetainingCapacity();
        self.counters.reset();
        self.is_prefilled = false;
        self.cancelled = false;
    }

    /// Cancels the session and immediately releases all per-session KV backing buffers
    /// without affecting any other session (PHOTON_SPEC §6.3).
    pub fn cancel(self: *GenerationSession) void {
        self.cancelled = true;
        self.is_prefilled = false;
        for (self.enc_kv) |*c| c.release();
        for (self.enc_gdn) |*g| g.release();
        for (self.dec_kv) |*c| c.release();
        for (self.dec_gdn) |*g| g.release();
        self.swa_kv.release();
        self.swa_gdn.release();
        if (self.recall_kv) |*rkv| rkv.release();
        if (self.indexer_k.len > 0) {
            self.allocator.free(self.indexer_k);
            self.indexer_k = &.{};
        }
        self.indexer_k_len = 0;
        self.history_tokens.clearAndFree(self.allocator);
        self.pending_recall_count = 0;
        self.recall_kv_dirty = false;
        self.swa_tokens_written = 0;
        self.active_dec0_chunk_idx = 0;
        self.open_tokens_len = 0;
        self.open_enc_counts = @splat(0);
        self.meta_pending_len = 0;
        self.open_bottleneck_len = 0;
        self.retained_tokens.clearAndFree(self.allocator);
        self.penalty_state.clearAndFree(self.allocator);
    }

    pub fn modelConfig(self: *const GenerationSession) *const photon.PhotonConfig {
        return self.weights_ref.modelConfig();
    }

    pub fn cumStride(self: *const GenerationSession, level_1based: usize) usize {
        std.debug.assert(level_1based <= self.modelConfig().num_levels);
        return self.cum_strides[level_1based];
    }

    pub fn openTokens(self: *const GenerationSession) []const u32 {
        return self.open_tokens[0..self.open_tokens_len];
    }

    pub fn openEncStates(self: *const GenerationSession, lvl: usize) []const f32 {
        std.debug.assert(lvl < self.modelConfig().num_levels);
        if (lvl == 0 or self.open_enc_states[lvl].len == 0) return &.{};
        return self.open_enc_states[lvl][0 .. self.open_enc_counts[lvl] * self.modelConfig().d_model];
    }

    pub fn openBottleneck(self: *const GenerationSession) []const f32 {
        if (self.open_bottleneck.len == 0) return &.{};
        const cfg = self.modelConfig();
        const width = if (cfg.num_levels == 1) cfg.d0Dec() else cfg.d_model;
        return self.open_bottleneck[0 .. self.open_bottleneck_len * width];
    }

    pub fn activeConvPrefix(self: *const GenerationSession, lvl: usize) []const f32 {
        std.debug.assert(lvl < self.modelConfig().num_levels);
        return self.active_conv_prefix[lvl];
    }

    pub fn activeRecState(self: *const GenerationSession, lvl: usize) []const f32 {
        std.debug.assert(lvl < self.modelConfig().num_levels);
        return self.active_rec_state[lvl];
    }

    /// Returns the active top-bottleneck decoder reconstruction (`X_hat^(L-1)` for `L >= 2`,
    /// or `X_hat^(0)` for `L == 1`).
    pub fn activeBottleneckReconstruction(self: *const GenerationSession) []const f32 {
        const num_levels = self.modelConfig().num_levels;
        return if (num_levels == 1)
            self.active_token_rec
        else
            self.active_rec_state[num_levels - 2];
    }

    /// Returns the Convention-P logits `[V]` predicting `t[tokens_ingested]`.
    pub fn nextLogits(self: *const GenerationSession) Error![]const f32 {
        if (self.cancelled) return error.Cancelled;
        if (!self.is_prefilled) return error.SessionNotPrefilled;
        return self.last_logits;
    }

    pub fn encoderKvLen(self: *const GenerationSession, lvl: usize) usize {
        std.debug.assert(lvl < self.enc_kv.len);
        return self.enc_kv[lvl].len;
    }

    pub fn decoderKvLen(self: *const GenerationSession, lvl: usize) usize {
        std.debug.assert(lvl < self.dec_kv.len);
        return self.dec_kv[lvl].len;
    }

    pub fn totalEncoderKvLogicalBytes(self: *const GenerationSession) u64 {
        var total: u64 = 0;
        for (self.enc_kv) |*c| total += c.logicalBytes();
        return total;
    }

    pub fn swaKvLogicalBytes(self: *const GenerationSession) u64 {
        return self.swa_kv.logicalBytes();
    }

    pub fn swaKvAllocatedBytes(self: *const GenerationSession) u64 {
        return self.swa_kv.allocatedBytes();
    }

    pub fn effectiveSparseRecallK(self: *const GenerationSession) u32 {
        return self.effective_sparse_recall_k;
    }

    pub fn recallKvLogicalBytes(self: *const GenerationSession) u64 {
        return if (self.recall_kv) |*rkv| rkv.logicalBytes() else 0;
    }

    pub fn recallKvAllocatedBytes(self: *const GenerationSession) u64 {
        return if (self.recall_kv) |*rkv| rkv.allocatedBytes() else 0;
    }

    pub fn historyTokensBytes(self: *const GenerationSession) u64 {
        return @as(u64, @intCast(self.history_tokens.items.len)) * @sizeOf(u32);
    }

    pub fn indexerRoutingMode(self: *const GenerationSession) []const u8 {
        return if (self.effective_sparse_recall_k > 0) "lightning" else "disabled";
    }

    pub fn indexerKvAllocatedBytes(self: *const GenerationSession) u64 {
        return @as(u64, @intCast(self.indexer_k.len)) * @sizeOf(f32);
    }

    pub fn indexerKvLogicalBytes(self: *const GenerationSession) u64 {
        const d_idx: u64 = self.modelConfig().lightning_indexer_dim;
        return @as(u64, @intCast(self.indexer_k_len)) * d_idx * @sizeOf(f32);
    }

    pub fn totalDecoderKvLogicalBytes(self: *const GenerationSession) u64 {
        var total: u64 = 0;
        for (self.dec_kv) |*c| total += c.logicalBytes();
        total += self.swa_kv.logicalBytes();
        if (self.recall_kv) |*rkv| total += rkv.logicalBytes();
        return total;
    }

    pub fn totalKvLogicalBytes(self: *const GenerationSession) u64 {
        return self.totalEncoderKvLogicalBytes() + self.totalDecoderKvLogicalBytes();
    }

    pub fn totalAllocatedKvBytes(self: *const GenerationSession) u64 {
        var total: u64 = 0;
        for (self.enc_kv) |*c| total += c.allocatedBytes();
        for (self.dec_kv) |*c| total += c.allocatedBytes();
        total += self.swa_kv.allocatedBytes();
        if (self.recall_kv) |*rkv| total += rkv.allocatedBytes();
        return total;
    }

    pub fn lowerEncoderAllocatedKvBytes(self: *const GenerationSession) u64 {
        const num_levels = self.modelConfig().num_levels;
        if (num_levels <= 1) return 0;
        var total: u64 = 0;
        for (0..num_levels - 1) |lvl| {
            total += self.enc_kv[lvl].allocatedBytes();
        }
        return total;
    }

    pub fn lowerEncoderAllocatedGdnStateBytes(self: *const GenerationSession) u64 {
        const num_levels = self.modelConfig().num_levels;
        if (num_levels <= 1) return 0;
        var total: u64 = 0;
        for (0..num_levels - 1) |lvl| {
            total += self.enc_gdn[lvl].allocatedBytes();
        }
        return total;
    }

    pub fn totalAllocatedGdnStateBytes(self: *const GenerationSession) u64 {
        var total: u64 = 0;
        for (self.enc_gdn) |*g| total += g.allocatedBytes();
        for (self.dec_gdn) |*g| total += g.allocatedBytes();
        total += self.swa_gdn.allocatedBytes();
        return total;
    }
};
