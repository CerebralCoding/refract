const std = @import("std");
const Io = std.Io;
const photon = @import("../photon/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const phase3_eval = @import("phase3_eval.zig");
const phase6_stats = @import("phase6_stats.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;

pub const MetalG1StepProbe = metal.photon_runtime.MetalG1StepProbe;
pub const RequiredBlockInterventionResult = metal.photon_runtime.RequiredBlockInterventionResult;
pub const applyRequiredBlockReplaceIntervention = metal.photon_runtime.applyRequiredBlockReplaceIntervention;
pub const Phase6OracleIntervention = generation.session.Phase6OracleIntervention;
pub const OracleAuditState = generation.session.OracleAuditState;
pub const Phase5OracleMode = generation.session.Phase5OracleMode;
pub const Phase5PrefillMode = generation.session.Phase5PrefillMode;
pub const Phase5RouterMode = generation.session.Phase5RouterMode;
pub const Phase5CachePolicy = generation.session.Phase5CachePolicy;
pub const CompressedKvMissPolicy = generation.session.CompressedKvMissPolicy;
pub const SparseRouterMode = generation.SparseRouterMode;
pub const RecallRepresentationMode = generation.RecallRepresentationMode;
pub const OneSoftmaxBgMode = generation.OneSoftmaxBgMode;

pub const DEFAULT_PHASE6_LEDGER_PATH: []const u8 = "docs/experiments/wsp/phase6_ledger.jsonl";
pub const MASS_PARTITION_TOL: f64 = phase6_stats.MASS_PARTITION_TOL;
pub const ADDITIVE_IDENTITY_TOL: f64 = phase6_stats.ADDITIVE_IDENTITY_TOL;

pub const G1OracleError = error{
    ProtectedHistoricalArtifact,
    OracleModeForbiddenInLock,
    NoCapturedStep,
    EmptyWindowSet,
    WindowCountMismatch,
    DimensionMismatch,
    InvalidPartition,
    PartitionCoverageViolation,
    MassSumViolation,
    NonFiniteLogits,
    RequiredBlockNotEligible,
    ZeroDecodeSteps,
    InvalidBlockSize,
    ExactKvUnavailable,
    OpenLoopTraceRequired,
};

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

fn elapsedMs(t0: i128) f64 {
    return @as(f64, @floatFromInt(nowNs() -| t0)) / 1_000_000.0;
}

/// Fail-closed guard preventing Phase VI runs from ever overwriting or mutating
/// immutable Phase II–V ledgers, promotion locks, or the Phase VI G0 control manifest.
pub fn validatePhase6LedgerPath(path: []const u8) G1OracleError!void {
    const protected = [_][]const u8{
        "phase5_ledger.jsonl",
        "phase4_ledger.jsonl",
        "phase3_ledger.jsonl",
        "phase2_ledger.jsonl",
        "phase5_promotion_lock.json",
        "phase5_corpus_manifest.json",
        "phase4_corpus_manifest.json",
        "phase6_control_manifest.json",
    };
    for (protected) |suffix| {
        if (std.mem.endsWith(u8, path, suffix)) {
            return error.ProtectedHistoricalArtifact;
        }
    }
}

/// Live fail-closed lock-mode guard: inspects EVERY diagnostic/oracle hook on `session`
/// (zero hardcoded `"none"` strings) and rejects any active diagnostic or oracle state.
pub fn enforceLockedModeFromSession(session: *const MetalSession) generation.GenerationError!void {
    try session.oracleAuditState().enforceLockedMode();
}

/// Live fail-closed lock-mode guard from `SessionConfig` plus runtime probe attachment state.
pub fn enforceLockedModeFromConfig(
    cfg: *const generation.SessionConfig,
    has_g1_step_probe: bool,
    has_state_probe: bool,
) generation.GenerationError!void {
    try cfg.oracleAuditState(has_g1_step_probe, has_state_probe).enforceLockedMode();
}

// ============================================================================
// 1. Exact Causal Key-Set Partitioning (`P_t`, `H_t`, `G_t`, `L_t`)
// ============================================================================

pub const CausalPartitionSpec = struct {
    step_pos: usize,
    is_prefill: bool,
    is_dense: bool,
    swa_window: usize,
    block_size: usize,
    prefix_len: usize,
    hist_boundary: usize,
    elig_blocks: usize,
};

/// Disjoint partition of all causally attendable keys `A_t = P_t ∪ H_t ∪ G_t ∪ L_t` at step `t = step_pos`:
/// - `P_t`: ephemeral converter prefix slots `[0, prefix_len)` (disjoint from token stream `[0, t]`)
/// - `H_t`: eligible historical blocks `[0, hist_end)` where `hist_end = elig_blocks * block_size`
///   and non-overlapping block `b` spans `J_b(t) = [b * B, (b + 1) * B)`
/// - `G_t`: mid-block eligibility gap `[hist_end, local_start)` (0 tokens in prefill or block-aligned decode;
///   up to `B - 1` tokens mid-block during decode)
/// - `L_t`: active local SWA window `[local_start, step_pos]` inclusive (always includes self `t`)
///
/// Invariant enforced by `fromSpec`:
///   `hist_end <= local_start <= step_pos + 1` and `|H_t| + |G_t| + |L_t| == step_pos + 1`.
pub const CausalPartition = struct {
    step_pos: usize,
    is_prefill: bool,
    is_dense: bool,
    swa_window: usize,
    block_size: usize,
    prefix_len: usize,
    elig_blocks: usize,
    hist_end: usize,
    local_start: usize,

    pub fn fromSpec(spec: CausalPartitionSpec) G1OracleError!CausalPartition {
        if (spec.block_size == 0) return error.InvalidBlockSize;

        var elig_blocks = spec.elig_blocks;
        if (spec.is_dense and elig_blocks == 0) {
            elig_blocks = photon.ops.eligibleRecallBlockCount(
                spec.step_pos / spec.block_size,
                spec.block_size,
                spec.swa_window,
            );
        }

        const hist_end = std.math.mul(usize, elig_blocks, spec.block_size) catch return error.InvalidPartition;
        if (hist_end > spec.step_pos + 1) return error.InvalidPartition;

        const local_start: usize = if (spec.is_prefill and !spec.is_dense) blk: {
            // `causal_sdpa_group_frontier` attends exact local halo `[h, t]` with `h = elig_blocks * B`.
            if (spec.hist_boundary != hist_end) return error.InvalidPartition;
            break :blk hist_end;
        } else blk: {
            // Exact SWA kernel bound: `q_start = (p > W) ? (p - W) : 0`.
            break :blk if (spec.step_pos > spec.swa_window) spec.step_pos - spec.swa_window else 0;
        };

        if (hist_end > local_start or local_start > spec.step_pos) {
            return error.InvalidPartition;
        }

        const part = CausalPartition{
            .step_pos = spec.step_pos,
            .is_prefill = spec.is_prefill,
            .is_dense = spec.is_dense,
            .swa_window = spec.swa_window,
            .block_size = spec.block_size,
            .prefix_len = spec.prefix_len,
            .elig_blocks = elig_blocks,
            .hist_end = hist_end,
            .local_start = local_start,
        };
        try part.validateCoverage();
        return part;
    }

    pub fn histTokenCount(self: CausalPartition) usize {
        return self.hist_end;
    }

    pub fn gapTokenCount(self: CausalPartition) usize {
        return self.local_start - self.hist_end;
    }

    pub fn localTokenCount(self: CausalPartition) usize {
        return self.step_pos - self.local_start + 1;
    }

    pub fn totalTokenKeys(self: CausalPartition) usize {
        return self.step_pos + 1;
    }

    pub fn totalAttendableKeys(self: CausalPartition) usize {
        return self.prefix_len + self.totalTokenKeys();
    }

    pub fn blockRange(self: CausalPartition, blk_id: usize) G1OracleError!struct { start: usize, end: usize } {
        if (blk_id >= self.elig_blocks) return error.InvalidPartition;
        const s = blk_id * self.block_size;
        const e = s + self.block_size;
        if (e > self.hist_end) return error.InvalidPartition;
        return .{ .start = s, .end = e };
    }

    pub fn validateCoverage(self: CausalPartition) G1OracleError!void {
        if (self.hist_end != self.elig_blocks * self.block_size) return error.PartitionCoverageViolation;
        if (self.hist_end > self.local_start or self.local_start > self.step_pos) {
            return error.PartitionCoverageViolation;
        }
        const covered = self.histTokenCount() + self.gapTokenCount() + self.localTokenCount();
        if (covered != self.step_pos + 1) return error.PartitionCoverageViolation;
    }
};

// ============================================================================
// 2. Exact FP64 Candidate Attention Mass Ceiling & Output Parity Analysis
// ============================================================================

pub const RequiredBlockDiagnostic = struct {
    blk_id: u32,
    is_eligible: bool,
    selected_by_router: bool,
    exact_full_mass: f64,
    exact_cond_mass: f64,
    exact_rank_0based: usize,
};

pub const LayerAttentionOracleAnalysis = struct {
    allocator: std.mem.Allocator,
    layer_idx: usize,
    slot_idx: usize,
    partition: CausalPartition,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    k_budget: usize,

    /// Head-averaged exact mass partition over `A_t = P_t ∪ H_t ∪ G_t ∪ L_t`.
    prefix_mass: f64,
    local_mass: f64,
    gap_mass: f64,
    hist_total_mass: f64,
    /// Worst-case per-head `|prefix + local + gap + sum_b m_b - 1.0|`.
    max_head_full_partition_err: f64,
    /// Worst-case per-head `|sum_b m_tilde_b - 1.0|` (0 when `elig_blocks == 0`).
    max_head_cond_partition_err: f64,

    /// Head-averaged full-softmax mass `m_b` per eligible block `b in [0, elig_blocks)`.
    block_full_mass: []f64,
    /// Head-averaged conditional historical mass `m_tilde_b` per eligible block `b in [0, elig_blocks)`.
    block_cond_mass: []f64,
    /// Per-layer exact-mass ceiling over `H_t` at `k_budget`.
    mass_ceiling: phase6_stats.MassCeilingSummary,

    /// Exact FP64 attention output `O_exact` `[n_heads * head_dim]` over full `A_t = P_t ∪ [0, t]`.
    o_exact: []f32,
    /// Comparison of captured pre-gate `attn_ctx_actual` against exact FP64 `O_exact`.
    output_rel_l2_err: f64,
    output_max_abs_err: f64,
    output_cosine: f64,
    head_max_rel_l2_err: f64,
    head_mean_rel_l2_err: f64,

    /// Optional counterfactual sparse-exact output `O_sparse` over `P_t ∪ L_t ∪ union_{b in S_t} J_b(t)`
    /// (excluding `G_t` and non-selected blocks) compared against full `O_exact`.
    sparse_vs_exact_rel_l2_err: f64,
    sparse_vs_exact_cosine: f64,

    /// Required-block diagnostics for needles (`R_i`).
    required_diagnostics: []RequiredBlockDiagnostic,
    required_full_mass_sum: f64,
    required_cond_mass_sum: f64,
    required_all_selected: bool,

    pub fn deinit(self: *LayerAttentionOracleAnalysis) void {
        self.allocator.free(self.block_full_mass);
        self.allocator.free(self.block_cond_mass);
        self.allocator.free(self.o_exact);
        self.allocator.free(self.required_diagnostics);
    }
};

pub const StepAttentionOracleAnalysis = struct {
    allocator: std.mem.Allocator,
    partition: CausalPartition,
    k_budget: usize,
    min_router_layer: usize,
    layers: []LayerAttentionOracleAnalysis,

    /// Mean across all captured full-attention layers.
    mean_prefix_mass: f64,
    mean_local_mass: f64,
    mean_gap_mass: f64,
    mean_hist_total_mass: f64,
    mean_perlayer_mass_at_k_full: f64,
    mean_perlayer_mass_at_k_cond: f64,
    mean_realized_mass_full: f64,
    mean_realized_mass_cond: f64,
    mean_recall_mass_ratio: f64,

    /// Shared-across-layers top-K ceiling (`FO-shared` upper bound) evaluated both over
    /// all full-attention layers and over `layer_idx >= min_router_layer`.
    shared_all_layers_mass_at_k_full: f64,
    shared_all_layers_mass_at_k_cond: f64,
    shared_min_router_mass_at_k_full: f64,
    shared_min_router_mass_at_k_cond: f64,

    /// Layer-averaged and worst-layer output parity against captured pre-gate `attn_ctx`.
    mean_output_rel_l2_err: f64,
    max_output_rel_l2_err: f64,
    max_output_abs_err: f64,
    min_output_cosine: f64,
    max_partition_err: f64,

    pub fn deinit(self: *StepAttentionOracleAnalysis) void {
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
    }
};

fn dotF64(a: []const f32, b: []const f32) f64 {
    var acc: f64 = 0.0;
    for (a, b) |av, bv| {
        acc += @as(f64, av) * @as(f64, bv);
    }
    return acc;
}

const VectorErrorMetrics = struct {
    rel_l2: f64,
    max_abs: f64,
    cosine: f64,
};

pub fn computeVectorErrorMetrics(reference: []const f32, actual: []const f32) G1OracleError!VectorErrorMetrics {
    if (reference.len != actual.len or reference.len == 0) return error.DimensionMismatch;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var act_sq: f64 = 0.0;
    var dot: f64 = 0.0;
    var max_abs: f64 = 0.0;
    for (reference, actual) |r, a| {
        if (!std.math.isFinite(r) or !std.math.isFinite(a)) return error.NonFiniteLogits;
        const rf: f64 = r;
        const af: f64 = a;
        const d = af - rf;
        diff_sq += d * d;
        ref_sq += rf * rf;
        act_sq += af * af;
        dot += rf * af;
        const ad = @abs(d);
        if (ad > max_abs) max_abs = ad;
    }
    const ref_norm = @sqrt(ref_sq);
    const act_norm = @sqrt(act_sq);
    const diff_norm = @sqrt(diff_sq);
    const rel_l2: f64 = if (ref_norm > 1e-12) diff_norm / ref_norm else diff_norm;
    const cosine: f64 = if (ref_norm > 1e-12 and act_norm > 1e-12)
        dot / (ref_norm * act_norm)
    else if (diff_norm <= 1e-12)
        1.0
    else
        0.0;
    return .{
        .rel_l2 = rel_l2,
        .max_abs = max_abs,
        .cosine = cosine,
    };
}

/// Exact FP64 single-layer attention mass & output analyzer on post-RoPE candidate tensors.
/// Never substitutes Native K/V; strictly operates on the candidate's own post-RoPE `q`, `k_pref`/`v_pref`,
/// and `k_tokens[0..t+1]` / `v_tokens[0..t+1]` captured pre-quantization and pre-eviction.
pub fn analyzeLayerExactAttentionF64(
    allocator: std.mem.Allocator,
    layer_idx: usize,
    slot_idx: usize,
    partition: CausalPartition,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    q_row: []const f32, // [n_heads * head_dim]
    k_pref: []const f32, // [prefix_len * n_kv_heads * head_dim]
    v_pref: []const f32, // [prefix_len * n_kv_heads * head_dim]
    k_tokens: []const f32, // [(step_pos + 1) * n_kv_heads * head_dim]
    v_tokens: []const f32, // [(step_pos + 1) * n_kv_heads * head_dim]
    attn_ctx_actual: ?[]const f32, // [n_heads * head_dim] pre-gate SDPA output
    selected_blocks: []const u32,
    required_blocks: []const u32,
    k_budget: usize,
) !LayerAttentionOracleAnalysis {
    try partition.validateCoverage();
    if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
        return error.DimensionMismatch;
    }
    const q_dim = n_heads * head_dim;
    const kv_dim = n_kv_heads * head_dim;
    const tok_count = partition.totalTokenKeys();
    if (q_row.len < q_dim) return error.DimensionMismatch;
    if (k_pref.len < partition.prefix_len * kv_dim or v_pref.len < partition.prefix_len * kv_dim) {
        return error.DimensionMismatch;
    }
    if (k_tokens.len < tok_count * kv_dim or v_tokens.len < tok_count * kv_dim) {
        return error.DimensionMismatch;
    }
    if (attn_ctx_actual) |act| {
        if (act.len < q_dim) return error.DimensionMismatch;
    }

    const elig = partition.elig_blocks;
    const B = partition.block_size;
    const group_size = n_heads / n_kv_heads;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));

    const block_full_mass = try allocator.alloc(f64, elig);
    errdefer allocator.free(block_full_mass);
    @memset(block_full_mass, 0.0);

    const block_cond_mass = try allocator.alloc(f64, elig);
    errdefer allocator.free(block_cond_mass);
    @memset(block_cond_mass, 0.0);

    const o_exact = try allocator.alloc(f32, q_dim);
    errdefer allocator.free(o_exact);
    @memset(o_exact, 0.0);

    const o_sparse = try allocator.alloc(f32, q_dim);
    defer allocator.free(o_sparse);
    @memset(o_sparse, 0.0);

    const is_selected = try allocator.alloc(bool, elig);
    defer allocator.free(is_selected);
    @memset(is_selected, false);
    for (selected_blocks) |b| {
        if (b < elig) is_selected[b] = true;
    }

    const total_keys = partition.totalAttendableKeys();
    const scores_buf = try allocator.alloc(f64, total_keys);
    defer allocator.free(scores_buf);
    const blk_log_mass = try allocator.alloc(f64, elig);
    defer allocator.free(blk_log_mass);
    const out_acc = try allocator.alloc(f64, head_dim);
    defer allocator.free(out_acc);
    const sparse_acc = try allocator.alloc(f64, head_dim);
    defer allocator.free(sparse_acc);

    const inv_heads = 1.0 / @as(f64, @floatFromInt(n_heads));
    var sum_prefix_mass: f64 = 0.0;
    var sum_local_mass: f64 = 0.0;
    var sum_gap_mass: f64 = 0.0;
    var sum_hist_mass: f64 = 0.0;
    var max_full_part_err: f64 = 0.0;
    var max_cond_part_err: f64 = 0.0;

    // Also compute mean per-head Mass@K / RealizedMass? No — `phase6_stats.computeMassCeilingFromLogMasses`
    // is defined on block log-masses or we can compute exact head-averaged block masses `m_b` / `m_tilde_b`
    // AND pass `log(m_b)` to `computeMassCeilingFromLogMasses` (preserving `sum m_b`, `Mass@K`, `RealizedMass`
    // identically to <= 1e-12!). Let's verify: for layer-level shared routing across heads, a block `b`'s exact
    // head-averaged mass is `m_{l,b} = (1/H_q) sum_h m_{l,h,b}` and conditional mass `m_tilde_{l,b} = m_{l,b} / sum_{b'} m_{l,b'}`.
    for (0..n_heads) |h| {
        const kh = h / group_size;
        const q_h = q_row[h * head_dim .. (h + 1) * head_dim];
        const kv_head_off = kh * head_dim;

        // 1. Prefix logits `P_t`
        var pref_lse: f64 = -std.math.inf(f64);
        for (0..partition.prefix_len) |pi| {
            const k_p = k_pref[pi * kv_dim + kv_head_off ..][0..head_dim];
            const s = dotF64(q_h, k_p) * scale;
            if (!std.math.isFinite(s)) return error.NonFiniteLogits;
            scores_buf[pi] = s;
            pref_lse = phase6_stats.logAddExpF64(pref_lse, s);
        }

        // 2. Historical block logits `H_t = union_{b=0..elig-1} J_b(t)`
        var hist_lse: f64 = -std.math.inf(f64);
        for (0..elig) |b| {
            var b_lse: f64 = -std.math.inf(f64);
            const tok_s = b * B;
            for (0..B) |off| {
                const t_idx = tok_s + off;
                const k_t = k_tokens[t_idx * kv_dim + kv_head_off ..][0..head_dim];
                const s = dotF64(q_h, k_t) * scale;
                if (!std.math.isFinite(s)) return error.NonFiniteLogits;
                scores_buf[partition.prefix_len + t_idx] = s;
                b_lse = phase6_stats.logAddExpF64(b_lse, s);
            }
            blk_log_mass[b] = b_lse;
            hist_lse = phase6_stats.logAddExpF64(hist_lse, b_lse);
        }

        // 3. Mid-block eligibility gap `G_t = [hist_end, local_start)`
        var gap_lse: f64 = -std.math.inf(f64);
        for (partition.hist_end..partition.local_start) |t_idx| {
            const k_t = k_tokens[t_idx * kv_dim + kv_head_off ..][0..head_dim];
            const s = dotF64(q_h, k_t) * scale;
            if (!std.math.isFinite(s)) return error.NonFiniteLogits;
            scores_buf[partition.prefix_len + t_idx] = s;
            gap_lse = phase6_stats.logAddExpF64(gap_lse, s);
        }

        // 4. Local SWA window `L_t = [local_start, step_pos]`
        var local_lse: f64 = -std.math.inf(f64);
        for (partition.local_start..tok_count) |t_idx| {
            const k_t = k_tokens[t_idx * kv_dim + kv_head_off ..][0..head_dim];
            const s = dotF64(q_h, k_t) * scale;
            if (!std.math.isFinite(s)) return error.NonFiniteLogits;
            scores_buf[partition.prefix_len + t_idx] = s;
            local_lse = phase6_stats.logAddExpF64(local_lse, s);
        }

        // Total log-normalizer over exact causal set `A_t = P_t ∪ H_t ∪ G_t ∪ L_t`
        var total_lse = phase6_stats.logAddExpF64(pref_lse, local_lse);
        total_lse = phase6_stats.logAddExpF64(total_lse, gap_lse);
        total_lse = phase6_stats.logAddExpF64(total_lse, hist_lse);
        if (!std.math.isFinite(total_lse)) return error.NonFiniteLogits;

        const m_pref = if (std.math.isFinite(pref_lse)) @exp(pref_lse - total_lse) else 0.0;
        const m_local = if (std.math.isFinite(local_lse)) @exp(local_lse - total_lse) else 0.0;
        const m_gap = if (std.math.isFinite(gap_lse)) @exp(gap_lse - total_lse) else 0.0;
        var m_hist_sum: f64 = 0.0;
        var m_cond_sum: f64 = 0.0;
        for (0..elig) |b| {
            const mb = @exp(blk_log_mass[b] - total_lse);
            const mtb = @exp(blk_log_mass[b] - hist_lse);
            m_hist_sum += mb;
            m_cond_sum += mtb;
            block_full_mass[b] += mb * inv_heads;
            block_cond_mass[b] += mtb * inv_heads;
        }
        const full_err = @abs((m_pref + m_local + m_gap + m_hist_sum) - 1.0);
        if (full_err > max_full_part_err) max_full_part_err = full_err;
        if (full_err > MASS_PARTITION_TOL) return error.MassSumViolation;

        if (elig > 0) {
            const cond_err = @abs(m_cond_sum - 1.0);
            if (cond_err > max_cond_part_err) max_cond_part_err = cond_err;
            if (cond_err > MASS_PARTITION_TOL) return error.MassSumViolation;
        }

        sum_prefix_mass += m_pref * inv_heads;
        sum_local_mass += m_local * inv_heads;
        sum_gap_mass += m_gap * inv_heads;
        sum_hist_mass += m_hist_sum * inv_heads;

        // 5. Exact FP64 attention output `O_exact` over full `A_t`
        @memset(out_acc, 0.0);
        for (0..partition.prefix_len) |pi| {
            const w = @exp(scores_buf[pi] - total_lse);
            const v_p = v_pref[pi * kv_dim + kv_head_off ..][0..head_dim];
            for (0..head_dim) |d| out_acc[d] += w * @as(f64, v_p[d]);
        }
        for (0..tok_count) |t_idx| {
            const w = @exp(scores_buf[partition.prefix_len + t_idx] - total_lse);
            const v_t = v_tokens[t_idx * kv_dim + kv_head_off ..][0..head_dim];
            for (0..head_dim) |d| out_acc[d] += w * @as(f64, v_t[d]);
        }
        for (0..head_dim) |d| {
            o_exact[h * head_dim + d] = @floatCast(out_acc[d]);
        }

        // 6. Counterfactual sparse exact-KV output `O_sparse` over `P_t ∪ L_t ∪ union_{b in S_t} J_b(t)`
        var sparse_lse = phase6_stats.logAddExpF64(pref_lse, local_lse);
        for (0..elig) |b| {
            if (is_selected[b]) {
                sparse_lse = phase6_stats.logAddExpF64(sparse_lse, blk_log_mass[b]);
            }
        }
        @memset(sparse_acc, 0.0);
        for (0..partition.prefix_len) |pi| {
            const w = @exp(scores_buf[pi] - sparse_lse);
            const v_p = v_pref[pi * kv_dim + kv_head_off ..][0..head_dim];
            for (0..head_dim) |d| sparse_acc[d] += w * @as(f64, v_p[d]);
        }
        for (0..elig) |b| {
            if (!is_selected[b]) continue;
            const tok_s = b * B;
            for (0..B) |off| {
                const t_idx = tok_s + off;
                const w = @exp(scores_buf[partition.prefix_len + t_idx] - sparse_lse);
                const v_t = v_tokens[t_idx * kv_dim + kv_head_off ..][0..head_dim];
                for (0..head_dim) |d| sparse_acc[d] += w * @as(f64, v_t[d]);
            }
        }
        for (partition.local_start..tok_count) |t_idx| {
            const w = @exp(scores_buf[partition.prefix_len + t_idx] - sparse_lse);
            const v_t = v_tokens[t_idx * kv_dim + kv_head_off ..][0..head_dim];
            for (0..head_dim) |d| sparse_acc[d] += w * @as(f64, v_t[d]);
        }
        for (0..head_dim) |d| {
            o_sparse[h * head_dim + d] = @floatCast(sparse_acc[d]);
        }
    }

    // Layer-level mass ceiling summary via `phase6_stats.computeMassCeilingFromLogMasses`
    // using `log(m_b)` so the head-averaged layer mass distribution satisfies all `phase6_stats` invariants.
    const layer_log_b = try allocator.alloc(f64, elig);
    defer allocator.free(layer_log_b);
    for (0..elig) |b| {
        layer_log_b[b] = if (block_full_mass[b] > 0.0) @log(block_full_mass[b]) else -std.math.inf(f64);
    }
    const layer_pref_log: f64 = if (sum_prefix_mass > 0.0) @log(sum_prefix_mass) else -std.math.inf(f64);
    const layer_local_log: f64 = if (sum_local_mass > 0.0) @log(sum_local_mass) else -std.math.inf(f64);
    const layer_gap_log: f64 = if (sum_gap_mass > 0.0) @log(sum_gap_mass) else -std.math.inf(f64);
    const mass_ceiling = try phase6_stats.computeMassCeilingFromLogMasses(
        allocator,
        layer_log_b,
        layer_pref_log,
        layer_local_log,
        layer_gap_log,
        selected_blocks,
        k_budget,
    );

    // Output comparison against captured pre-gate `attn_ctx_actual`
    var output_rel_l2_err: f64 = 0.0;
    var output_max_abs_err: f64 = 0.0;
    var output_cosine: f64 = 1.0;
    var head_max_rel_l2_err: f64 = 0.0;
    var head_mean_rel_l2_err: f64 = 0.0;
    if (attn_ctx_actual) |act| {
        const whole = try computeVectorErrorMetrics(o_exact, act[0..q_dim]);
        output_rel_l2_err = whole.rel_l2;
        output_max_abs_err = whole.max_abs;
        output_cosine = whole.cosine;
        var sum_hr: f64 = 0.0;
        for (0..n_heads) |h| {
            const hm = try computeVectorErrorMetrics(
                o_exact[h * head_dim .. (h + 1) * head_dim],
                act[h * head_dim .. (h + 1) * head_dim],
            );
            sum_hr += hm.rel_l2;
            if (hm.rel_l2 > head_max_rel_l2_err) head_max_rel_l2_err = hm.rel_l2;
        }
        head_mean_rel_l2_err = sum_hr * inv_heads;
    }

    const sparse_metrics = try computeVectorErrorMetrics(o_exact, o_sparse);

    // Required-block diagnostics (for needle trials `R_i`)
    const req_diags = try allocator.alloc(RequiredBlockDiagnostic, required_blocks.len);
    errdefer allocator.free(req_diags);
    var req_full_sum: f64 = 0.0;
    var req_cond_sum: f64 = 0.0;
    var req_all_sel = required_blocks.len > 0;
    for (required_blocks, 0..) |rb, ri| {
        if (rb < elig) {
            const fm = block_full_mass[rb];
            const cm = block_cond_mass[rb];
            var rank: usize = 0;
            for (0..elig) |b| {
                if (block_full_mass[b] > fm or (block_full_mass[b] == fm and b < rb)) {
                    rank += 1;
                }
            }
            const sel = is_selected[rb];
            if (!sel) req_all_sel = false;
            req_full_sum += fm;
            req_cond_sum += cm;
            req_diags[ri] = .{
                .blk_id = rb,
                .is_eligible = true,
                .selected_by_router = sel,
                .exact_full_mass = fm,
                .exact_cond_mass = cm,
                .exact_rank_0based = rank,
            };
        } else {
            req_all_sel = false;
            req_diags[ri] = .{
                .blk_id = rb,
                .is_eligible = false,
                .selected_by_router = false,
                .exact_full_mass = 0.0,
                .exact_cond_mass = 0.0,
                .exact_rank_0based = elig,
            };
        }
    }

    return .{
        .allocator = allocator,
        .layer_idx = layer_idx,
        .slot_idx = slot_idx,
        .partition = partition,
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .k_budget = k_budget,
        .prefix_mass = sum_prefix_mass,
        .local_mass = sum_local_mass,
        .gap_mass = sum_gap_mass,
        .hist_total_mass = sum_hist_mass,
        .max_head_full_partition_err = max_full_part_err,
        .max_head_cond_partition_err = max_cond_part_err,
        .block_full_mass = block_full_mass,
        .block_cond_mass = block_cond_mass,
        .mass_ceiling = mass_ceiling,
        .o_exact = o_exact,
        .output_rel_l2_err = output_rel_l2_err,
        .output_max_abs_err = output_max_abs_err,
        .output_cosine = output_cosine,
        .head_max_rel_l2_err = head_max_rel_l2_err,
        .head_mean_rel_l2_err = head_mean_rel_l2_err,
        .sparse_vs_exact_rel_l2_err = sparse_metrics.rel_l2,
        .sparse_vs_exact_cosine = sparse_metrics.cosine,
        .required_diagnostics = req_diags,
        .required_full_mass_sum = req_full_sum,
        .required_cond_mass_sum = req_cond_sum,
        .required_all_selected = req_all_sel,
    };
}

fn computeTopKSumFromWeights(allocator: std.mem.Allocator, weights: []const f64, k_budget: usize) !f64 {
    if (weights.len == 0 or k_budget == 0) return 0.0;
    const sorted = try allocator.alloc(f64, weights.len);
    defer allocator.free(sorted);
    @memcpy(sorted, weights);
    std.mem.sort(f64, sorted, {}, std.sort.desc(f64));
    const k_eff = @min(k_budget, sorted.len);
    var acc: f64 = 0.0;
    for (0..k_eff) |i| acc += sorted[i];
    return acc;
}

/// Analyzes ALL captured full-attention layers of `probe` against the session's own exact
/// post-RoPE candidate `oracle_exact_k` cache, streaming ONE layer at a time so host RAM stays
/// bounded (`<= 320 MiB` even at 32K context on 27B).
pub fn analyzeCapturedStepExactF64(
    allocator: std.mem.Allocator,
    session: *const MetalSession,
    probe: *const MetalG1StepProbe,
    required_blocks: []const u32,
    k_budget: usize,
) !StepAttentionOracleAnalysis {
    if (!probe.has_capture or probe.n_slots == 0) return error.NoCapturedStep;
    const cfg = &session.weights.config;
    const block_size = session.cum_strides[cfg.num_levels];
    if (block_size == 0) return error.InvalidBlockSize;

    const partition = try CausalPartition.fromSpec(.{
        .step_pos = probe.captured_step_pos,
        .is_prefill = probe.captured_is_prefill,
        .is_dense = probe.captured_is_dense,
        .swa_window = session.effective_swa_window,
        .block_size = block_size,
        .prefix_len = probe.prefix_len,
        .hist_boundary = probe.captured_hist_boundary,
        .elig_blocks = probe.captured_elig_blocks,
    });

    const min_router_layer = session.minRouterLayerIdx();
    const layers = try allocator.alloc(LayerAttentionOracleAnalysis, probe.n_slots);
    var built: usize = 0;
    errdefer {
        for (0..built) |i| layers[i].deinit();
        allocator.free(layers);
    }

    const tok_count = partition.totalTokenKeys();
    for (0..probe.n_slots) |si| {
        const sl = &probe.slots[si];
        var kv_snap = session.readOracleExactKvLayer(allocator, sl.layer_idx, 0, tok_count) catch {
            return error.ExactKvUnavailable;
        };
        defer kv_snap.deinit();

        const q_row = try probe.layerQ(sl);
        const k_pref = try probe.layerKPref(sl);
        const v_pref = try probe.layerVPref(sl);
        const attn_ctx = try probe.layerAttnCtx(sl);
        const sel_blks = probe.layerSelectedBlocks(sl);

        layers[si] = try analyzeLayerExactAttentionF64(
            allocator,
            sl.layer_idx,
            sl.slot_idx,
            partition,
            probe.n_heads,
            probe.n_kv_heads,
            probe.head_dim,
            q_row,
            k_pref,
            v_pref,
            kv_snap.k,
            kv_snap.v,
            attn_ctx,
            sel_blks,
            required_blocks,
            k_budget,
        );
        built += 1;
    }

    const inv_l = 1.0 / @as(f64, @floatFromInt(layers.len));
    var sum_pref: f64 = 0.0;
    var sum_local: f64 = 0.0;
    var sum_gap: f64 = 0.0;
    var sum_hist: f64 = 0.0;
    var sum_mk_full: f64 = 0.0;
    var sum_mk_cond: f64 = 0.0;
    var sum_rm_full: f64 = 0.0;
    var sum_rm_cond: f64 = 0.0;
    var sum_ratio: f64 = 0.0;
    var sum_rel_l2: f64 = 0.0;
    var max_rel_l2: f64 = 0.0;
    var max_abs_err: f64 = 0.0;
    var min_cos: f64 = 1.0;
    var max_part_err: f64 = 0.0;

    const elig = partition.elig_blocks;
    const shared_all_full = try allocator.alloc(f64, elig);
    defer allocator.free(shared_all_full);
    @memset(shared_all_full, 0.0);
    const shared_all_cond = try allocator.alloc(f64, elig);
    defer allocator.free(shared_all_cond);
    @memset(shared_all_cond, 0.0);

    const shared_min_full = try allocator.alloc(f64, elig);
    defer allocator.free(shared_min_full);
    @memset(shared_min_full, 0.0);
    const shared_min_cond = try allocator.alloc(f64, elig);
    defer allocator.free(shared_min_cond);
    @memset(shared_min_cond, 0.0);
    var min_layer_count: usize = 0;

    for (layers) |*la| {
        sum_pref += la.prefix_mass;
        sum_local += la.local_mass;
        sum_gap += la.gap_mass;
        sum_hist += la.hist_total_mass;
        sum_mk_full += la.mass_ceiling.mass_at_k_full;
        sum_mk_cond += la.mass_ceiling.mass_at_k_cond;
        sum_rm_full += la.mass_ceiling.realized_mass_full;
        sum_rm_cond += la.mass_ceiling.realized_mass_cond;
        sum_ratio += la.mass_ceiling.recall_mass_ratio;
        sum_rel_l2 += la.output_rel_l2_err;
        if (la.output_rel_l2_err > max_rel_l2) max_rel_l2 = la.output_rel_l2_err;
        if (la.output_max_abs_err > max_abs_err) max_abs_err = la.output_max_abs_err;
        if (la.output_cosine < min_cos) min_cos = la.output_cosine;
        if (la.max_head_full_partition_err > max_part_err) max_part_err = la.max_head_full_partition_err;
        if (la.max_head_cond_partition_err > max_part_err) max_part_err = la.max_head_cond_partition_err;

        for (0..elig) |b| {
            shared_all_full[b] += la.block_full_mass[b] * inv_l;
            shared_all_cond[b] += la.block_cond_mass[b] * inv_l;
        }
        if (la.layer_idx >= min_router_layer) {
            min_layer_count += 1;
            for (0..elig) |b| {
                shared_min_full[b] += la.block_full_mass[b];
                shared_min_cond[b] += la.block_cond_mass[b];
            }
        }
    }

    if (min_layer_count > 0) {
        const inv_m = 1.0 / @as(f64, @floatFromInt(min_layer_count));
        for (0..elig) |b| {
            shared_min_full[b] *= inv_m;
            shared_min_cond[b] *= inv_m;
        }
    } else {
        @memcpy(shared_min_full, shared_all_full);
        @memcpy(shared_min_cond, shared_all_cond);
    }

    const shared_all_mk_full = try computeTopKSumFromWeights(allocator, shared_all_full, k_budget);
    const shared_all_mk_cond = try computeTopKSumFromWeights(allocator, shared_all_cond, k_budget);
    const shared_min_mk_full = try computeTopKSumFromWeights(allocator, shared_min_full, k_budget);
    const shared_min_mk_cond = try computeTopKSumFromWeights(allocator, shared_min_cond, k_budget);

    return .{
        .allocator = allocator,
        .partition = partition,
        .k_budget = k_budget,
        .min_router_layer = min_router_layer,
        .layers = layers,
        .mean_prefix_mass = sum_pref * inv_l,
        .mean_local_mass = sum_local * inv_l,
        .mean_gap_mass = sum_gap * inv_l,
        .mean_hist_total_mass = sum_hist * inv_l,
        .mean_perlayer_mass_at_k_full = sum_mk_full * inv_l,
        .mean_perlayer_mass_at_k_cond = sum_mk_cond * inv_l,
        .mean_realized_mass_full = sum_rm_full * inv_l,
        .mean_realized_mass_cond = sum_rm_cond * inv_l,
        .mean_recall_mass_ratio = sum_ratio * inv_l,
        .shared_all_layers_mass_at_k_full = shared_all_mk_full,
        .shared_all_layers_mass_at_k_cond = shared_all_mk_cond,
        .shared_min_router_mass_at_k_full = shared_min_mk_full,
        .shared_min_router_mass_at_k_cond = shared_min_mk_cond,
        .mean_output_rel_l2_err = sum_rel_l2 * inv_l,
        .max_output_rel_l2_err = max_rel_l2,
        .max_output_abs_err = max_abs_err,
        .min_output_cosine = min_cos,
        .max_partition_err = max_part_err,
    };
}

// ============================================================================
// 3. Complete P6-G1 Factorial Cell Definitions & Session Config Builder
// ============================================================================

/// Explicit separation of open-loop fixed-trace replay cells vs closed-loop trajectory cells.
pub const G1TrajectoryMode = enum(u8) {
    closed_loop_trajectory = 0,
    open_loop_trace_replay = 1,

    pub fn name(self: G1TrajectoryMode) []const u8 {
        return switch (self) {
            .closed_loop_trajectory => "closed_loop_trajectory",
            .open_loop_trace_replay => "open_loop_trace_replay",
        };
    }
};

/// Canonical Phase VI G1 factorial cells decomposing architecture, prefill, selection
/// (lag-1 shared vs lag-0 shared vs lag-0 per-layer vs equal-K required-block),
/// negative controls (`F0`, `Frand`), KV representation (`FI_exact` vs `FI_int8_allhit`),
/// bounded cache residency/demotion (`FC`/`BC`), and background aggregation (`FBG`).
pub const G1CellKind = enum(u8) {
    dd, // Candidate dense exact prefill + dense exact decode
    fd, // Strict causal_group_frontier prefill + dense exact decode
    bd, // Boundary-exact causal_group_frontier prefill + dense exact decode
    fm, // Strict frontier + mean_key_q (or configured live router)
    bm, // Boundary-exact frontier + mean_key_q (or configured live router)
    fo_shared_lag1, // Strict frontier + candidate_exact_mass_oracle (1-step lag decode)
    bo_shared_lag1, // Boundary-exact frontier + candidate_exact_mass_oracle (1-step lag decode)
    fo_shared_lag0, // Strict frontier + 0-lag shared exact-mass decode oracle
    bo_shared_lag0, // Boundary-exact frontier + 0-lag shared exact-mass decode oracle
    fo_perlayer_lag0, // Strict frontier + 0-lag per-layer exact-mass decode oracle
    bo_perlayer_lag0, // Boundary-exact frontier + 0-lag per-layer exact-mass decode oracle
    ff, // Strict frontier + equal-K required-block replacement (needles)
    bf, // Boundary-exact frontier + equal-K required-block replacement (needles)
    f0, // Negative control: K = 0 (summary-only / no exact historical blocks)
    f_rand, // Negative control: random eligible blocks at equal K
    fi_exact, // Open-loop fixed trace replay with exact FP32 KV (100% hit)
    fi_int8_allhit, // Open-loop fixed trace replay with INT8 KV (100% hit, no eviction)
    bi_exact, // Boundary-exact open-loop fixed trace replay with exact FP32 KV
    bi_int8_allhit, // Boundary-exact open-loop fixed trace replay with INT8 KV (100% hit)
    fc_open_loop, // Open-loop fixed trace replay with bounded INT8 cache cap + demotion
    fc_closed_loop, // Closed-loop trajectory with bounded INT8 cache cap + demotion
    bc_closed_loop, // Boundary-exact closed-loop trajectory with bounded INT8 cache cap + demotion
    bb, // Boundary-exact bounded-cache baseline cell (explicitly recognized by parseP6CellKind)
    fbg_none, // Open-loop fixed trace replay with background summary disabled
    fbg_mean, // Open-loop fixed trace replay with flat mean background summary
    fbg_hier_adaptive, // Open-loop fixed trace replay with hier_adaptive M=64 background summary
    fbg_hier_l2, // Open-loop fixed trace replay with hier_l2 background summary

    pub fn name(self: G1CellKind) []const u8 {
        return switch (self) {
            .dd => "DD",
            .fd => "FD",
            .bd => "BD",
            .fm => "FM",
            .bm => "BM",
            .fo_shared_lag1 => "FO_shared_lag1",
            .bo_shared_lag1 => "BO_shared_lag1",
            .fo_shared_lag0 => "FO_shared_lag0",
            .bo_shared_lag0 => "BO_shared_lag0",
            .fo_perlayer_lag0 => "FO_perlayer_lag0",
            .bo_perlayer_lag0 => "BO_perlayer_lag0",
            .ff => "FF",
            .bf => "BF",
            .f0 => "F0",
            .f_rand => "F_rand",
            .fi_exact => "FI_exact",
            .fi_int8_allhit => "FI_int8_allhit",
            .bi_exact => "BI_exact",
            .bi_int8_allhit => "BI_int8_allhit",
            .fc_open_loop => "FC_open_loop",
            .fc_closed_loop => "FC_closed_loop",
            .bc_closed_loop => "BC_closed_loop",
            .bb => "BB",
            .fbg_none => "FBG_none",
            .fbg_mean => "FBG_mean",
            .fbg_hier_adaptive => "FBG_hier_adaptive",
            .fbg_hier_l2 => "FBG_hier_l2",
        };
    }

    pub fn trajectoryMode(self: G1CellKind) G1TrajectoryMode {
        return switch (self) {
            .fi_exact,
            .fi_int8_allhit,
            .bi_exact,
            .bi_int8_allhit,
            .fc_open_loop,
            .fbg_none,
            .fbg_mean,
            .fbg_hier_adaptive,
            .fbg_hier_l2,
            => .open_loop_trace_replay,
            else => .closed_loop_trajectory,
        };
    }

    pub fn isDiagnosticOrOracle(self: G1CellKind) bool {
        return switch (self) {
            .fm, .bm, .fc_closed_loop, .bc_closed_loop, .bb => false,
            else => true,
        };
    }

    pub fn usesBoundaryExactPrefill(self: G1CellKind) bool {
        return switch (self) {
            .bd,
            .bm,
            .bo_shared_lag1,
            .bo_shared_lag0,
            .bo_perlayer_lag0,
            .bf,
            .bi_exact,
            .bi_int8_allhit,
            .bc_closed_loop,
            .bb,
            => true,
            else => false,
        };
    }
};

pub fn parseG1CellKind(raw: []const u8) ?G1CellKind {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(s, "dd")) return .dd;
    if (std.ascii.eqlIgnoreCase(s, "fd")) return .fd;
    if (std.ascii.eqlIgnoreCase(s, "bd")) return .bd;
    if (std.ascii.eqlIgnoreCase(s, "fm")) return .fm;
    if (std.ascii.eqlIgnoreCase(s, "bm")) return .bm;
    if (std.ascii.eqlIgnoreCase(s, "fo_shared_lag1") or std.ascii.eqlIgnoreCase(s, "fo_lag1")) return .fo_shared_lag1;
    if (std.ascii.eqlIgnoreCase(s, "bo_shared_lag1") or std.ascii.eqlIgnoreCase(s, "bo_lag1")) return .bo_shared_lag1;
    if (std.ascii.eqlIgnoreCase(s, "fo_shared_lag0") or std.ascii.eqlIgnoreCase(s, "fo_lag0")) return .fo_shared_lag0;
    if (std.ascii.eqlIgnoreCase(s, "bo_shared_lag0") or std.ascii.eqlIgnoreCase(s, "bo_lag0")) return .bo_shared_lag0;
    if (std.ascii.eqlIgnoreCase(s, "fo_perlayer_lag0") or std.ascii.eqlIgnoreCase(s, "fo")) return .fo_perlayer_lag0;
    if (std.ascii.eqlIgnoreCase(s, "bo_perlayer_lag0") or std.ascii.eqlIgnoreCase(s, "bo")) return .bo_perlayer_lag0;
    if (std.ascii.eqlIgnoreCase(s, "ff")) return .ff;
    if (std.ascii.eqlIgnoreCase(s, "bf")) return .bf;
    if (std.ascii.eqlIgnoreCase(s, "f0")) return .f0;
    if (std.ascii.eqlIgnoreCase(s, "f_rand") or std.ascii.eqlIgnoreCase(s, "frand")) return .f_rand;
    if (std.ascii.eqlIgnoreCase(s, "fi_exact")) return .fi_exact;
    if (std.ascii.eqlIgnoreCase(s, "fi_int8_allhit") or std.ascii.eqlIgnoreCase(s, "fi_int8")) return .fi_int8_allhit;
    if (std.ascii.eqlIgnoreCase(s, "bi_exact")) return .bi_exact;
    if (std.ascii.eqlIgnoreCase(s, "bi_int8_allhit") or std.ascii.eqlIgnoreCase(s, "bi_int8")) return .bi_int8_allhit;
    if (std.ascii.eqlIgnoreCase(s, "fc_open_loop") or std.ascii.eqlIgnoreCase(s, "fc_open")) return .fc_open_loop;
    if (std.ascii.eqlIgnoreCase(s, "fc_closed_loop") or std.ascii.eqlIgnoreCase(s, "fc_closed") or std.ascii.eqlIgnoreCase(s, "fc")) return .fc_closed_loop;
    if (std.ascii.eqlIgnoreCase(s, "bc_closed_loop") or std.ascii.eqlIgnoreCase(s, "bc")) return .bc_closed_loop;
    if (std.ascii.eqlIgnoreCase(s, "bb")) return .bb;
    if (std.ascii.eqlIgnoreCase(s, "fbg_none")) return .fbg_none;
    if (std.ascii.eqlIgnoreCase(s, "fbg_mean")) return .fbg_mean;
    if (std.ascii.eqlIgnoreCase(s, "fbg_hier_adaptive")) return .fbg_hier_adaptive;
    if (std.ascii.eqlIgnoreCase(s, "fbg_hier_l2")) return .fbg_hier_l2;
    return null;
}

pub const G1CellConfig = struct {
    cell: G1CellKind,
    max_context_tokens: usize,
    swa_window: u32 = 512,
    sparse_recall_k: u32 = 32,
    frontier_group_q: u32 = 64,
    pin_sink_blocks: u32 = 1,
    bg_adaptive_top_m: u32 = 64,
    router_refresh_interval: u32 = 1,
    router_inv_temp: f32 = 1.0,
    router_min_layer_frac: f32 = 0.0,
    router_seed: u64 = 2026_1217_0601,
    /// Enable fused HINT8-PC decode (matches OP-P5-Bal production decode speed & parity).
    use_fused_hint8_decode: bool = false,
    /// Release lower encoder KV caches immediately after prefill in `RecGen` (matches production).
    release_lower_encoders_after_prefill: bool = true,
    /// Optional bounded INT8 KV cache cap in MiB for `FC`/`BC` cells (default 1024 MiB production cap;
    /// can also be set to stress caps such as 64/128/256 MiB for controlled eviction studies).
    cache_cap_mib: u32 = 1024,
    /// For `FM`/`BM`/`FC`/`BC`, optional live causal router/cache overrides (defaults preserve OP-P5-Bal).
    live_router_mode: SparseRouterMode = .mean_key_q,
    live_p5_router_mode: Phase5RouterMode = .legacy,
    live_cache_policy: Phase5CachePolicy = .stratified_coverage,
    p6_router_subblock_count: u32 = 1,
    p6_router_shortlist_alpha: u32 = 4,
    p6_router_submodular_tau: f32 = 0.75,
    p6_router_adaptive_cov_thresh: f32 = 0.0,
    p6_router_k_min: u32 = 16,
    p6_router_evicted_slack_bias: f32 = 0.0,
    p6_causal_turn_trigger_tokens: []const u32 = &.{},
    p6_router_sticky_gamma: f32 = 0.85,
    p6_router_sticky_beta: f32 = 0.0,
    p6_router_xlayer_alpha: f32 = 0.0,
    p6_prefill_route_q: u32 = 0,
    p6_shortlist_resident_backfill: bool = false,
    p6_norm_resident_only: bool = false,
    p6_sticky_resident_only: bool = false,
    p6_retention_policy: ?generation.session.P6RetentionPolicy = null,
    p7_sdpa_opt_stage: u8 = 0,
    p7_profile_prefill_stages: bool = false,
    p7_fast_prefill: bool = false,
    p6_bg_expand_budget: u32 = 0,
    p6_decode_router_refresh: u32 = 1,
    /// For `FF`/`BF`, required historical block IDs `R_i`.
    required_blocks: []const u32 = &.{},
    /// For open-loop fixed-trace cells (`FI_*`, `BI_*`, `FC_open_loop`, `FBG_*`), per-step fixed trace.
    fixed_step_trace: ?[]const []const u32 = null,
    /// Optional layer-aware fixed trace recorded by live compressed `FC_closed_loop`.
    fixed_layer_step_trace: ?*const metal.photon_runtime.RecordedLayerBlockTrace = null,
    /// Optional single-set fallback fixed recall blocks.
    fixed_recall_blocks: []const u32 = &.{},
    /// Always capture candidate post-RoPE exact K/V during G1 analysis so `analyzeCapturedStepExactF64` works.
    capture_exact_kv: bool = true,

    pub fn buildSessionConfig(self: G1CellConfig) G1OracleError!generation.SessionConfig {
        if (self.cell.trajectoryMode() == .open_loop_trace_replay and
            self.fixed_step_trace == null and self.fixed_layer_step_trace == null and self.fixed_recall_blocks.len == 0)
        {
            return error.OpenLoopTraceRequired;
        }

        const prefill_mode: Phase5PrefillMode = if (self.cell.usesBoundaryExactPrefill())
            .causal_group_frontier_boundary_exact
        else
            .causal_group_frontier;

        var cfg = generation.SessionConfig{
            .mode = .rec_gen,
            .max_context_tokens = self.max_context_tokens,
            .local_swa_window_override = self.swa_window,
            .sparse_recall_top_k_override = self.sparse_recall_k,
            .sparse_router_mode = self.live_router_mode,
            .router_refresh_interval = self.router_refresh_interval,
            .router_inv_temp = self.router_inv_temp,
            .router_min_layer_frac = self.router_min_layer_frac,
            .router_seed = self.router_seed,
            .use_fused_hint8_decode = self.use_fused_hint8_decode,
            .one_softmax_bg_mode = .hier_adaptive,
            .bg_adaptive_top_m = self.bg_adaptive_top_m,
            .recall_repr_mode = .compressed_kv_int8,
            .recall_kv_cache_cap_mib = self.cache_cap_mib,
            .compressed_kv_miss_policy = .demote_to_bg_summary,
            .phase5_prefill_mode = prefill_mode,
            .prefill_group_q = self.frontier_group_q,
            .p5_router_mode = self.live_p5_router_mode,
            .p5_pin_sink_blocks = self.pin_sink_blocks,
            .p5_cache_policy = self.live_cache_policy,
            .p6_router_subblock_count = self.p6_router_subblock_count,
            .p6_router_shortlist_alpha = self.p6_router_shortlist_alpha,
            .p6_router_submodular_tau = self.p6_router_submodular_tau,
            .p6_router_adaptive_cov_thresh = self.p6_router_adaptive_cov_thresh,
            .p6_router_k_min = self.p6_router_k_min,
            .p6_router_evicted_slack_bias = self.p6_router_evicted_slack_bias,
            .p6_causal_turn_trigger_tokens = self.p6_causal_turn_trigger_tokens,
            .p6_router_sticky_gamma = self.p6_router_sticky_gamma,
            .p6_router_sticky_beta = self.p6_router_sticky_beta,
            .p6_router_xlayer_alpha = self.p6_router_xlayer_alpha,
            .p6_prefill_route_q = self.p6_prefill_route_q,
            .p6_shortlist_resident_backfill = self.p6_shortlist_resident_backfill,
            .p6_norm_resident_only = self.p6_norm_resident_only,
            .p6_sticky_resident_only = self.p6_sticky_resident_only,
            .p6_retention_policy = self.p6_retention_policy,
            .p7_sdpa_opt_stage = self.p7_sdpa_opt_stage,
            .p7_profile_prefill_stages = self.p7_profile_prefill_stages,
            .p7_fast_prefill = self.p7_fast_prefill,
            .p6_bg_expand_budget = self.p6_bg_expand_budget,
            .p6_decode_router_refresh = self.p6_decode_router_refresh,
            .capture_exact_kv_diagnostic = self.capture_exact_kv,
            .phase5_oracle_mode = .none,
            .phase6_oracle_intervention = .none,
            .ignore_eos = true,
        };

        switch (self.cell) {
            .dd => {
                cfg.phase5_oracle_mode = .dd;
                cfg.phase5_prefill_mode = .legacy_swa;
                cfg.sparse_router_mode = .recent_eligible;
                cfg.p5_router_mode = .legacy;
                cfg.recall_repr_mode = .dense_exact_kv_oracle;
                cfg.one_softmax_bg_mode = .none;
            },
            .fd, .bd => {
                cfg.phase5_oracle_mode = .hd;
                cfg.p5_router_mode = self.live_p5_router_mode;
                cfg.capture_exact_kv_diagnostic = true;
                // Under `p6_g2b_ckv_i8`, strict routed prefill requires `compressed_kv_int8` while `.hd`
                // runs dense diagnostic decode over `oracle_exact_k` carrying the routed prefill state.
                if (cfg.sparse_router_mode == .p6_g2b_ckv_i8) {
                    cfg.recall_repr_mode = .compressed_kv_int8;
                    cfg.recall_kv_cache_cap_mib = self.cache_cap_mib;
                    cfg.compressed_kv_miss_policy = .demote_to_bg_summary;
                } else {
                    cfg.recall_repr_mode = .exact_kv_oracle;
                }
            },
            .fm, .bm => {
                if (cfg.sparse_router_mode == .p6_g2b_ckv_i8) {
                    // G2-B requires `compressed_kv_int8`; use unbounded all-hit cap so `FM`/`BM` remain valid.
                    cfg.recall_repr_mode = .compressed_kv_int8;
                    cfg.recall_kv_cache_cap_mib = 8192;
                    cfg.compressed_kv_miss_policy = .demote_to_bg_summary;
                } else {
                    cfg.recall_repr_mode = .exact_kv_oracle;
                }
            },
            .fo_shared_lag1, .bo_shared_lag1 => {
                cfg.sparse_router_mode = .candidate_exact_mass_oracle;
                cfg.p5_router_mode = .legacy;
                cfg.recall_repr_mode = .exact_kv_oracle;
            },
            .fo_shared_lag0, .bo_shared_lag0 => {
                cfg.sparse_router_mode = .candidate_exact_mass_oracle;
                cfg.p5_router_mode = .legacy;
                cfg.phase6_oracle_intervention = .exact_mass_shared_lag0;
                cfg.recall_repr_mode = .exact_kv_oracle;
            },
            .fo_perlayer_lag0, .bo_perlayer_lag0 => {
                cfg.sparse_router_mode = .candidate_exact_mass_oracle;
                cfg.p5_router_mode = .legacy;
                cfg.phase6_oracle_intervention = .exact_mass_perlayer_lag0;
                cfg.recall_repr_mode = .exact_kv_oracle;
            },
            .ff, .bf => {
                cfg.phase6_oracle_intervention = .required_block_replace;
                cfg.oracle_required_blocks = self.required_blocks;
                cfg.oracle_strict_required_eligibility = true;
                if (cfg.sparse_router_mode == .p6_g2b_ckv_i8) {
                    cfg.recall_repr_mode = .compressed_kv_int8;
                    cfg.recall_kv_cache_cap_mib = 8192;
                    cfg.compressed_kv_miss_policy = .demote_to_bg_summary;
                } else {
                    cfg.recall_repr_mode = .exact_kv_oracle;
                }
            },
            .f0 => {
                cfg.sparse_recall_top_k_override = 0;
                cfg.sparse_router_mode = .recent_eligible;
                cfg.p5_router_mode = .legacy;
                cfg.recall_repr_mode = .exact_kv_oracle;
            },
            .f_rand => {
                cfg.sparse_router_mode = .random_eligible;
                cfg.p5_router_mode = .legacy;
                cfg.recall_repr_mode = .exact_kv_oracle;
            },
            .fi_exact, .bi_exact => {
                cfg.sparse_router_mode = .fixed_trace;
                cfg.p5_router_mode = .legacy;
                cfg.fixed_step_trace = self.fixed_step_trace;
                cfg.fixed_recall_blocks = self.fixed_recall_blocks;
                cfg.recall_repr_mode = .exact_kv_oracle;
            },
            .fi_int8_allhit, .bi_int8_allhit => {
                cfg.sparse_router_mode = .fixed_trace;
                cfg.p5_router_mode = .legacy;
                cfg.fixed_step_trace = self.fixed_step_trace;
                cfg.fixed_recall_blocks = self.fixed_recall_blocks;
                cfg.recall_repr_mode = .compressed_kv_int8;
                // High cap clamped by `max_ctx_blks` in planner; fail closed on ANY miss (zero halo fallback!).
                cfg.recall_kv_cache_cap_mib = 8192;
                cfg.compressed_kv_miss_policy = .demote_to_bg_summary;
                cfg.fail_closed_on_compressed_miss = true;
            },
            .fc_open_loop => {
                cfg.sparse_router_mode = .fixed_trace;
                cfg.p5_router_mode = .legacy;
                cfg.fixed_step_trace = self.fixed_step_trace;
                cfg.fixed_recall_blocks = self.fixed_recall_blocks;
                cfg.recall_repr_mode = .compressed_kv_int8;
                cfg.recall_kv_cache_cap_mib = self.cache_cap_mib;
                cfg.compressed_kv_miss_policy = .demote_to_bg_summary;
            },
            .fc_closed_loop, .bc_closed_loop, .bb => {
                cfg.recall_repr_mode = .compressed_kv_int8;
                cfg.recall_kv_cache_cap_mib = self.cache_cap_mib;
                cfg.compressed_kv_miss_policy = .demote_to_bg_summary;
            },
            .fbg_none => {
                cfg.sparse_router_mode = .fixed_trace;
                cfg.p5_router_mode = .legacy;
                cfg.fixed_step_trace = self.fixed_step_trace;
                cfg.fixed_recall_blocks = self.fixed_recall_blocks;
                cfg.recall_repr_mode = .exact_kv_oracle;
                cfg.one_softmax_bg_mode = .none;
            },
            .fbg_mean => {
                cfg.sparse_router_mode = .fixed_trace;
                cfg.p5_router_mode = .legacy;
                cfg.fixed_step_trace = self.fixed_step_trace;
                cfg.fixed_recall_blocks = self.fixed_recall_blocks;
                cfg.recall_repr_mode = .exact_kv_oracle;
                cfg.one_softmax_bg_mode = .mean;
            },
            .fbg_hier_adaptive => {
                cfg.sparse_router_mode = .fixed_trace;
                cfg.p5_router_mode = .legacy;
                cfg.fixed_step_trace = self.fixed_step_trace;
                cfg.fixed_recall_blocks = self.fixed_recall_blocks;
                cfg.recall_repr_mode = .exact_kv_oracle;
                cfg.one_softmax_bg_mode = .hier_adaptive;
            },
            .fbg_hier_l2 => {
                cfg.sparse_router_mode = .fixed_trace;
                cfg.p5_router_mode = .legacy;
                cfg.fixed_step_trace = self.fixed_step_trace;
                cfg.fixed_recall_blocks = self.fixed_recall_blocks;
                cfg.recall_repr_mode = .exact_kv_oracle;
                cfg.one_softmax_bg_mode = .hier_l2;
            },
        }
        // When replaying decoupled `M_tile x Q_route` traces (`p6_prefill_route_q < frontier_group_q`),
        // run open-loop prefill at `Q_route` cadence so every recorded sub-group anchor replays verbatim.
        if (self.cell.trajectoryMode() == .open_loop_trace_replay and
            self.p6_prefill_route_q > 0 and
            self.p6_prefill_route_q < self.frontier_group_q and
            cfg.phase5_prefill_mode != .legacy_swa)
        {
            cfg.prefill_group_q = self.p6_prefill_route_q;
            cfg.p6_prefill_route_q = 0;
        }
        // Zero G2-B prefill sub-route stride whenever the effective cell is non-G2-B or non-causal-hier.
        if (cfg.sparse_router_mode != .p6_g2b_ckv_i8 or cfg.phase5_prefill_mode == .legacy_swa) {
            cfg.p6_prefill_route_q = 0;
        }
        return cfg;
    }
};

// ============================================================================
// 4. Open-Loop Trace Recorder, Window Evaluator & Multi-Factor Decomposition
// ============================================================================

pub const RecordedBlockTrace = struct {
    allocator: std.mem.Allocator,
    steps: [][]u32,

    pub fn deinit(self: *RecordedBlockTrace) void {
        for (self.steps) |s| self.allocator.free(s);
        self.allocator.free(self.steps);
    }

    pub fn asConstSlices(self: *const RecordedBlockTrace, allocator: std.mem.Allocator) ![]const []const u32 {
        const out = try allocator.alloc([]const u32, self.steps.len);
        for (self.steps, 0..) |s, i| out[i] = s;
        return out;
    }
};

pub const G1WindowEvalSummary = struct {
    window_idx: usize,
    prompt_len: usize,
    decode_steps: usize,
    mean_nll: f64,
    nll_sum: f64,
    ppl: f64,
    prefill_ms: f64,
    decode_ms: f64,
    cache_hits: u64,
    cache_misses: u64,
    cache_demotions: u64,
    p6_eligible_blocks_sum: u64 = 0,
    p6_shortlist_total: u64 = 0,
    p6_shortlist_resident: u64 = 0,
    p6_selected_total: u64 = 0,
    p6_selected_resident: u64 = 0,
    p6_selected_evicted: u64 = 0,
    p6_delivered_exact_blocks: u64 = 0,
    p6_delivered_bg_nodes: u64 = 0,
    p6_bg_overflow_drops: u64 = 0,
    audit_state: OracleAuditState,
    last_intervention: RequiredBlockInterventionResult,
    /// Optional final-step exact attention summary when `analyze_final_step` is enabled.
    has_step_analysis: bool = false,
    final_prefix_mass: f64 = 0.0,
    final_local_mass: f64 = 0.0,
    final_gap_mass: f64 = 0.0,
    final_mass_at_k_cond: f64 = 0.0,
    final_shared_mass_at_k_cond: f64 = 0.0,
    final_realized_mass_cond: f64 = 0.0,
    final_recall_mass_ratio: f64 = 0.0,
    final_output_rel_l2_err: f64 = 0.0,
};

pub const G1CellEvalResult = struct {
    allocator: std.mem.Allocator,
    cell: G1CellKind,
    trajectory_mode: G1TrajectoryMode,
    windows: []G1WindowEvalSummary,
    total_targets: usize,
    pooled_nll: f64,
    pooled_ppl: f64,
    mean_window_nll: f64,
    total_cache_hits: u64,
    total_cache_misses: u64,
    total_cache_demotions: u64,
    total_p6_eligible_blocks_sum: u64 = 0,
    total_p6_shortlist_total: u64 = 0,
    total_p6_shortlist_resident: u64 = 0,
    total_p6_selected_total: u64 = 0,
    total_p6_selected_resident: u64 = 0,
    total_p6_selected_evicted: u64 = 0,
    total_p6_delivered_exact_blocks: u64 = 0,
    total_p6_delivered_bg_nodes: u64 = 0,
    total_p6_bg_overflow_drops: u64 = 0,
    memory_watermarks: phase3_eval.PhaseMemoryWatermarks = .{},
    p7_sdpa_opt_stage: u8 = 0,
    p7_fast_prefill: bool = false,
    prefill_group_q: u32 = 64,
    p6_bg_expand_budget: u32 = 0,
    p6_decode_router_refresh: u32 = 1,
    p7_profile_prefill_stages: bool = false,
    prefill_profile: metal.photon_runtime.PrefillProfileCounters = .{},
    elapsed_ms: f64,

    pub fn deinit(self: *G1CellEvalResult) void {
        self.allocator.free(self.windows);
    }
};

fn nllFromLogitsF64(logits: []const f32, target_tok: u32) G1OracleError!f64 {
    if (target_tok >= logits.len or logits.len == 0) return error.DimensionMismatch;
    var max_l: f64 = -std.math.inf(f64);
    for (logits) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        const vf: f64 = v;
        if (vf > max_l) max_l = vf;
    }
    var sum_exp: f64 = 0.0;
    for (logits) |v| {
        sum_exp += @exp(@as(f64, v) - max_l);
    }
    const lse = max_l + @log(sum_exp);
    const nll = lse - @as(f64, logits[target_tok]);
    if (!std.math.isFinite(nll) or nll <= -1e-12) return error.NonFiniteLogits;
    return if (nll < 0.0) 0.0 else nll;
}

/// Evaluates a single `G1CellConfig` across a slice of token windows (`prompt = tokens[0..prompt_len]`,
/// teacher-forced targets `tokens[prompt_len .. prompt_len + decode_steps]`).
/// - When `per_window_traces` is provided on an open-loop cell, window `wi` replays `per_window_traces[wi]`.
/// - When `out_traces` is provided, records each window's per-step selected block trace so subsequent
///   open-loop cells (`FI_exact`, `FI_int8_allhit`, `FC_open_loop`, `FBG_*`) replay the EXACT same trace.
pub fn evalG1CellOnWindows(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *PhotonKernelLib,
    int8_kernels: ?*const Int8KernelLib,
    weights: *const MetalPhotonWeights,
    cell_cfg: G1CellConfig,
    windows_tokens: []const []const u32,
    prompt_len: usize,
    decode_steps: usize,
    analyze_final_step: bool,
    per_window_traces: ?[]const RecordedBlockTrace,
    out_traces: ?[]RecordedBlockTrace,
) !G1CellEvalResult {
    return evalG1CellOnWindowsInternal(
        allocator,
        device,
        kernels,
        int8_kernels,
        weights,
        cell_cfg,
        windows_tokens,
        prompt_len,
        decode_steps,
        analyze_final_step,
        per_window_traces,
        out_traces,
        null,
        null,
    );
}

/// Phase VII layer-aware G1 evaluator: records/replays full per-layer `RecordedLayerBlockTrace`
/// across all full-attention layers (eliminating single-layer `activeRecallBlocks()` collapse and
/// `FM` vs `compressed_kv_int8` conflicts) with checked per-window `MetalGpuStats.diffChecked` deltas.
pub fn evalG1CellOnWindowsWithLayerTraces(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *PhotonKernelLib,
    int8_kernels: ?*const Int8KernelLib,
    weights: *const MetalPhotonWeights,
    cell_cfg: G1CellConfig,
    windows_tokens: []const []const u32,
    prompt_len: usize,
    decode_steps: usize,
    analyze_final_step: bool,
    per_window_layer_traces: ?[]const metal.photon_runtime.RecordedLayerBlockTrace,
    out_layer_traces: ?[]metal.photon_runtime.RecordedLayerBlockTrace,
) !G1CellEvalResult {
    return evalG1CellOnWindowsInternal(
        allocator,
        device,
        kernels,
        int8_kernels,
        weights,
        cell_cfg,
        windows_tokens,
        prompt_len,
        decode_steps,
        analyze_final_step,
        null,
        null,
        per_window_layer_traces,
        out_layer_traces,
    );
}

fn evalG1CellOnWindowsInternal(
    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *PhotonKernelLib,
    int8_kernels: ?*const Int8KernelLib,
    weights: *const MetalPhotonWeights,
    cell_cfg: G1CellConfig,
    windows_tokens: []const []const u32,
    prompt_len: usize,
    decode_steps: usize,
    analyze_final_step: bool,
    per_window_traces: ?[]const RecordedBlockTrace,
    out_traces: ?[]RecordedBlockTrace,
    per_window_layer_traces: ?[]const metal.photon_runtime.RecordedLayerBlockTrace,
    out_layer_traces: ?[]metal.photon_runtime.RecordedLayerBlockTrace,
) !G1CellEvalResult {
    if (windows_tokens.len == 0) return error.EmptyWindowSet;
    if (decode_steps == 0) return error.ZeroDecodeSteps;
    if (per_window_traces) |pwt| {
        if (pwt.len != windows_tokens.len) return error.WindowCountMismatch;
    }
    if (out_traces) |ot| {
        if (ot.len != windows_tokens.len) return error.WindowCountMismatch;
    }
    if (per_window_layer_traces) |pwlt| {
        if (pwlt.len != windows_tokens.len) return error.WindowCountMismatch;
    }
    if (out_layer_traces) |olt| {
        if (olt.len != windows_tokens.len) return error.WindowCountMismatch;
    }

    const t_all = nowNs();
    var mem_rec = try metal.MemoryTelemetryRecorder.init(
        allocator,
        device,
        metal.memory_telemetry.DEFAULT_POLL_CADENCE_MS,
    );
    defer mem_rec.deinit();
    try mem_rec.recordPhotonPhase(.post_load, 0, weights, null, &.{}, &.{});
    mem_rec.markRuntimeScopeStart();

    var build_cfg = cell_cfg;
    var first_trace_slices: ?[]const []const u32 = null;
    defer if (first_trace_slices) |s| allocator.free(s);
    if (per_window_traces) |pwt| {
        first_trace_slices = try pwt[0].asConstSlices(allocator);
        build_cfg.fixed_step_trace = first_trace_slices;
    }
    if (per_window_layer_traces) |pwlt| {
        build_cfg.fixed_layer_step_trace = &pwlt[0];
    }
    const sess_cfg = try build_cfg.buildSessionConfig();
    var sess = try MetalSession.initWithInt8Kernels(allocator, device, kernels, int8_kernels, weights, sess_cfg);
    var sess_deinited = false;
    defer if (!sess_deinited) sess.deinit();
    try mem_rec.recordPhotonPhase(.session_init, 0, weights, &sess, &.{}, &.{});

    if (out_layer_traces != null) {
        try sess.setLayerTraceRecording(true);
    }
    defer if (!sess_deinited and out_layer_traces != null) {
        sess.setLayerTraceRecording(false) catch {};
    };

    var probe_opt: ?MetalG1StepProbe = if (analyze_final_step)
        try MetalG1StepProbe.initAllFullAttnLayers(device, &weights.config)
    else
        null;
    defer if (probe_opt) |*p| p.deinit();
    if (probe_opt) |*p| sess.attachG1StepProbe(p);

    const summaries = try allocator.alloc(G1WindowEvalSummary, windows_tokens.len);
    errdefer allocator.free(summaries);

    var recorded_count: usize = 0;
    errdefer if (out_traces) |ot| {
        for (0..recorded_count) |i| ot[i].deinit();
    };
    var recorded_layer_count: usize = 0;
    errdefer if (out_layer_traces) |olt| {
        for (0..recorded_layer_count) |i| olt[i].deinit();
    };

    var total_nll_sum: f64 = 0.0;
    var total_targets: usize = 0;
    var sum_win_nll: f64 = 0.0;
    var tot_hits: u64 = 0;
    var tot_misses: u64 = 0;
    var tot_demotions: u64 = 0;
    var tot_p6_elig: u64 = 0;
    var tot_p6_sl_tot: u64 = 0;
    var tot_p6_sl_res: u64 = 0;
    var tot_p6_sel_tot: u64 = 0;
    var tot_p6_sel_res: u64 = 0;
    var tot_p6_sel_ev: u64 = 0;
    var tot_p6_deliv_ex: u64 = 0;
    var tot_p6_deliv_bg: u64 = 0;
    var tot_p6_bg_ovf: u64 = 0;
    var prefill_prof: metal.photon_runtime.PrefillProfileCounters = .{};

    for (windows_tokens, 0..) |toks, wi| {
        if (toks.len < prompt_len + decode_steps) return error.DimensionMismatch;
        var win_trace_slices: ?[]const []const u32 = null;
        defer {
            if (win_trace_slices) |s| {
                sess.config.fixed_step_trace = null;
                allocator.free(s);
            }
            if (per_window_layer_traces != null) {
                sess.setFixedLayerStepTrace(null);
            }
        }
        if (per_window_traces) |pwt| {
            win_trace_slices = try pwt[wi].asConstSlices(allocator);
            sess.config.fixed_step_trace = win_trace_slices;
        }
        try sess.reset();
        if (per_window_layer_traces) |pwlt| {
            sess.setFixedLayerStepTrace(&pwlt[wi]);
        }
        if (probe_opt) |*p| p.resetCapture();

        const trace_steps: ?[][]u32 = if (out_traces != null)
            try allocator.alloc([]u32, decode_steps)
        else
            null;
        var trace_filled: usize = 0;
        errdefer if (trace_steps) |ts| {
            for (0..trace_filled) |si| allocator.free(ts[si]);
            allocator.free(ts);
        };

        var layer_trace_opt: ?metal.photon_runtime.RecordedLayerBlockTrace = if (out_layer_traces != null)
            metal.photon_runtime.RecordedLayerBlockTrace.init(allocator, sess.numFullAttnLayers())
        else
            null;
        errdefer if (layer_trace_opt) |*lt| lt.deinit();

        sess.gpu_stats.reset();
        const gs_before = sess.gpu_stats;

        mem_rec.setWindowIndex(@intCast(wi));
        const t_pref = nowNs();
        try sess.prefill(toks[0..prompt_len]);
        prefill_prof.addFrom(sess.prefillProfile());
        try mem_rec.recordPhotonPhase(.post_prefill_pre_release, 0, weights, &sess, &.{}, &.{});
        if (cell_cfg.release_lower_encoders_after_prefill) {
            _ = sess.releaseLowerEncoders();
            try mem_rec.recordPhotonPhase(.post_lower_encoder_release, 0, weights, &sess, &.{}, &.{});
        }
        const prefill_ms = elapsedMs(t_pref);

        const t_dec = nowNs();
        var win_nll_sum: f64 = 0.0;
        for (0..decode_steps) |step| {
            const target = toks[prompt_len + step];
            const nll = try nllFromLogitsF64(try sess.nextLogits(), target);
            win_nll_sum += nll;

            if (trace_steps) |ts| {
                const active = sess.activeRecallBlocks();
                const copy = try allocator.alloc(u32, active.len);
                @memcpy(copy, active);
                ts[step] = copy;
                trace_filled += 1;
            }
            if (layer_trace_opt) |*lt| {
                const step_pos: usize = if (step == 0) prompt_len - 1 else prompt_len + step - 1;
                try sess.captureCurrentLayerTraceStep(step_pos, step == 0, lt);
            }

            if (step + 1 < decode_steps) {
                _ = try sess.stepForcedToken(target);
            }
            if ((step % 16 == 0) or (step + 1 == decode_steps)) {
                try mem_rec.recordPhase(.decode_sample, @intCast(step), null);
            }
        }
        const decode_ms = elapsedMs(t_dec);

        if (out_traces) |ot| {
            ot[wi] = .{ .allocator = allocator, .steps = trace_steps.? };
            recorded_count += 1;
        }
        if (out_layer_traces) |olt| {
            olt[wi] = layer_trace_opt.?;
            layer_trace_opt = null;
            recorded_layer_count += 1;
        }

        const mean_nll = win_nll_sum / @as(f64, @floatFromInt(decode_steps));
        const gs = try metal.photon_runtime.MetalGpuStats.diffChecked(sess.gpu_stats, gs_before);
        var summary = G1WindowEvalSummary{
            .window_idx = wi,
            .prompt_len = prompt_len,
            .decode_steps = decode_steps,
            .mean_nll = mean_nll,
            .nll_sum = win_nll_sum,
            .ppl = @exp(mean_nll),
            .prefill_ms = prefill_ms,
            .decode_ms = decode_ms,
            .cache_hits = gs.compressed_kv_hits,
            .cache_misses = gs.compressed_kv_misses,
            .cache_demotions = gs.compressed_kv_bg_demoted_misses,
            .p6_eligible_blocks_sum = gs.p6_eligible_blocks_sum,
            .p6_shortlist_total = gs.p6_shortlist_total,
            .p6_shortlist_resident = gs.p6_shortlist_resident,
            .p6_selected_total = gs.p6_selected_total,
            .p6_selected_resident = gs.p6_selected_resident,
            .p6_selected_evicted = gs.p6_selected_evicted,
            .p6_delivered_exact_blocks = gs.p6_delivered_exact_blocks,
            .p6_delivered_bg_nodes = gs.p6_delivered_bg_nodes,
            .p6_bg_overflow_drops = gs.p6_bg_overflow_drops,
            .audit_state = sess.oracleAuditState(),
            .last_intervention = sess.lastInterventionResult(),
        };

        if (probe_opt) |*p| {
            if (p.has_capture) {
                var step_an = try analyzeCapturedStepExactF64(
                    allocator,
                    &sess,
                    p,
                    cell_cfg.required_blocks,
                    @intCast(cell_cfg.sparse_recall_k),
                );
                defer step_an.deinit();
                summary.has_step_analysis = true;
                summary.final_prefix_mass = step_an.mean_prefix_mass;
                summary.final_local_mass = step_an.mean_local_mass;
                summary.final_gap_mass = step_an.mean_gap_mass;
                summary.final_mass_at_k_cond = step_an.mean_perlayer_mass_at_k_cond;
                summary.final_shared_mass_at_k_cond = step_an.shared_min_router_mass_at_k_cond;
                summary.final_realized_mass_cond = step_an.mean_realized_mass_cond;
                summary.final_recall_mass_ratio = step_an.mean_recall_mass_ratio;
                summary.final_output_rel_l2_err = step_an.mean_output_rel_l2_err;
            }
        }

        summaries[wi] = summary;
        total_nll_sum += win_nll_sum;
        total_targets += decode_steps;
        sum_win_nll += mean_nll;
        tot_hits += gs.compressed_kv_hits;
        tot_misses += gs.compressed_kv_misses;
        tot_demotions += gs.compressed_kv_bg_demoted_misses;
        tot_p6_elig += gs.p6_eligible_blocks_sum;
        tot_p6_sl_tot += gs.p6_shortlist_total;
        tot_p6_sl_res += gs.p6_shortlist_resident;
        tot_p6_sel_tot += gs.p6_selected_total;
        tot_p6_sel_res += gs.p6_selected_resident;
        tot_p6_sel_ev += gs.p6_selected_evicted;
        tot_p6_deliv_ex += gs.p6_delivered_exact_blocks;
        tot_p6_deliv_bg += gs.p6_delivered_bg_nodes;
        tot_p6_bg_ovf += gs.p6_bg_overflow_drops;
    }

    try mem_rec.recordPhotonPhase(.post_drain, 0, weights, &sess, &.{}, &.{});
    if (out_layer_traces != null) {
        sess.setLayerTraceRecording(false) catch {};
    }
    sess.deinit();
    sess_deinited = true;
    try mem_rec.recordPhotonPhase(.post_deinit, 0, weights, null, &.{}, &.{});
    const mem_summary = try mem_rec.finishAndSummarize();
    const mem_wm = phase3_eval.PhaseMemoryWatermarks.fromRecorder(&mem_rec, &mem_summary);

    const pooled_nll = total_nll_sum / @as(f64, @floatFromInt(total_targets));
    return .{
        .allocator = allocator,
        .cell = cell_cfg.cell,
        .trajectory_mode = cell_cfg.cell.trajectoryMode(),
        .windows = summaries,
        .total_targets = total_targets,
        .pooled_nll = pooled_nll,
        .pooled_ppl = @exp(pooled_nll),
        .mean_window_nll = sum_win_nll / @as(f64, @floatFromInt(windows_tokens.len)),
        .total_cache_hits = tot_hits,
        .total_cache_misses = tot_misses,
        .total_cache_demotions = tot_demotions,
        .total_p6_eligible_blocks_sum = tot_p6_elig,
        .total_p6_shortlist_total = tot_p6_sl_tot,
        .total_p6_shortlist_resident = tot_p6_sl_res,
        .total_p6_selected_total = tot_p6_sel_tot,
        .total_p6_selected_resident = tot_p6_sel_res,
        .total_p6_selected_evicted = tot_p6_sel_ev,
        .total_p6_delivered_exact_blocks = tot_p6_deliv_ex,
        .total_p6_delivered_bg_nodes = tot_p6_deliv_bg,
        .total_p6_bg_overflow_drops = tot_p6_bg_ovf,
        .memory_watermarks = mem_wm,
        .p7_sdpa_opt_stage = cell_cfg.p7_sdpa_opt_stage,
        .p7_fast_prefill = cell_cfg.p7_fast_prefill,
        .prefill_group_q = cell_cfg.frontier_group_q,
        .p6_bg_expand_budget = cell_cfg.p6_bg_expand_budget,
        .p6_decode_router_refresh = cell_cfg.p6_decode_router_refresh,
        .p7_profile_prefill_stages = cell_cfg.p7_profile_prefill_stages,
        .prefill_profile = prefill_prof,
        .elapsed_ms = elapsedMs(t_all),
    };
}

/// Exact multi-factor additive log-scale (NLL) decomposition for Phase VI G1,
/// verified to `<= 1e-12` via `phase6_stats.verifyAdditiveDecompositionIdentity`:
///
/// Closed-loop chain from Native to bounded live candidate `FC_closed`:
///   `total_delta = NLL(FC_closed) - NLL(Native)`
///   `= delta_arch (DD - Native)`
///   `+ delta_prefill (FD - DD)`
///   `+ delta_oracle_gap (FO - FD)`
///   `+ delta_router_selection (FM - FO)`
///   `+ delta_closed_cache_repr (FC_closed - FM)`
///
/// Plus isolated open-loop sub-factor measurements on a matched fixed trace:
///   `delta_repr_int8_open = NLL(FI_int8_allhit) - NLL(FI_exact)`
///   `delta_cache_eviction_open = NLL(FC_open_loop) - NLL(FI_int8_allhit)`
///   `delta_bg_ablation_open = NLL(FBG_none) - NLL(FBG_hier_adaptive)`
pub const G1DecompositionReport = struct {
    nll_native: f64,
    nll_dd: f64,
    nll_fd: f64,
    nll_bd: f64,
    nll_fo: f64,
    nll_fm: f64,
    nll_fc_closed: f64,

    delta_arch: f64,
    delta_prefill_strict: f64,
    delta_prefill_boundary_exact: f64,
    delta_oracle_gap: f64,
    delta_router_selection: f64,
    delta_closed_cache_repr: f64,
    total_delta: f64,
    closed_identity_residual: f64,

    // Open-loop isolated deltas (optional when open-loop cells were run)
    has_open_loop_repr: bool = false,
    delta_repr_int8_open: f64 = 0.0,
    has_open_loop_cache: bool = false,
    delta_cache_eviction_open: f64 = 0.0,
    has_open_loop_bg: bool = false,
    delta_bg_ablation_open: f64 = 0.0,

    pub fn compute(
        nll_native: f64,
        nll_dd: f64,
        nll_fd: f64,
        nll_bd: f64,
        nll_fo: f64,
        nll_fm: f64,
        nll_fc_closed: f64,
    ) phase6_stats.StatsError!G1DecompositionReport {
        const vals = [_]f64{ nll_native, nll_dd, nll_fd, nll_bd, nll_fo, nll_fm, nll_fc_closed };
        for (vals) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteMetric;
            if (v < 0.0) return error.NegativeNll;
        }
        const delta_arch = nll_dd - nll_native;
        const delta_prefill_strict = nll_fd - nll_dd;
        const delta_prefill_bd = nll_bd - nll_dd;
        const delta_oracle_gap = nll_fo - nll_fd;
        const delta_router_sel = nll_fm - nll_fo;
        const delta_closed_cr = nll_fc_closed - nll_fm;
        const total_delta = nll_fc_closed - nll_native;

        const terms = [_]f64{
            delta_arch,
            delta_prefill_strict,
            delta_oracle_gap,
            delta_router_sel,
            delta_closed_cr,
        };
        const residual = try phase6_stats.verifyAdditiveDecompositionIdentity(
            total_delta,
            &terms,
            ADDITIVE_IDENTITY_TOL,
        );

        return .{
            .nll_native = nll_native,
            .nll_dd = nll_dd,
            .nll_fd = nll_fd,
            .nll_bd = nll_bd,
            .nll_fo = nll_fo,
            .nll_fm = nll_fm,
            .nll_fc_closed = nll_fc_closed,
            .delta_arch = delta_arch,
            .delta_prefill_strict = delta_prefill_strict,
            .delta_prefill_boundary_exact = delta_prefill_bd,
            .delta_oracle_gap = delta_oracle_gap,
            .delta_router_selection = delta_router_sel,
            .delta_closed_cache_repr = delta_closed_cr,
            .total_delta = total_delta,
            .closed_identity_residual = residual,
        };
    }

    pub fn attachOpenLoopDeltas(
        self: *G1DecompositionReport,
        nll_fi_exact: ?f64,
        nll_fi_int8_allhit: ?f64,
        nll_fc_open_loop: ?f64,
        nll_fbg_none: ?f64,
        nll_fbg_hier: ?f64,
    ) phase6_stats.StatsError!void {
        if (nll_fi_exact != null and nll_fi_int8_allhit != null) {
            const a = nll_fi_exact.?;
            const b = nll_fi_int8_allhit.?;
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.NonFiniteMetric;
            if (a < 0.0 or b < 0.0) return error.NegativeNll;
            self.has_open_loop_repr = true;
            self.delta_repr_int8_open = b - a;
        }
        if (nll_fi_int8_allhit != null and nll_fc_open_loop != null) {
            const a = nll_fi_int8_allhit.?;
            const b = nll_fc_open_loop.?;
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.NonFiniteMetric;
            if (a < 0.0 or b < 0.0) return error.NegativeNll;
            self.has_open_loop_cache = true;
            self.delta_cache_eviction_open = b - a;
        }
        if (nll_fbg_none != null and nll_fbg_hier != null) {
            const a = nll_fbg_none.?;
            const b = nll_fbg_hier.?;
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.NonFiniteMetric;
            if (a < 0.0 or b < 0.0) return error.NegativeNll;
            self.has_open_loop_bg = true;
            self.delta_bg_ablation_open = a - b;
        }
    }
};

// ============================================================================
// 5. Phase VI G1 JSONL Ledger Formatting & Protected Append
// ============================================================================

pub fn formatG1CellLedgerJson(
    allocator: std.mem.Allocator,
    run_id: []const u8,
    context_len: usize,
    res: *const G1CellEvalResult,
    audit_state: OracleAuditState,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var an_cnt: usize = 0;
    var sum_pref: f64 = 0.0;
    var sum_local: f64 = 0.0;
    var sum_gap: f64 = 0.0;
    var sum_mk: f64 = 0.0;
    var sum_smk: f64 = 0.0;
    var sum_rm: f64 = 0.0;
    var sum_rat: f64 = 0.0;
    var sum_l2: f64 = 0.0;
    for (res.windows) |w| {
        if (w.has_step_analysis) {
            an_cnt += 1;
            sum_pref += w.final_prefix_mass;
            sum_local += w.final_local_mass;
            sum_gap += w.final_gap_mass;
            sum_mk += w.final_mass_at_k_cond;
            sum_smk += w.final_shared_mass_at_k_cond;
            sum_rm += w.final_realized_mass_cond;
            sum_rat += w.final_recall_mass_ratio;
            sum_l2 += w.final_output_rel_l2_err;
        }
    }
    const inv_an: f64 = if (an_cnt > 0) 1.0 / @as(f64, @floatFromInt(an_cnt)) else 0.0;
    try out.print(
        allocator,
        "{{\"schema\":\"phase6_g1_v1\",\"run_id\":\"{s}\",\"cell\":\"{s}\",\"trajectory_mode\":\"{s}\",\"context_len\":{d},\"n_windows\":{d},\"total_targets\":{d},\"pooled_nll\":{d:.9},\"pooled_ppl\":{d:.6},\"mean_window_nll\":{d:.9},\"per_win_nll\":[",
        .{
            run_id,
            res.cell.name(),
            res.trajectory_mode.name(),
            context_len,
            res.windows.len,
            res.total_targets,
            res.pooled_nll,
            res.pooled_ppl,
            res.mean_window_nll,
        },
    );
    for (res.windows, 0..) |w, wi| {
        try out.print(allocator, "{s}{d:.6}", .{ if (wi > 0) "," else "", w.mean_nll });
    }
    const wm = res.memory_watermarks;
    try out.print(
        allocator,
        "],\"cache_hits\":{d},\"cache_misses\":{d},\"cache_demotions\":{d},\"p6_eligible_blocks_sum\":{d},\"p6_shortlist_total\":{d},\"p6_shortlist_resident\":{d},\"p6_selected_total\":{d},\"p6_selected_resident\":{d},\"p6_selected_evicted\":{d},\"p6_delivered_exact_blocks\":{d},\"p6_delivered_bg_nodes\":{d},\"p6_bg_overflow_drops\":{d},\"m_init_bytes\":{d},\"m_prefill_bytes\":{d},\"m_post_release_bytes\":{d},\"m_decode_bytes\":{d},\"m_peak_bytes\":{d},\"m_final_bytes\":{d},\"peak_bound_kind\":\"{s}\"",
        .{
            res.total_cache_hits,
            res.total_cache_misses,
            res.total_cache_demotions,
            res.total_p6_eligible_blocks_sum,
            res.total_p6_shortlist_total,
            res.total_p6_shortlist_resident,
            res.total_p6_selected_total,
            res.total_p6_selected_resident,
            res.total_p6_selected_evicted,
            res.total_p6_delivered_exact_blocks,
            res.total_p6_delivered_bg_nodes,
            res.total_p6_bg_overflow_drops,
            wm.m_init_bytes,
            wm.m_prefill_bytes,
            wm.m_post_release_bytes,
            wm.m_decode_bytes,
            wm.m_peak_bytes,
            wm.m_final_bytes,
            wm.peak_bound_kind.name(),
        },
    );
    const pp = res.prefill_profile;
    try out.print(
        allocator,
        ",\"p7_sdpa_opt_stage\":{d},\"p7_fast_prefill\":{},\"prefill_group_q\":{d},\"p6_bg_expand_budget\":{d},\"p6_decode_router_refresh\":{d},\"p7_profile_prefill_stages\":{},\"stage_lower_enc_proj_ms\":{d:.3},\"stage_gdn_layers_ms\":{d:.3},\"stage_p6_stage1_extrema_shortlist_ms\":{d:.3},\"stage_p6_stage2_score_ms\":{d:.3},\"stage_p6_submod_select_bg_emit_ms\":{d:.3},\"stage_p6_sdpa_frontier_ms\":{d:.3},\"stage_block_commit_summary_quant_ms\":{d:.3},\"stage_cache_dir_blits_sync_ms\":{d:.3}",
        .{
            res.p7_sdpa_opt_stage,
            res.p7_fast_prefill,
            res.prefill_group_q,
            res.p6_bg_expand_budget,
            res.p6_decode_router_refresh,
            res.p7_profile_prefill_stages,
            @as(f64, @floatFromInt(pp.stage_lower_enc_proj_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_gdn_layers_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_p6_stage1_extrema_shortlist_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_p6_stage2_score_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_p6_submod_select_bg_emit_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_p6_sdpa_frontier_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_block_commit_summary_quant_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(pp.stage_cache_dir_blits_sync_ns)) / 1_000_000.0,
        },
    );
    try out.print(
        allocator,
        ",\"has_step_analysis\":{},\"prefix_mass\":{d:.6},\"local_mass\":{d:.6},\"gap_mass\":{d:.6},\"perlayer_mass_at_k_cond\":{d:.6},\"shared_mass_at_k_cond\":{d:.6},\"realized_mass_cond\":{d:.6},\"recall_mass_ratio\":{d:.6},\"output_rel_l2_err\":{d:.6},\"has_diagnostic_or_oracle\":{},\"phase5_oracle_mode\":\"{s}\",\"phase6_oracle_intervention\":\"{s}\",\"wall_ms\":{d:.3},\"elapsed_ms\":{d:.3}}}",
        .{
            an_cnt > 0,
            sum_pref * inv_an,
            sum_local * inv_an,
            sum_gap * inv_an,
            sum_mk * inv_an,
            sum_smk * inv_an,
            sum_rm * inv_an,
            sum_rat * inv_an,
            sum_l2 * inv_an,
            audit_state.hasAnyDiagnosticOrOracle(),
            @tagName(audit_state.phase5_oracle_mode),
            @tagName(audit_state.phase6_oracle_intervention),
            res.elapsed_ms,
            res.elapsed_ms,
        },
    );
    return try out.toOwnedSlice(allocator);
}

pub fn appendPhase6LedgerLine(
    allocator: std.mem.Allocator,
    io: Io,
    path: []const u8,
    line: []const u8,
) !void {
    try validatePhase6LedgerPath(path);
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
