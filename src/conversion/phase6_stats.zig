const std = @import("std");
const phase4_corpus = @import("phase4_corpus.zig");
const phase5_stats = @import("phase5_stats.zig");

pub const DomainKind = phase4_corpus.DomainKind;

pub const DEFAULT_BOOTSTRAP_REPLICATES: usize = 10_000;
pub const DEFAULT_BOOTSTRAP_SEED: u64 = 2026_1217_0601;
pub const DEFAULT_MIN_GROUPS_WARNING: usize = 8;
pub const DEFAULT_MIN_GROUPS_PER_DOMAIN_WARNING: usize = 4;
pub const MAX_EXACT_ENUMERATION_GROUPS: usize = 5;

/// Exact log-scale non-inferiority margins:
/// +5% relative PPL == log(1.05) nats/token
/// +1% relative PPL == log(1.01) nats/token
pub const NON_INFERIORITY_5PCT_NATS: f64 = @log(@as(f64, 1.05));
pub const NON_INFERIORITY_1PCT_NATS: f64 = @log(@as(f64, 1.01));
pub const ADDITIVE_IDENTITY_TOL: f64 = 1.0e-12;
pub const MASS_PARTITION_TOL: f64 = 1.0e-12;

/// Exact two-sided 95% normal quantile Phi^{-1}(0.975) for Wilson/Newcombe CIs.
pub const WILSON_Z_95: f64 = 1.959963984540054;
/// Exact one-sided 95% normal quantile Phi^{-1}(0.95).
pub const WILSON_Z_90: f64 = 1.6448536269514722;

pub const StatsError = error{
    EmptyObservations,
    EmptyGroupId,
    ZeroTargetTokens,
    NonFiniteMetric,
    NegativeNll,
    InvalidQuantile,
    InvalidAlpha,
    InvalidReplicateCount,
    GroupDomainConflict,
    InvalidTrialCounts,
    EmptyRequiredBlocks,
    EmptyGateComponents,
    NoClaimedParetoAxes,
    NegativeTolerance,
    EnumerationTooLarge,
    AdditiveIdentityViolation,
    InvalidMassPartition,
    NonMonotonicMemoryWatermark,
    UnclassifiedTrackedBytes,
} || std.mem.Allocator.Error;

/// Exact relative perplexity delta in percentage from log-scale NLL delta (nats/token):
///   `100 * (exp(d_nats) - 1)`
/// Always compute deltas on the log/NLL scale and transform only at reporting time.
pub fn relPplPctFromNats(d_nats: f64) f64 {
    return 100.0 * (@exp(d_nats) - 1.0);
}

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn nextUniformIndex(state: *u64, upper_bound: usize) usize {
    std.debug.assert(upper_bound > 0);
    if (upper_bound == 1) {
        state.* = splitMix64(state.*);
        return 0;
    }
    const bound: u64 = @intCast(upper_bound);
    const threshold = (0 -% bound) % bound;
    while (true) {
        state.* = splitMix64(state.*);
        const r = state.*;
        if (r >= threshold) {
            return @intCast(r % bound);
        }
    }
}

/// Fail-closed linear-interpolated quantile on a non-empty ascending-sorted `f64` slice.
/// Rejects empty slices, non-finite `q`, or `q` outside `[0.0, 1.0]` (never silently clamps).
pub fn quantileSorted(sorted: []const f64, q: f64) StatsError!f64 {
    if (sorted.len == 0) return error.EmptyObservations;
    if (!std.math.isFinite(q) or q < 0.0 or q > 1.0) return error.InvalidQuantile;
    for (sorted) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteMetric;
    }
    if (sorted.len == 1) return sorted[0];
    const pos = q * @as(f64, @floatFromInt(sorted.len - 1));
    const lo: usize = @intFromFloat(@floor(pos));
    const hi: usize = @min(sorted.len - 1, lo + 1);
    const frac = pos - @as(f64, @floatFromInt(lo));
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

// ============================================================================
// 0. FP64 Stable LogSumExp, Special Functions, & Additive / Mass Invariants
// ============================================================================

pub fn logAddExpF64(a: f64, b: f64) f64 {
    if (std.math.isNan(a) or std.math.isNan(b)) return std.math.nan(f64);
    if (std.math.isNegativeInf(a)) return b;
    if (std.math.isNegativeInf(b)) return a;
    if (std.math.isPositiveInf(a) or std.math.isPositiveInf(b)) return std.math.inf(f64);
    const m = @max(a, b);
    return m + std.math.log1p(@exp(-@abs(a - b)));
}

/// FP64 stable `log(sum_i exp(vals[i]))`. Returns `-inf` for empty slices; fails on NaN or `+inf`.
pub fn logSumExpF64(vals: []const f64) StatsError!f64 {
    if (vals.len == 0) return -std.math.inf(f64);
    var max_v: f64 = -std.math.inf(f64);
    for (vals) |v| {
        if (std.math.isNan(v) or std.math.isPositiveInf(v)) return error.NonFiniteMetric;
        if (v > max_v) max_v = v;
    }
    if (std.math.isNegativeInf(max_v)) return -std.math.inf(f64);
    var sum_e: f64 = 0.0;
    for (vals) |v| {
        if (!std.math.isNegativeInf(v)) {
            sum_e += @exp(v - max_v);
        }
    }
    const res = max_v + @log(sum_e);
    if (!std.math.isFinite(res)) return error.NonFiniteMetric;
    return res;
}

/// Verifies `|total - sum(terms)| <= tol` in FP64 (default `1e-12`).
pub fn verifyAdditiveDecompositionIdentity(
    total: f64,
    terms: []const f64,
    tol: f64,
) StatsError!f64 {
    if (!std.math.isFinite(total) or !std.math.isFinite(tol) or tol < 0.0) {
        return error.NonFiniteMetric;
    }
    var acc: f64 = 0.0;
    for (terms) |t| {
        if (!std.math.isFinite(t)) return error.NonFiniteMetric;
        acc += t;
    }
    const residual = @abs(total - acc);
    if (!std.math.isFinite(residual) or residual > tol) {
        return error.AdditiveIdentityViolation;
    }
    return residual;
}

/// Summary of exact historical block softmax mass, top-K ceiling (`Mass@K`),
/// realized mass captured by selected blocks `S`, and partition-sum residuals.
pub const MassCeilingSummary = struct {
    elig_blocks: usize = 0,
    k_budget: usize = 0,
    prefix_mass: f64 = 0.0,
    local_mass: f64 = 0.0,
    gap_mass: f64 = 0.0,
    hist_total_mass_full: f64 = 0.0,
    partition_sum_residual: f64 = 0.0,
    cond_hist_sum_residual: f64 = 0.0,
    mass_at_k_full: f64 = 0.0,
    mass_at_k_cond: f64 = 0.0,
    realized_mass_full: f64 = 0.0,
    realized_mass_cond: f64 = 0.0,
    recall_mass_ratio: f64 = 1.0,
};

/// Computes exact `Mass@K` (full-softmax and conditional historical), `RealizedMass`,
/// `RecallMassRatio = RealizedMass / Mass@K`, and checks both partition-sum invariants
/// (`|prefix + local + gap + sum_b m_b - 1.0| <= 1e-12` and `|sum_b m_tilde_b - 1.0| <= 1e-12`).
pub fn computeMassCeilingFromLogMasses(
    allocator: std.mem.Allocator,
    block_log_masses: []const f64,
    prefix_log_z: f64,
    local_log_z: f64,
    gap_log_z: f64,
    selected_blocks: []const u32,
    k_budget: usize,
) StatsError!MassCeilingSummary {
    const elig = block_log_masses.len;
    if (std.math.isNan(prefix_log_z) or std.math.isPositiveInf(prefix_log_z) or
        std.math.isNan(local_log_z) or std.math.isPositiveInf(local_log_z) or
        std.math.isNan(gap_log_z) or std.math.isPositiveInf(gap_log_z))
    {
        return error.NonFiniteMetric;
    }

    const z_hist = try logSumExpF64(block_log_masses);
    const z_pl = logAddExpF64(prefix_log_z, local_log_z);
    const z_plg = logAddExpF64(z_pl, gap_log_z);
    const z_full = logAddExpF64(z_plg, z_hist);
    if (!std.math.isFinite(z_full)) return error.InvalidMassPartition;

    const prefix_mass = if (std.math.isNegativeInf(prefix_log_z)) 0.0 else @exp(prefix_log_z - z_full);
    const local_mass = if (std.math.isNegativeInf(local_log_z)) 0.0 else @exp(local_log_z - z_full);
    const gap_mass = if (std.math.isNegativeInf(gap_log_z)) 0.0 else @exp(gap_log_z - z_full);

    if (elig == 0) {
        const res = @abs((prefix_mass + local_mass + gap_mass) - 1.0);
        if (res > MASS_PARTITION_TOL) return error.InvalidMassPartition;
        return .{
            .elig_blocks = 0,
            .k_budget = k_budget,
            .prefix_mass = prefix_mass,
            .local_mass = local_mass,
            .gap_mass = gap_mass,
            .partition_sum_residual = res,
            .recall_mass_ratio = 1.0,
        };
    }

    const m_full = try allocator.alloc(f64, elig);
    defer allocator.free(m_full);
    const m_cond = try allocator.alloc(f64, elig);
    defer allocator.free(m_cond);

    var hist_sum_full: f64 = 0.0;
    var hist_sum_cond: f64 = 0.0;
    for (block_log_masses, 0..) |a_b, b| {
        const mf = if (std.math.isNegativeInf(a_b)) 0.0 else @exp(a_b - z_full);
        const mc = if (std.math.isNegativeInf(a_b) or std.math.isNegativeInf(z_hist)) 0.0 else @exp(a_b - z_hist);
        m_full[b] = mf;
        m_cond[b] = mc;
        hist_sum_full += mf;
        hist_sum_cond += mc;
    }

    const part_res = @abs((prefix_mass + local_mass + gap_mass + hist_sum_full) - 1.0);
    const cond_res = if (std.math.isNegativeInf(z_hist)) 0.0 else @abs(hist_sum_cond - 1.0);
    if (part_res > MASS_PARTITION_TOL or cond_res > MASS_PARTITION_TOL) {
        return error.InvalidMassPartition;
    }

    // Deduplicate selected blocks strictly inside `[0, elig)`.
    var seen = try allocator.alloc(bool, elig);
    defer allocator.free(seen);
    @memset(seen, false);
    var real_full: f64 = 0.0;
    var real_cond: f64 = 0.0;
    for (selected_blocks) |sb| {
        if (sb < elig and !seen[sb]) {
            seen[sb] = true;
            real_full += m_full[sb];
            real_cond += m_cond[sb];
        }
    }

    // Exact top-K ceiling (`Mass@K`) by sorting block masses descending.
    const sorted_full = try allocator.dupe(f64, m_full);
    defer allocator.free(sorted_full);
    std.mem.sort(f64, sorted_full, {}, std.sort.desc(f64));
    const sorted_cond = try allocator.dupe(f64, m_cond);
    defer allocator.free(sorted_cond);
    std.mem.sort(f64, sorted_cond, {}, std.sort.desc(f64));

    const eff_k = @min(k_budget, elig);
    var topk_full: f64 = 0.0;
    var topk_cond: f64 = 0.0;
    for (0..eff_k) |i| {
        topk_full += sorted_full[i];
        topk_cond += sorted_cond[i];
    }

    const ratio = if (topk_cond > 1.0e-15)
        @min(real_cond / topk_cond, 1.0 + 1.0e-12)
    else
        1.0;

    return .{
        .elig_blocks = elig,
        .k_budget = eff_k,
        .prefix_mass = prefix_mass,
        .local_mass = local_mass,
        .gap_mass = gap_mass,
        .hist_total_mass_full = hist_sum_full,
        .partition_sum_residual = part_res,
        .cond_hist_sum_residual = cond_res,
        .mass_at_k_full = topk_full,
        .mass_at_k_cond = topk_cond,
        .realized_mass_full = real_full,
        .realized_mass_cond = real_cond,
        .recall_mass_ratio = ratio,
    };
}

/// Lanczos FP64 `lgamma(x)` for `x > 0` (accurate to `< 1e-14` relative error).
pub fn lgammaF64(x_in: f64) f64 {
    std.debug.assert(x_in > 0.0);
    const g: f64 = 7.0;
    const p = [_]f64{
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    };
    if (x_in < 0.5) {
        return @log(std.math.pi / @sin(std.math.pi * x_in)) - lgammaF64(1.0 - x_in);
    }
    const z = x_in - 1.0;
    var x: f64 = p[0];
    for (1..p.len) |i| {
        x += p[i] / (z + @as(f64, @floatFromInt(i)));
    }
    const t = z + g + 0.5;
    return 0.5 * @log(2.0 * std.math.pi) + (z + 0.5) * @log(t) - t + @log(x);
}

fn betacfF64(a: f64, b: f64, x: f64) f64 {
    const max_it: usize = 200;
    const eps: f64 = 3.0e-15;
    const fpmin: f64 = 1.0e-300;
    const qab = a + b;
    const qap = a + 1.0;
    const qam = a - 1.0;
    var c: f64 = 1.0;
    var d: f64 = 1.0 - qab * x / qap;
    if (@abs(d) < fpmin) d = fpmin;
    d = 1.0 / d;
    var h: f64 = d;
    for (1..max_it + 1) |m_u| {
        const m: f64 = @floatFromInt(m_u);
        const m2 = 2.0 * m;
        var aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (@abs(d) < fpmin) d = fpmin;
        c = 1.0 + aa / c;
        if (@abs(c) < fpmin) c = fpmin;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (@abs(d) < fpmin) d = fpmin;
        c = 1.0 + aa / c;
        if (@abs(c) < fpmin) c = fpmin;
        d = 1.0 / d;
        const del = d * c;
        h *= del;
        if (@abs(del - 1.0) < eps) break;
    }
    return h;
}

/// Regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1`, `a > 0, b > 0`.
pub fn regularizedIncompleteBeta(a: f64, b: f64, x: f64) f64 {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const log_bt = lgammaF64(a + b) - lgammaF64(a) - lgammaF64(b) + a * @log(x) + b * std.math.log1p(-x);
    const bt = @exp(log_bt);
    if (x < (a + 1.0) / (a + b + 2.0)) {
        return bt * betacfF64(a, b, x) / a;
    } else {
        return 1.0 - bt * betacfF64(b, a, 1.0 - x) / b;
    }
}

/// Inverse regularized incomplete beta `I_p(a, b) = target` via monotone bisection (`tol < 1e-13`).
fn inverseRegularizedIncompleteBeta(a: f64, b: f64, target: f64) f64 {
    if (target <= 0.0) return 0.0;
    if (target >= 1.0) return 1.0;
    var lo: f64 = 0.0;
    var hi: f64 = 1.0;
    for (0..100) |_| {
        const mid = 0.5 * (lo + hi);
        const val = regularizedIncompleteBeta(a, b, mid);
        if (val < target) {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo <= 1.0e-14) break;
    }
    return 0.5 * (lo + hi);
}

fn logBinomChoose(n: usize, k: usize) f64 {
    const nf: f64 = @floatFromInt(n);
    const kf: f64 = @floatFromInt(k);
    return lgammaF64(nf + 1.0) - lgammaF64(kf + 1.0) - lgammaF64(nf - kf + 1.0);
}

// ============================================================================
// 1. Paired NLL Cluster Bootstrap, Exact G^G Enumeration & Non-Inferiority
// ============================================================================

pub const PairedWindowObservation = phase5_stats.PairedWindowObservation;

pub const BootstrapConfig = struct {
    replicates: usize = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: u64 = DEFAULT_BOOTSTRAP_SEED,
    domain_stratified_micro: bool = false,
    min_groups_warning: usize = DEFAULT_MIN_GROUPS_WARNING,
    min_groups_per_domain_warning: usize = DEFAULT_MIN_GROUPS_PER_DOMAIN_WARNING,
};

pub const PairedNllSummary = phase5_stats.PairedNllSummary;
pub const DomainNllReport = phase5_stats.DomainNllReport;
pub const PairedNllGateReport = phase5_stats.PairedNllGateReport;

const NllGroupCluster = struct {
    group_id: []const u8,
    domain: DomainKind,
    native_nll_sum: f64,
    cand_nll_sum: f64,
    delta_nll_sum: f64,
    total_tokens: usize,
    window_count: usize,
};

pub const WeightedGroupSample = struct {
    delta_sum: f64,
    weight: f64,
};

pub const ExactBootstrapDistribution = struct {
    n_groups: usize,
    total_resamples: usize,
    exact_mean: f64,
    exact_variance: f64,
    exact_std: f64,
    q025: f64,
    q050: f64,
    q500: f64,
    q950: f64,
    q975: f64,
};

/// Exact discrete enumeration of ALL `G^G` with-replacement group-cluster bootstrap resamples
/// for tiny group counts (`1 <= G <= 5`). Used to unit-verify Monte Carlo cluster bootstrap
/// convergence, moments, and quantiles without approximation.
pub fn exactEnumerateClusterBootstrap(
    allocator: std.mem.Allocator,
    groups: []const WeightedGroupSample,
) StatsError!ExactBootstrapDistribution {
    const g = groups.len;
    if (g == 0) return error.EmptyObservations;
    if (g > MAX_EXACT_ENUMERATION_GROUPS) return error.EnumerationTooLarge;
    for (groups) |gr| {
        if (!std.math.isFinite(gr.delta_sum) or !std.math.isFinite(gr.weight)) return error.NonFiniteMetric;
        if (!(gr.weight > 0.0)) return error.ZeroTargetTokens;
    }

    var total: usize = 1;
    for (0..g) |_| total *= g;

    const vals = try allocator.alloc(f64, total);
    defer allocator.free(vals);

    for (0..total) |code| {
        var rem = code;
        var num: f64 = 0.0;
        var den: f64 = 0.0;
        for (0..g) |_| {
            const idx = rem % g;
            rem /= g;
            num += groups[idx].delta_sum;
            den += groups[idx].weight;
        }
        vals[code] = num / den;
    }

    var sum: f64 = 0.0;
    for (vals) |v| sum += v;
    const mean = sum / @as(f64, @floatFromInt(total));
    var var_sum: f64 = 0.0;
    for (vals) |v| {
        const d = v - mean;
        var_sum += d * d;
    }
    const variance = var_sum / @as(f64, @floatFromInt(total));

    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    return .{
        .n_groups = g,
        .total_resamples = total,
        .exact_mean = mean,
        .exact_variance = variance,
        .exact_std = @sqrt(@max(variance, 0.0)),
        .q025 = try quantileSorted(vals, 0.025),
        .q050 = try quantileSorted(vals, 0.05),
        .q500 = try quantileSorted(vals, 0.5),
        .q950 = try quantileSorted(vals, 0.95),
        .q975 = try quantileSorted(vals, 0.975),
    };
}

fn buildSummaryFromBoot(
    native_nll: f64,
    cand_nll: f64,
    d_bar: f64,
    boot_sorted: []const f64,
    n_groups: usize,
    n_windows: usize,
    total_tokens: usize,
    min_groups_warning: usize,
) StatsError!PairedNllSummary {
    const lo = try quantileSorted(boot_sorted, 0.025);
    const hi = try quantileSorted(boot_sorted, 0.975);
    const os_hi = try quantileSorted(boot_sorted, 0.95);
    return .{
        .native_nll = native_nll,
        .candidate_nll = cand_nll,
        .native_ppl = @exp(native_nll),
        .candidate_ppl = @exp(cand_nll),
        .d_bar_nats = d_bar,
        .rel_ppl_pct = relPplPctFromNats(d_bar),
        .ci95_lo_nats = lo,
        .ci95_hi_nats = hi,
        .ci95_lo_rel_ppl_pct = relPplPctFromNats(lo),
        .ci95_hi_rel_ppl_pct = relPplPctFromNats(hi),
        .one_sided_95_hi_nats = os_hi,
        .one_sided_95_hi_rel_ppl_pct = relPplPctFromNats(os_hi),
        .passes_non_inferiority_5pct = os_hi <= NON_INFERIORITY_5PCT_NATS,
        .passes_non_inferiority_1pct = os_hi <= NON_INFERIORITY_1PCT_NATS,
        .passes_two_sided_5pct = hi <= NON_INFERIORITY_5PCT_NATS,
        .passes_two_sided_1pct = hi <= NON_INFERIORITY_1PCT_NATS,
        .n_groups = n_groups,
        .n_windows = n_windows,
        .total_tokens = total_tokens,
        .underpowered = n_groups < min_groups_warning or n_groups <= 1,
    };
}

/// Evaluates token-weighted pooled micro NLL and equal-domain log-scale macro NLL
/// with group-level cluster bootstrap. Strictly rejects negative or non-finite NLLs,
/// empty group IDs, zero target tokens, and never averages raw PPLs.
pub fn evaluatePairedNll(
    allocator: std.mem.Allocator,
    observations: []const PairedWindowObservation,
    cfg: BootstrapConfig,
) StatsError!PairedNllGateReport {
    if (observations.len == 0) return error.EmptyObservations;
    if (cfg.replicates == 0) return error.InvalidReplicateCount;

    var group_map = std.StringHashMap(usize).init(allocator);
    defer group_map.deinit();
    var clusters: std.ArrayList(NllGroupCluster) = .empty;
    defer clusters.deinit(allocator);

    const win_deltas = try allocator.alloc(f64, observations.len);
    defer allocator.free(win_deltas);
    const win_cand_nlls = try allocator.alloc(f64, observations.len);
    defer allocator.free(win_cand_nlls);

    var worst_win_idx: usize = 0;
    var worst_win_delta: f64 = -std.math.inf(f64);
    var worst_win_cand: f64 = -std.math.inf(f64);
    var worst_win_nat: f64 = -std.math.inf(f64);

    var dom_worst_delta: [DomainKind.ALL.len]f64 = @splat(-std.math.inf(f64));
    var dom_worst_cand: [DomainKind.ALL.len]f64 = @splat(-std.math.inf(f64));
    var dom_worst_nat: [DomainKind.ALL.len]f64 = @splat(-std.math.inf(f64));

    for (observations, 0..) |obs, i| {
        if (obs.group_id.len == 0) return error.EmptyGroupId;
        if (obs.target_tokens == 0) return error.ZeroTargetTokens;
        if (!std.math.isFinite(obs.native_nll) or !std.math.isFinite(obs.candidate_nll)) {
            return error.NonFiniteMetric;
        }
        if (obs.native_nll < 0.0 or obs.candidate_nll < 0.0) {
            return error.NegativeNll;
        }
        const delta = obs.candidate_nll - obs.native_nll;
        const wt: f64 = @floatFromInt(obs.target_tokens);
        win_deltas[i] = delta;
        win_cand_nlls[i] = obs.candidate_nll;

        if (delta > worst_win_delta) {
            worst_win_delta = delta;
            worst_win_idx = i;
        }
        if (obs.candidate_nll > worst_win_cand) worst_win_cand = obs.candidate_nll;
        if (obs.native_nll > worst_win_nat) worst_win_nat = obs.native_nll;

        const di = obs.domain.idx();
        if (delta > dom_worst_delta[di]) dom_worst_delta[di] = delta;
        if (obs.candidate_nll > dom_worst_cand[di]) dom_worst_cand[di] = obs.candidate_nll;
        if (obs.native_nll > dom_worst_nat[di]) dom_worst_nat[di] = obs.native_nll;

        if (group_map.get(obs.group_id)) |cidx| {
            const c = &clusters.items[cidx];
            if (c.domain != obs.domain) return error.GroupDomainConflict;
            c.native_nll_sum += obs.native_nll * wt;
            c.cand_nll_sum += obs.candidate_nll * wt;
            c.delta_nll_sum += delta * wt;
            c.total_tokens += obs.target_tokens;
            c.window_count += 1;
        } else {
            const cidx = clusters.items.len;
            try clusters.append(allocator, .{
                .group_id = obs.group_id,
                .domain = obs.domain,
                .native_nll_sum = obs.native_nll * wt,
                .cand_nll_sum = obs.candidate_nll * wt,
                .delta_nll_sum = delta * wt,
                .total_tokens = obs.target_tokens,
                .window_count = 1,
            });
            try group_map.put(obs.group_id, cidx);
        }
    }

    std.mem.sort(NllGroupCluster, clusters.items, {}, struct {
        fn lt(_: void, a: NllGroupCluster, b: NllGroupCluster) bool {
            if (a.domain.idx() != b.domain.idx()) return a.domain.idx() < b.domain.idx();
            return std.mem.lessThan(u8, a.group_id, b.group_id);
        }
    }.lt);

    var dom_start: [DomainKind.ALL.len]usize = @splat(0);
    var dom_len: [DomainKind.ALL.len]usize = @splat(0);
    var dom_nat_sum: [DomainKind.ALL.len]f64 = @splat(0.0);
    var dom_cand_sum: [DomainKind.ALL.len]f64 = @splat(0.0);
    var dom_delta_sum: [DomainKind.ALL.len]f64 = @splat(0.0);
    var dom_tok_sum: [DomainKind.ALL.len]usize = @splat(0);
    var dom_win_sum: [DomainKind.ALL.len]usize = @splat(0);

    var tot_nat_sum: f64 = 0.0;
    var tot_cand_sum: f64 = 0.0;
    var tot_delta_sum: f64 = 0.0;
    var tot_tokens: usize = 0;

    for (clusters.items, 0..) |c, ci| {
        const di = c.domain.idx();
        if (dom_len[di] == 0) dom_start[di] = ci;
        dom_len[di] += 1;
        dom_nat_sum[di] += c.native_nll_sum;
        dom_cand_sum[di] += c.cand_nll_sum;
        dom_delta_sum[di] += c.delta_nll_sum;
        dom_tok_sum[di] += c.total_tokens;
        dom_win_sum[di] += c.window_count;

        tot_nat_sum += c.native_nll_sum;
        tot_cand_sum += c.cand_nll_sum;
        tot_delta_sum += c.delta_nll_sum;
        tot_tokens += c.total_tokens;
    }

    var present_domains: usize = 0;
    var macro_nat_sum: f64 = 0.0;
    var macro_cand_sum: f64 = 0.0;
    var macro_delta_sum: f64 = 0.0;
    for (DomainKind.ALL) |dom| {
        const di = dom.idx();
        if (dom_len[di] == 0) continue;
        present_domains += 1;
        const dt: f64 = @floatFromInt(dom_tok_sum[di]);
        macro_nat_sum += dom_nat_sum[di] / dt;
        macro_cand_sum += dom_cand_sum[di] / dt;
        macro_delta_sum += dom_delta_sum[di] / dt;
    }

    const micro_nat = tot_nat_sum / @as(f64, @floatFromInt(tot_tokens));
    const micro_cand = tot_cand_sum / @as(f64, @floatFromInt(tot_tokens));
    const micro_d_bar = tot_delta_sum / @as(f64, @floatFromInt(tot_tokens));

    const pd_f: f64 = @floatFromInt(present_domains);
    const macro_nat = macro_nat_sum / pd_f;
    const macro_cand = macro_cand_sum / pd_f;
    const macro_d_bar = macro_delta_sum / pd_f;

    const reps = cfg.replicates;
    const boot_micro = try allocator.alloc(f64, reps);
    defer allocator.free(boot_micro);
    const boot_macro = try allocator.alloc(f64, reps);
    defer allocator.free(boot_macro);

    var boot_dom: [DomainKind.ALL.len]?[]f64 = @splat(null);
    defer {
        for (&boot_dom) |*bd| {
            if (bd.*) |buf| allocator.free(buf);
        }
    }
    for (DomainKind.ALL) |dom| {
        const di = dom.idx();
        if (dom_len[di] > 0) {
            boot_dom[di] = try allocator.alloc(f64, reps);
        }
    }

    var rng_strat = splitMix64(cfg.seed ^ 0x61a7_5a71_0001);
    for (0..reps) |r| {
        var macro_acc: f64 = 0.0;
        var micro_strat_num: f64 = 0.0;
        var micro_strat_den: usize = 0;

        for (DomainKind.ALL) |dom| {
            const di = dom.idx();
            const g_cnt = dom_len[di];
            if (g_cnt == 0) continue;
            const g_slice = clusters.items[dom_start[di] .. dom_start[di] + g_cnt];
            var d_num: f64 = 0.0;
            var d_den: usize = 0;
            for (0..g_cnt) |_| {
                const picked = g_slice[nextUniformIndex(&rng_strat, g_cnt)];
                d_num += picked.delta_nll_sum;
                d_den += picked.total_tokens;
            }
            const d_val = d_num / @as(f64, @floatFromInt(d_den));
            boot_dom[di].?[r] = d_val;
            macro_acc += d_val;
            micro_strat_num += d_num;
            micro_strat_den += d_den;
        }
        boot_macro[r] = macro_acc / pd_f;
        if (cfg.domain_stratified_micro) {
            boot_micro[r] = micro_strat_num / @as(f64, @floatFromInt(micro_strat_den));
        }
    }

    if (!cfg.domain_stratified_micro) {
        var rng_micro = splitMix64(cfg.seed ^ 0x61a7_5a71_0002);
        const total_g = clusters.items.len;
        for (0..reps) |r| {
            var num: f64 = 0.0;
            var den: usize = 0;
            for (0..total_g) |_| {
                const picked = clusters.items[nextUniformIndex(&rng_micro, total_g)];
                num += picked.delta_nll_sum;
                den += picked.total_tokens;
            }
            boot_micro[r] = num / @as(f64, @floatFromInt(den));
        }
    }

    std.mem.sort(f64, boot_micro, {}, std.sort.asc(f64));
    std.mem.sort(f64, boot_macro, {}, std.sort.asc(f64));

    const micro_summary = try buildSummaryFromBoot(
        micro_nat,
        micro_cand,
        micro_d_bar,
        boot_micro,
        clusters.items.len,
        observations.len,
        tot_tokens,
        cfg.min_groups_warning,
    );
    const macro_summary = try buildSummaryFromBoot(
        macro_nat,
        macro_cand,
        macro_d_bar,
        boot_macro,
        clusters.items.len,
        observations.len,
        tot_tokens,
        cfg.min_groups_warning,
    );

    var per_domain: [DomainKind.ALL.len]?DomainNllReport = @splat(null);
    var worst_domain: DomainKind = observations[0].domain;
    var worst_dom_delta: f64 = -std.math.inf(f64);
    var worst_dom_os_hi: f64 = -std.math.inf(f64);
    var underpowered_any_dom = false;

    for (DomainKind.ALL) |dom| {
        const di = dom.idx();
        if (dom_len[di] == 0) continue;
        const bd = boot_dom[di].?;
        std.mem.sort(f64, bd, {}, std.sort.asc(f64));
        const dt: f64 = @floatFromInt(dom_tok_sum[di]);
        const d_nat = dom_nat_sum[di] / dt;
        const d_cand = dom_cand_sum[di] / dt;
        const d_delta = dom_delta_sum[di] / dt;
        const d_sum = try buildSummaryFromBoot(
            d_nat,
            d_cand,
            d_delta,
            bd,
            dom_len[di],
            dom_win_sum[di],
            dom_tok_sum[di],
            cfg.min_groups_per_domain_warning,
        );
        if (d_sum.underpowered) underpowered_any_dom = true;
        if (d_delta > worst_dom_delta) {
            worst_dom_delta = d_delta;
            worst_domain = dom;
            worst_dom_os_hi = d_sum.one_sided_95_hi_nats;
        }
        per_domain[di] = .{
            .domain = dom,
            .summary = d_sum,
            .worst_window_delta_nats = dom_worst_delta[di],
            .worst_window_delta_rel_ppl_pct = relPplPctFromNats(dom_worst_delta[di]),
            .worst_window_cand_nll = dom_worst_cand[di],
            .worst_window_native_nll = dom_worst_nat[di],
        };
    }

    std.mem.sort(f64, win_deltas, {}, std.sort.asc(f64));
    std.mem.sort(f64, win_cand_nlls, {}, std.sort.asc(f64));

    return .{
        .micro = micro_summary,
        .macro = macro_summary,
        .present_domains = present_domains,
        .per_domain = per_domain,
        .worst_domain = worst_domain,
        .worst_domain_delta_nats = worst_dom_delta,
        .worst_domain_rel_ppl_pct = relPplPctFromNats(worst_dom_delta),
        .worst_domain_one_sided_95_hi_nats = worst_dom_os_hi,
        .worst_window_index = worst_win_idx,
        .worst_window_delta_nats = worst_win_delta,
        .worst_window_delta_rel_ppl_pct = relPplPctFromNats(worst_win_delta),
        .worst_window_cand_nll = worst_win_cand,
        .worst_window_native_nll = worst_win_nat,
        .p95_window_delta_nats = try quantileSorted(win_deltas, 0.95),
        .p95_window_cand_nll = try quantileSorted(win_cand_nlls, 0.95),
        .replicates = reps,
        .seed = cfg.seed,
        .underpowered_overall = micro_summary.underpowered,
        .underpowered_any_domain = underpowered_any_dom,
    };
}

// ============================================================================
// 2. Exact Clopper-Pearson, Wilson, Exact McNemar, Newcombe Paired Diff
// ============================================================================

pub const WilsonCi = phase5_stats.WilsonCi;

pub fn wilson95Ci(successes: usize, trials: usize) StatsError!WilsonCi {
    if (trials == 0 or successes > trials) return error.InvalidTrialCounts;
    const n: f64 = @floatFromInt(trials);
    const p: f64 = @as(f64, @floatFromInt(successes)) / n;
    const z = WILSON_Z_95;
    const z2 = z * z;
    const denom = 1.0 + z2 / n;
    const center = (p + z2 / (2.0 * n)) / denom;
    const half = (z / denom) * @sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n);
    return .{
        .successes = successes,
        .trials = trials,
        .rate = p,
        .ci95_lo = if (successes == 0) 0.0 else @max(0.0, center - half),
        .ci95_hi = if (successes == trials) 1.0 else @min(1.0, center + half),
    };
}

pub const ClopperPearsonCi = struct {
    successes: usize,
    trials: usize,
    alpha: f64,
    rate: f64,
    ci_lo: f64,
    ci_hi: f64,
    /// Exact one-sided `(1 - alpha)` lower bound `P(Bin(n, p_lo) >= k) = alpha`.
    one_sided_lo: f64,
    /// Exact one-sided `(1 - alpha)` upper bound `P(Bin(n, p_hi) <= k) = alpha`.
    one_sided_hi: f64,
};

/// Exact Clopper-Pearson binomial confidence interval (guaranteed >= 1 - alpha coverage
/// at every boundary including `0/N` and `N/N`).
pub fn clopperPearsonCi(successes: usize, trials: usize, alpha: f64) StatsError!ClopperPearsonCi {
    if (trials == 0 or successes > trials) return error.InvalidTrialCounts;
    if (!std.math.isFinite(alpha) or alpha <= 0.0 or alpha >= 1.0) return error.InvalidAlpha;

    const kf: f64 = @floatFromInt(successes);
    const nf: f64 = @floatFromInt(trials);
    const half_a = 0.5 * alpha;

    const ci_lo: f64 = if (successes == 0)
        0.0
    else if (successes == trials)
        std.math.pow(f64, half_a, 1.0 / nf)
    else
        inverseRegularizedIncompleteBeta(kf, nf - kf + 1.0, half_a);

    const ci_hi: f64 = if (successes == trials)
        1.0
    else if (successes == 0)
        1.0 - std.math.pow(f64, half_a, 1.0 / nf)
    else
        inverseRegularizedIncompleteBeta(kf + 1.0, nf - kf, 1.0 - half_a);

    const one_lo: f64 = if (successes == 0)
        0.0
    else if (successes == trials)
        std.math.pow(f64, alpha, 1.0 / nf)
    else
        inverseRegularizedIncompleteBeta(kf, nf - kf + 1.0, alpha);

    const one_hi: f64 = if (successes == trials)
        1.0
    else if (successes == 0)
        1.0 - std.math.pow(f64, alpha, 1.0 / nf)
    else
        inverseRegularizedIncompleteBeta(kf + 1.0, nf - kf, 1.0 - alpha);

    return .{
        .successes = successes,
        .trials = trials,
        .alpha = alpha,
        .rate = kf / nf,
        .ci_lo = ci_lo,
        .ci_hi = ci_hi,
        .one_sided_lo = one_lo,
        .one_sided_hi = one_hi,
    };
}

pub fn clopperPearson95Ci(successes: usize, trials: usize) StatsError!ClopperPearsonCi {
    return clopperPearsonCi(successes, trials, 0.05);
}

pub const ExactMcNemarResult = struct {
    n_cand_only: usize,
    n_native_only: usize,
    n_discordant: usize,
    /// Exact two-sided McNemar binomial p-value under `H_0: P(C-only) == P(N-only)`.
    p_value_two_sided: f64,
    /// Exact one-sided p-value testing `H_1: candidate > native` (`P(Bin(m, 0.5) >= n_cand_only)`).
    p_value_cand_better: f64,
    /// Exact one-sided p-value testing `H_1: native > candidate` (`P(Bin(m, 0.5) >= n_native_only)`).
    p_value_native_better: f64,
};

fn binomialHalfTailGe(m: usize, k: usize) f64 {
    if (k == 0) return 1.0;
    if (k > m) return 0.0;
    const log_half_m = -@as(f64, @floatFromInt(m)) * @log(@as(f64, 2.0));
    var sum: f64 = 0.0;
    for (k..m + 1) |i| {
        sum += @exp(logBinomChoose(m, i) + log_half_m);
    }
    return std.math.clamp(sum, 0.0, 1.0);
}

/// Exact McNemar test on paired discordant counts `(n_cand_only, n_native_only)`.
pub fn exactMcNemarTest(n_cand_only: usize, n_native_only: usize) ExactMcNemarResult {
    const m = n_cand_only + n_native_only;
    if (m == 0) {
        return .{
            .n_cand_only = 0,
            .n_native_only = 0,
            .n_discordant = 0,
            .p_value_two_sided = 1.0,
            .p_value_cand_better = 1.0,
            .p_value_native_better = 1.0,
        };
    }
    const max_bc = @max(n_cand_only, n_native_only);
    const p_tail = binomialHalfTailGe(m, max_bc);
    const p_two = @min(1.0, 2.0 * p_tail);
    return .{
        .n_cand_only = n_cand_only,
        .n_native_only = n_native_only,
        .n_discordant = m,
        .p_value_two_sided = p_two,
        .p_value_cand_better = binomialHalfTailGe(m, n_cand_only),
        .p_value_native_better = binomialHalfTailGe(m, n_native_only),
    };
}

pub const NewcombePairedDiffCi = struct {
    diff_pp: f64,
    ci95_lo_pp: f64,
    ci95_hi_pp: f64,
    one_sided_95_lo_pp: f64,
    phi_hat: f64,
};

fn newcombeDiffAtZ(
    n_both_pass: usize,
    n_cand_only: usize,
    n_native_only: usize,
    n_both_fail: usize,
    z: f64,
) StatsError!struct { lo: f64, hi: f64, diff: f64, phi: f64 } {
    const n_tot = n_both_pass + n_cand_only + n_native_only + n_both_fail;
    if (n_tot == 0) return error.InvalidTrialCounts;
    const nf: f64 = @floatFromInt(n_tot);
    const a: f64 = @floatFromInt(n_both_pass);
    const b: f64 = @floatFromInt(n_cand_only);
    const c: f64 = @floatFromInt(n_native_only);
    const d: f64 = @floatFromInt(n_both_fail);

    const e = a + b; // cand passed
    const f = c + d; // cand failed
    const g = a + c; // native passed
    const h = b + d; // native failed

    const p1 = e / nf;
    const p2 = g / nf;
    const z2 = z * z;
    const denom = 1.0 + z2 / nf;

    const c1 = (p1 + z2 / (2.0 * nf)) / denom;
    const h1 = (z / denom) * @sqrt((p1 * (1.0 - p1) + z2 / (4.0 * nf)) / nf);
    const l1 = if (n_both_pass + n_cand_only == 0) 0.0 else @max(0.0, c1 - h1);
    const up1 = if (n_both_pass + n_cand_only == n_tot) 1.0 else @min(1.0, c1 + h1);

    const c2 = (p2 + z2 / (2.0 * nf)) / denom;
    const h2 = (z / denom) * @sqrt((p2 * (1.0 - p2) + z2 / (4.0 * nf)) / nf);
    const l2 = if (n_both_pass + n_native_only == 0) 0.0 else @max(0.0, c2 - h2);
    const up2 = if (n_both_pass + n_native_only == n_tot) 1.0 else @min(1.0, c2 + h2);

    // Newcombe (1998) Method 10 correlation estimate with continuity correction.
    const marg_prod = e * f * g * h;
    var phi: f64 = 0.0;
    if (marg_prod > 0.0) {
        const raw = a * d - b * c;
        const adj: f64 = if (raw > 0.0)
            @max(raw - 0.5 * nf, 0.0)
        else if (raw < 0.0)
            @min(raw + 0.5 * nf, 0.0)
        else
            0.0;
        phi = std.math.clamp(adj / @sqrt(marg_prod), -1.0, 1.0);
    }

    const d_lo_sq = @max(0.0, (p1 - l1) * (p1 - l1) - 2.0 * phi * (p1 - l1) * (up2 - p2) + (up2 - p2) * (up2 - p2));
    const d_hi_sq = @max(0.0, (up1 - p1) * (up1 - p1) - 2.0 * phi * (up1 - p1) * (p2 - l2) + (p2 - l2) * (p2 - l2));
    const diff = p1 - p2;
    return .{
        .lo = @max(-1.0, diff - @sqrt(d_lo_sq)),
        .hi = @min(1.0, diff + @sqrt(d_hi_sq)),
        .diff = diff,
        .phi = phi,
    };
}

/// Newcombe Method 10 score CI for paired binary difference `100 * (p_cand - p_native)` (pp).
/// Remains valid and non-degenerate even when discordant counts are 0 (`0/N` or `N/N`).
pub fn newcombePairedDiff95Ci(
    n_both_pass: usize,
    n_cand_only: usize,
    n_native_only: usize,
    n_both_fail: usize,
) StatsError!NewcombePairedDiffCi {
    const r95 = try newcombeDiffAtZ(n_both_pass, n_cand_only, n_native_only, n_both_fail, WILSON_Z_95);
    const r90 = try newcombeDiffAtZ(n_both_pass, n_cand_only, n_native_only, n_both_fail, WILSON_Z_90);
    return .{
        .diff_pp = 100.0 * r95.diff,
        .ci95_lo_pp = 100.0 * r95.lo,
        .ci95_hi_pp = 100.0 * r95.hi,
        .one_sided_95_lo_pp = 100.0 * r90.lo,
        .phi_hat = r95.phi,
    };
}

pub const BinaryTrial = phase5_stats.BinaryTrial;
pub const PairedBinaryTrial = phase5_stats.PairedBinaryTrial;
pub const RetrievalTrial = phase5_stats.RetrievalTrial;
pub const RetrievalTrialScore = phase5_stats.RetrievalTrialScore;

pub const ClusteredBinaryReport = struct {
    successes: usize,
    trials: usize,
    n_groups: usize,
    rate: f64,
    ci95_lo: f64,
    ci95_hi: f64,
    one_sided_95_lo: f64,
    wilson_95: WilsonCi,
    clopper_pearson_95: ClopperPearsonCi,
    underpowered: bool,
};

const BinaryGroupCluster = struct {
    group_id: []const u8,
    passed: usize,
    total: usize,
};

pub fn evaluateClusteredBinaryRate(
    allocator: std.mem.Allocator,
    trials: []const BinaryTrial,
    cfg: BootstrapConfig,
) StatsError!ClusteredBinaryReport {
    if (trials.len == 0) return error.EmptyObservations;
    if (cfg.replicates == 0) return error.InvalidReplicateCount;

    var gmap = std.StringHashMap(usize).init(allocator);
    defer gmap.deinit();
    var clusters: std.ArrayList(BinaryGroupCluster) = .empty;
    defer clusters.deinit(allocator);

    var tot_pass: usize = 0;
    for (trials) |t| {
        if (t.group_id.len == 0) return error.EmptyGroupId;
        const p: usize = if (t.passed) 1 else 0;
        tot_pass += p;
        if (gmap.get(t.group_id)) |idx| {
            clusters.items[idx].passed += p;
            clusters.items[idx].total += 1;
        } else {
            const idx = clusters.items.len;
            try clusters.append(allocator, .{ .group_id = t.group_id, .passed = p, .total = 1 });
            try gmap.put(t.group_id, idx);
        }
    }

    std.mem.sort(BinaryGroupCluster, clusters.items, {}, struct {
        fn lt(_: void, a: BinaryGroupCluster, b: BinaryGroupCluster) bool {
            return std.mem.lessThan(u8, a.group_id, b.group_id);
        }
    }.lt);

    const boot = try allocator.alloc(f64, cfg.replicates);
    defer allocator.free(boot);
    var rng = splitMix64(cfg.seed ^ 0x6b1a_0001);
    const ng = clusters.items.len;
    for (0..cfg.replicates) |r| {
        var sp: usize = 0;
        var st: usize = 0;
        for (0..ng) |_| {
            const c = clusters.items[nextUniformIndex(&rng, ng)];
            sp += c.passed;
            st += c.total;
        }
        boot[r] = @as(f64, @floatFromInt(sp)) / @as(f64, @floatFromInt(st));
    }
    std.mem.sort(f64, boot, {}, std.sort.asc(f64));

    return .{
        .successes = tot_pass,
        .trials = trials.len,
        .n_groups = ng,
        .rate = @as(f64, @floatFromInt(tot_pass)) / @as(f64, @floatFromInt(trials.len)),
        .ci95_lo = try quantileSorted(boot, 0.025),
        .ci95_hi = try quantileSorted(boot, 0.975),
        .one_sided_95_lo = try quantileSorted(boot, 0.05),
        .wilson_95 = try wilson95Ci(tot_pass, trials.len),
        .clopper_pearson_95 = try clopperPearson95Ci(tot_pass, trials.len),
        .underpowered = ng < cfg.min_groups_warning or ng <= 1,
    };
}

pub const PairedBinaryAccuracyReport = struct {
    trials: usize,
    n_groups: usize,
    native_passed: usize,
    candidate_passed: usize,
    n_both_pass: usize,
    n_both_fail: usize,
    n_cand_only: usize,
    n_native_only: usize,
    native_rate: f64,
    candidate_rate: f64,
    diff_pp: f64,
    ci95_lo_pp: f64,
    ci95_hi_pp: f64,
    one_sided_95_lo_pp: f64,
    native_wilson_95: WilsonCi,
    candidate_wilson_95: WilsonCi,
    native_clopper_pearson_95: ClopperPearsonCi,
    candidate_clopper_pearson_95: ClopperPearsonCi,
    mcnemar: ExactMcNemarResult,
    newcombe_diff_95_pp: NewcombePairedDiffCi,
    underpowered: bool,
};

const PairedBinaryCluster = struct {
    group_id: []const u8,
    native_passed: usize,
    cand_passed: usize,
    total: usize,
};

pub fn evaluatePairedBinaryAccuracy(
    allocator: std.mem.Allocator,
    trials: []const PairedBinaryTrial,
    cfg: BootstrapConfig,
) StatsError!PairedBinaryAccuracyReport {
    if (trials.len == 0) return error.EmptyObservations;
    if (cfg.replicates == 0) return error.InvalidReplicateCount;

    var gmap = std.StringHashMap(usize).init(allocator);
    defer gmap.deinit();
    var clusters: std.ArrayList(PairedBinaryCluster) = .empty;
    defer clusters.deinit(allocator);

    var n_nat: usize = 0;
    var n_cand: usize = 0;
    var n_both_pass: usize = 0;
    var n_both_fail: usize = 0;
    var n_cand_only: usize = 0;
    var n_nat_only: usize = 0;

    for (trials) |t| {
        if (t.group_id.len == 0) return error.EmptyGroupId;
        const np: usize = if (t.native_passed) 1 else 0;
        const cp: usize = if (t.candidate_passed) 1 else 0;
        n_nat += np;
        n_cand += cp;
        if (t.native_passed and t.candidate_passed) {
            n_both_pass += 1;
        } else if (!t.native_passed and !t.candidate_passed) {
            n_both_fail += 1;
        } else if (t.candidate_passed and !t.native_passed) {
            n_cand_only += 1;
        } else {
            n_nat_only += 1;
        }

        if (gmap.get(t.group_id)) |idx| {
            clusters.items[idx].native_passed += np;
            clusters.items[idx].cand_passed += cp;
            clusters.items[idx].total += 1;
        } else {
            const idx = clusters.items.len;
            try clusters.append(allocator, .{
                .group_id = t.group_id,
                .native_passed = np,
                .cand_passed = cp,
                .total = 1,
            });
            try gmap.put(t.group_id, idx);
        }
    }

    std.mem.sort(PairedBinaryCluster, clusters.items, {}, struct {
        fn lt(_: void, a: PairedBinaryCluster, b: PairedBinaryCluster) bool {
            return std.mem.lessThan(u8, a.group_id, b.group_id);
        }
    }.lt);

    const boot = try allocator.alloc(f64, cfg.replicates);
    defer allocator.free(boot);
    var rng = splitMix64(cfg.seed ^ 0x6b1a_0002);
    const ng = clusters.items.len;
    for (0..cfg.replicates) |r| {
        var sn: usize = 0;
        var sc: usize = 0;
        var st: usize = 0;
        for (0..ng) |_| {
            const c = clusters.items[nextUniformIndex(&rng, ng)];
            sn += c.native_passed;
            sc += c.cand_passed;
            st += c.total;
        }
        const diff = @as(f64, @floatFromInt(sc)) - @as(f64, @floatFromInt(sn));
        boot[r] = 100.0 * diff / @as(f64, @floatFromInt(st));
    }
    std.mem.sort(f64, boot, {}, std.sort.asc(f64));

    const nf: f64 = @floatFromInt(trials.len);
    const nat_rate = @as(f64, @floatFromInt(n_nat)) / nf;
    const cand_rate = @as(f64, @floatFromInt(n_cand)) / nf;
    const diff_pp = 100.0 * (@as(f64, @floatFromInt(n_cand)) - @as(f64, @floatFromInt(n_nat))) / nf;

    return .{
        .trials = trials.len,
        .n_groups = ng,
        .native_passed = n_nat,
        .candidate_passed = n_cand,
        .n_both_pass = n_both_pass,
        .n_both_fail = n_both_fail,
        .n_cand_only = n_cand_only,
        .n_native_only = n_nat_only,
        .native_rate = nat_rate,
        .candidate_rate = cand_rate,
        .diff_pp = diff_pp,
        .ci95_lo_pp = try quantileSorted(boot, 0.025),
        .ci95_hi_pp = try quantileSorted(boot, 0.975),
        .one_sided_95_lo_pp = try quantileSorted(boot, 0.05),
        .native_wilson_95 = try wilson95Ci(n_nat, trials.len),
        .candidate_wilson_95 = try wilson95Ci(n_cand, trials.len),
        .native_clopper_pearson_95 = try clopperPearson95Ci(n_nat, trials.len),
        .candidate_clopper_pearson_95 = try clopperPearson95Ci(n_cand, trials.len),
        .mcnemar = exactMcNemarTest(n_cand_only, n_nat_only),
        .newcombe_diff_95_pp = try newcombePairedDiff95Ci(n_both_pass, n_cand_only, n_nat_only, n_both_fail),
        .underpowered = ng < cfg.min_groups_warning or ng <= 1,
    };
}

pub const RetrievalRecallReport = struct {
    n_trials: usize,
    n_groups: usize,
    total_required_unique_blocks: usize,
    total_hit_blocks: usize,
    mean_rec_blk_at_k: f64,
    rec_blk_ci95_lo: f64,
    rec_blk_ci95_hi: f64,
    rec_blk_one_sided_95_lo: f64,
    all_required_exact_count: usize,
    all_required_exact_rate: f64,
    all_required_ci95_lo: f64,
    all_required_ci95_hi: f64,
    all_required_one_sided_95_lo: f64,
    all_required_wilson_95: WilsonCi,
    all_required_clopper_pearson_95: ClopperPearsonCi,
    underpowered: bool,
};

pub fn scoreRetrievalTrial(
    allocator: std.mem.Allocator,
    required_blocks: []const u32,
    selected_blocks: []const u32,
) StatsError!RetrievalTrialScore {
    return phase5_stats.scoreRetrievalTrial(allocator, required_blocks, selected_blocks);
}

const RetrievalGroupCluster = struct {
    group_id: []const u8,
    rec_sum: f64,
    exact_sum: usize,
    trial_count: usize,
};

pub fn evaluateRetrievalRecall(
    allocator: std.mem.Allocator,
    trials: []const RetrievalTrial,
    cfg: BootstrapConfig,
) StatsError!RetrievalRecallReport {
    if (trials.len == 0) return error.EmptyObservations;
    if (cfg.replicates == 0) return error.InvalidReplicateCount;

    var gmap = std.StringHashMap(usize).init(allocator);
    defer gmap.deinit();
    var clusters: std.ArrayList(RetrievalGroupCluster) = .empty;
    defer clusters.deinit(allocator);

    var tot_req: usize = 0;
    var tot_hits: usize = 0;
    var tot_rec_sum: f64 = 0.0;
    var tot_exact: usize = 0;

    for (trials) |t| {
        if (t.group_id.len == 0) return error.EmptyGroupId;
        const sc = try scoreRetrievalTrial(allocator, t.required_blocks, t.selected_blocks);
        tot_req += sc.required_unique;
        tot_hits += sc.hits;
        tot_rec_sum += sc.rec_blk_at_k;
        const ex: usize = if (sc.all_required_exact) 1 else 0;
        tot_exact += ex;

        if (gmap.get(t.group_id)) |idx| {
            clusters.items[idx].rec_sum += sc.rec_blk_at_k;
            clusters.items[idx].exact_sum += ex;
            clusters.items[idx].trial_count += 1;
        } else {
            const idx = clusters.items.len;
            try clusters.append(allocator, .{
                .group_id = t.group_id,
                .rec_sum = sc.rec_blk_at_k,
                .exact_sum = ex,
                .trial_count = 1,
            });
            try gmap.put(t.group_id, idx);
        }
    }

    std.mem.sort(RetrievalGroupCluster, clusters.items, {}, struct {
        fn lt(_: void, a: RetrievalGroupCluster, b: RetrievalGroupCluster) bool {
            return std.mem.lessThan(u8, a.group_id, b.group_id);
        }
    }.lt);

    const boot_rec = try allocator.alloc(f64, cfg.replicates);
    defer allocator.free(boot_rec);
    const boot_exact = try allocator.alloc(f64, cfg.replicates);
    defer allocator.free(boot_exact);

    var rng = splitMix64(cfg.seed ^ 0x7e7a_0003);
    const ng = clusters.items.len;
    for (0..cfg.replicates) |r| {
        var r_sum: f64 = 0.0;
        var e_sum: usize = 0;
        var n_tr: usize = 0;
        for (0..ng) |_| {
            const c = clusters.items[nextUniformIndex(&rng, ng)];
            r_sum += c.rec_sum;
            e_sum += c.exact_sum;
            n_tr += c.trial_count;
        }
        const nt_f: f64 = @floatFromInt(n_tr);
        boot_rec[r] = r_sum / nt_f;
        boot_exact[r] = @as(f64, @floatFromInt(e_sum)) / nt_f;
    }
    std.mem.sort(f64, boot_rec, {}, std.sort.asc(f64));
    std.mem.sort(f64, boot_exact, {}, std.sort.asc(f64));

    const nf: f64 = @floatFromInt(trials.len);
    return .{
        .n_trials = trials.len,
        .n_groups = ng,
        .total_required_unique_blocks = tot_req,
        .total_hit_blocks = tot_hits,
        .mean_rec_blk_at_k = tot_rec_sum / nf,
        .rec_blk_ci95_lo = try quantileSorted(boot_rec, 0.025),
        .rec_blk_ci95_hi = try quantileSorted(boot_rec, 0.975),
        .rec_blk_one_sided_95_lo = try quantileSorted(boot_rec, 0.05),
        .all_required_exact_count = tot_exact,
        .all_required_exact_rate = @as(f64, @floatFromInt(tot_exact)) / nf,
        .all_required_ci95_lo = try quantileSorted(boot_exact, 0.025),
        .all_required_ci95_hi = try quantileSorted(boot_exact, 0.975),
        .all_required_one_sided_95_lo = try quantileSorted(boot_exact, 0.05),
        .all_required_wilson_95 = try wilson95Ci(tot_exact, trials.len),
        .all_required_clopper_pearson_95 = try clopperPearson95Ci(tot_exact, trials.len),
        .underpowered = ng < cfg.min_groups_warning or ng <= 1,
    };
}

// ============================================================================
// 3. Intersection-Union Gate (Confirmation Default: fail_on_underpowered = true)
// ============================================================================

pub const GateComponentKind = phase5_stats.GateComponentKind;
pub const GateComponent = phase5_stats.GateComponent;
pub const IntersectionUnionGateResult = phase5_stats.IntersectionUnionGateResult;

pub const IntersectionUnionOptions = struct {
    /// Default `true` for formal Phase VI confirmation gates (underpowered components fail closed).
    fail_on_underpowered: bool = true,
};

pub fn evaluateIntersectionUnionGate(
    components: []const GateComponent,
    opts: IntersectionUnionOptions,
) StatsError!IntersectionUnionGateResult {
    return phase5_stats.evaluateIntersectionUnionGate(components, .{
        .fail_on_underpowered = opts.fail_on_underpowered,
    });
}

// ============================================================================
// 4. Non-Overlapping UMA Memory Summary Validation & Pareto Frontier Re-Exports
// ============================================================================

/// Validates separated, non-summable UMA memory metrics so peak/steady/final watermarks
/// and tracked-buffer reconciliation invariants are enforced fail-closed.
pub const UmaMemorySummaryCheck = struct {
    os_peak_bytes: u64,
    os_prefill_bytes: u64,
    os_steady_bytes: u64,
    os_final_bytes: u64,
    metal_driver_peak_bytes: u64,
    metal_driver_steady_bytes: u64,
    metal_driver_final_bytes: u64,
    metal_tracked_peak_bytes: u64,
    unclassified_gpu_allocated_bytes: u64 = 0,
    unclassified_gpu_logical_bytes: u64 = 0,

    pub fn validate(self: UmaMemorySummaryCheck) StatsError!void {
        if (self.os_peak_bytes < self.os_prefill_bytes or
            self.os_peak_bytes < self.os_steady_bytes or
            self.os_peak_bytes < self.os_final_bytes)
        {
            return error.NonMonotonicMemoryWatermark;
        }
        if (self.metal_driver_peak_bytes < self.metal_driver_steady_bytes or
            self.metal_driver_peak_bytes < self.metal_driver_final_bytes)
        {
            return error.NonMonotonicMemoryWatermark;
        }
        if (self.unclassified_gpu_allocated_bytes != 0 or self.unclassified_gpu_logical_bytes != 0) {
            return error.UnclassifiedTrackedBytes;
        }
    }
};

pub const ParetoPoint = phase5_stats.ParetoPoint;
pub const ParetoTolerance = phase5_stats.ParetoTolerance;
pub const DominanceRelation = phase5_stats.DominanceRelation;
pub const DominanceComparison = phase5_stats.DominanceComparison;
pub const ParetoFrontierEntry = phase5_stats.ParetoFrontierEntry;
pub const ParetoFrontierResult = phase5_stats.ParetoFrontierResult;
pub const compareCandidateToReference = phase5_stats.compareCandidateToReference;
pub const buildParetoFrontier = phase5_stats.buildParetoFrontier;
