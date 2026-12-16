const std = @import("std");
const phase4_corpus = @import("phase4_corpus.zig");

pub const DomainKind = phase4_corpus.DomainKind;

pub const DEFAULT_BOOTSTRAP_REPLICATES: usize = 10_000;
pub const DEFAULT_BOOTSTRAP_SEED: u64 = 2026_1216_0902;
pub const DEFAULT_MIN_GROUPS_WARNING: usize = 8;
pub const DEFAULT_MIN_GROUPS_PER_DOMAIN_WARNING: usize = 4;

/// Exact log-scale non-inferiority margins (§9.2):
/// +5% relative PPL == log(1.05) nats/token
/// +1% relative PPL == log(1.01) nats/token
pub const NON_INFERIORITY_5PCT_NATS: f64 = @log(@as(f64, 1.05));
pub const NON_INFERIORITY_1PCT_NATS: f64 = @log(@as(f64, 1.01));

/// Exact two-sided 95% normal quantile Phi^{-1}(0.975) for Wilson score CI.
pub const WILSON_Z_95: f64 = 1.959963984540054;

pub const StatsError = error{
    EmptyObservations,
    EmptyGroupId,
    ZeroTargetTokens,
    NonFiniteMetric,
    InvalidReplicateCount,
    GroupDomainConflict,
    InvalidTrialCounts,
    EmptyRequiredBlocks,
    EmptyGateComponents,
    NoClaimedParetoAxes,
    NegativeTolerance,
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

/// Linear-interpolated quantile on a non-empty ascending-sorted `f64` slice.
pub fn quantileSorted(sorted: []const f64, q: f64) f64 {
    std.debug.assert(sorted.len > 0);
    if (sorted.len == 1) return sorted[0];
    const clamped = std.math.clamp(q, 0.0, 1.0);
    const pos = clamped * @as(f64, @floatFromInt(sorted.len - 1));
    const lo: usize = @intFromFloat(@floor(pos));
    const hi: usize = @min(sorted.len - 1, lo + 1);
    const frac = pos - @as(f64, @floatFromInt(lo));
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

// ============================================================================
// 1. Paired NLL Cluster Bootstrap & Non-Inferiority Gate (§9.2)
// ============================================================================

pub const PairedWindowObservation = struct {
    window_id: []const u8,
    /// Canonical independent cluster key (document_id / canonical_url / repo_name / conversation_tree_id).
    group_id: []const u8,
    domain: DomainKind,
    native_nll: f64,
    candidate_nll: f64,
    target_tokens: usize,
};

pub const BootstrapConfig = struct {
    replicates: usize = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: u64 = DEFAULT_BOOTSTRAP_SEED,
    /// When true, micro cluster bootstrap resamples groups within each present domain
    /// (preserving domain group counts while keeping all related windows within a group together).
    domain_stratified_micro: bool = false,
    min_groups_warning: usize = DEFAULT_MIN_GROUPS_WARNING,
    min_groups_per_domain_warning: usize = DEFAULT_MIN_GROUPS_PER_DOMAIN_WARNING,
};

pub const PairedNllSummary = struct {
    native_nll: f64,
    candidate_nll: f64,
    native_ppl: f64,
    candidate_ppl: f64,
    /// Exact paired NLL delta `candidate_nll - native_nll` (nats/token).
    d_bar_nats: f64,
    /// Exact relative PPL change `100 * (exp(d_bar_nats) - 1)`.
    rel_ppl_pct: f64,
    /// Two-sided 95% cluster-bootstrap CI [2.5%, 97.5%] in nats/token.
    ci95_lo_nats: f64,
    ci95_hi_nats: f64,
    /// Two-sided 95% cluster-bootstrap CI in relative PPL percentage.
    ci95_lo_rel_ppl_pct: f64,
    ci95_hi_rel_ppl_pct: f64,
    /// One-sided 95% upper confidence bound (95.0% quantile) in nats/token.
    one_sided_95_hi_nats: f64,
    one_sided_95_hi_rel_ppl_pct: f64,
    /// One-sided alpha=0.05 non-inferiority checks (`one_sided_95_hi_nats <= log(1 + margin)`).
    passes_non_inferiority_5pct: bool,
    passes_non_inferiority_1pct: bool,
    /// Stricter two-sided 95% upper-bound checks (`ci95_hi_nats <= log(1 + margin)`).
    passes_two_sided_5pct: bool,
    passes_two_sided_1pct: bool,
    n_groups: usize,
    n_windows: usize,
    total_tokens: usize,
    underpowered: bool,
};

pub const DomainNllReport = struct {
    domain: DomainKind,
    summary: PairedNllSummary,
    worst_window_delta_nats: f64,
    worst_window_delta_rel_ppl_pct: f64,
    worst_window_cand_nll: f64,
    worst_window_native_nll: f64,
};

pub const PairedNllGateReport = struct {
    /// Token-pooled micro paired NLL delta across all windows (cluster-bootstrapped over groups).
    micro: PairedNllSummary,
    /// Equal-domain-weight macro paired NLL delta (log-scale average across present domains;
    /// NEVER averages raw PPL; cluster-bootstrapped stratified by domain).
    macro: PairedNllSummary,
    present_domains: usize,
    per_domain: [DomainKind.ALL.len]?DomainNllReport,
    worst_domain: DomainKind,
    worst_domain_delta_nats: f64,
    worst_domain_rel_ppl_pct: f64,
    worst_domain_one_sided_95_hi_nats: f64,
    worst_window_index: usize,
    worst_window_delta_nats: f64,
    worst_window_delta_rel_ppl_pct: f64,
    worst_window_cand_nll: f64,
    worst_window_native_nll: f64,
    p95_window_delta_nats: f64,
    p95_window_cand_nll: f64,
    replicates: usize,
    seed: u64,
    underpowered_overall: bool,
    underpowered_any_domain: bool,
};

const NllGroupCluster = struct {
    group_id: []const u8,
    domain: DomainKind,
    native_nll_sum: f64,
    cand_nll_sum: f64,
    delta_nll_sum: f64,
    total_tokens: usize,
    window_count: usize,
};

fn buildSummaryFromBoot(
    native_nll: f64,
    cand_nll: f64,
    d_bar: f64,
    boot_sorted: []const f64,
    n_groups: usize,
    n_windows: usize,
    total_tokens: usize,
    min_groups_warning: usize,
) PairedNllSummary {
    const lo = quantileSorted(boot_sorted, 0.025);
    const hi = quantileSorted(boot_sorted, 0.975);
    const os_hi = quantileSorted(boot_sorted, 0.95);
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

/// Evaluates paired NLL delta with group-level cluster bootstrap (retaining all windows
/// belonging to each sampled independent document/repo/conversation group together).
/// Never bootstraps individual tokens as independent and never averages raw PPL.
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

    // Sort clusters canonically by (domain, group_id) so bootstrap draws are invariant to input order.
    std.mem.sort(NllGroupCluster, clusters.items, {}, struct {
        fn lt(_: void, a: NllGroupCluster, b: NllGroupCluster) bool {
            if (a.domain.idx() != b.domain.idx()) return a.domain.idx() < b.domain.idx();
            return std.mem.lessThan(u8, a.group_id, b.group_id);
        }
    }.lt);

    // Partition sorted cluster indices by domain (contiguous ranges after sort).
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

    // 1. Domain-stratified cluster bootstrap for macro + per-domain (and optionally micro).
    var rng_strat = splitMix64(cfg.seed ^ 0x51a7_5a71_0001);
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

    // 2. Unstratified global cluster bootstrap for micro when domain_stratified_micro == false.
    if (!cfg.domain_stratified_micro) {
        var rng_micro = splitMix64(cfg.seed ^ 0x51a7_5a71_0002);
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

    const micro_summary = buildSummaryFromBoot(
        micro_nat,
        micro_cand,
        micro_d_bar,
        boot_micro,
        clusters.items.len,
        observations.len,
        tot_tokens,
        cfg.min_groups_warning,
    );
    const macro_summary = buildSummaryFromBoot(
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
        const d_sum = buildSummaryFromBoot(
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
        .p95_window_delta_nats = quantileSorted(win_deltas, 0.95),
        .p95_window_cand_nll = quantileSorted(win_cand_nlls, 0.95),
        .replicates = reps,
        .seed = cfg.seed,
        .underpowered_overall = micro_summary.underpowered,
        .underpowered_any_domain = underpowered_any_dom,
    };
}

// ============================================================================
// 2. Binary Accuracy, Paired Discordant Difference & Retrieval Recall (§9.3)
// ============================================================================

pub const WilsonCi = struct {
    successes: usize,
    trials: usize,
    rate: f64,
    ci95_lo: f64,
    ci95_hi: f64,
};

/// Exact Wilson score 95% confidence interval for independent Bernoulli trials.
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

pub const BinaryTrial = struct {
    trial_id: []const u8,
    group_id: []const u8,
    passed: bool,
};

pub const ClusteredBinaryReport = struct {
    successes: usize,
    trials: usize,
    n_groups: usize,
    rate: f64,
    ci95_lo: f64,
    ci95_hi: f64,
    one_sided_95_lo: f64,
    wilson_95: WilsonCi,
    underpowered: bool,
};

const BinaryGroupCluster = struct {
    group_id: []const u8,
    passed: usize,
    total: usize,
};

/// Group-clustered bootstrap for correlated binary trials (preserving all trials within each group).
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
        .ci95_lo = quantileSorted(boot, 0.025),
        .ci95_hi = quantileSorted(boot, 0.975),
        .one_sided_95_lo = quantileSorted(boot, 0.05),
        .wilson_95 = try wilson95Ci(tot_pass, trials.len),
        .underpowered = ng < cfg.min_groups_warning or ng <= 1,
    };
}

pub const PairedBinaryTrial = struct {
    trial_id: []const u8,
    group_id: []const u8,
    native_passed: bool,
    candidate_passed: bool,
};

pub const PairedBinaryAccuracyReport = struct {
    trials: usize,
    n_groups: usize,
    native_passed: usize,
    candidate_passed: usize,
    n_both_pass: usize,
    n_both_fail: usize,
    /// Discordant improvements: Native failed, Candidate passed.
    n_cand_only: usize,
    /// Discordant regressions: Native passed, Candidate failed.
    n_native_only: usize,
    native_rate: f64,
    candidate_rate: f64,
    /// Paired accuracy difference `100 * (C - N)` in percentage points (pp).
    diff_pp: f64,
    /// Group-clustered bootstrap two-sided 95% CI for `C - N` in percentage points (pp).
    ci95_lo_pp: f64,
    ci95_hi_pp: f64,
    /// One-sided 95% lower confidence bound for `C - N` in percentage points (pp).
    one_sided_95_lo_pp: f64,
    native_wilson_95: WilsonCi,
    candidate_wilson_95: WilsonCi,
    underpowered: bool,
};

const PairedBinaryCluster = struct {
    group_id: []const u8,
    native_passed: usize,
    cand_passed: usize,
    total: usize,
};

/// Evaluates paired binary capability accuracy `C - N` (pp) with group-clustered bootstrap
/// over independent groups, preserving discordant trial pairing within each group.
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
        .ci95_lo_pp = quantileSorted(boot, 0.025),
        .ci95_hi_pp = quantileSorted(boot, 0.975),
        .one_sided_95_lo_pp = quantileSorted(boot, 0.05),
        .native_wilson_95 = try wilson95Ci(n_nat, trials.len),
        .candidate_wilson_95 = try wilson95Ci(n_cand, trials.len),
        .underpowered = ng < cfg.min_groups_warning or ng <= 1,
    };
}

pub const RetrievalTrial = struct {
    trial_id: []const u8,
    /// Independent cluster ID (set equal to `trial_id` for independent trials,
    /// or shared document/conversation ID when multiple queries share a context).
    group_id: []const u8,
    /// Non-empty set `R` of required historical block IDs (duplicates deduplicated).
    required_blocks: []const u32,
    /// Top-K selected block IDs `S` (duplicates deduplicated).
    selected_blocks: []const u32,
};

pub const RetrievalTrialScore = struct {
    required_unique: usize,
    hits: usize,
    rec_blk_at_k: f64,
    all_required_exact: bool,
};

pub const RetrievalRecallReport = struct {
    n_trials: usize,
    n_groups: usize,
    total_required_unique_blocks: usize,
    total_hit_blocks: usize,
    /// Trial-averaged `RecBlk@K = mean_i (|R_i ∩ S_i| / |R_i|)`.
    mean_rec_blk_at_k: f64,
    rec_blk_ci95_lo: f64,
    rec_blk_ci95_hi: f64,
    rec_blk_one_sided_95_lo: f64,
    /// Multi-block all-required exact hit rate `mean_i 1[R_i ⊆ S_i]`.
    all_required_exact_count: usize,
    all_required_exact_rate: f64,
    all_required_ci95_lo: f64,
    all_required_ci95_hi: f64,
    all_required_one_sided_95_lo: f64,
    all_required_wilson_95: WilsonCi,
    underpowered: bool,
};

/// Scores a single retrieval trial (`RecBlk@K` and `1[R ⊆ S]`), deduplicating `R` and `S`
/// so duplicate block IDs can never inflate recall above 1.0.
pub fn scoreRetrievalTrial(
    allocator: std.mem.Allocator,
    required_blocks: []const u32,
    selected_blocks: []const u32,
) StatsError!RetrievalTrialScore {
    if (required_blocks.len == 0) return error.EmptyRequiredBlocks;

    var req_set = std.AutoHashMap(u32, void).init(allocator);
    defer req_set.deinit();
    for (required_blocks) |b| try req_set.put(b, {});

    var sel_set = std.AutoHashMap(u32, void).init(allocator);
    defer sel_set.deinit();
    for (selected_blocks) |b| try sel_set.put(b, {});

    var hits: usize = 0;
    var it = req_set.keyIterator();
    while (it.next()) |rk| {
        if (sel_set.contains(rk.*)) hits += 1;
    }
    const req_u = req_set.count();
    return .{
        .required_unique = req_u,
        .hits = hits,
        .rec_blk_at_k = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(req_u)),
        .all_required_exact = (hits == req_u),
    };
}

const RetrievalGroupCluster = struct {
    group_id: []const u8,
    rec_sum: f64,
    exact_sum: usize,
    trial_count: usize,
};

/// Evaluates `RecBlk@K` and multi-block all-required exact rate `1[R ⊆ S]` using
/// trial/group-level cluster bootstrap — NEVER treating blocks within a trial as independent.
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
        .rec_blk_ci95_lo = quantileSorted(boot_rec, 0.025),
        .rec_blk_ci95_hi = quantileSorted(boot_rec, 0.975),
        .rec_blk_one_sided_95_lo = quantileSorted(boot_rec, 0.05),
        .all_required_exact_count = tot_exact,
        .all_required_exact_rate = @as(f64, @floatFromInt(tot_exact)) / nf,
        .all_required_ci95_lo = quantileSorted(boot_exact, 0.025),
        .all_required_ci95_hi = quantileSorted(boot_exact, 0.975),
        .all_required_one_sided_95_lo = quantileSorted(boot_exact, 0.05),
        .all_required_wilson_95 = try wilson95Ci(tot_exact, trials.len),
        .underpowered = ng < cfg.min_groups_warning or ng <= 1,
    };
}

// ============================================================================
// 3. Intersection-Union Multi-Claim Gate Evaluator (§9.3)
// ============================================================================

pub const GateComponentKind = enum {
    nll_non_inferiority,
    domain_nll_guard,
    tail_nll_guard,
    capability_accuracy,
    retrieval_recall,
    all_required_exact,
    memory_budget,
    latency_budget,
    custom,
};

pub const GateComponent = struct {
    name: []const u8,
    kind: GateComponentKind,
    passed: bool,
    observed_value: f64,
    threshold_value: f64,
    ci_bound: f64,
    underpowered: bool = false,
    required: bool = true,
};

pub const IntersectionUnionOptions = struct {
    /// When true, any required component marked `underpowered` fails the gate.
    fail_on_underpowered: bool = false,
};

pub const IntersectionUnionGateResult = struct {
    overall_passed: bool,
    required_total: usize,
    required_passed: usize,
    required_failed: usize,
    optional_total: usize,
    optional_failed: usize,
    underpowered_required_count: usize,
    first_failure_index: ?usize,
    first_failure_name: ?[]const u8,
};

/// Evaluates an intersection-union multi-claim gate: EVERY predeclared required
/// component must pass. No macro average can hide a single context, domain,
/// retrieval, memory, or capability failure.
pub fn evaluateIntersectionUnionGate(
    components: []const GateComponent,
    opts: IntersectionUnionOptions,
) StatsError!IntersectionUnionGateResult {
    if (components.len == 0) return error.EmptyGateComponents;

    var req_total: usize = 0;
    var req_pass: usize = 0;
    var req_fail: usize = 0;
    var opt_total: usize = 0;
    var opt_fail: usize = 0;
    var under_req: usize = 0;
    var first_fail_idx: ?usize = null;
    var first_fail_name: ?[]const u8 = null;

    for (components, 0..) |c, i| {
        if (!std.math.isFinite(c.observed_value) or !std.math.isFinite(c.threshold_value) or !std.math.isFinite(c.ci_bound)) {
            return error.NonFiniteMetric;
        }
        if (c.required) {
            req_total += 1;
            if (c.underpowered) under_req += 1;
            const comp_ok = c.passed and (!opts.fail_on_underpowered or !c.underpowered);
            if (comp_ok) {
                req_pass += 1;
            } else {
                req_fail += 1;
                if (first_fail_idx == null) {
                    first_fail_idx = i;
                    first_fail_name = c.name;
                }
            }
        } else {
            opt_total += 1;
            if (!c.passed) opt_fail += 1;
        }
    }

    if (req_total == 0) return error.EmptyGateComponents;

    return .{
        .overall_passed = (req_fail == 0),
        .required_total = req_total,
        .required_passed = req_pass,
        .required_failed = req_fail,
        .optional_total = opt_total,
        .optional_failed = opt_fail,
        .underpowered_required_count = under_req,
        .first_failure_index = first_fail_idx,
        .first_failure_name = first_fail_name,
    };
}

// ============================================================================
// 4. Nondominated Pareto Frontier & Explicit Dominance / Tradeoff Test (§9.4)
// ============================================================================

/// Four minimize-is-better operating point axes (§9.4):
///   `(prefill_s, decode_s_per_tok, peak_phys_gib, quality_loss_nats)`
pub const ParetoPoint = struct {
    label: []const u8,
    prefill_s: f64,
    decode_s_per_tok: f64,
    peak_phys_gib: f64,
    quality_loss_nats: f64,

    pub fn validate(self: ParetoPoint) StatsError!void {
        if (!std.math.isFinite(self.prefill_s) or
            !std.math.isFinite(self.decode_s_per_tok) or
            !std.math.isFinite(self.peak_phys_gib) or
            !std.math.isFinite(self.quality_loss_nats))
        {
            return error.NonFiniteMetric;
        }
    }
};

pub const ParetoTolerance = struct {
    prefill_s_tol: f64 = 1e-6,
    decode_s_per_tok_tol: f64 = 1e-9,
    peak_phys_gib_tol: f64 = 1e-6,
    quality_loss_nats_tol: f64 = 1e-6,
    claim_prefill: bool = true,
    claim_decode: bool = true,
    claim_memory: bool = true,
    claim_quality: bool = true,

    pub fn validate(self: ParetoTolerance) StatsError!void {
        if (!std.math.isFinite(self.prefill_s_tol) or
            !std.math.isFinite(self.decode_s_per_tok_tol) or
            !std.math.isFinite(self.peak_phys_gib_tol) or
            !std.math.isFinite(self.quality_loss_nats_tol))
        {
            return error.NonFiniteMetric;
        }
        if (self.prefill_s_tol < 0.0 or
            self.decode_s_per_tok_tol < 0.0 or
            self.peak_phys_gib_tol < 0.0 or
            self.quality_loss_nats_tol < 0.0)
        {
            return error.NegativeTolerance;
        }
        if (!self.claim_prefill and !self.claim_decode and !self.claim_memory and !self.claim_quality) {
            return error.NoClaimedParetoAxes;
        }
    }
};

pub const DominanceRelation = enum {
    dominates_reference,
    dominated_by_reference,
    equivalent_within_tolerance,
    tradeoff_speed_vs_memory,
    tradeoff_quality_vs_speed,
    tradeoff_quality_vs_memory,
    tradeoff_prefill_vs_decode,
    tradeoff_multi_axis,

    pub fn label(self: DominanceRelation) []const u8 {
        return switch (self) {
            .dominates_reference => "dominates_native",
            .dominated_by_reference => "dominated_by_native",
            .equivalent_within_tolerance => "equivalent_within_tolerance",
            .tradeoff_speed_vs_memory => "tradeoff_speed_vs_memory",
            .tradeoff_quality_vs_speed => "tradeoff_quality_vs_speed",
            .tradeoff_quality_vs_memory => "tradeoff_quality_vs_memory",
            .tradeoff_prefill_vs_decode => "tradeoff_prefill_vs_decode",
            .tradeoff_multi_axis => "tradeoff_multi_axis",
        };
    }
};

pub const DominanceComparison = struct {
    relation: DominanceRelation,
    candidate_dominates: bool,
    reference_dominates: bool,
    better_prefill: bool,
    better_decode: bool,
    better_memory: bool,
    better_quality: bool,
    worse_prefill: bool,
    worse_decode: bool,
    worse_memory: bool,
    worse_quality: bool,
};

/// Explicit dominance & tradeoff classification between `candidate` and `reference` (e.g. Native):
/// `candidate` dominates `reference` iff no worse on all claimed axes within tolerance and
/// strictly better on at least one claimed axis; otherwise explicitly classifies dominance,
/// equivalence, or exact tradeoff (`speed_vs_memory`, `quality_vs_speed`, `quality_vs_memory`,
/// `prefill_vs_decode`, or `multi_axis`).
pub fn compareCandidateToReference(
    candidate: ParetoPoint,
    reference: ParetoPoint,
    tol: ParetoTolerance,
) StatsError!DominanceComparison {
    try candidate.validate();
    try reference.validate();
    try tol.validate();

    const bp = tol.claim_prefill and (candidate.prefill_s < reference.prefill_s - tol.prefill_s_tol);
    const wp = tol.claim_prefill and (candidate.prefill_s > reference.prefill_s + tol.prefill_s_tol);

    const bd = tol.claim_decode and (candidate.decode_s_per_tok < reference.decode_s_per_tok - tol.decode_s_per_tok_tol);
    const wd = tol.claim_decode and (candidate.decode_s_per_tok > reference.decode_s_per_tok + tol.decode_s_per_tok_tol);

    const bm = tol.claim_memory and (candidate.peak_phys_gib < reference.peak_phys_gib - tol.peak_phys_gib_tol);
    const wm = tol.claim_memory and (candidate.peak_phys_gib > reference.peak_phys_gib + tol.peak_phys_gib_tol);

    const bq = tol.claim_quality and (candidate.quality_loss_nats < reference.quality_loss_nats - tol.quality_loss_nats_tol);
    const wq = tol.claim_quality and (candidate.quality_loss_nats > reference.quality_loss_nats + tol.quality_loss_nats_tol);

    const any_better = bp or bd or bm or bq;
    const any_worse = wp or wd or wm or wq;

    const cand_dom = any_better and !any_worse;
    const ref_dom = any_worse and !any_better;

    const rel: DominanceRelation = if (cand_dom)
        .dominates_reference
    else if (ref_dom)
        .dominated_by_reference
    else if (!any_better and !any_worse)
        .equivalent_within_tolerance
    else blk: {
        const speed_better = bp or bd;
        const speed_worse = wp or wd;
        const inv_speed = speed_better or speed_worse;
        const inv_mem = bm or wm;
        const inv_qual = bq or wq;

        if (inv_speed and inv_mem and !inv_qual and !(speed_better and speed_worse)) {
            break :blk .tradeoff_speed_vs_memory;
        }
        if (inv_speed and inv_qual and !inv_mem and !(speed_better and speed_worse)) {
            break :blk .tradeoff_quality_vs_speed;
        }
        if (inv_qual and inv_mem and !inv_speed) {
            break :blk .tradeoff_quality_vs_memory;
        }
        if (!inv_mem and !inv_qual and ((bp and wd) or (bd and wp))) {
            break :blk .tradeoff_prefill_vs_decode;
        }
        break :blk .tradeoff_multi_axis;
    };

    return .{
        .relation = rel,
        .candidate_dominates = cand_dom,
        .reference_dominates = ref_dom,
        .better_prefill = bp,
        .better_decode = bd,
        .better_memory = bm,
        .better_quality = bq,
        .worse_prefill = wp,
        .worse_decode = wd,
        .worse_memory = wm,
        .worse_quality = wq,
    };
}

pub const ParetoFrontierEntry = struct {
    original_index: usize,
    point: ParetoPoint,
    is_nondominated: bool,
    dominated_by_index: ?usize,
};

pub const ParetoFrontierResult = struct {
    allocator: std.mem.Allocator,
    /// Full status for every input point in original order.
    entries: []ParetoFrontierEntry,
    /// Indices into `entries` (original input indices) on the nondominated Pareto frontier,
    /// deterministically ordered by `(quality_loss_nats, decode_s_per_tok, prefill_s, peak_phys_gib, original_index)`.
    frontier_indices: []usize,

    pub fn deinit(self: *ParetoFrontierResult) void {
        self.allocator.free(self.entries);
        self.allocator.free(self.frontier_indices);
        self.entries = &.{};
        self.frontier_indices = &.{};
    }
};

/// Constructs the nondominated Pareto frontier over `(prefill_s, decode_s_per_tok, peak_phys_gib, quality_loss_nats)`.
pub fn buildParetoFrontier(
    allocator: std.mem.Allocator,
    points: []const ParetoPoint,
    tol: ParetoTolerance,
) StatsError!ParetoFrontierResult {
    if (points.len == 0) return error.EmptyObservations;
    try tol.validate();
    for (points) |p| try p.validate();

    const entries = try allocator.alloc(ParetoFrontierEntry, points.len);
    errdefer allocator.free(entries);

    var frontier: std.ArrayList(usize) = .empty;
    errdefer frontier.deinit(allocator);

    for (points, 0..) |cand, i| {
        var dom_by: ?usize = null;
        for (points, 0..) |other, j| {
            if (i == j) continue;
            const cmp = try compareCandidateToReference(other, cand, tol);
            if (cmp.candidate_dominates) {
                dom_by = j;
                break;
            }
        }
        entries[i] = .{
            .original_index = i,
            .point = cand,
            .is_nondominated = (dom_by == null),
            .dominated_by_index = dom_by,
        };
        if (dom_by == null) {
            try frontier.append(allocator, i);
        }
    }

    const SortCtx = struct {
        pts: []const ParetoPoint,
        fn lt(ctx: @This(), a_idx: usize, b_idx: usize) bool {
            const a = ctx.pts[a_idx];
            const b = ctx.pts[b_idx];
            if (a.quality_loss_nats != b.quality_loss_nats) return a.quality_loss_nats < b.quality_loss_nats;
            if (a.decode_s_per_tok != b.decode_s_per_tok) return a.decode_s_per_tok < b.decode_s_per_tok;
            if (a.prefill_s != b.prefill_s) return a.prefill_s < b.prefill_s;
            if (a.peak_phys_gib != b.peak_phys_gib) return a.peak_phys_gib < b.peak_phys_gib;
            return a_idx < b_idx;
        }
    };
    std.mem.sort(usize, frontier.items, SortCtx{ .pts = points }, SortCtx.lt);

    return .{
        .allocator = allocator,
        .entries = entries,
        .frontier_indices = try frontier.toOwnedSlice(allocator),
    };
}
