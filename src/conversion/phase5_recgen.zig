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
const phase6_corpus = @import("phase6_corpus.zig");
const phase6_lock = @import("phase6_lock.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;

pub const DEFAULT_PHASE5_LEDGER_PATH: []const u8 = "docs/experiments/wsp/phase5_ledger.jsonl";
pub const DEFAULT_NESTED_HORIZONS = [_]usize{ 64, 256, 512, 1024, 2048 };
pub const DEFAULT_RECGEN_SEED: u64 = 2026_1216_0600;

pub const RecGenError = error{
    Phase4LedgerProtected,
    DrafterMustBeDisabled,
    ConfirmationRequiresPromotionLock,
    SilentTruncationForbidden,
    NonFiniteLogits,
    VocabSizeMismatch,
    EmptyLogits,
    InvalidTargetToken,
    LowerEncoderDispatchedInRecGen,
    EmptyWindowSet,
    EmptyHorizons,
    HorizonsNotStrictlyIncreasing,
    HorizonExceedsTrajectory,
    WindowTrajectoryMismatch,
    NoModelConfigured,
    InvalidHorizonCsv,
    DiagnosticModeForbiddenInConfirmation,
};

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

pub fn validatePhase5LedgerPath(path: []const u8) RecGenError!void {
    if (std.mem.endsWith(u8, path, "phase4_ledger.jsonl") or
        std.mem.endsWith(u8, path, "phase3_ledger.jsonl") or
        std.mem.endsWith(u8, path, "phase2_ledger.jsonl"))
    {
        return error.Phase4LedgerProtected;
    }
}

// ============================================================================
// 1. Prompt Buckets, No-Silent-Truncation Guard & Nested Horizon Parsing (§8)
// ============================================================================

pub const PromptBucket = enum {
    p64,
    p1k,
    p3k_4k,
    p15k_16k,
    p31k_32k,
    p128k,
    custom,

    pub fn classify(prompt_len: usize) PromptBucket {
        if (prompt_len <= 128) return .p64;
        if (prompt_len <= 1536) return .p1k;
        if (prompt_len <= 4608) return .p3k_4k;
        if (prompt_len <= 18432) return .p15k_16k;
        if (prompt_len <= 36864) return .p31k_32k;
        if (prompt_len >= 120000) return .p128k;
        return .custom;
    }

    pub fn name(self: PromptBucket) []const u8 {
        return switch (self) {
            .p64 => "64",
            .p1k => "1K",
            .p3k_4k => "3K_4K",
            .p15k_16k => "15K_16K",
            .p31k_32k => "31K_32K",
            .p128k => "128K",
            .custom => "custom",
        };
    }
};

pub const RepartitionedSplit = struct {
    prompt_len: usize,
    cont_len: usize,
    repartitioned: bool,
};

/// Explicitly repartitions a contiguous window `(prompt_len, cont_len)` when the caller requests
/// explicit nested horizons (`--p5-recgen-horizons 64,256,512,1024,2048`) whose `max_req` exceeds
/// the manifest's default `cont_len` (e.g. `512` in Phase VI manifests).
/// Fail-closed: rejects packed multi-doc windows and any window where `total_tokens < 1024 + max_req`.
pub fn repartitionContiguousWindowForHorizon(
    prompt_len: usize,
    cont_len: usize,
    total_tokens: usize,
    is_contiguous: bool,
    max_req: usize,
) RecGenError!RepartitionedSplit {
    if (max_req == 0 or total_tokens < prompt_len + cont_len) return error.SilentTruncationForbidden;
    if (max_req <= cont_len) {
        return .{ .prompt_len = prompt_len, .cont_len = cont_len, .repartitioned = false };
    }
    if (!is_contiguous) return error.SilentTruncationForbidden;
    const min_needed = std.math.add(usize, 1024, max_req) catch return error.SilentTruncationForbidden;
    if (total_tokens < min_needed) return error.SilentTruncationForbidden;
    return .{
        .prompt_len = total_tokens - max_req,
        .cont_len = max_req,
        .repartitioned = true,
    };
}

/// Rejects silent truncation unconditionally if `prompt_len + max_horizon` exceeds
/// either the window's available tokens or the configured `max_context_tokens`.
pub fn validateNoSilentTruncation(
    prompt_len: usize,
    max_horizon: usize,
    available_window_len: usize,
    max_context_tokens: usize,
) RecGenError!void {
    if (prompt_len == 0 or max_horizon == 0) return error.SilentTruncationForbidden;
    const needed = std.math.add(usize, prompt_len, max_horizon) catch return error.SilentTruncationForbidden;
    if (needed > available_window_len) return error.SilentTruncationForbidden;
    if (needed > max_context_tokens) return error.SilentTruncationForbidden;
}

/// Parses a comma-separated list of nested horizons (e.g. `"64,256,512,1024,2048"`),
/// requiring positive strictly-increasing integers.
pub fn parseNestedHorizonsCsv(allocator: std.mem.Allocator, csv: []const u8) ![]usize {
    var list: std.ArrayList(usize) = .empty;
    errdefer list.deinit(allocator);

    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len == 0) continue;
        const h = std.fmt.parseInt(usize, s, 10) catch return error.InvalidHorizonCsv;
        if (h == 0) return error.InvalidHorizonCsv;
        if (list.items.len > 0 and h <= list.items[list.items.len - 1]) {
            return error.HorizonsNotStrictlyIncreasing;
        }
        try list.append(allocator, h);
    }
    if (list.items.len == 0) return error.EmptyHorizons;
    return list.toOwnedSlice(allocator);
}

/// Resolves active nested horizons without silent truncation:
/// - When `explicit_horizons == true` (e.g. user passed `--p5-recgen-horizons`), EVERY requested
///   horizon MUST satisfy `h <= cont_len` AND `prompt_len + h <= max_context_tokens`; otherwise
///   fails closed with `error.SilentTruncationForbidden` (NEVER silently drops a requested horizon!).
/// - When `explicit_horizons == false` (default auto-nested horizons), selects all default horizons
///   `<= cont_len` and verifies `prompt_len + max_h <= max_context_tokens` (failing closed if none fit).
pub fn resolveNestedHorizons(
    allocator: std.mem.Allocator,
    requested_horizons: []const usize,
    explicit_horizons: bool,
    prompt_len: usize,
    cont_len: usize,
    max_context_tokens: usize,
) ![]usize {
    if (requested_horizons.len == 0) return error.EmptyHorizons;
    for (requested_horizons, 0..) |h, hi| {
        if (h == 0) return error.EmptyHorizons;
        if (hi > 0 and h <= requested_horizons[hi - 1]) return error.HorizonsNotStrictlyIncreasing;
    }

    if (explicit_horizons) {
        const max_req = requested_horizons[requested_horizons.len - 1];
        try validateNoSilentTruncation(prompt_len, max_req, prompt_len + cont_len, max_context_tokens);
        return allocator.dupe(usize, requested_horizons);
    }

    var active: std.ArrayList(usize) = .empty;
    errdefer active.deinit(allocator);
    for (requested_horizons) |h| {
        if (h <= cont_len) try active.append(allocator, h);
    }
    if (active.items.len == 0) return error.SilentTruncationForbidden;
    const max_h = active.items[active.items.len - 1];
    try validateNoSilentTruncation(prompt_len, max_h, prompt_len + cont_len, max_context_tokens);
    return active.toOwnedSlice(allocator);
}

// ============================================================================
// 2. Exact Numerically Stable Log-Softmax, NLL & D_KL(p_Hier || q_Rec)
// ============================================================================

pub const StepDistributionMetrics = struct {
    hier_nll: f64,
    rec_nll: f64,
    kl_hier_rec: f64,
    max_abs_logit_diff: f64,
    hier_top1: u32,
    rec_top1: u32,
    top1_agree: bool,
};

pub const PairKlMetrics = struct {
    kl_hier_rec: f64,
    max_abs_logit_diff: f64,
    hier_top1: u32,
    rec_top1: u32,
    top1_agree: bool,
};

/// Exact FP64 log-sum-exp stabilized `D_KL(p_Hier || q_Rec)` without a ground-truth target token.
/// Rejects ANY NaN or Inf in either logit vector (`error.NonFiniteLogits`), returns exact `0.0`
/// on identical logits, and stays finite and non-negative even on extreme logits (`[-1e4, +1e4]`).
pub fn computeExactStableKlOnly(
    p_hier_logits: []const f32,
    q_rec_logits: []const f32,
) RecGenError!PairKlMetrics {
    if (p_hier_logits.len == 0) return error.EmptyLogits;
    if (p_hier_logits.len != q_rec_logits.len) return error.VocabSizeMismatch;

    var mp: f64 = -std.math.inf(f64);
    var mq: f64 = -std.math.inf(f64);
    var ap: usize = 0;
    var aq: usize = 0;
    var max_diff: f64 = 0.0;

    for (p_hier_logits, q_rec_logits, 0..) |pv_f32, qv_f32, i| {
        if (!std.math.isFinite(pv_f32) or !std.math.isFinite(qv_f32)) {
            return error.NonFiniteLogits;
        }
        const pv: f64 = pv_f32;
        const qv: f64 = qv_f32;
        if (pv > mp) {
            mp = pv;
            ap = i;
        }
        if (qv > mq) {
            mq = qv;
            aq = i;
        }
        const ad = @abs(pv - qv);
        if (ad > max_diff) max_diff = ad;
    }

    var sep: f64 = 0.0;
    var seq: f64 = 0.0;
    for (p_hier_logits) |pv| sep += @exp(@as(f64, pv) - mp);
    for (q_rec_logits) |qv| seq += @exp(@as(f64, qv) - mq);
    if (!std.math.isFinite(sep) or !std.math.isFinite(seq) or sep <= 0.0 or seq <= 0.0) {
        return error.NonFiniteLogits;
    }

    const lsep = mp + @log(sep);
    const lseq = mq + @log(seq);

    var kl: f64 = 0.0;
    for (p_hier_logits, q_rec_logits) |pv, qv| {
        const lp = @as(f64, pv) - lsep;
        const lq = @as(f64, qv) - lseq;
        const pr = @exp(lp);
        if (pr > 0.0) {
            kl += pr * (lp - lq);
        }
    }
    if (!std.math.isFinite(kl)) return error.NonFiniteLogits;

    return .{
        .kl_hier_rec = if (kl < 0.0) 0.0 else kl,
        .max_abs_logit_diff = max_diff,
        .hier_top1 = @intCast(ap),
        .rec_top1 = @intCast(aq),
        .top1_agree = (ap == aq),
    };
}

/// Exact FP64 log-sum-exp stabilized NLLs, `D_KL(p_Hier || q_Rec)`, max abs logit diff,
/// and top-1 agreement for a single teacher-forced step. Fails closed on ANY NaN/Inf.
pub fn computeExactStableKlAndNll(
    p_hier_logits: []const f32,
    q_rec_logits: []const f32,
    target_token: u32,
) RecGenError!StepDistributionMetrics {
    if (p_hier_logits.len == 0) return error.EmptyLogits;
    if (p_hier_logits.len != q_rec_logits.len) return error.VocabSizeMismatch;
    if (target_token >= p_hier_logits.len) return error.InvalidTargetToken;

    var mp: f64 = -std.math.inf(f64);
    var mq: f64 = -std.math.inf(f64);
    var ap: usize = 0;
    var aq: usize = 0;
    var max_diff: f64 = 0.0;

    for (p_hier_logits, q_rec_logits, 0..) |pv_f32, qv_f32, i| {
        if (!std.math.isFinite(pv_f32) or !std.math.isFinite(qv_f32)) {
            return error.NonFiniteLogits;
        }
        const pv: f64 = pv_f32;
        const qv: f64 = qv_f32;
        if (pv > mp) {
            mp = pv;
            ap = i;
        }
        if (qv > mq) {
            mq = qv;
            aq = i;
        }
        const ad = @abs(pv - qv);
        if (ad > max_diff) max_diff = ad;
    }

    var sep: f64 = 0.0;
    var seq: f64 = 0.0;
    for (p_hier_logits) |pv| sep += @exp(@as(f64, pv) - mp);
    for (q_rec_logits) |qv| seq += @exp(@as(f64, qv) - mq);
    if (!std.math.isFinite(sep) or !std.math.isFinite(seq) or sep <= 0.0 or seq <= 0.0) {
        return error.NonFiniteLogits;
    }

    const lsep = mp + @log(sep);
    const lseq = mq + @log(seq);

    var kl: f64 = 0.0;
    for (p_hier_logits, q_rec_logits) |pv, qv| {
        const lp = @as(f64, pv) - lsep;
        const lq = @as(f64, qv) - lseq;
        const pr = @exp(lp);
        if (pr > 0.0) {
            kl += pr * (lp - lq);
        }
    }
    const hier_nll = -(@as(f64, p_hier_logits[@intCast(target_token)]) - lsep);
    const rec_nll = -(@as(f64, q_rec_logits[@intCast(target_token)]) - lseq);
    if (!std.math.isFinite(kl) or !std.math.isFinite(hier_nll) or !std.math.isFinite(rec_nll)) {
        return error.NonFiniteLogits;
    }

    return .{
        .hier_nll = hier_nll,
        .rec_nll = rec_nll,
        .kl_hier_rec = if (kl < 0.0) 0.0 else kl,
        .max_abs_logit_diff = max_diff,
        .hier_top1 = @intCast(ap),
        .rec_top1 = @intCast(aq),
        .top1_agree = (ap == aq),
    };
}

fn nllFromLogitsChecked(logits: []const f32, target: u32) RecGenError!f64 {
    if (logits.len == 0) return error.EmptyLogits;
    if (target >= logits.len) return error.InvalidTargetToken;
    var m: f64 = -std.math.inf(f64);
    for (logits) |lv| {
        if (!std.math.isFinite(lv)) return error.NonFiniteLogits;
        if (@as(f64, lv) > m) m = lv;
    }
    var se: f64 = 0.0;
    for (logits) |lv| se += @exp(@as(f64, lv) - m);
    const nll = -(@as(f64, logits[@intCast(target)]) - (m + @log(se)));
    if (!std.math.isFinite(nll)) return error.NonFiniteLogits;
    return nll;
}

fn greedyArgmaxChecked(logits: []const f32) RecGenError!u32 {
    if (logits.len == 0) return error.EmptyLogits;
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

// ============================================================================
// 3. Teacher-Forced Nested-Horizon RecGen vs HierGen Evaluator (§8 & §9.3)
// ============================================================================

pub const WindowNestedTrajectory = struct {
    window_id: []const u8,
    /// Independent cluster ID (document/repo/conversation) for `phase5_stats` bootstrap.
    group_id: []const u8,
    domain: phase4_corpus.DomainKind = .fineweb_edu,
    prompt_len: usize,
    /// Full continuation targets `[0..cont_len)`; all nested horizons share exact prefixes of this slice!
    target_tokens: []const u32,
    hier_step_nlls: []const f64,
    rec_step_nlls: []const f64,
    native_step_nlls: ?[]const f64 = null,
    step_kls: []const f64,
    step_top1_agree: []const bool,
    /// Step-0 (first target immediately after prefill) diagnostics.
    first_target_kl: f64,
    first_target_max_abs_logit_diff: f64,
    first_target_top1_agree: bool,
    first_target_hier_nll: f64,
    first_target_rec_nll: f64,
    /// Optional diagnostic trajectories (strictly opt-in via `--p6-recgen-diagnose-router`):
    /// - `fixed_router_rec_step_nlls`: RecGen NLLs when replaying HierGen's exact per-step recall blocks.
    /// - `step_recall_jaccard`: per-step set Jaccard similarity between HierGen and RecGen active recall blocks.
    fixed_router_rec_step_nlls: ?[]const f64 = null,
    step_recall_jaccard: ?[]const f64 = null,
    /// MUST be strictly 0 for RecGen!
    lower_enc_decode_dispatches: u64 = 0,
    non_finite_count: usize = 0,
};

pub const WindowHorizonSummary = struct {
    window_id: []const u8,
    domain: phase4_corpus.DomainKind,
    hier_nll: f64,
    rec_nll: f64,
    delta_nll: f64,
    rel_ppl_pct: f64,
    mean_kl: f64,
    max_kl: f64,
    top1_agreement: f64,
    router_jaccard_mean: ?f64 = null,
    fixed_router_rel_ppl_pct: ?f64 = null,
};

pub const DomainHorizonSummary = struct {
    domain: phase4_corpus.DomainKind,
    n_windows: usize,
    hier_nll: f64,
    rec_nll: f64,
    rel_ppl_pct: f64,
    worst_window_rel_ppl_pct: f64,
    worst_window_id: []const u8,
};

pub const RolloverDriftProfile = struct {
    /// Mean `rec_nll - hier_nll` bucketed by `step % 4` (`C_1 = 4` intra-chunk phase).
    c1_phase_mean_delta_nll: [4]f64 = @splat(0.0),
    /// Mean `rec_nll - hier_nll` at top-level `B = 16` rollover boundaries (`step % 16 == 0`, `step > 0`).
    b_boundary_mean_delta_nll: f64 = 0.0,
    /// Mean `rec_nll - hier_nll` on interior steps (`step % 16 != 0` or `step == 0`).
    b_interior_mean_delta_nll: f64 = 0.0,
    /// Mean `rec_nll - hier_nll` across the 4 equal temporal quartiles of `[0, H)`.
    step_quartiles_mean_delta_nll: [4]f64 = @splat(0.0),
    /// Mean `D_KL(p_Hier || q_Rec)` across the 4 equal temporal quartiles of `[0, H)`.
    step_quartiles_mean_kl: [4]f64 = @splat(0.0),
};

pub const RouterIsolationSummary = struct {
    free_router_rel_ppl_pct: f64,
    fixed_router_rel_ppl_pct: f64,
    free_router_worst_win_rel_ppl_pct: f64,
    fixed_router_worst_win_rel_ppl_pct: f64,
    mean_recall_jaccard: f64,
    min_recall_jaccard: f64,
    flip_step_count: usize,
    total_compared_steps: usize,
};

/// Exact set Jaccard similarity in `[0.0, 1.0]` between two active recall block lists (`1.0` if both empty).
pub fn computeRecallBlockJaccard(a: []const u32, b: []const u32) f64 {
    if (a.len == 0 and b.len == 0) return 1.0;
    var inter: usize = 0;
    var a_unique: usize = 0;
    for (a, 0..) |va, ia| {
        var dup_a = false;
        for (a[0..ia]) |prev| {
            if (prev == va) {
                dup_a = true;
                break;
            }
        }
        if (dup_a) continue;
        a_unique += 1;
        for (b) |vb| {
            if (va == vb) {
                inter += 1;
                break;
            }
        }
    }
    var b_unique: usize = 0;
    for (b, 0..) |vb, ib| {
        var dup_b = false;
        for (b[0..ib]) |prev| {
            if (prev == vb) {
                dup_b = true;
                break;
            }
        }
        if (!dup_b) b_unique += 1;
    }
    const uni = a_unique + b_unique -| inter;
    if (uni == 0) return 1.0;
    return @as(f64, @floatFromInt(inter)) / @as(f64, @floatFromInt(uni));
}

/// Deterministic round-robin domain-stratified window index selection across all present domains
/// so multi-prompt free-greedy evaluation covers every domain instead of only the first slice.
pub fn selectStratifiedWindowIndices(
    allocator: std.mem.Allocator,
    domains: []const phase4_corpus.DomainKind,
    max_count: usize,
) ![]usize {
    const target = @min(domains.len, max_count);
    if (target == 0) return allocator.alloc(usize, 0);

    const n_doms = phase4_corpus.DomainKind.ALL.len;
    var per_dom: [n_doms]std.ArrayList(usize) = @splat(.empty);
    defer for (&per_dom) |*lst| lst.deinit(allocator);

    for (domains, 0..) |d, idx| {
        try per_dom[d.idx()].append(allocator, idx);
    }

    var cursors: [n_doms]usize = @splat(0);
    const selected = try allocator.alloc(usize, target);
    var out_i: usize = 0;
    while (out_i < target) {
        var progressed = false;
        for (phase4_corpus.DomainKind.ALL) |d| {
            const di = d.idx();
            if (cursors[di] < per_dom[di].items.len) {
                selected[out_i] = per_dom[di].items[cursors[di]];
                cursors[di] += 1;
                out_i += 1;
                progressed = true;
                if (out_i == target) break;
            }
        }
        if (!progressed) break;
    }
    return selected;
}

pub const NestedRecGenThresholds = struct {
    /// Aggregate relative PPL guard (`<= +1.0%` point AND upper 95% CI `<= +1.0%`).
    max_agg_rel_ppl_pct: f64 = 1.0,
    /// Worst single-window relative PPL guard (`<= +3.0%`).
    max_worst_window_rel_ppl_pct: f64 = 3.0,
    /// Exact mean `D_KL(p_Hier || q_Rec)` guard (`<= 0.01`).
    max_mean_kl: f64 = 0.01,
    /// Minimum top-1 agreement (`>= 0.98`, i.e., 98%).
    min_top1_agreement: f64 = 0.98,
    /// When true, `lower_enc_decode_dispatches > 0` returns `error.LowerEncoderDispatchedInRecGen` immediately.
    /// When false, records `lower_enc_passed = false` and fails the intersection-union gate.
    fail_closed_on_lower_enc_disp: bool = true,
    fail_on_underpowered: bool = false,
};

pub const NestedHorizonReport = struct {
    horizon: usize,
    n_windows: usize,
    total_tokens: usize,
    prefix_target_sha256: [64]u8,
    /// Paired `RecGen - HierGen` NLL/RelPPL & cluster-bootstrap 95% CI (`native_nll := hier_nll`, `candidate_nll := rec_nll`).
    paired_rec_vs_hier: phase5_stats.PairedNllGateReport,
    /// Optional paired `RecGen - Native` and `HierGen - Native` reports.
    paired_rec_vs_native: ?phase5_stats.PairedNllGateReport,
    paired_hier_vs_native: ?phase5_stats.PairedNllGateReport,
    mean_kl: f64,
    p95_kl: f64,
    max_kl: f64,
    top1_agreement: f64,
    hier_nll_p50: f64,
    hier_nll_p95: f64,
    hier_nll_p99: f64,
    hier_nll_max: f64,
    rec_nll_p50: f64,
    rec_nll_p95: f64,
    rec_nll_p99: f64,
    rec_nll_max: f64,
    delta_nll_p95: f64,
    delta_nll_p99: f64,
    delta_nll_max: f64,
    worst_window_rel_ppl_pct: f64,
    worst_window_id: []const u8,
    worst_window_domain: phase4_corpus.DomainKind,
    worst_window_mean_kl: f64,
    worst_window_max_kl: f64,
    per_window: []WindowHorizonSummary,
    per_domain: [phase4_corpus.DomainKind.ALL.len]?DomainHorizonSummary,
    rollover_profile: RolloverDriftProfile,
    router_isolation: ?RouterIsolationSummary = null,
    passes_point_1pct: bool,
    passes_ci95_hi_1pct: bool,
    passes_worst_window_3pct: bool,
    passes_mean_kl: bool,
    passes_top1: bool,
    horizon_passed: bool,
};

pub const NestedRecGenReport = struct {
    allocator: std.mem.Allocator,
    prompt_len: usize,
    prompt_bucket: PromptBucket,
    n_windows: usize,
    horizons: []NestedHorizonReport,
    /// Prefix-sharing invariant verified: every `H_k` is strictly a prefix of `H_{k+1}` on every window.
    nested_prefix_verified: bool,
    first_target_mean_kl: f64,
    first_target_max_kl: f64,
    first_target_max_abs_logit_diff: f64,
    first_target_top1_agreement: f64,
    total_lower_enc_decode_dispatches: u64,
    total_non_finite_count: usize,
    lower_enc_passed: bool,
    non_finite_passed: bool,
    all_horizons_passed: bool,
    first_failed_horizon: ?usize,
    gate: phase5_stats.IntersectionUnionGateResult,

    pub fn deinit(self: *NestedRecGenReport) void {
        for (self.horizons) |*hr| {
            if (hr.per_window.len > 0) self.allocator.free(hr.per_window);
            hr.per_window = &.{};
        }
        self.allocator.free(self.horizons);
        self.horizons = &.{};
    }
};

/// Evaluates nested horizons `H_0 < H_1 < ... < H_{m-1}` strictly over the SAME recorded
/// continuation history per window, computing per-horizon paired NLL delta, RelPPL%,
/// group-cluster-bootstrap 95% CIs via `phase5_stats`, worst-window RelPPL (`<= +3%`),
/// exact `D_KL` (mean/p95/max; guard `<= 0.01`), top-1 agreement (`>= 98%`), token NLL tails,
/// first-target post-prefill diagnostics, and an intersection-union gate across ALL horizons
/// so NO intermediate horizon failure (e.g. H256/H512) can ever be masked by H1024!
pub fn evaluateNestedRecGenTrajectories(
    allocator: std.mem.Allocator,
    trajectories: []const WindowNestedTrajectory,
    horizons: []const usize,
    max_context_tokens: usize,
    thresholds: NestedRecGenThresholds,
    boot_cfg: phase5_stats.BootstrapConfig,
) !NestedRecGenReport {
    if (trajectories.len == 0) return error.EmptyWindowSet;
    if (horizons.len == 0) return error.EmptyHorizons;

    for (horizons, 0..) |h, hi| {
        if (h == 0) return error.EmptyHorizons;
        if (hi > 0 and h <= horizons[hi - 1]) return error.HorizonsNotStrictlyIncreasing;
    }
    const max_h = horizons[horizons.len - 1];
    const prompt_len = trajectories[0].prompt_len;

    var total_low_enc: u64 = 0;
    var total_non_finite: usize = 0;
    var has_all_native = true;
    var has_all_fixed_router = true;
    var has_all_jaccard = true;

    var ft_kl_sum: f64 = 0.0;
    var ft_kl_max: f64 = 0.0;
    var ft_ldiff_max: f64 = 0.0;
    var ft_top1_hits: usize = 0;

    for (trajectories) |tr| {
        if (tr.prompt_len != prompt_len) return error.WindowTrajectoryMismatch;
        const cont_len = tr.target_tokens.len;
        if (tr.hier_step_nlls.len != cont_len or
            tr.rec_step_nlls.len != cont_len or
            tr.step_kls.len != cont_len or
            tr.step_top1_agree.len != cont_len)
        {
            return error.WindowTrajectoryMismatch;
        }
        if (tr.native_step_nlls) |ns| {
            if (ns.len != cont_len) return error.WindowTrajectoryMismatch;
        } else {
            has_all_native = false;
        }
        if (tr.fixed_router_rec_step_nlls) |fs| {
            if (fs.len != cont_len) return error.WindowTrajectoryMismatch;
        } else {
            has_all_fixed_router = false;
        }
        if (tr.step_recall_jaccard) |js| {
            if (js.len != cont_len) return error.WindowTrajectoryMismatch;
        } else {
            has_all_jaccard = false;
        }
        try validateNoSilentTruncation(tr.prompt_len, max_h, tr.prompt_len + cont_len, max_context_tokens);

        total_low_enc += tr.lower_enc_decode_dispatches;
        total_non_finite += tr.non_finite_count;

        if (!std.math.isFinite(tr.first_target_kl) or
            !std.math.isFinite(tr.first_target_max_abs_logit_diff) or
            !std.math.isFinite(tr.first_target_hier_nll) or
            !std.math.isFinite(tr.first_target_rec_nll))
        {
            return error.NonFiniteLogits;
        }
        ft_kl_sum += tr.first_target_kl;
        if (tr.first_target_kl > ft_kl_max) ft_kl_max = tr.first_target_kl;
        if (tr.first_target_max_abs_logit_diff > ft_ldiff_max) ft_ldiff_max = tr.first_target_max_abs_logit_diff;
        if (tr.first_target_top1_agree) ft_top1_hits += 1;
    }

    if (thresholds.fail_closed_on_lower_enc_disp and total_low_enc > 0) {
        return error.LowerEncoderDispatchedInRecGen;
    }
    if (total_non_finite > 0) return error.NonFiniteLogits;

    const h_reports = try allocator.alloc(NestedHorizonReport, horizons.len);
    var h_init: usize = 0;
    errdefer {
        for (h_reports[0..h_init]) |*hr| {
            if (hr.per_window.len > 0) allocator.free(hr.per_window);
        }
        allocator.free(h_reports);
    }

    // Every horizon gets 5 required gate components + 2 global components (lower_enc_disp, non_finite).
    var gate_comps: std.ArrayList(phase5_stats.GateComponent) = .empty;
    defer gate_comps.deinit(allocator);

    const obs_buf = try allocator.alloc(phase5_stats.PairedWindowObservation, trajectories.len);
    defer allocator.free(obs_buf);
    const nat_rec_obs = try allocator.alloc(phase5_stats.PairedWindowObservation, trajectories.len);
    defer allocator.free(nat_rec_obs);
    const nat_hier_obs = try allocator.alloc(phase5_stats.PairedWindowObservation, trajectories.len);
    defer allocator.free(nat_hier_obs);

    var all_horizons_ok = true;
    var first_failed_h: ?usize = null;

    for (horizons, 0..) |h_val, hi| {
        const total_toks = trajectories.len * h_val;
        const all_kls = try allocator.alloc(f64, total_toks);
        defer allocator.free(all_kls);
        const all_hnlls = try allocator.alloc(f64, total_toks);
        defer allocator.free(all_hnlls);
        const all_rnlls = try allocator.alloc(f64, total_toks);
        defer allocator.free(all_rnlls);
        const all_dnlls = try allocator.alloc(f64, total_toks);
        defer allocator.free(all_dnlls);

        var kl_sum: f64 = 0.0;
        var max_kl: f64 = 0.0;
        var top1_cnt: usize = 0;
        var flat_i: usize = 0;
        var pfx_hasher = std.crypto.hash.sha2.Sha256.init(.{});

        const per_win = try allocator.alloc(WindowHorizonSummary, trajectories.len);
        var per_win_owned = true;
        errdefer if (per_win_owned) allocator.free(per_win);

        var worst_win_idx: usize = 0;
        var worst_win_rel: f64 = -std.math.inf(f64);

        const n_doms = phase4_corpus.DomainKind.ALL.len;
        var dom_cnt: [n_doms]usize = @splat(0);
        var dom_hsum: [n_doms]f64 = @splat(0.0);
        var dom_rsum: [n_doms]f64 = @splat(0.0);
        var dom_worst_rel: [n_doms]f64 = @splat(-std.math.inf(f64));
        var dom_worst_id: [n_doms][]const u8 = @splat("");

        var c1_dnll_sum: [4]f64 = @splat(0.0);
        var c1_dnll_cnt: [4]usize = @splat(0);
        var b_bnd_sum: f64 = 0.0;
        var b_bnd_cnt: usize = 0;
        var b_int_sum: f64 = 0.0;
        var b_int_cnt: usize = 0;
        var q_dnll_sum: [4]f64 = @splat(0.0);
        var q_kl_sum: [4]f64 = @splat(0.0);
        var q_cnt: [4]usize = @splat(0);

        var fixed_h_sum_all: f64 = 0.0;
        var fixed_r_sum_all: f64 = 0.0;
        var fixed_worst_rel: f64 = -std.math.inf(f64);
        var jacc_sum_all: f64 = 0.0;
        var jacc_min_all: f64 = 1.0;
        var flip_steps_all: usize = 0;
        var cmp_steps_all: usize = 0;

        for (trajectories, 0..) |tr, wi| {
            // Strictly slice prefix [0..h_val) of the SAME recorded trajectory!
            const t_pfx = tr.target_tokens[0..h_val];
            const t_sha = phase2_eval.hashTokenSliceHex(t_pfx);
            pfx_hasher.update(&t_sha);

            var w_hsum: f64 = 0.0;
            var w_rsum: f64 = 0.0;
            var w_nsum: f64 = 0.0;
            var w_fsum: f64 = 0.0;
            var w_klsum: f64 = 0.0;
            var w_maxkl: f64 = 0.0;
            var w_t1: usize = 0;
            var w_jacc_sum: f64 = 0.0;
            for (0..h_val) |s| {
                const hn = tr.hier_step_nlls[s];
                const rn = tr.rec_step_nlls[s];
                const kv = tr.step_kls[s];
                if (!std.math.isFinite(hn) or !std.math.isFinite(rn) or !std.math.isFinite(kv)) {
                    return error.NonFiniteLogits;
                }
                const dn = rn - hn;
                w_hsum += hn;
                w_rsum += rn;
                w_klsum += kv;
                if (kv > w_maxkl) w_maxkl = kv;
                if (tr.step_top1_agree[s]) w_t1 += 1;
                if (has_all_native) {
                    const nn = tr.native_step_nlls.?[s];
                    if (!std.math.isFinite(nn)) return error.NonFiniteLogits;
                    w_nsum += nn;
                }
                if (has_all_fixed_router) {
                    const fnll = tr.fixed_router_rec_step_nlls.?[s];
                    if (!std.math.isFinite(fnll)) return error.NonFiniteLogits;
                    w_fsum += fnll;
                }
                if (has_all_jaccard) {
                    const jv = tr.step_recall_jaccard.?[s];
                    if (!std.math.isFinite(jv)) return error.NonFiniteLogits;
                    w_jacc_sum += jv;
                    jacc_sum_all += jv;
                    if (jv < jacc_min_all) jacc_min_all = jv;
                    if (jv < 1.0 - 1e-12) flip_steps_all += 1;
                    cmp_steps_all += 1;
                }
                kl_sum += kv;
                if (kv > max_kl) max_kl = kv;
                if (tr.step_top1_agree[s]) top1_cnt += 1;

                c1_dnll_sum[s % 4] += dn;
                c1_dnll_cnt[s % 4] += 1;
                if (s > 0 and (s % 16) == 0) {
                    b_bnd_sum += dn;
                    b_bnd_cnt += 1;
                } else {
                    b_int_sum += dn;
                    b_int_cnt += 1;
                }
                const qi: usize = @min((s * 4) / h_val, 3);
                q_dnll_sum[qi] += dn;
                q_kl_sum[qi] += kv;
                q_cnt[qi] += 1;

                all_kls[flat_i] = kv;
                all_hnlls[flat_i] = hn;
                all_rnlls[flat_i] = rn;
                all_dnlls[flat_i] = dn;
                flat_i += 1;
            }

            const hf: f64 = @floatFromInt(h_val);
            const w_hmean = w_hsum / hf;
            const w_rmean = w_rsum / hf;
            const w_dn = w_rmean - w_hmean;
            const w_rel = (@exp(w_dn) - 1.0) * 100.0;
            const w_frel_opt: ?f64 = if (has_all_fixed_router) blk_fr: {
                const w_fmean = w_fsum / hf;
                const fr = (@exp(w_fmean - w_hmean) - 1.0) * 100.0;
                fixed_h_sum_all += w_hsum;
                fixed_r_sum_all += w_fsum;
                if (fr > fixed_worst_rel) fixed_worst_rel = fr;
                break :blk_fr fr;
            } else null;
            const w_jacc_opt: ?f64 = if (has_all_jaccard) (w_jacc_sum / hf) else null;

            per_win[wi] = .{
                .window_id = tr.window_id,
                .domain = tr.domain,
                .hier_nll = w_hmean,
                .rec_nll = w_rmean,
                .delta_nll = w_dn,
                .rel_ppl_pct = w_rel,
                .mean_kl = w_klsum / hf,
                .max_kl = w_maxkl,
                .top1_agreement = @as(f64, @floatFromInt(w_t1)) / hf,
                .router_jaccard_mean = w_jacc_opt,
                .fixed_router_rel_ppl_pct = w_frel_opt,
            };
            if (w_rel > worst_win_rel) {
                worst_win_rel = w_rel;
                worst_win_idx = wi;
            }
            const di = tr.domain.idx();
            dom_cnt[di] += 1;
            dom_hsum[di] += w_hsum;
            dom_rsum[di] += w_rsum;
            if (w_rel > dom_worst_rel[di]) {
                dom_worst_rel[di] = w_rel;
                dom_worst_id[di] = tr.window_id;
            }

            obs_buf[wi] = .{
                .window_id = tr.window_id,
                .group_id = tr.group_id,
                .domain = tr.domain,
                .native_nll = w_hmean,
                .candidate_nll = w_rmean,
                .target_tokens = h_val,
            };
            if (has_all_native) {
                nat_rec_obs[wi] = .{
                    .window_id = tr.window_id,
                    .group_id = tr.group_id,
                    .domain = tr.domain,
                    .native_nll = w_nsum / hf,
                    .candidate_nll = w_rsum / hf,
                    .target_tokens = h_val,
                };
                nat_hier_obs[wi] = .{
                    .window_id = tr.window_id,
                    .group_id = tr.group_id,
                    .domain = tr.domain,
                    .native_nll = w_nsum / hf,
                    .candidate_nll = w_hsum / hf,
                    .target_tokens = h_val,
                };
            }
        }

        const paired_rh = try phase5_stats.evaluatePairedNll(allocator, obs_buf, boot_cfg);
        const paired_rn: ?phase5_stats.PairedNllGateReport = if (has_all_native)
            try phase5_stats.evaluatePairedNll(allocator, nat_rec_obs, boot_cfg)
        else
            null;
        const paired_hn: ?phase5_stats.PairedNllGateReport = if (has_all_native)
            try phase5_stats.evaluatePairedNll(allocator, nat_hier_obs, boot_cfg)
        else
            null;

        std.mem.sort(f64, all_kls, {}, std.sort.asc(f64));
        std.mem.sort(f64, all_hnlls, {}, std.sort.asc(f64));
        std.mem.sort(f64, all_rnlls, {}, std.sort.asc(f64));
        std.mem.sort(f64, all_dnlls, {}, std.sort.asc(f64));

        const tf: f64 = @floatFromInt(total_toks);
        const mean_kl = kl_sum / tf;
        const top1_agree = @as(f64, @floatFromInt(top1_cnt)) / tf;
        const worst_rel = paired_rh.worst_window_delta_rel_ppl_pct;

        const pass_pt = paired_rh.micro.rel_ppl_pct <= thresholds.max_agg_rel_ppl_pct;
        const pass_ci = paired_rh.micro.ci95_hi_rel_ppl_pct <= thresholds.max_agg_rel_ppl_pct;
        const pass_ww = worst_rel <= thresholds.max_worst_window_rel_ppl_pct;
        const pass_kl = mean_kl <= thresholds.max_mean_kl;
        const pass_t1 = top1_agree >= thresholds.min_top1_agreement;
        const h_ok = pass_pt and pass_ci and pass_ww and pass_kl and pass_t1;

        if (!h_ok) {
            all_horizons_ok = false;
            if (first_failed_h == null) first_failed_h = h_val;
        }

        var pfx_dig: [32]u8 = undefined;
        pfx_hasher.final(&pfx_dig);

        var per_dom: [n_doms]?DomainHorizonSummary = @splat(null);
        for (phase4_corpus.DomainKind.ALL) |dom| {
            const di = dom.idx();
            if (dom_cnt[di] == 0) continue;
            const dtoks: f64 = @floatFromInt(dom_cnt[di] * h_val);
            const dh = dom_hsum[di] / dtoks;
            const dr = dom_rsum[di] / dtoks;
            per_dom[di] = .{
                .domain = dom,
                .n_windows = dom_cnt[di],
                .hier_nll = dh,
                .rec_nll = dr,
                .rel_ppl_pct = (@exp(dr - dh) - 1.0) * 100.0,
                .worst_window_rel_ppl_pct = dom_worst_rel[di],
                .worst_window_id = dom_worst_id[di],
            };
        }

        var rprof = RolloverDriftProfile{};
        for (0..4) |pi| {
            if (c1_dnll_cnt[pi] > 0) {
                rprof.c1_phase_mean_delta_nll[pi] = c1_dnll_sum[pi] / @as(f64, @floatFromInt(c1_dnll_cnt[pi]));
            }
            if (q_cnt[pi] > 0) {
                const qf: f64 = @floatFromInt(q_cnt[pi]);
                rprof.step_quartiles_mean_delta_nll[pi] = q_dnll_sum[pi] / qf;
                rprof.step_quartiles_mean_kl[pi] = q_kl_sum[pi] / qf;
            }
        }
        if (b_bnd_cnt > 0) rprof.b_boundary_mean_delta_nll = b_bnd_sum / @as(f64, @floatFromInt(b_bnd_cnt));
        if (b_int_cnt > 0) rprof.b_interior_mean_delta_nll = b_int_sum / @as(f64, @floatFromInt(b_int_cnt));

        const r_iso: ?RouterIsolationSummary = if (has_all_fixed_router or has_all_jaccard) .{
            .free_router_rel_ppl_pct = paired_rh.micro.rel_ppl_pct,
            .fixed_router_rel_ppl_pct = if (has_all_fixed_router) (@exp((fixed_r_sum_all - fixed_h_sum_all) / tf) - 1.0) * 100.0 else paired_rh.micro.rel_ppl_pct,
            .free_router_worst_win_rel_ppl_pct = worst_rel,
            .fixed_router_worst_win_rel_ppl_pct = if (has_all_fixed_router) fixed_worst_rel else worst_rel,
            .mean_recall_jaccard = if (cmp_steps_all > 0) jacc_sum_all / @as(f64, @floatFromInt(cmp_steps_all)) else 1.0,
            .min_recall_jaccard = if (cmp_steps_all > 0) jacc_min_all else 1.0,
            .flip_step_count = flip_steps_all,
            .total_compared_steps = cmp_steps_all,
        } else null;

        const ww = per_win[worst_win_idx];
        h_reports[hi] = .{
            .horizon = h_val,
            .n_windows = trajectories.len,
            .total_tokens = total_toks,
            .prefix_target_sha256 = phase4_corpus.digestToHex(pfx_dig),
            .paired_rec_vs_hier = paired_rh,
            .paired_rec_vs_native = paired_rn,
            .paired_hier_vs_native = paired_hn,
            .mean_kl = mean_kl,
            .p95_kl = phase5_stats.quantileSorted(all_kls, 0.95),
            .max_kl = max_kl,
            .top1_agreement = top1_agree,
            .hier_nll_p50 = phase5_stats.quantileSorted(all_hnlls, 0.50),
            .hier_nll_p95 = phase5_stats.quantileSorted(all_hnlls, 0.95),
            .hier_nll_p99 = phase5_stats.quantileSorted(all_hnlls, 0.99),
            .hier_nll_max = all_hnlls[all_hnlls.len - 1],
            .rec_nll_p50 = phase5_stats.quantileSorted(all_rnlls, 0.50),
            .rec_nll_p95 = phase5_stats.quantileSorted(all_rnlls, 0.95),
            .rec_nll_p99 = phase5_stats.quantileSorted(all_rnlls, 0.99),
            .rec_nll_max = all_rnlls[all_rnlls.len - 1],
            .delta_nll_p95 = phase5_stats.quantileSorted(all_dnlls, 0.95),
            .delta_nll_p99 = phase5_stats.quantileSorted(all_dnlls, 0.99),
            .delta_nll_max = all_dnlls[all_dnlls.len - 1],
            .worst_window_rel_ppl_pct = worst_rel,
            .worst_window_id = ww.window_id,
            .worst_window_domain = ww.domain,
            .worst_window_mean_kl = ww.mean_kl,
            .worst_window_max_kl = ww.max_kl,
            .per_window = per_win,
            .per_domain = per_dom,
            .rollover_profile = rprof,
            .router_isolation = r_iso,
            .passes_point_1pct = pass_pt,
            .passes_ci95_hi_1pct = pass_ci,
            .passes_worst_window_3pct = pass_ww,
            .passes_mean_kl = pass_kl,
            .passes_top1 = pass_t1,
            .horizon_passed = h_ok,
        };
        per_win_owned = false;
        h_init += 1;

        // Add per-horizon components directly into the intersection-union gate so NO
        // intermediate horizon failure can EVER be hidden by a later horizon!
        try gate_comps.append(allocator, .{
            .name = "horizon_rel_ppl_point_and_ci",
            .kind = .nll_non_inferiority,
            .passed = pass_pt and pass_ci,
            .observed_value = paired_rh.micro.rel_ppl_pct,
            .threshold_value = thresholds.max_agg_rel_ppl_pct,
            .ci_bound = paired_rh.micro.ci95_hi_rel_ppl_pct,
            .underpowered = paired_rh.underpowered_overall,
            .required = true,
        });
        try gate_comps.append(allocator, .{
            .name = "horizon_worst_window_rel_ppl",
            .kind = .tail_nll_guard,
            .passed = pass_ww,
            .observed_value = worst_rel,
            .threshold_value = thresholds.max_worst_window_rel_ppl_pct,
            .ci_bound = worst_rel,
            .underpowered = false,
            .required = true,
        });
        try gate_comps.append(allocator, .{
            .name = "horizon_mean_kl",
            .kind = .custom,
            .passed = pass_kl,
            .observed_value = mean_kl,
            .threshold_value = thresholds.max_mean_kl,
            .ci_bound = mean_kl,
            .underpowered = false,
            .required = true,
        });
        try gate_comps.append(allocator, .{
            .name = "horizon_top1_agreement",
            .kind = .custom,
            .passed = pass_t1,
            .observed_value = top1_agree,
            .threshold_value = thresholds.min_top1_agreement,
            .ci_bound = top1_agree,
            .underpowered = false,
            .required = true,
        });
    }

    const low_enc_ok = (total_low_enc == 0);
    const non_fin_ok = (total_non_finite == 0);
    try gate_comps.append(allocator, .{
        .name = "recgen_zero_lower_enc_disp",
        .kind = .custom,
        .passed = low_enc_ok,
        .observed_value = @floatFromInt(total_low_enc),
        .threshold_value = 0.0,
        .ci_bound = 0.0,
        .underpowered = false,
        .required = true,
    });
    try gate_comps.append(allocator, .{
        .name = "recgen_zero_non_finite",
        .kind = .custom,
        .passed = non_fin_ok,
        .observed_value = @floatFromInt(total_non_finite),
        .threshold_value = 0.0,
        .ci_bound = 0.0,
        .underpowered = false,
        .required = true,
    });

    const gate_res = try phase5_stats.evaluateIntersectionUnionGate(gate_comps.items, .{
        .fail_on_underpowered = thresholds.fail_on_underpowered,
    });

    const nwf: f64 = @floatFromInt(trajectories.len);
    return .{
        .allocator = allocator,
        .prompt_len = prompt_len,
        .prompt_bucket = PromptBucket.classify(prompt_len),
        .n_windows = trajectories.len,
        .horizons = h_reports,
        .nested_prefix_verified = true,
        .first_target_mean_kl = ft_kl_sum / nwf,
        .first_target_max_kl = ft_kl_max,
        .first_target_max_abs_logit_diff = ft_ldiff_max,
        .first_target_top1_agreement = @as(f64, @floatFromInt(ft_top1_hits)) / nwf,
        .total_lower_enc_decode_dispatches = total_low_enc,
        .total_non_finite_count = total_non_finite,
        .lower_enc_passed = low_enc_ok,
        .non_finite_passed = non_fin_ok,
        .all_horizons_passed = all_horizons_ok,
        .first_failed_horizon = first_failed_h,
        .gate = gate_res,
    };
}

// ============================================================================
// 4. Closed-Loop Free-Running Greedy Stability & Repetition Detector (§8)
// ============================================================================

pub const RepetitionConfig = struct {
    min_ngram: usize = 1,
    max_ngram: usize = 16,
    /// Consecutive repeats of a single token (1-gram) that trigger stall detection.
    min_single_token_repeats: usize = 8,
    /// Consecutive repeats of an n-gram (`n >= 2`) that trigger loop detection.
    min_ngram_repeats: usize = 3,
};

pub const RepetitionReport = struct {
    detected: bool = false,
    ngram_len: usize = 0,
    repeat_count: usize = 0,
    loop_start_step: ?usize = null,
};

/// Deterministic n-gram repetition/stall detector for closed-loop free-running greedy outputs.
/// Flags consecutive cyclic loops of length `n in [min_ngram .. max_ngram]` repeating at least
/// `min_single_token_repeats` (for `n == 1`) or `min_ngram_repeats` (for `n >= 2`) times.
pub fn detectRepetitionLoop(tokens: []const u32, cfg: RepetitionConfig) RepetitionReport {
    if (tokens.len < 2 or cfg.min_ngram == 0 or cfg.max_ngram < cfg.min_ngram) return .{};

    const max_n = @min(cfg.max_ngram, tokens.len / 2);
    var n: usize = cfg.min_ngram;
    while (n <= max_n) : (n += 1) {
        const req_reps: usize = if (n == 1) cfg.min_single_token_repeats else cfg.min_ngram_repeats;
        if (req_reps < 2 or tokens.len < n * req_reps) continue;

        var start: usize = 0;
        while (start + n * req_reps <= tokens.len) : (start += 1) {
            const pat = tokens[start .. start + n];
            var reps: usize = 1;
            var pos = start + n;
            while (pos + n <= tokens.len and std.mem.eql(u32, pat, tokens[pos .. pos + n])) {
                reps += 1;
                pos += n;
            }
            if (reps >= req_reps) {
                return .{
                    .detected = true,
                    .ngram_len = n,
                    .repeat_count = reps,
                    .loop_start_step = start,
                };
            }
        }
    }
    return .{};
}

pub const FreeGreedyStopReason = enum {
    eos,
    max_new_tokens,
    repetition_stall,
    non_finite,

    pub fn name(self: FreeGreedyStopReason) []const u8 {
        return @tagName(self);
    }
};

pub const FreeGreedyRunTrace = struct {
    tokens: []const u32,
    stop_reason: FreeGreedyStopReason,
    first_token_latency_ms: f64,
    total_decode_ms: f64,
    step_latencies_ms: []const f64,
    lower_enc_decode_dispatches: u64 = 0,
};

pub const FreeGreedyPairReport = struct {
    window_id: []const u8,
    domain: phase4_corpus.DomainKind = .fineweb_edu,
    prompt_len: usize,
    exact_matched_prefix_len: usize,
    /// `null` if HierGen and RecGen emitted identical token sequences; else first step index where they differ.
    first_divergence_step: ?usize,
    hier_emitted_tokens: usize,
    rec_emitted_tokens: usize,
    native_emitted_tokens: usize = 0,
    native_direct_tok_s: f64 = 0.0,
    native_first_token_ms: f64 = 0.0,
    native_matched_prefix_vs_rec: usize = 0,
    hier_stop_reason: FreeGreedyStopReason,
    rec_stop_reason: FreeGreedyStopReason,
    hier_repetition: RepetitionReport,
    rec_repetition: RepetitionReport,
    /// Direct tokens/sec computed from ACTUAL emitted tokens (NEVER teacher-forced!).
    hier_direct_tok_s: f64,
    rec_direct_tok_s: f64,
    hier_first_token_ms: f64,
    rec_first_token_ms: f64,
    hier_step_p50_ms: f64,
    hier_step_p95_ms: f64,
    rec_step_p50_ms: f64,
    rec_step_p95_ms: f64,
    /// Pre-divergence-only KL stats (NEVER includes any step `t > first_divergence_step`!).
    pre_div_kl_steps: usize,
    pre_div_mean_kl: f64,
    pre_div_p95_kl: f64,
    pre_div_max_kl: f64,
    rec_lower_enc_decode_dispatches: u64,
    lower_enc_passed: bool,
};

fn computePercentiles(allocator: std.mem.Allocator, values: []const f64) !struct { p50: f64, p95: f64 } {
    if (values.len == 0) return .{ .p50 = 0.0, .p95 = 0.0 };
    const tmp = try allocator.dupe(f64, values);
    defer allocator.free(tmp);
    std.mem.sort(f64, tmp, {}, std.sort.asc(f64));
    return .{
        .p50 = phase5_stats.quantileSorted(tmp, 0.50),
        .p95 = phase5_stats.quantileSorted(tmp, 0.95),
    };
}

/// Analyzes a matched closed-loop free-running greedy rollout pair (`.hier_gen` vs `.rec_gen`),
/// computing exact matched prefix length, first divergence step, repetition/stall flags,
/// direct emitted-token `tok/s`, p50/p95 decode step latency, and **pre-divergence-only** KL
/// (strictly ignoring any logits or KL samples for `step > first_divergence_step` where the
/// two rollouts no longer share a causal prefix!).
pub fn analyzeFreeGreedyPair(
    allocator: std.mem.Allocator,
    window_id: []const u8,
    prompt_len: usize,
    hier: FreeGreedyRunTrace,
    rec: FreeGreedyRunTrace,
    /// Optional per-step logits for CPU testing or live analysis; only steps `<= first_divergence_step` are ever compared!
    hier_step_logits_opt: ?[]const []const f32,
    rec_step_logits_opt: ?[]const []const f32,
    /// Optional pre-computed pre-divergence KL slice (indexed by step `0..`).
    precomputed_step_kls_opt: ?[]const f64,
    rep_cfg: RepetitionConfig,
    fail_closed_on_lower_enc_disp: bool,
) !FreeGreedyPairReport {
    if (fail_closed_on_lower_enc_disp and rec.lower_enc_decode_dispatches > 0) {
        return error.LowerEncoderDispatchedInRecGen;
    }

    const min_len = @min(hier.tokens.len, rec.tokens.len);
    var matched: usize = 0;
    while (matched < min_len and hier.tokens[matched] == rec.tokens[matched]) : (matched += 1) {}

    const first_div: ?usize = if (matched == hier.tokens.len and matched == rec.tokens.len)
        null
    else
        matched;

    // Shared-history step count:
    // - For steps `0..matched-1`, both models had identical prefix AND picked the same token.
    // - At step `d = matched` (if both models emitted a token at step `d`), both models STILL had
    //   the exact same causal prefix `prompt ++ y[0..d-1]`, so their next-token distributions are
    //   strictly comparable!
    // - For ALL steps `t > d`, histories differ -> NEVER compare distributions!
    const shared_history_steps: usize = if (first_div) |d|
        (if (d < min_len) d + 1 else d)
    else
        matched;

    var kl_buf: std.ArrayList(f64) = .empty;
    defer kl_buf.deinit(allocator);

    if (hier_step_logits_opt != null and rec_step_logits_opt != null) {
        const hl = hier_step_logits_opt.?;
        const rl = rec_step_logits_opt.?;
        const n_cmp = @min(shared_history_steps, @min(hl.len, rl.len));
        try kl_buf.ensureTotalCapacity(allocator, n_cmp);
        for (0..n_cmp) |s| {
            const km = try computeExactStableKlOnly(hl[s], rl[s]);
            kl_buf.appendAssumeCapacity(km.kl_hier_rec);
        }
    } else if (precomputed_step_kls_opt) |pkls| {
        const n_cmp = @min(shared_history_steps, pkls.len);
        try kl_buf.ensureTotalCapacity(allocator, n_cmp);
        for (0..n_cmp) |s| {
            if (!std.math.isFinite(pkls[s])) return error.NonFiniteLogits;
            kl_buf.appendAssumeCapacity(@max(0.0, pkls[s]));
        }
    }

    var pre_mean_kl: f64 = 0.0;
    var pre_p95_kl: f64 = 0.0;
    var pre_max_kl: f64 = 0.0;
    if (kl_buf.items.len > 0) {
        var ks: f64 = 0.0;
        for (kl_buf.items) |kv| {
            ks += kv;
            if (kv > pre_max_kl) pre_max_kl = kv;
        }
        pre_mean_kl = ks / @as(f64, @floatFromInt(kl_buf.items.len));
        std.mem.sort(f64, kl_buf.items, {}, std.sort.asc(f64));
        pre_p95_kl = phase5_stats.quantileSorted(kl_buf.items, 0.95);
    }

    const h_lat = try computePercentiles(allocator, hier.step_latencies_ms);
    const r_lat = try computePercentiles(allocator, rec.step_latencies_ms);

    const h_tps = if (hier.total_decode_ms > 0.0)
        (@as(f64, @floatFromInt(hier.tokens.len)) * 1000.0) / hier.total_decode_ms
    else
        0.0;
    const r_tps = if (rec.total_decode_ms > 0.0)
        (@as(f64, @floatFromInt(rec.tokens.len)) * 1000.0) / rec.total_decode_ms
    else
        0.0;

    return .{
        .window_id = window_id,
        .prompt_len = prompt_len,
        .exact_matched_prefix_len = matched,
        .first_divergence_step = first_div,
        .hier_emitted_tokens = hier.tokens.len,
        .rec_emitted_tokens = rec.tokens.len,
        .hier_stop_reason = hier.stop_reason,
        .rec_stop_reason = rec.stop_reason,
        .hier_repetition = detectRepetitionLoop(hier.tokens, rep_cfg),
        .rec_repetition = detectRepetitionLoop(rec.tokens, rep_cfg),
        .hier_direct_tok_s = h_tps,
        .rec_direct_tok_s = r_tps,
        .hier_first_token_ms = hier.first_token_latency_ms,
        .rec_first_token_ms = rec.first_token_latency_ms,
        .hier_step_p50_ms = h_lat.p50,
        .hier_step_p95_ms = h_lat.p95,
        .rec_step_p50_ms = r_lat.p50,
        .rec_step_p95_ms = r_lat.p95,
        .pre_div_kl_steps = kl_buf.items.len,
        .pre_div_mean_kl = pre_mean_kl,
        .pre_div_p95_kl = pre_p95_kl,
        .pre_div_max_kl = pre_max_kl,
        .rec_lower_enc_decode_dispatches = rec.lower_enc_decode_dispatches,
        .lower_enc_passed = (rec.lower_enc_decode_dispatches == 0),
    };
}

// ============================================================================
// 5. Atomic Phase V Ledger Formatting (P5-G6)
// ============================================================================

pub fn formatRecGenLedgerRecord(
    allocator: std.mem.Allocator,
    run_id: []const u8,
    utc: []const u8,
    model_label: []const u8,
    partition: phase4_corpus.PartitionKind,
    suite_name: []const u8,
    manifest_sha: [64]u8,
    ckpt_manifest_sha: [64]u8,
    recall_k: u32,
    router_mode: generation.SparseRouterMode,
    bg_mode: generation.OneSoftmaxBgMode,
    repr_mode: generation.RecallRepresentationMode,
    lock_sha_opt: ?[64]u8,
    tf_report: *const NestedRecGenReport,
    free_pairs: []const FreeGreedyPairReport,
) ![]u8 {
    var rec: std.ArrayList(u8) = .empty;
    errdefer rec.deinit(allocator);

    try rec.appendSlice(allocator, "{\"run_id\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, run_id);
    try rec.appendSlice(allocator, ",\"gate\":\"P5-G6\",\"record_kind\":\"nested_recgen_stability\",\"utc\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, utc);
    try rec.appendSlice(allocator, ",\"model\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, model_label);
    try rec.appendSlice(allocator, ",\"partition\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, @tagName(partition));
    try rec.appendSlice(allocator, ",\"suite\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, suite_name);
    try rec.print(
        allocator,
        ",\"manifest_sha\":\"{s}\",\"ckpt_manifest_sha\":\"{s}\",\"load_drafter\":false,\"prompt_len\":{d},\"prompt_bucket\":\"{s}\",\"n_windows\":{d},\"recall_k\":{d},\"router\":\"{s}\",\"bg\":\"{s}\",\"repr\":\"{s}\"",
        .{
            manifest_sha,
            ckpt_manifest_sha,
            tf_report.prompt_len,
            tf_report.prompt_bucket.name(),
            tf_report.n_windows,
            recall_k,
            @tagName(router_mode),
            @tagName(bg_mode),
            @tagName(repr_mode),
        },
    );
    if (lock_sha_opt) |lsha| {
        try rec.print(allocator, ",\"promotion_lock_sha256\":\"{s}\"", .{lsha});
    }

    try rec.print(
        allocator,
        ",\"lower_enc_disp\":{d},\"non_finite_count\":{d},\"nested_prefix_verified\":{},\"first_target\":{{\"mean_kl\":{d:.6},\"max_kl\":{d:.6},\"max_abs_logit_diff\":{d:.6},\"top1_agree\":{d:.4}}},\"horizons\":[",
        .{
            tf_report.total_lower_enc_decode_dispatches,
            tf_report.total_non_finite_count,
            tf_report.nested_prefix_verified,
            tf_report.first_target_mean_kl,
            tf_report.first_target_max_kl,
            tf_report.first_target_max_abs_logit_diff,
            tf_report.first_target_top1_agreement,
        },
    );
    for (tf_report.horizons, 0..) |hr, i| {
        if (i > 0) try rec.append(allocator, ',');
        const m = hr.paired_rec_vs_hier.micro;
        try rec.print(
            allocator,
            "{{\"h\":{d},\"prefix_target_sha\":\"{s}\",\"hier_nll\":{d:.6},\"rec_nll\":{d:.6},\"d_bar_nats\":{d:.6},\"rel_ppl_pct\":{d:.4},\"ci95_lo_rel_ppl_pct\":{d:.4},\"ci95_hi_rel_ppl_pct\":{d:.4},\"worst_win_rel_ppl_pct\":{d:.4},\"worst_win_id\":",
            .{
                hr.horizon,
                hr.prefix_target_sha256,
                m.native_nll,
                m.candidate_nll,
                m.d_bar_nats,
                m.rel_ppl_pct,
                m.ci95_lo_rel_ppl_pct,
                m.ci95_hi_rel_ppl_pct,
                hr.worst_window_rel_ppl_pct,
            },
        );
        try serve.template.appendJsonQuotedString(&rec, allocator, hr.worst_window_id);
        try rec.print(
            allocator,
            ",\"worst_win_domain\":\"{s}\",\"worst_win_mean_kl\":{d:.6},\"worst_win_max_kl\":{d:.6},\"mean_kl\":{d:.6},\"p95_kl\":{d:.6},\"max_kl\":{d:.6},\"top1\":{d:.4},\"rec_nll_p95\":{d:.4},\"rec_nll_p99\":{d:.4},\"rec_nll_max\":{d:.4},\"delta_nll_p95\":{d:.4},\"per_domain\":{{",
            .{
                @tagName(hr.worst_window_domain),
                hr.worst_window_mean_kl,
                hr.worst_window_max_kl,
                hr.mean_kl,
                hr.p95_kl,
                hr.max_kl,
                hr.top1_agreement,
                hr.rec_nll_p95,
                hr.rec_nll_p99,
                hr.rec_nll_max,
                hr.delta_nll_p95,
            },
        );
        var dom_first = true;
        for (hr.per_domain) |maybe_ds| {
            if (maybe_ds) |ds| {
                if (!dom_first) try rec.append(allocator, ',');
                dom_first = false;
                try rec.print(
                    allocator,
                    "\"{s}\":{{\"n\":{d},\"hier_nll\":{d:.6},\"rec_nll\":{d:.6},\"rel_ppl_pct\":{d:.4},\"worst_win_rel_ppl_pct\":{d:.4},\"worst_win_id\":",
                    .{ @tagName(ds.domain), ds.n_windows, ds.hier_nll, ds.rec_nll, ds.rel_ppl_pct, ds.worst_window_rel_ppl_pct },
                );
                try serve.template.appendJsonQuotedString(&rec, allocator, ds.worst_window_id);
                try rec.append(allocator, '}');
            }
        }
        try rec.appendSlice(allocator, "},\"top_outliers\":[");
        const top_k = @min(hr.per_window.len, 5);
        if (top_k > 0) {
            const sorted_w = try allocator.dupe(WindowHorizonSummary, hr.per_window);
            defer allocator.free(sorted_w);
            std.mem.sort(WindowHorizonSummary, sorted_w, {}, struct {
                fn gt(_: void, a: WindowHorizonSummary, b: WindowHorizonSummary) bool {
                    return a.rel_ppl_pct > b.rel_ppl_pct;
                }
            }.gt);
            for (sorted_w[0..top_k], 0..) |ow, oi| {
                if (oi > 0) try rec.append(allocator, ',');
                try rec.appendSlice(allocator, "{\"window_id\":");
                try serve.template.appendJsonQuotedString(&rec, allocator, ow.window_id);
                try rec.print(
                    allocator,
                    ",\"domain\":\"{s}\",\"hier_nll\":{d:.6},\"rec_nll\":{d:.6},\"rel_ppl_pct\":{d:.4},\"mean_kl\":{d:.6},\"max_kl\":{d:.6},\"top1\":{d:.4}",
                    .{ @tagName(ow.domain), ow.hier_nll, ow.rec_nll, ow.rel_ppl_pct, ow.mean_kl, ow.max_kl, ow.top1_agreement },
                );
                if (ow.router_jaccard_mean) |rj| {
                    try rec.print(allocator, ",\"router_jaccard_mean\":{d:.6}", .{rj});
                }
                if (ow.fixed_router_rel_ppl_pct) |frp| {
                    try rec.print(allocator, ",\"fixed_router_rel_ppl_pct\":{d:.4}", .{frp});
                }
                try rec.append(allocator, '}');
            }
        }
        const rp = hr.rollover_profile;
        try rec.print(
            allocator,
            "],\"rollover_profile\":{{\"c1_phase_dnll\":[{d:.6},{d:.6},{d:.6},{d:.6}],\"b_boundary_dnll\":{d:.6},\"b_interior_dnll\":{d:.6},\"quartile_dnll\":[{d:.6},{d:.6},{d:.6},{d:.6}],\"quartile_kl\":[{d:.6},{d:.6},{d:.6},{d:.6}]}}",
            .{
                rp.c1_phase_mean_delta_nll[0],
                rp.c1_phase_mean_delta_nll[1],
                rp.c1_phase_mean_delta_nll[2],
                rp.c1_phase_mean_delta_nll[3],
                rp.b_boundary_mean_delta_nll,
                rp.b_interior_mean_delta_nll,
                rp.step_quartiles_mean_delta_nll[0],
                rp.step_quartiles_mean_delta_nll[1],
                rp.step_quartiles_mean_delta_nll[2],
                rp.step_quartiles_mean_delta_nll[3],
                rp.step_quartiles_mean_kl[0],
                rp.step_quartiles_mean_kl[1],
                rp.step_quartiles_mean_kl[2],
                rp.step_quartiles_mean_kl[3],
            },
        );
        if (hr.router_isolation) |ri| {
            try rec.print(
                allocator,
                ",\"router_isolation\":{{\"free_rel_ppl_pct\":{d:.4},\"fixed_rel_ppl_pct\":{d:.4},\"free_worst_win_pct\":{d:.4},\"fixed_worst_win_pct\":{d:.4},\"mean_jaccard\":{d:.6},\"min_jaccard\":{d:.6},\"flip_steps\":{d},\"compared_steps\":{d}}}",
                .{
                    ri.free_router_rel_ppl_pct,
                    ri.fixed_router_rel_ppl_pct,
                    ri.free_router_worst_win_rel_ppl_pct,
                    ri.fixed_router_worst_win_rel_ppl_pct,
                    ri.mean_recall_jaccard,
                    ri.min_recall_jaccard,
                    ri.flip_step_count,
                    ri.total_compared_steps,
                },
            );
        }
        try rec.print(allocator, ",\"passed\":{}}}", .{hr.horizon_passed});
    }
    try rec.appendSlice(allocator, "],\"free_greedy\":[");
    for (free_pairs, 0..) |fp, i| {
        if (i > 0) try rec.append(allocator, ',');
        try rec.appendSlice(allocator, "{\"window_id\":");
        try serve.template.appendJsonQuotedString(&rec, allocator, fp.window_id);
        try rec.print(
            allocator,
            ",\"domain\":\"{s}\",\"matched_prefix\":{d},\"first_div_step\":",
            .{ @tagName(fp.domain), fp.exact_matched_prefix_len },
        );
        if (fp.first_divergence_step) |d| {
            try rec.print(allocator, "{d}", .{d});
        } else {
            try rec.appendSlice(allocator, "null");
        }
        try rec.print(
            allocator,
            ",\"hier_emitted\":{d},\"rec_emitted\":{d},\"hier_stop\":\"{s}\",\"rec_stop\":\"{s}\",\"hier_rep_loop\":{},\"rec_rep_loop\":{},\"hier_tok_s\":{d:.3},\"rec_tok_s\":{d:.3},\"hier_ttft_ms\":{d:.2},\"rec_ttft_ms\":{d:.2},\"rec_p50_ms\":{d:.3},\"rec_p95_ms\":{d:.3},\"pre_div_kl_steps\":{d},\"pre_div_mean_kl\":{d:.6},\"pre_div_max_kl\":{d:.6},\"lower_enc_disp\":{d}}}",
            .{
                fp.hier_emitted_tokens,
                fp.rec_emitted_tokens,
                fp.hier_stop_reason.name(),
                fp.rec_stop_reason.name(),
                fp.hier_repetition.detected,
                fp.rec_repetition.detected,
                fp.hier_direct_tok_s,
                fp.rec_direct_tok_s,
                fp.hier_first_token_ms,
                fp.rec_first_token_ms,
                fp.rec_step_p50_ms,
                fp.rec_step_p95_ms,
                fp.pre_div_kl_steps,
                fp.pre_div_mean_kl,
                fp.pre_div_max_kl,
                fp.rec_lower_enc_decode_dispatches,
            },
        );
    }
    try rec.print(
        allocator,
        "],\"gate_passed\":{},\"status\":\"{s}\"}}",
        .{ tf_report.gate.overall_passed, if (tf_report.gate.overall_passed) "PASS" else "FAIL" },
    );

    return rec.toOwnedSlice(allocator);
}

// ============================================================================
// 6. Metal GPU Runner (`--phase5-mode g6_recgen`)
// ============================================================================

pub const G6RecGenCliConfig = struct {
    hf_dir: []const u8 = "zig-out/hf-cache/Qwen3.8-27B",
    manifest_path: ?[]const u8 = null,
    p4_base_dir: []const u8 = "zig-out/hf-cache/refract-phase4",
    suite_name: []const u8 = "1k",
    partition: phase4_corpus.PartitionKind = .development,
    promotion_lock_path: ?[]const u8 = null,
    photon_rfrt_path: ?[]const u8 = null,
    native_hint8_rfrt_path: ?[]const u8 = null,
    ledger_out_path: []const u8 = DEFAULT_PHASE5_LEDGER_PATH,
    run_id: []const u8 = "p5_g6_recgen",
    model_label: []const u8 = "p5_photon",
    horizons_csv: []const u8 = "64,256,512,1024,2048",
    horizons_explicit: bool = false,
    free_greedy_max_new: usize = 256,
    free_greedy_windows: usize = 4,
    eval_windows_limit: usize = 0,
    max_context_tokens: usize = 4096,
    recall_k: u32 = 16,
    bg_mode: generation.OneSoftmaxBgMode = .hier_adaptive,
    bg_log_w_bias: f32 = 0.0,
    bg_adaptive_top_m: u32 = 32,
    router_mode: generation.SparseRouterMode = .mean_key_q,
    router_refresh_interval: u32 = 16,
    router_inv_temp: f32 = 4.0,
    router_hybrid_alpha: f32 = 0.5,
    router_min_layer_frac: f32 = 0.35,
    use_fused_hint8_decode: bool = true,
    recall_repr_mode: generation.RecallRepresentationMode = .compressed_kv_int8,
    recall_halo_blocks: u32 = 1,
    recall_kv_cache_cap_mib: u32 = 256,
    native_kv_precision: metal.KvPrecision = .f32,
    native_prefill_chunk: usize = 0,
    bootstrap_replicates: usize = phase5_stats.DEFAULT_BOOTSTRAP_REPLICATES,
    seed: u64 = DEFAULT_RECGEN_SEED,
    thresholds: NestedRecGenThresholds = .{},
    rep_cfg: RepetitionConfig = .{},
    load_drafter: bool = false,
    p5_prefill_mode: generation.session.Phase5PrefillMode = .legacy_swa,
    p5_group_q: u32 = 32,
    p5_swa_w: ?u32 = null,
    p5_pin_sink_blocks: u32 = 1,
    p5_router_mode: generation.session.Phase5RouterMode = .legacy,
    p5_cache_policy: generation.session.Phase5CachePolicy = .recency_ring,
    p5_miss_policy: ?generation.session.CompressedKvMissPolicy = null,
    p5_max_visits: u32 = 256,
    p5_adaptive_k_min: u32 = 0,
    p5_adaptive_k_max: u32 = 0,
    p5_adaptive_mass_thresh: f32 = 0.0,
    p5_query_pool_len: u32 = 8,
    p5_max_bg_nodes: u32 = 64,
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
    include_assistant_eos: bool = false,
    measurement_mode: []const u8 = "direct_monotonic",
    build_git_sha: ?[]const u8 = null,
    build_flags: ?[]const u8 = null,
    binary_path: ?[]const u8 = null,
    source_manifest_path: ?[]const u8 = null,
    dev_selection_criterion: []const u8 = "",
    release_lower_enc_weights: bool = false,
    /// Strictly opt-in dev diagnostic (`--p6-recgen-diagnose-router`): records HierGen active recall
    /// blocks per step and replays a paired `fixed_step_trace` RecGen rollout to separate recursive
    /// bottleneck drift from router-selection flips. Rejected unconditionally in locked/confirmation mode.
    diagnose_router_isolation: bool = false,
};

fn findAddedTokenId(bpe: *const model.BpeTokenizer, content: []const u8) ?u32 {
    for (bpe.added_tokens) |at| {
        if (std.mem.eql(u8, at.content, content)) return at.id;
    }
    return null;
}

fn isStopToken(tok: u32, eos_opt: ?u32, im_end_opt: ?u32) bool {
    if (eos_opt) |e| if (tok == e) return true;
    if (im_end_opt) |ie| if (tok == ie) return true;
    return false;
}

const SimpleWindow = struct {
    window_id: []u8,
    group_id: []u8,
    domain: phase4_corpus.DomainKind,
    tokens: []u32,
    prompt_len: usize,
    cont_len: usize,
    is_contiguous: bool = true,

    fn deinit(self: *SimpleWindow, allocator: std.mem.Allocator) void {
        allocator.free(self.window_id);
        allocator.free(self.group_id);
        allocator.free(self.tokens);
    }
};

fn phase6DomainToP4(d: phase6_corpus.Phase6Domain) phase4_corpus.DomainKind {
    return switch (d) {
        .fineweb_edu => .fineweb_edu,
        .dolma_books, .scientific_papers => .dolma_prose,
        .code => .code,
        .math => .math,
        .chat => .chat,
        .multilingual => .multilingual,
    };
}

fn peekRecGenManifestSchemaVersion(allocator: std.mem.Allocator, io: Io, man_path: []const u8) !u32 {
    const raw = try Io.Dir.cwd().readFileAlloc(io, man_path, allocator, .unlimited);
    defer allocator.free(raw);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidManifest;
    const sv = parsed.value.object.get("schema_version") orelse return 2;
    return switch (sv) {
        .integer => |iv| std.math.cast(u32, iv) orelse return error.InvalidManifest,
        else => return error.InvalidManifest,
    };
}

fn verifyG6OperatingPointMatchesLock(op: phase5_lock.OperatingPointLock, cfg: G6RecGenCliConfig) !void {
    if (op.load_drafter or cfg.load_drafter) return error.DrafterMustBeDisabled;
    const eff_swa: u32 = cfg.p5_swa_w orelse 128;
    const eff_miss = phase5_lock.resolveEffectiveMissPolicyName(
        cfg.p5_prefill_mode,
        cfg.p5_router_mode,
        cfg.p5_cache_policy,
        cfg.p5_miss_policy,
    );
    const eff_mass_milli = try phase5_lock.encodeAdaptiveMassThresholdMilli(cfg.p5_adaptive_mass_thresh);
    const eff_adaptive_policy = try phase5_lock.resolveAdaptivePolicyName(
        @tagName(cfg.p5_router_mode),
        cfg.p5_adaptive_k_min,
        cfg.p5_adaptive_k_max,
        eff_mass_milli,
    );
    const rt_op = phase5_lock.OperatingPointLock{
        .prefill_mode = @tagName(cfg.p5_prefill_mode),
        .decode_mode = "rec_gen",
        .swa_window = eff_swa,
        .block_size = 16,
        .recall_k = cfg.recall_k,
        .adaptive_policy = eff_adaptive_policy,
        .adaptive_k_min = cfg.p5_adaptive_k_min,
        .adaptive_k_max = cfg.p5_adaptive_k_max,
        .adaptive_mass_threshold_milli = eff_mass_milli,
        .router_mode = @tagName(cfg.router_mode),
        .router_refresh_interval = cfg.router_refresh_interval,
        .router_inv_temp_milli = try phase5_lock.roundMilliChecked(cfg.router_inv_temp),
        .router_hybrid_alpha_milli = try phase5_lock.roundMilliChecked(cfg.router_hybrid_alpha),
        .router_min_layer_frac_milli = try phase5_lock.roundMilliChecked(cfg.router_min_layer_frac),
        .bg_mode = @tagName(cfg.bg_mode),
        .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
        .bg_log_w_bias_milli = try phase5_lock.roundMilliChecked(cfg.bg_log_w_bias),
        .recall_repr_mode = @tagName(cfg.recall_repr_mode),
        .recall_halo_blocks = cfg.recall_halo_blocks,
        .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
        .native_kv_precision = @tagName(cfg.native_kv_precision),
        .native_prefill_chunk = std.math.cast(u32, cfg.native_prefill_chunk) orelse return error.InvalidPromotionLock,
        .weight_quantization = "hint8_pc",
        .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
        .recgen_cadence = 4,
        .seed = cfg.seed,
        .measurement_mode = cfg.measurement_mode,
        .load_drafter = cfg.load_drafter,
        .p5_group_q = cfg.p5_group_q,
        .p5_router_mode = @tagName(cfg.p5_router_mode),
        .p5_cache_policy = @tagName(cfg.p5_cache_policy),
        .p5_miss_policy = eff_miss,
        .pinned_sink_blocks = cfg.p5_pin_sink_blocks,
        .max_visited_nodes = cfg.p5_max_visits,
        .max_bg_nodes = cfg.p5_max_bg_nodes,
        .query_pool_len = cfg.p5_query_pool_len,
        .phase5_oracle_mode = "none",
        .include_assistant_eos = cfg.include_assistant_eos,
        .release_lower_enc_weights = cfg.release_lower_enc_weights,
    };
    return phase5_lock.verifyOperatingPointMatchesLock(op, rt_op);
}

fn peekRecGenLockSchemaVersion(allocator: std.mem.Allocator, io: Io, lock_path: []const u8) !u32 {
    const raw = try Io.Dir.cwd().readFileAlloc(io, lock_path, allocator, .unlimited);
    defer allocator.free(raw);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidPromotionLock;
    const sv = parsed.value.object.get("schema_version") orelse return 1;
    return switch (sv) {
        .integer => |iv| std.math.cast(u32, iv) orelse return error.InvalidPromotionLock,
        else => return error.InvalidPromotionLock,
    };
}

/// Validates G6 confirmation policy before GPU work starts.
pub fn validateG6RunPolicy(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: G6RecGenCliConfig,
    assets_opt: ?phase5_corpus.ChatAssetHashes,
) !?[64]u8 {
    if (cfg.load_drafter) return error.DrafterMustBeDisabled;
    try validatePhase5LedgerPath(cfg.ledger_out_path);
    if (cfg.diagnose_router_isolation and (cfg.partition == .confirmation or cfg.promotion_lock_path != null or std.mem.endsWith(u8, cfg.ledger_out_path, "phase5_ledger.jsonl") or std.mem.endsWith(u8, cfg.ledger_out_path, "phase6_ledger.jsonl"))) {
        return error.DiagnosticModeForbiddenInConfirmation;
    }

    if (cfg.partition == .confirmation) {
        if (cfg.eval_windows_limit != 0) return error.IncompleteConfirmationSubsetForbidden;
        const lock_path = cfg.promotion_lock_path orelse return error.ConfirmationRequiresPromotionLock;
        const lock_schema_ver = try peekRecGenLockSchemaVersion(allocator, io, lock_path);
        if (lock_schema_ver == phase6_lock.PROMOTION_LOCK_SCHEMA_VERSION_V3) {
            try phase6_lock.validatePhase6LedgerPath(cfg.ledger_out_path);
            var lock_v3 = try phase6_lock.loadAndVerifyPhase6LockFile(allocator, io, lock_path);
            defer lock_v3.deinit();

            const build_sha = cfg.build_git_sha orelse return error.MissingBuildIdentity;
            const build_fl = cfg.build_flags orelse return error.MissingBuildIdentity;
            const bin_path = cfg.binary_path orelse return error.MissingBuildIdentity;
            const src_path = cfg.source_manifest_path orelse return error.CorpusIdentityMismatch;
            const bin_sha = try phase3_eval.hashFileHex(allocator, io, bin_path);
            const src_sha = try phase3_eval.hashFileHex(allocator, io, src_path);

            var nat_full_sha = lock_v3.spec.native_rfrt_full_sha256;
            var nat_man_sha = lock_v3.spec.native_rfrt_manifest_sha256;
            if (cfg.native_hint8_rfrt_path) |npath| {
                const nid = try phase5_lock.computeRfrtIdentity(allocator, io, npath);
                nat_full_sha = nid.full_sha256;
                nat_man_sha = nid.manifest_sha256;
            }
            var cand_full_sha = lock_v3.spec.candidate_rfrt_full_sha256;
            var cand_man_sha = lock_v3.spec.candidate_rfrt_manifest_sha256;
            if (cfg.photon_rfrt_path) |ppath| {
                const pid = try phase5_lock.computeRfrtIdentity(allocator, io, ppath);
                cand_full_sha = pid.full_sha256;
                cand_man_sha = pid.manifest_sha256;
            }

            const tok_sha = if (assets_opt) |a| a.tokenizer_sha256 else lock_v3.spec.tokenizer_sha256;
            const tok_cfg_sha = if (assets_opt) |a| a.tokenizer_config_sha256 else lock_v3.spec.tokenizer_config_sha256;
            const chat_tpl_sha = if (assets_opt) |a| a.chat_template_sha256 else lock_v3.spec.chat_template_sha256;

            const man_path = cfg.manifest_path orelse try std.fmt.allocPrint(allocator, "{s}/manifests/dev_manifest.json", .{cfg.p4_base_dir});
            defer if (cfg.manifest_path == null) allocator.free(man_path);
            var holdout_data = try phase6_lock.computePhase6HoldoutSuiteLockEntries(
                allocator,
                io,
                man_path,
                &.{cfg.suite_name},
                cfg.include_assistant_eos,
                phase6_lock.DEFAULT_NATIVE_F32_MAX_PROMPT_LEN,
            );
            defer holdout_data.deinit(allocator);
            const su_actual = holdout_data.entries[0];

            var bound_suite_opt: ?phase6_lock.SuiteLockEntryV3 = null;
            for (lock_v3.spec.required_suites) |su| {
                if (std.mem.eql(u8, su.suite_name, cfg.suite_name)) {
                    bound_suite_opt = su;
                    break;
                }
            }
            const bound_su = bound_suite_opt orelse return error.SuiteNotBoundInLock;
            const primary_comp = if (std.mem.eql(u8, bound_su.primary_native_kv_precision, "f32"))
                lock_v3.spec.native_f32
            else
                lock_v3.spec.native_i8;
            const active_nat_comp: phase6_lock.NativeComparatorLock = if (cfg.native_hint8_rfrt_path != null) .{
                .kv_precision = @tagName(cfg.native_kv_precision),
                .prefill_chunk = std.math.cast(u32, cfg.native_prefill_chunk) orelse return error.NativeComparatorMismatch,
                .batch_size = 1,
                .load_drafter = cfg.load_drafter,
                .load_mtp = false,
                .max_verify_tokens = 1,
                .weight_quantization = "hint8",
            } else primary_comp;

            if (cfg.max_context_tokens > lock_v3.spec.op.max_context) {
                return error.OperatingPointMismatch;
            }
            const eff_meas_mode: []const u8 = if (std.mem.eql(u8, cfg.measurement_mode, "direct_monotonic"))
                "isolated_gpu_lock"
            else
                cfg.measurement_mode;
            const eff_swa: u32 = cfg.p5_swa_w orelse 512;
            const eff_miss = phase5_lock.resolveEffectiveMissPolicyName(
                cfg.p5_prefill_mode,
                cfg.p5_router_mode,
                cfg.p5_cache_policy,
                cfg.p5_miss_policy,
            );
            const eff_mass_milli = try phase5_lock.encodeAdaptiveMassThresholdMilli(cfg.p5_adaptive_mass_thresh);
            const eff_adaptive_policy = if (cfg.p5_adaptive_k_max == 0 and cfg.p5_adaptive_k_min == 0 and eff_mass_milli == 0)
                phase5_lock.ADAPTIVE_POLICY_FIXED
            else
                try phase5_lock.resolveAdaptivePolicyName(
                    @tagName(cfg.p5_router_mode),
                    cfg.p5_adaptive_k_min,
                    cfg.p5_adaptive_k_max,
                    eff_mass_milli,
                );
            const turn_trig_csv = try phase6_lock.formatCanonicalTokenIdsCsv(allocator, cfg.p6_causal_turn_trigger_tokens);
            defer allocator.free(turn_trig_csv);
            const sketch_cfg = if (cfg.router_mode == .p6_g2b_ckv_i8)
                try std.fmt.allocPrint(
                    allocator,
                    "sb={d},alpha={d},tau={d},kmin={d},acov={d},slack={d}",
                    .{
                        cfg.p6_router_subblock_count,
                        cfg.p6_router_shortlist_alpha,
                        try phase6_lock.roundMilliStrict(cfg.p6_router_submodular_tau),
                        cfg.p6_router_k_min,
                        try phase6_lock.roundMilliStrict(cfg.p6_router_adaptive_cov_thresh),
                        try phase6_lock.roundMilliStrict(cfg.p6_router_evicted_slack_bias),
                    },
                )
            else
                try allocator.dupe(u8, "none");
            defer allocator.free(sketch_cfg);
            const sketch_ver: []const u8 = if (cfg.router_mode == .p6_g2b_ckv_i8) "p6_g2b_ckv_i8_v1" else "none";

            const rt_op = phase6_lock.OperatingPointLockV3{
                .adaptive_k_max = cfg.p5_adaptive_k_max,
                .adaptive_k_min = cfg.p5_adaptive_k_min,
                .adaptive_mass_thresh_milli = eff_mass_milli,
                .adaptive_policy = eff_adaptive_policy,
                .batch_size = 1,
                .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
                .bg_log_w_bias_milli = try phase6_lock.roundMilliStrict(cfg.bg_log_w_bias),
                .bg_mode = @tagName(cfg.bg_mode),
                .block_size = 16,
                .decode_mode = "rec_gen_single_token",
                .load_drafter = cfg.load_drafter,
                .load_mtp = false,
                .max_context = lock_v3.spec.op.max_context,
                .max_verify_tokens = 1,
                .measurement_mode = eff_meas_mode,
                .p5_cache_policy = @tagName(cfg.p5_cache_policy),
                .p5_group_q = cfg.p5_group_q,
                .p5_max_bg_nodes = cfg.p5_max_bg_nodes,
                .p5_max_visits = cfg.p5_max_visits,
                .p5_miss_policy = eff_miss,
                .p5_pin_sink_blocks = cfg.p5_pin_sink_blocks,
                .p5_query_pool_len = cfg.p5_query_pool_len,
                .p5_router_mode = @tagName(cfg.p5_router_mode),
                .p6_causal_turn_trigger_enabled = cfg.p6_causal_turn_trigger_tokens.len > 0,
                .p6_causal_turn_trigger_tokens_csv = turn_trig_csv,
                .p6_prefill_route_q = cfg.p6_prefill_route_q,
                .p6_router_sticky_beta_milli = try phase6_lock.roundMilliStrict(cfg.p6_router_sticky_beta),
                .p6_router_sticky_gamma_milli = try phase6_lock.roundMilliStrict(cfg.p6_router_sticky_gamma),
                .p6_router_xlayer_alpha_milli = try phase6_lock.roundMilliStrict(cfg.p6_router_xlayer_alpha),
                .prefill_mode = @tagName(cfg.p5_prefill_mode),
                .recall_halo_blocks = cfg.recall_halo_blocks,
                .recall_k = cfg.recall_k,
                .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
                .recall_repr_mode = @tagName(cfg.recall_repr_mode),
                .recgen_cadence = 4,
                .release_lower_enc_weights = cfg.release_lower_enc_weights,
                .retain_encoder_for_multiturn = false,
                .router_artifact_sha256 = "none",
                .router_inv_temp_milli = try phase6_lock.roundMilliStrict(cfg.router_inv_temp),
                .router_min_layer_frac_milli = try phase6_lock.roundMilliStrict(cfg.router_min_layer_frac),
                .router_mode = @tagName(cfg.router_mode),
                .router_refresh_interval = cfg.router_refresh_interval,
                .router_sketch_config = sketch_cfg,
                .router_sketch_version = sketch_ver,
                .seed = cfg.seed,
                .strict_causal_invariance = true,
                .swa_window = eff_swa,
                .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
                .weight_quantization = "hint8_pc",
            };
            const eff_dev_crit = if (cfg.dev_selection_criterion.len > 0)
                cfg.dev_selection_criterion
            else
                lock_v3.spec.dev_selection_criterion;

            const ticket = try phase6_lock.verifyPhase6ConfirmationRuntime(&lock_v3, &.{
                .phase = .confirmation,
                .partition = .holdout,
                .oracle_audit = .{
                    .sparse_router_mode = cfg.router_mode,
                    .recall_repr_mode = cfg.recall_repr_mode,
                    .has_fixed_step_trace = cfg.diagnose_router_isolation,
                },
                .build_git_sha = build_sha,
                .build_flags = build_fl,
                .binary_sha256 = bin_sha,
                .native_rfrt_full_sha256 = nat_full_sha,
                .native_rfrt_manifest_sha256 = nat_man_sha,
                .candidate_rfrt_full_sha256 = cand_full_sha,
                .candidate_rfrt_manifest_sha256 = cand_man_sha,
                .tokenizer_sha256 = tok_sha,
                .tokenizer_config_sha256 = tok_cfg_sha,
                .chat_template_sha256 = chat_tpl_sha,
                .chat_format_version = phase5_corpus.QWEN38_CHAT_FORMAT_VERSION,
                .include_assistant_eos = cfg.include_assistant_eos,
                .dev_selection_criterion = eff_dev_crit,
                .source_manifest_sha256 = src_sha,
                .holdout_manifest_sha256 = holdout_data.holdout_manifest_sha256,
                .tokens_bin_sha256 = holdout_data.tokens_bin_sha256,
                .role_masks_bin_sha256 = holdout_data.role_masks_bin_sha256,
                .active_native_comparator = active_nat_comp,
                .capability = lock_v3.spec.capability,
                .needle = lock_v3.spec.needle,
                .op = rt_op,
                .suite_name = cfg.suite_name,
                .actual_window_count = su_actual.window_count,
                .actual_prompt_len = su_actual.prompt_len,
                .actual_cont_len = su_actual.cont_len,
                .actual_suite_include_assistant_eos = su_actual.include_assistant_eos,
                .actual_role_mask_sha256 = su_actual.role_mask_sha256,
                .actual_combined_window_sha256 = su_actual.combined_window_sha256,
                .actual_combined_prompt_sha256 = su_actual.combined_prompt_sha256,
                .actual_combined_target_sha256 = su_actual.combined_target_sha256,
                .eval_windows_limit = cfg.eval_windows_limit,
                .per_domain_limit = 0,
                .run_id = cfg.run_id,
                .ledger_path = cfg.ledger_out_path,
            });
            if (try phase5_lock.ledgerContainsRunId(allocator, io, cfg.ledger_out_path, cfg.run_id)) {
                return error.DuplicateLedgerRunId;
            }
            return ticket.lock_canonical_sha256;
        }

        var lock = try phase5_lock.loadAndVerifyPromotionLockFile(allocator, io, lock_path);
        defer lock.deinit();

        try phase5_lock.verifyOptionalBuildIdentity(allocator, io, &lock.spec, cfg.build_git_sha, cfg.build_flags, cfg.binary_path);
        try verifyG6OperatingPointMatchesLock(lock.spec.op, cfg);
        if (!phase5_lock.matchesExpectedRunId(lock.spec.expected_run_id, cfg.run_id)) {
            return error.RunIdMismatch;
        }
        if (!std.mem.eql(u8, lock.spec.expected_ledger_path, cfg.ledger_out_path)) {
            return error.LedgerPathMismatch;
        }
        if (try phase5_lock.ledgerContainsRunId(allocator, io, cfg.ledger_out_path, cfg.run_id)) {
            return error.DuplicateLedgerRunId;
        }
        if (assets_opt) |assets| {
            if (!std.mem.eql(u8, &lock.spec.tokenizer_sha256, &assets.tokenizer_sha256)) return error.TokenizerHashMismatch;
            if (!std.mem.eql(u8, &lock.spec.tokenizer_config_sha256, &assets.tokenizer_config_sha256)) return error.TokenizerConfigHashMismatch;
            if (!std.mem.eql(u8, &lock.spec.chat_template_sha256, &assets.chat_template_sha256)) return error.ChatTemplateHashMismatch;
        }
        if (cfg.photon_rfrt_path) |ppath| {
            const pid = try phase5_lock.computeRfrtIdentity(allocator, io, ppath);
            if (!std.mem.eql(u8, &lock.spec.candidate_rfrt_full_sha256, &pid.full_sha256)) return error.CandidateCheckpointFullShaMismatch;
            if (!std.mem.eql(u8, &lock.spec.candidate_rfrt_manifest_sha256, &pid.manifest_sha256)) return error.CandidateCheckpointManifestShaMismatch;
        }
        if (cfg.native_hint8_rfrt_path) |npath| {
            const nid = try phase5_lock.computeRfrtIdentity(allocator, io, npath);
            if (!std.mem.eql(u8, &lock.spec.native_rfrt_full_sha256, &nid.full_sha256)) return error.NativeCheckpointFullShaMismatch;
            if (!std.mem.eql(u8, &lock.spec.native_rfrt_manifest_sha256, &nid.manifest_sha256)) return error.NativeCheckpointManifestShaMismatch;
        }
        return lock.canonical_sha256;
    }
    return null;
}

/// CLI entrypoint for `--phase5-mode g6_recgen` (P5-G6 Nested RecGen vs HierGen & Free-Greedy Stability).
pub fn runG6RecGenCli(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: G6RecGenCliConfig,
    out: *Io.Writer,
) !void {
    const ppath = cfg.photon_rfrt_path orelse return error.NoModelConfigured;
    const assets = try phase5_corpus.hashQwen38TokenizerAssets(allocator, io, cfg.hf_dir);
    const lock_sha_opt = try validateG6RunPolicy(allocator, io, cfg, assets);

    var loaded_lock_opt: ?phase5_lock.LoadedPromotionLock = null;
    defer if (loaded_lock_opt) |*lk| lk.deinit();
    var loaded_lock_v3_opt: ?phase6_lock.LoadedPhase6Lock = null;
    defer if (loaded_lock_v3_opt) |*lk| lk.deinit();
    var confirm_ticket_opt: ?phase5_lock.VerifiedConfirmationTicket = null;
    if (cfg.partition == .confirmation) {
        if (cfg.eval_windows_limit != 0) return error.IncompleteConfirmationSubsetForbidden;
        const lock_path = cfg.promotion_lock_path orelse return error.ConfirmationRequiresPromotionLock;
        const lock_schema_ver = try peekRecGenLockSchemaVersion(allocator, io, lock_path);
        if (lock_schema_ver == phase6_lock.PROMOTION_LOCK_SCHEMA_VERSION_V3) {
            loaded_lock_v3_opt = try phase6_lock.loadAndVerifyPhase6LockFile(allocator, io, lock_path);
            const lk = &loaded_lock_v3_opt.?;
            var bound_opt: ?phase6_lock.SuiteLockEntryV3 = null;
            for (lk.spec.required_suites) |su| {
                if (std.mem.eql(u8, su.suite_name, cfg.suite_name)) {
                    bound_opt = su;
                    break;
                }
            }
            const bound = bound_opt orelse return error.SuiteNotBoundInLock;
            confirm_ticket_opt = .{
                .lock_canonical_sha256 = lk.canonical_sha256,
                .confirm_manifest_sha256 = lk.spec.holdout_manifest_sha256,
                .suite_name = bound.suite_name,
                .window_count = bound.window_count,
                .role_mask_sha256 = bound.role_mask_sha256,
                .combined_window_sha256 = bound.combined_window_sha256,
                .combined_prompt_sha256 = bound.combined_prompt_sha256,
                .combined_target_sha256 = bound.combined_target_sha256,
                .run_id = cfg.run_id,
            };
        } else {
            loaded_lock_opt = try phase5_lock.loadAndVerifyPromotionLockFile(allocator, io, lock_path);
            const lk = &loaded_lock_opt.?;
            const bound = lk.findSuite(cfg.suite_name) orelse return error.SuiteNotBoundInLock;
            confirm_ticket_opt = .{
                .lock_canonical_sha256 = lk.canonical_sha256,
                .confirm_manifest_sha256 = lk.spec.confirm_manifest_sha256,
                .suite_name = bound.suite_name,
                .window_count = bound.window_count,
                .role_mask_sha256 = bound.role_mask_sha256,
                .combined_window_sha256 = bound.combined_window_sha256,
                .combined_prompt_sha256 = bound.combined_prompt_sha256,
                .combined_target_sha256 = bound.combined_target_sha256,
                .run_id = cfg.run_id,
            };
        }
    }

    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.hf_dir});
    defer allocator.free(tok_path);
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited);
    defer allocator.free(tok_bytes);
    var bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes);
    defer bpe.deinit();
    const eos_opt = bpe.eosId();
    const im_end_opt = findAddedTokenId(&bpe, "<|im_end|>");

    const man_path = cfg.manifest_path orelse try std.fmt.allocPrint(allocator, "{s}/manifests/dev_manifest.json", .{cfg.p4_base_dir});
    defer if (cfg.manifest_path == null) allocator.free(man_path);

    // Load suite (Schema v4 Phase VI -> Schema v3 Phase V -> Schema v2 Phase IV, strictly fail-closed on holdout/confirmation).
    var wins: std.ArrayList(SimpleWindow) = .empty;
    defer {
        for (wins.items) |*w| w.deinit(allocator);
        wins.deinit(allocator);
    }
    var manifest_sha: [64]u8 = @splat('0');

    const schema_ver = try peekRecGenManifestSchemaVersion(allocator, io, man_path);
    if (schema_ver == phase6_corpus.PHASE6_SCHEMA_VERSION) {
        const allow_holdout = (cfg.partition == .confirmation and confirm_ticket_opt != null);
        const p6_wins = try phase6_corpus.loadPhase6ManifestSuite(allocator, io, man_path, cfg.suite_name, allow_holdout);
        defer {
            for (p6_wins) |*w| w.deinit(allocator);
            allocator.free(p6_wins);
        }
        manifest_sha = try phase3_eval.hashFileHex(allocator, io, man_path);
        for (p6_wins) |w| {
            try wins.append(allocator, .{
                .window_id = try allocator.dupe(u8, w.window_id),
                .group_id = try allocator.dupe(u8, if (w.group_keys.len > 0) w.group_keys else w.window_id),
                .domain = phase6DomainToP4(w.domain),
                .tokens = try allocator.dupe(u32, w.tokens),
                .prompt_len = w.prompt_len,
                .cont_len = w.cont_len,
                .is_contiguous = (w.packing == .contiguous),
            });
        }
    } else if (schema_ver == phase5_corpus.PHASE5_SCHEMA_VERSION) {
        var suite = try phase5_corpus.loadPhase5EvalSuite(
            allocator,
            io,
            man_path,
            cfg.suite_name,
            assets,
            if (cfg.partition == .confirmation) .confirmation_eval else .dev_tuning,
            if (confirm_ticket_opt) |*tk| tk else null,
        );
        defer suite.deinit();
        manifest_sha = suite.manifest_sha256;
        for (suite.windows) |w| {
            try wins.append(allocator, .{
                .window_id = try allocator.dupe(u8, w.window_id),
                .group_id = try allocator.dupe(u8, w.window_id),
                .domain = w.domain,
                .tokens = try allocator.dupe(u32, w.tokens),
                .prompt_len = w.prompt_len,
                .cont_len = w.cont_len,
                .is_contiguous = (w.packing == .contiguous),
            });
        }
    } else {
        if (cfg.partition == .confirmation) return error.ConfirmationRequiresPromotionLock;
        var suite4 = try phase4_corpus.loadFrozenEvalSuite(allocator, io, man_path, cfg.suite_name, &assets.tokenizer_sha256, .{
            .allow_confirmation = false,
        });
        defer suite4.deinit();
        manifest_sha = suite4.manifest_sha256;
        for (suite4.windows) |w| {
            try wins.append(allocator, .{
                .window_id = try allocator.dupe(u8, w.window_id),
                .group_id = try allocator.dupe(u8, w.window_id),
                .domain = w.domain,
                .tokens = try allocator.dupe(u32, w.tokens),
                .prompt_len = w.prompt_len,
                .cont_len = w.cont_len,
                .is_contiguous = !w.is_packed,
            });
        }
    }

    if (wins.items.len == 0) return error.EmptyWindowSet;
    const n_wins = if (cfg.eval_windows_limit > 0 and cfg.eval_windows_limit < wins.items.len and cfg.partition != .confirmation)
        cfg.eval_windows_limit
    else
        wins.items.len;

    const req_horizons = try parseNestedHorizonsCsv(allocator, cfg.horizons_csv);
    defer allocator.free(req_horizons);

    // Explicit contiguous repartitioning when `--p5-recgen-horizons` requests `max_req > cont_len`
    // (e.g. `H=64,256,512,1024,2048` on Phase VI contiguous `4k`/`16k` windows with default `cont_len=512`).
    const max_req_h = req_horizons[req_horizons.len - 1];
    if (cfg.horizons_explicit and max_req_h > wins.items[0].cont_len) {
        const orig_p = wins.items[0].prompt_len;
        const orig_c = wins.items[0].cont_len;
        for (wins.items[0..n_wins]) |*w| {
            const sp = try repartitionContiguousWindowForHorizon(w.prompt_len, w.cont_len, w.tokens.len, w.is_contiguous, max_req_h);
            w.prompt_len = sp.prompt_len;
            w.cont_len = sp.cont_len;
        }
        try out.print(
            "  [P6-G5.1] Repartitioned {d} contiguous windows for explicit max_H={d}: prompt_len={d} -> {d}, cont_len={d} -> {d}\n",
            .{ n_wins, max_req_h, orig_p, wins.items[0].prompt_len, orig_c, wins.items[0].cont_len },
        );
    }

    // Resolve nested horizons without silent truncation: explicit `--p5-recgen-horizons`
    // fails closed if ANY requested horizon exceeds `cont_len` or `max_context_tokens`.
    const cont_len = wins.items[0].cont_len;
    const p_len = wins.items[0].prompt_len;
    const active_h = try resolveNestedHorizons(
        allocator,
        req_horizons,
        cfg.horizons_explicit,
        p_len,
        cont_len,
        cfg.max_context_tokens,
    );
    defer allocator.free(active_h);
    const max_h = active_h[active_h.len - 1];

    // Explicitly validate no silent truncation on EVERY window!
    for (wins.items[0..n_wins]) |w| {
        try validateNoSilentTruncation(w.prompt_len, max_h, w.tokens.len, cfg.max_context_tokens);
        if (cfg.free_greedy_max_new > 0) {
            if (w.prompt_len + cfg.free_greedy_max_new > cfg.max_context_tokens) {
                return error.SilentTruncationForbidden;
            }
        }
    }

    var ts_buf: [32]u8 = undefined;
    const utc = utcNowIso8601(&ts_buf);

    try out.print(
        "\n=== REFRACT Phase V P5-G6 Nested RecGen vs HierGen & Free-Greedy Stability | run_id={s} | suite={s} ({d}w, p={d} bucket={s}, max_H={d}, free_new={d}, load_drafter=false) ===\n",
        .{ cfg.run_id, cfg.suite_name, n_wins, p_len, PromptBucket.classify(p_len).name(), max_h, cfg.free_greedy_max_new },
    );
    try out.flush();

    // Precompute deterministic domain-stratified free-greedy window indices (shared by Native, HierGen, RecGen).
    const win_domains = try allocator.alloc(phase4_corpus.DomainKind, n_wins);
    defer allocator.free(win_domains);
    for (wins.items[0..n_wins], 0..) |w, wi| win_domains[wi] = w.domain;
    const free_win_indices = try selectStratifiedWindowIndices(allocator, win_domains, cfg.free_greedy_windows);
    defer allocator.free(free_win_indices);

    var device = try Device.initDefault();
    defer device.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    // Optional Native reference on identical trajectories (Part A teacher-forced + Part B free-greedy),
    // executed and completely freed BEFORE uploading PHOTON weights so both 27B models are NEVER resident simultaneously!
    const NativeFreeRec = struct {
        tokens: []u32,
        direct_tok_s: f64,
        ttft_ms: f64,
    };
    var native_step_nlls_all: ?[][]f64 = null;
    defer if (native_step_nlls_all) |arr| {
        for (arr) |s| allocator.free(s);
        allocator.free(arr);
    };
    var native_free_all: ?[]NativeFreeRec = null;
    defer if (native_free_all) |arr| {
        for (arr) |r| allocator.free(r.tokens);
        allocator.free(arr);
    };
    if (cfg.native_hint8_rfrt_path) |npath| {
        var q38_kernels = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_kernels.deinit();
        var int8_kernels = try Int8KernelLib.init(&device);
        defer int8_kernels.deinit();
        var loaded_nat = try qwen38.loadQ38pToMetal(allocator, io, &device, npath, .{
            .verify_checksum = false,
            .load_hybrid_coarse = false,
            .load_mtp = false,
            .load_vision = false,
            .load_drafter = false,
        });
        defer loaded_nat.deinit();
        const pref_chunk: usize = if (cfg.native_prefill_chunk > 0) cfg.native_prefill_chunk else 512;
        var sess_nat = try qwen38.Qwen38MetalSession.init(allocator, &device, &photon_kernels, &q38_kernels, &int8_kernels, &loaded_nat.weights, .{
            .max_seq = cfg.max_context_tokens,
            .max_prefill_chunk = pref_chunk,
            .kv_precision = cfg.native_kv_precision,
            .use_wy_prefill = true,
            .max_verify_tokens = 1,
        });
        defer sess_nat.deinit();

        const nat_arr = try allocator.alloc([]f64, n_wins);
        var ni_init: usize = 0;
        errdefer {
            for (nat_arr[0..ni_init]) |s| allocator.free(s);
            allocator.free(nat_arr);
        }
        for (wins.items[0..n_wins], 0..) |w, wi| {
            const pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);
            sess_nat.reset();
            var lg = try sess_nat.prefill(w.tokens[0..w.prompt_len]);
            const cont = w.tokens[w.prompt_len .. w.prompt_len + max_h];
            nat_arr[wi] = try allocator.alloc(f64, max_h);
            ni_init += 1;
            for (0..max_h) |s| {
                nat_arr[wi][s] = try nllFromLogitsChecked(lg, cont[s]);
                if (s + 1 < max_h) lg = try sess_nat.decodeStep(cont[s]);
            }
        }
        native_step_nlls_all = nat_arr;

        const n_free_nat = free_win_indices.len;
        if (cfg.free_greedy_max_new > 0 and n_free_nat > 0) {
            const nf_arr = try allocator.alloc(NativeFreeRec, n_free_nat);
            var nf_init: usize = 0;
            errdefer {
                for (nf_arr[0..nf_init]) |r| allocator.free(r.tokens);
                allocator.free(nf_arr);
            }
            for (free_win_indices, 0..) |win_idx, wi| {
                const w = wins.items[win_idx];
                const pool = metal.c_abi.refract_metal_autorelease_pool_push();
                defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);
                sess_nat.reset();
                const tp0 = nowNs();
                var lg = try sess_nat.prefill(w.tokens[0..w.prompt_len]);
                const pref_ms = elapsedMs(tp0);
                var n_toks: std.ArrayList(u32) = .empty;
                errdefer n_toks.deinit(allocator);
                var ttft_ms = pref_ms;
                const td0 = nowNs();
                for (0..cfg.free_greedy_max_new) |s| {
                    const tok = try greedyArgmaxChecked(lg);
                    if (s == 0) ttft_ms = pref_ms + elapsedMs(td0);
                    if (isStopToken(tok, eos_opt, im_end_opt)) break;
                    try n_toks.append(allocator, tok);
                    if (s + 1 < cfg.free_greedy_max_new) lg = try sess_nat.decodeStep(tok);
                }
                const dec_ms = elapsedMs(td0);
                const tps = if (dec_ms > 0.0) (@as(f64, @floatFromInt(n_toks.items.len)) * 1000.0) / dec_ms else 0.0;
                nf_arr[wi] = .{
                    .tokens = try n_toks.toOwnedSlice(allocator),
                    .direct_tok_s = tps,
                    .ttft_ms = ttft_ms,
                };
                nf_init += 1;
            }
            native_free_all = nf_arr;
        }
    }

    // Now upload PHOTON candidate weights & sessions after Native GPU memory has been released!
    var file = try Io.Dir.cwd().openFile(io, ppath, .{ .mode = .read_only });
    defer file.close(io);
    const stat = try file.stat(io);
    const raw_map = try std.posix.mmap(null, @intCast(stat.size), .{ .READ = true }, .{ .TYPE = .SHARED }, file.handle, 0);
    defer std.posix.munmap(raw_map);

    var reader = try model.CheckpointReader.openBorrowed(allocator, raw_map);
    defer reader.deinit();
    const ckpt_manifest_sha = phase4_corpus.digestToHex(reader.validated.sha256);
    var gpu_w = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    var sess_hier = try MetalSession.init(allocator, &device, &photon_kernels, &gpu_w, .{
        .mode = .hier_gen,
        .max_context_tokens = cfg.max_context_tokens,
        .eos_token_id = im_end_opt orelse eos_opt,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = cfg.recall_k,
        .one_softmax_bg_mode = cfg.bg_mode,
        .bg_log_w_bias = cfg.bg_log_w_bias,
        .sparse_router_mode = cfg.router_mode,
        .router_seed = cfg.seed,
        .router_refresh_interval = cfg.router_refresh_interval,
        .router_inv_temp = cfg.router_inv_temp,
        .router_hybrid_alpha = cfg.router_hybrid_alpha,
        .router_min_layer_frac = cfg.router_min_layer_frac,
        .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
        .recall_repr_mode = cfg.recall_repr_mode,
        .recall_halo_blocks = cfg.recall_halo_blocks,
        .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
        .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
        .phase5_prefill_mode = cfg.p5_prefill_mode,
        .prefill_group_q = cfg.p5_group_q,
        .local_swa_window_override = cfg.p5_swa_w,
        .p5_pin_sink_blocks = cfg.p5_pin_sink_blocks,
        .p5_router_mode = cfg.p5_router_mode,
        .p5_cache_policy = cfg.p5_cache_policy,
        .compressed_kv_miss_policy = cfg.p5_miss_policy,
        .p5_max_visited_nodes = cfg.p5_max_visits,
        .p5_adaptive_k_min = cfg.p5_adaptive_k_min,
        .p5_adaptive_k_max = cfg.p5_adaptive_k_max,
        .p5_adaptive_mass_thresh = cfg.p5_adaptive_mass_thresh,
        .p5_query_pool_len = cfg.p5_query_pool_len,
        .p5_max_bg_nodes = cfg.p5_max_bg_nodes,
        .p6_router_subblock_count = cfg.p6_router_subblock_count,
        .p6_router_shortlist_alpha = cfg.p6_router_shortlist_alpha,
        .p6_router_submodular_tau = cfg.p6_router_submodular_tau,
        .p6_router_adaptive_cov_thresh = cfg.p6_router_adaptive_cov_thresh,
        .p6_router_k_min = cfg.p6_router_k_min,
        .p6_router_evicted_slack_bias = cfg.p6_router_evicted_slack_bias,
        .p6_causal_turn_trigger_tokens = cfg.p6_causal_turn_trigger_tokens,
        .p6_router_sticky_gamma = cfg.p6_router_sticky_gamma,
        .p6_router_sticky_beta = cfg.p6_router_sticky_beta,
        .p6_router_xlayer_alpha = cfg.p6_router_xlayer_alpha,
        .p6_prefill_route_q = cfg.p6_prefill_route_q,
        .p6_shortlist_resident_backfill = cfg.p6_shortlist_resident_backfill,
        .p6_norm_resident_only = cfg.p6_norm_resident_only,
        .p6_sticky_resident_only = cfg.p6_sticky_resident_only,
        .p6_retention_policy = cfg.p6_retention_policy,
        .p7_sdpa_opt_stage = cfg.p7_sdpa_opt_stage,
        .p7_profile_prefill_stages = cfg.p7_profile_prefill_stages,
        .p7_fast_prefill = cfg.p7_fast_prefill,
        .p6_bg_expand_budget = cfg.p6_bg_expand_budget,
        .p6_decode_router_refresh = cfg.p6_decode_router_refresh,
    });
    defer sess_hier.deinit();

    var sess_rec = try MetalSession.init(allocator, &device, &photon_kernels, &gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = cfg.max_context_tokens,
        .eos_token_id = im_end_opt orelse eos_opt,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = cfg.recall_k,
        .one_softmax_bg_mode = cfg.bg_mode,
        .bg_log_w_bias = cfg.bg_log_w_bias,
        .sparse_router_mode = cfg.router_mode,
        .router_seed = cfg.seed,
        .router_refresh_interval = cfg.router_refresh_interval,
        .router_inv_temp = cfg.router_inv_temp,
        .router_hybrid_alpha = cfg.router_hybrid_alpha,
        .router_min_layer_frac = cfg.router_min_layer_frac,
        .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
        .recall_repr_mode = cfg.recall_repr_mode,
        .recall_halo_blocks = cfg.recall_halo_blocks,
        .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
        .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
        .phase5_prefill_mode = cfg.p5_prefill_mode,
        .prefill_group_q = cfg.p5_group_q,
        .local_swa_window_override = cfg.p5_swa_w,
        .p5_pin_sink_blocks = cfg.p5_pin_sink_blocks,
        .p5_router_mode = cfg.p5_router_mode,
        .p5_cache_policy = cfg.p5_cache_policy,
        .compressed_kv_miss_policy = cfg.p5_miss_policy,
        .p5_max_visited_nodes = cfg.p5_max_visits,
        .p5_adaptive_k_min = cfg.p5_adaptive_k_min,
        .p5_adaptive_k_max = cfg.p5_adaptive_k_max,
        .p5_adaptive_mass_thresh = cfg.p5_adaptive_mass_thresh,
        .p5_query_pool_len = cfg.p5_query_pool_len,
        .p5_max_bg_nodes = cfg.p5_max_bg_nodes,
        .p6_router_subblock_count = cfg.p6_router_subblock_count,
        .p6_router_shortlist_alpha = cfg.p6_router_shortlist_alpha,
        .p6_router_submodular_tau = cfg.p6_router_submodular_tau,
        .p6_router_adaptive_cov_thresh = cfg.p6_router_adaptive_cov_thresh,
        .p6_router_k_min = cfg.p6_router_k_min,
        .p6_router_evicted_slack_bias = cfg.p6_router_evicted_slack_bias,
        .p6_causal_turn_trigger_tokens = cfg.p6_causal_turn_trigger_tokens,
        .p6_router_sticky_gamma = cfg.p6_router_sticky_gamma,
        .p6_router_sticky_beta = cfg.p6_router_sticky_beta,
        .p6_router_xlayer_alpha = cfg.p6_router_xlayer_alpha,
        .p6_prefill_route_q = cfg.p6_prefill_route_q,
        .p6_shortlist_resident_backfill = cfg.p6_shortlist_resident_backfill,
        .p6_norm_resident_only = cfg.p6_norm_resident_only,
        .p6_sticky_resident_only = cfg.p6_sticky_resident_only,
        .p6_retention_policy = cfg.p6_retention_policy,
        .p7_sdpa_opt_stage = cfg.p7_sdpa_opt_stage,
        .p7_profile_prefill_stages = cfg.p7_profile_prefill_stages,
        .p7_fast_prefill = cfg.p7_fast_prefill,
        .p6_bg_expand_budget = cfg.p6_bg_expand_budget,
        .p6_decode_router_refresh = cfg.p6_decode_router_refresh,
    });
    defer sess_rec.deinit();

    // Part A: Teacher-forced nested horizons on IDENTICAL histories per window
    const trajs = try allocator.alloc(WindowNestedTrajectory, n_wins);
    defer allocator.free(trajs);
    const h_nll_bufs = try allocator.alloc([]f64, n_wins);
    const r_nll_bufs = try allocator.alloc([]f64, n_wins);
    const kl_bufs = try allocator.alloc([]f64, n_wins);
    const t1_bufs = try allocator.alloc([]bool, n_wins);
    const f_nll_bufs: ?[][]f64 = if (cfg.diagnose_router_isolation) try allocator.alloc([]f64, n_wins) else null;
    const jacc_bufs: ?[][]f64 = if (cfg.diagnose_router_isolation) try allocator.alloc([]f64, n_wins) else null;
    var t_init: usize = 0;
    defer {
        for (0..t_init) |i| {
            allocator.free(h_nll_bufs[i]);
            allocator.free(r_nll_bufs[i]);
            allocator.free(kl_bufs[i]);
            allocator.free(t1_bufs[i]);
            if (f_nll_bufs) |fb| allocator.free(fb[i]);
            if (jacc_bufs) |jb| allocator.free(jb[i]);
        }
        allocator.free(h_nll_bufs);
        allocator.free(r_nll_bufs);
        allocator.free(kl_bufs);
        allocator.free(t1_bufs);
        if (f_nll_bufs) |fb| allocator.free(fb);
        if (jacc_bufs) |jb| allocator.free(jb);
    }

    for (wins.items[0..n_wins], 0..) |w, wi| {
        const pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

        const prompt = w.tokens[0..w.prompt_len];
        const cont = w.tokens[w.prompt_len .. w.prompt_len + max_h];

        sess_hier.gpu_stats.reset();
        sess_rec.gpu_stats.reset();
        if (cfg.diagnose_router_isolation) {
            try sess_hier.setLayerTraceRecording(true);
            try sess_rec.setLayerTraceRecording(true);
        }
        defer if (cfg.diagnose_router_isolation) {
            sess_hier.setLayerTraceRecording(false) catch {};
            sess_rec.setLayerTraceRecording(false) catch {};
        };

        try sess_hier.prefill(prompt);
        try sess_rec.prefill(prompt);
        _ = sess_rec.releaseLowerEncoders();
        const gs_post_pref = sess_rec.gpu_stats;
        var rec_post_prefill_snap: ?metal.photon_runtime.MetalCausalSessionSnapshot = if (cfg.diagnose_router_isolation)
            try sess_rec.captureCausalSnapshot(allocator)
        else
            null;
        defer if (rec_post_prefill_snap) |*snap| snap.deinit();

        h_nll_bufs[wi] = try allocator.alloc(f64, max_h);
        r_nll_bufs[wi] = try allocator.alloc(f64, max_h);
        kl_bufs[wi] = try allocator.alloc(f64, max_h);
        t1_bufs[wi] = try allocator.alloc(bool, max_h);
        if (f_nll_bufs) |fb| fb[wi] = try allocator.alloc(f64, max_h);
        if (jacc_bufs) |jb| jb[wi] = try allocator.alloc(f64, max_h);
        t_init += 1;

        var hier_layer_trace = metal.photon_runtime.RecordedLayerBlockTrace.init(allocator, sess_hier.numFullAttnLayers());
        defer hier_layer_trace.deinit();

        var ft_m: StepDistributionMetrics = undefined;
        for (0..max_h) |s| {
            const hl = try sess_hier.nextLogits();
            const rl = try sess_rec.nextLogits();
            const sm = try computeExactStableKlAndNll(hl, rl, cont[s]);
            if (s == 0) ft_m = sm;
            h_nll_bufs[wi][s] = sm.hier_nll;
            r_nll_bufs[wi][s] = sm.rec_nll;
            kl_bufs[wi][s] = sm.kl_hier_rec;
            t1_bufs[wi][s] = sm.top1_agree;
            if (cfg.diagnose_router_isolation) {
                const n_layers = sess_hier.numFullAttnLayers();
                if (n_layers > 0 and n_layers == sess_rec.numFullAttnLayers()) {
                    var jacc_sum: f64 = 0.0;
                    for (0..n_layers) |li| {
                        jacc_sum += computeRecallBlockJaccard(
                            sess_hier.activeRecallBlocksForLayer(li),
                            sess_rec.activeRecallBlocksForLayer(li),
                        );
                    }
                    jacc_bufs.?[wi][s] = jacc_sum / @as(f64, @floatFromInt(n_layers));
                } else {
                    jacc_bufs.?[wi][s] = computeRecallBlockJaccard(
                        sess_hier.activeRecallBlocks(),
                        sess_rec.activeRecallBlocks(),
                    );
                }
                const step_pos: usize = if (s == 0) w.prompt_len - 1 else w.prompt_len + s - 1;
                try sess_hier.captureCurrentLayerTraceStep(step_pos, s == 0, &hier_layer_trace);
            }
            if (s + 1 < max_h) {
                _ = try sess_hier.stepForcedToken(cont[s]);
                _ = try sess_rec.stepForcedToken(cont[s]);
            }
        }

        const gs_dec = try metal.photon_runtime.MetalGpuStats.diffChecked(sess_rec.gpu_stats, gs_post_pref);
        const low_delta = gs_dec.lower_encoder_decode_dispatches;

        if (cfg.diagnose_router_isolation) {
            // Restore exact post-prefill/post-release `sess_rec` state, then replay per-layer
            // `hier_layer_trace` across all full-attention layers strictly on decode!
            try sess_rec.restoreCausalSnapshot(&rec_post_prefill_snap.?);
            const saved_router_mode = sess_rec.config.sparse_router_mode;
            const saved_p5_router_mode = sess_rec.config.p5_router_mode;
            defer {
                sess_rec.setFixedLayerStepTrace(null);
                sess_rec.config.sparse_router_mode = saved_router_mode;
                sess_rec.config.p5_router_mode = saved_p5_router_mode;
            }
            sess_rec.config.sparse_router_mode = .fixed_trace;
            sess_rec.config.p5_router_mode = .legacy;
            sess_rec.setFixedLayerStepTrace(&hier_layer_trace);
            sess_rec.fixed_step_trace_cursor = 1;
            for (0..max_h) |s| {
                const fl = try sess_rec.nextLogits();
                f_nll_bufs.?[wi][s] = try nllFromLogitsChecked(fl, cont[s]);
                if (s + 1 < max_h) {
                    _ = try sess_rec.stepForcedToken(cont[s]);
                }
            }
        }

        trajs[wi] = .{
            .window_id = w.window_id,
            .group_id = w.group_id,
            .domain = w.domain,
            .prompt_len = w.prompt_len,
            .target_tokens = cont,
            .hier_step_nlls = h_nll_bufs[wi],
            .rec_step_nlls = r_nll_bufs[wi],
            .native_step_nlls = if (native_step_nlls_all) |na| na[wi] else null,
            .step_kls = kl_bufs[wi],
            .step_top1_agree = t1_bufs[wi],
            .first_target_kl = ft_m.kl_hier_rec,
            .first_target_max_abs_logit_diff = ft_m.max_abs_logit_diff,
            .first_target_top1_agree = ft_m.top1_agree,
            .first_target_hier_nll = ft_m.hier_nll,
            .first_target_rec_nll = ft_m.rec_nll,
            .fixed_router_rec_step_nlls = if (f_nll_bufs) |fb| fb[wi] else null,
            .step_recall_jaccard = if (jacc_bufs) |jb| jb[wi] else null,
            .lower_enc_decode_dispatches = low_delta,
        };
    }

    var tf_report = try evaluateNestedRecGenTrajectories(
        allocator,
        trajs,
        active_h,
        cfg.max_context_tokens,
        cfg.thresholds,
        .{
            .replicates = cfg.bootstrap_replicates,
            .seed = cfg.seed,
        },
    );
    defer tf_report.deinit();

    for (tf_report.horizons) |hr| {
        const m = hr.paired_rec_vs_hier.micro;
        try out.print(
            "  [TF H={d: >4}] HierNLL={d:.5} RecNLL={d:.5} RelPPL={d:.3}% [95%CI {d:.3}..{d:.3}%] worst_w={d:.3}% ({s}/{s}) | KL={d:.5} (p95={d:.5} max={d:.4}) | top1={d:.2}% | {s}\n",
            .{
                hr.horizon,
                m.native_nll,
                m.candidate_nll,
                m.rel_ppl_pct,
                m.ci95_lo_rel_ppl_pct,
                m.ci95_hi_rel_ppl_pct,
                hr.worst_window_rel_ppl_pct,
                hr.worst_window_id,
                @tagName(hr.worst_window_domain),
                hr.mean_kl,
                hr.p95_kl,
                hr.max_kl,
                hr.top1_agreement * 100.0,
                if (hr.horizon_passed) "PASS" else "FAIL",
            },
        );
        if (hr.router_isolation) |ri| {
            try out.print(
                "    [Router-Iso H={d}] free={d:.3}% (worst={d:.3}%) vs fixed_trace={d:.3}% (worst={d:.3}%) | jaccard={d:.4} (min={d:.4}, flips={d}/{d})\n",
                .{
                    hr.horizon,
                    ri.free_router_rel_ppl_pct,
                    ri.free_router_worst_win_rel_ppl_pct,
                    ri.fixed_router_rel_ppl_pct,
                    ri.fixed_router_worst_win_rel_ppl_pct,
                    ri.mean_recall_jaccard,
                    ri.min_recall_jaccard,
                    ri.flip_step_count,
                    ri.total_compared_steps,
                },
            );
        }
    }

    // Part B: Closed-loop free-running greedy generation (NO teacher forcing!, domain-stratified across present domains)
    const n_free = free_win_indices.len;
    var free_reports: std.ArrayList(FreeGreedyPairReport) = .empty;
    defer free_reports.deinit(allocator);

    if (cfg.free_greedy_max_new > 0 and n_free > 0) {
        const h_toks = try allocator.alloc(u32, cfg.free_greedy_max_new);
        defer allocator.free(h_toks);
        const r_toks = try allocator.alloc(u32, cfg.free_greedy_max_new);
        defer allocator.free(r_toks);
        const h_lats = try allocator.alloc(f64, cfg.free_greedy_max_new);
        defer allocator.free(h_lats);
        const r_lats = try allocator.alloc(f64, cfg.free_greedy_max_new);
        defer allocator.free(r_lats);
        const pre_kls = try allocator.alloc(f64, cfg.free_greedy_max_new);
        defer allocator.free(pre_kls);

        for (free_win_indices, 0..) |win_idx, fwi| {
            const w = wins.items[win_idx];
            const pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

            const prompt = w.tokens[0..w.prompt_len];
            sess_hier.gpu_stats.reset();
            sess_rec.gpu_stats.reset();

            const th_p0 = nowNs();
            try sess_hier.prefill(prompt);
            const h_pref_ms = elapsedMs(th_p0);

            const tr_p0 = nowNs();
            try sess_rec.prefill(prompt);
            _ = sess_rec.releaseLowerEncoders();
            const r_pref_ms = elapsedMs(tr_p0);
            const low_before = sess_rec.gpu_stats.lower_encoder_decode_dispatches;

            var h_done = false;
            var r_done = false;
            var h_cnt: usize = 0;
            var r_cnt: usize = 0;
            var h_stop: FreeGreedyStopReason = .max_new_tokens;
            var r_stop: FreeGreedyStopReason = .max_new_tokens;
            var h_ttft_ms: f64 = h_pref_ms;
            var r_ttft_ms: f64 = r_pref_ms;
            var h_dec_ms: f64 = 0.0;
            var r_dec_ms: f64 = 0.0;
            var still_aligned = true;
            var pre_kl_cnt: usize = 0;

            for (0..cfg.free_greedy_max_new) |step| {
                if (h_done and r_done) break;

                var hl_opt: ?[]const f32 = null;
                var rl_opt: ?[]const f32 = null;
                var h_tok: u32 = 0;
                var r_tok: u32 = 0;

                if (!h_done) {
                    const t0 = nowNs();
                    const hl = try sess_hier.nextLogits();
                    hl_opt = hl;
                    h_tok = try greedyArgmaxChecked(hl);
                    const dt = elapsedMs(t0);
                    if (step == 0) h_ttft_ms = h_pref_ms + dt;
                    h_lats[h_cnt] = dt;
                    h_dec_ms += dt;
                }
                if (!r_done) {
                    const t0 = nowNs();
                    const rl = try sess_rec.nextLogits();
                    rl_opt = rl;
                    r_tok = try greedyArgmaxChecked(rl);
                    const dt = elapsedMs(t0);
                    if (step == 0) r_ttft_ms = r_pref_ms + dt;
                    r_lats[r_cnt] = dt;
                    r_dec_ms += dt;
                }

                // Compute pre-divergence-only KL STRICTLY while histories are identical!
                if (still_aligned and hl_opt != null and rl_opt != null) {
                    const km = try computeExactStableKlOnly(hl_opt.?, rl_opt.?);
                    pre_kls[pre_kl_cnt] = km.kl_hier_rec;
                    pre_kl_cnt += 1;
                    if (h_tok != r_tok) still_aligned = false;
                } else {
                    still_aligned = false;
                }

                // Advance each model independently using its OWN greedy token (closed-loop, NO forcing!).
                if (!h_done) {
                    if (isStopToken(h_tok, eos_opt, im_end_opt)) {
                        h_stop = .eos;
                        h_done = true;
                        if (cfg.release_lower_enc_weights and fwi + 1 == n_free) {
                            _ = gpu_w.releaseLowerEncoders();
                        }
                    } else {
                        h_toks[h_cnt] = h_tok;
                        h_cnt += 1;
                        if (step + 1 < cfg.free_greedy_max_new) {
                            const t0 = nowNs();
                            _ = try sess_hier.stepForcedToken(h_tok);
                            const dt = elapsedMs(t0);
                            h_lats[h_cnt - 1] += dt;
                            h_dec_ms += dt;
                        }
                    }
                }
                if (!r_done) {
                    if (isStopToken(r_tok, eos_opt, im_end_opt)) {
                        r_stop = .eos;
                        r_done = true;
                    } else {
                        r_toks[r_cnt] = r_tok;
                        r_cnt += 1;
                        if (step + 1 < cfg.free_greedy_max_new) {
                            const t0 = nowNs();
                            _ = try sess_rec.stepForcedToken(r_tok);
                            const dt = elapsedMs(t0);
                            r_lats[r_cnt - 1] += dt;
                            r_dec_ms += dt;
                        }
                    }
                }
            }

            const low_delta = sess_rec.gpu_stats.lower_encoder_decode_dispatches -| low_before;
            var pair_rep = try analyzeFreeGreedyPair(
                allocator,
                w.window_id,
                w.prompt_len,
                .{
                    .tokens = h_toks[0..h_cnt],
                    .stop_reason = h_stop,
                    .first_token_latency_ms = h_ttft_ms,
                    .total_decode_ms = h_dec_ms,
                    .step_latencies_ms = h_lats[0..h_cnt],
                },
                .{
                    .tokens = r_toks[0..r_cnt],
                    .stop_reason = r_stop,
                    .first_token_latency_ms = r_ttft_ms,
                    .total_decode_ms = r_dec_ms,
                    .step_latencies_ms = r_lats[0..r_cnt],
                    .lower_enc_decode_dispatches = low_delta,
                },
                null,
                null,
                pre_kls[0..pre_kl_cnt],
                cfg.rep_cfg,
                cfg.thresholds.fail_closed_on_lower_enc_disp,
            );
            pair_rep.domain = w.domain;
            if (native_free_all) |nfa| {
                const nf_rec = nfa[fwi];
                pair_rep.native_emitted_tokens = nf_rec.tokens.len;
                pair_rep.native_direct_tok_s = nf_rec.direct_tok_s;
                pair_rep.native_first_token_ms = nf_rec.ttft_ms;
                const mn_len = @min(nf_rec.tokens.len, r_cnt);
                var nm: usize = 0;
                while (nm < mn_len and nf_rec.tokens[nm] == r_toks[nm]) : (nm += 1) {}
                pair_rep.native_matched_prefix_vs_rec = nm;
            }
            try free_reports.append(allocator, pair_rep);

            try out.print(
                "  [Free-Greedy {s}] matched_pfx={d} first_div={any} | emitted H={d} R={d} | rep_loop R={} | direct_tok/s R={d:.2} | ttft={d:.1}ms p50={d:.2}ms p95={d:.2}ms | pre_div_KL={d:.5} ({d} steps) | low_enc={d}\n",
                .{
                    pair_rep.window_id,
                    pair_rep.exact_matched_prefix_len,
                    pair_rep.first_divergence_step,
                    pair_rep.hier_emitted_tokens,
                    pair_rep.rec_emitted_tokens,
                    pair_rep.rec_repetition.detected,
                    pair_rep.rec_direct_tok_s,
                    pair_rep.rec_first_token_ms,
                    pair_rep.rec_step_p50_ms,
                    pair_rep.rec_step_p95_ms,
                    pair_rep.pre_div_mean_kl,
                    pair_rep.pre_div_kl_steps,
                    pair_rep.rec_lower_enc_decode_dispatches,
                },
            );
        }
    }

    const line = try formatRecGenLedgerRecord(
        allocator,
        cfg.run_id,
        utc,
        cfg.model_label,
        cfg.partition,
        cfg.suite_name,
        manifest_sha,
        ckpt_manifest_sha,
        cfg.recall_k,
        cfg.router_mode,
        cfg.bg_mode,
        cfg.recall_repr_mode,
        lock_sha_opt,
        &tf_report,
        free_reports.items,
    );
    defer allocator.free(line);

    try phase5_lock.appendLedgerLineAtomic(
        allocator,
        io,
        cfg.ledger_out_path,
        line,
        cfg.partition == .confirmation,
    );

    try out.print("  [P5-G6 Overall] gate={s} | lower_enc_disp={d} | ledger={s}\n", .{
        if (tf_report.gate.overall_passed) "PASS" else "FAIL",
        tf_report.total_lower_enc_decode_dispatches,
        cfg.ledger_out_path,
    });
    try out.flush();
}
