const std = @import("std");
const Io = std.Io;
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const phase3_eval = @import("phase3_eval.zig");
const phase4_corpus = @import("phase4_corpus.zig");
const phase5_corpus = @import("phase5_corpus.zig");
const phase5_lock = @import("phase5_lock.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;
const MetalStateProbe = metal.photon_runtime.MetalStateProbe;
pub const Phase5OracleMode = generation.session.Phase5OracleMode;
pub const Phase5PrefillMode = generation.session.Phase5PrefillMode;
pub const Phase5RouterMode = generation.session.Phase5RouterMode;
pub const Phase5CachePolicy = generation.session.Phase5CachePolicy;
pub const CompressedKvMissPolicy = generation.session.CompressedKvMissPolicy;

pub const DEFAULT_PHASE5_LEDGER_PATH: []const u8 = "docs/experiments/wsp/phase5_ledger.jsonl";
pub const DECOMPOSITION_IDENTITY_TOL: f64 = 1e-12;

pub const OracleError = error{
    Phase4LedgerProtected,
    ConfirmationForbiddenForOracle,
    EmptyWindowSet,
    WindowCountMismatch,
    TargetSequenceMismatch,
    DecompositionIdentityViolation,
    InvalidLayerSelection,
    DimensionMismatch,
    InvalidSketchDim,
    NoComparableHeads,
};

// ============================================================================
// 1. Log-Scale NLL Decomposition (§3.2) & Paired Bootstrap CIs
// ============================================================================

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

pub const TermDecompositionCi = struct {
    /// Equal-weight mean across windows (nats/token).
    mean_nats: f64,
    /// Token-weighted pooled aggregate across all scored targets (nats/token).
    pooled_nats: f64,
    /// Relative PPL percentage `100 * (exp(mean_nats) - 1)`.
    rel_ppl_pct: f64,
    /// Pooled relative PPL percentage `100 * (exp(pooled_nats) - 1)`.
    pooled_rel_ppl_pct: f64,
    /// Paired bootstrap 95% CI in nats/token.
    ci_lo_nats: f64,
    ci_hi_nats: f64,
    /// Paired bootstrap 95% CI in relative PPL percentage `100 * (exp(d) - 1)`.
    ci_lo_rel_ppl_pct: f64,
    ci_hi_rel_ppl_pct: f64,
};

pub const FactorialNllDecomposition = struct {
    n_windows: usize,
    total_targets: usize,
    has_native: bool,
    target_hash: [64]u8,

    // Aggregate NLLs (equal-weight and token-pooled)
    mean_nll_native: f64,
    mean_nll_dd: f64,
    mean_nll_sd: f64,
    mean_nll_ds: f64,
    mean_nll_ss: f64,

    pooled_nll_native: f64,
    pooled_nll_dd: f64,
    pooled_nll_sd: f64,
    pooled_nll_ds: f64,
    pooled_nll_ss: f64,

    // Exact log-scale additive decomposition:
    //   delta_architecture = n_DD - n_native
    //   delta_prefill      = n_SD - n_DD
    //   delta_dec          = n_DS - n_DD
    //   delta_int          = n_SS - n_SD - n_DS + n_DD
    //   total_delta        = n_SS - n_native == delta_architecture + delta_prefill + delta_dec + delta_int
    delta_architecture: TermDecompositionCi,
    delta_prefill: TermDecompositionCi,
    delta_dec: TermDecompositionCi,
    delta_int: TermDecompositionCi,
    total_delta: TermDecompositionCi,

    identity_residual_mean: f64,
    identity_residual_pooled: f64,
    max_window_identity_residual: f64,

    pub fn relPplPctFromNats(nats: f64) f64 {
        return 100.0 * (@exp(nats) - 1.0);
    }
};

fn computeTermBootstrapCi(
    allocator: std.mem.Allocator,
    per_win_delta: []const f64,
    per_win_targets: []const usize,
    n_resamples: usize,
    seed: u64,
) !TermDecompositionCi {
    if (per_win_delta.len == 0) return error.EmptyWindowSet;
    const n = per_win_delta.len;
    var sum_eq: f64 = 0.0;
    var sum_pool: f64 = 0.0;
    var tot_tok: usize = 0;
    for (0..n) |i| {
        sum_eq += per_win_delta[i];
        const wt: usize = if (per_win_targets.len == n) per_win_targets[i] else 1;
        sum_pool += per_win_delta[i] * @as(f64, @floatFromInt(wt));
        tot_tok += wt;
    }
    const mean_nats = sum_eq / @as(f64, @floatFromInt(n));
    const pooled_nats = sum_pool / @as(f64, @floatFromInt(@max(tot_tok, 1)));

    const resamp = @max(n_resamples, 1);
    const boot = try allocator.alloc(f64, resamp);
    defer allocator.free(boot);

    var rng = splitMix64(seed);
    for (0..resamp) |r| {
        var acc: f64 = 0.0;
        for (0..n) |_| {
            rng = splitMix64(rng);
            const idx: usize = @intCast(rng % @as(u64, @intCast(n)));
            acc += per_win_delta[idx];
        }
        boot[r] = acc / @as(f64, @floatFromInt(n));
    }
    std.mem.sort(f64, boot, {}, std.sort.asc(f64));
    const lo_idx = @min(resamp - 1, (resamp * 25) / 1000);
    const hi_idx = @min(resamp - 1, (resamp * 975) / 1000);
    const lo = boot[lo_idx];
    const hi = boot[hi_idx];

    return .{
        .mean_nats = mean_nats,
        .pooled_nats = pooled_nats,
        .rel_ppl_pct = FactorialNllDecomposition.relPplPctFromNats(mean_nats),
        .pooled_rel_ppl_pct = FactorialNllDecomposition.relPplPctFromNats(pooled_nats),
        .ci_lo_nats = lo,
        .ci_hi_nats = hi,
        .ci_lo_rel_ppl_pct = FactorialNllDecomposition.relPplPctFromNats(lo),
        .ci_hi_rel_ppl_pct = FactorialNllDecomposition.relPplPctFromNats(hi),
    };
}

/// Computes the exact Phase V §3.2 log-scale additive NLL decomposition over matched windows:
///   `delta_architecture = n_DD - n_native`
///   `delta_prefill      = n_SD - n_DD`
///   `delta_dec          = n_DS - n_DD`
///   `delta_int          = n_SS - n_SD - n_DS + n_DD`
/// verifying `n_SS - n_native == delta_architecture + delta_prefill + delta_dec + delta_int`
/// both per-window and at equal-weight / token-pooled aggregates.
pub fn computeFactorialNllDecomposition(
    allocator: std.mem.Allocator,
    per_win_native_opt: ?[]const f64,
    per_win_dd: []const f64,
    per_win_sd: []const f64,
    per_win_ds: []const f64,
    per_win_ss: []const f64,
    per_win_targets: []const usize,
    target_hash: [64]u8,
    n_resamples: usize,
    seed: u64,
) !FactorialNllDecomposition {
    const n = per_win_dd.len;
    if (n == 0) return error.EmptyWindowSet;
    if (per_win_sd.len != n or per_win_ds.len != n or per_win_ss.len != n) {
        return error.WindowCountMismatch;
    }
    if (per_win_targets.len != 0 and per_win_targets.len != n) {
        return error.WindowCountMismatch;
    }
    if (per_win_native_opt) |nat| {
        if (nat.len != n) return error.WindowCountMismatch;
    }

    const d_arch = try allocator.alloc(f64, n);
    defer allocator.free(d_arch);
    const d_pref = try allocator.alloc(f64, n);
    defer allocator.free(d_pref);
    const d_dec = try allocator.alloc(f64, n);
    defer allocator.free(d_dec);
    const d_int = try allocator.alloc(f64, n);
    defer allocator.free(d_int);
    const d_tot = try allocator.alloc(f64, n);
    defer allocator.free(d_tot);

    var sum_nat: f64 = 0.0;
    var sum_dd: f64 = 0.0;
    var sum_sd: f64 = 0.0;
    var sum_ds: f64 = 0.0;
    var sum_ss: f64 = 0.0;
    var pool_nat: f64 = 0.0;
    var pool_dd: f64 = 0.0;
    var pool_sd: f64 = 0.0;
    var pool_ds: f64 = 0.0;
    var pool_ss: f64 = 0.0;
    var total_targets: usize = 0;
    var max_win_res: f64 = 0.0;

    for (0..n) |i| {
        const n_dd = per_win_dd[i];
        const n_sd = per_win_sd[i];
        const n_ds = per_win_ds[i];
        const n_ss = per_win_ss[i];
        const n_nat = if (per_win_native_opt) |nat| nat[i] else n_dd;

        d_arch[i] = n_dd - n_nat;
        d_pref[i] = n_sd - n_dd;
        d_dec[i] = n_ds - n_dd;
        d_int[i] = n_ss - n_sd - n_ds + n_dd;
        d_tot[i] = n_ss - n_nat;

        const w_res = @abs(d_tot[i] - (d_arch[i] + d_pref[i] + d_dec[i] + d_int[i]));
        if (w_res > max_win_res) max_win_res = w_res;

        const wt: usize = if (per_win_targets.len == n) per_win_targets[i] else 1;
        const wt_f: f64 = @floatFromInt(wt);
        sum_nat += n_nat;
        sum_dd += n_dd;
        sum_sd += n_sd;
        sum_ds += n_ds;
        sum_ss += n_ss;
        pool_nat += n_nat * wt_f;
        pool_dd += n_dd * wt_f;
        pool_sd += n_sd * wt_f;
        pool_ds += n_ds * wt_f;
        pool_ss += n_ss * wt_f;
        total_targets += wt;
    }

    const nf: f64 = @floatFromInt(n);
    const tf: f64 = @floatFromInt(@max(total_targets, 1));
    const t_arch = try computeTermBootstrapCi(allocator, d_arch, per_win_targets, n_resamples, seed ^ 0x1111_0001);
    const t_pref = try computeTermBootstrapCi(allocator, d_pref, per_win_targets, n_resamples, seed ^ 0x2222_0002);
    const t_dec = try computeTermBootstrapCi(allocator, d_dec, per_win_targets, n_resamples, seed ^ 0x3333_0003);
    const t_int = try computeTermBootstrapCi(allocator, d_int, per_win_targets, n_resamples, seed ^ 0x4444_0004);
    const t_tot = try computeTermBootstrapCi(allocator, d_tot, per_win_targets, n_resamples, seed ^ 0x5555_0005);

    const id_res_mean = @abs(t_tot.mean_nats - (t_arch.mean_nats + t_pref.mean_nats + t_dec.mean_nats + t_int.mean_nats));
    const id_res_pooled = @abs(t_tot.pooled_nats - (t_arch.pooled_nats + t_pref.pooled_nats + t_dec.pooled_nats + t_int.pooled_nats));
    if (id_res_mean > DECOMPOSITION_IDENTITY_TOL or id_res_pooled > DECOMPOSITION_IDENTITY_TOL or max_win_res > DECOMPOSITION_IDENTITY_TOL) {
        return error.DecompositionIdentityViolation;
    }

    return .{
        .n_windows = n,
        .total_targets = total_targets,
        .has_native = per_win_native_opt != null,
        .target_hash = target_hash,
        .mean_nll_native = sum_nat / nf,
        .mean_nll_dd = sum_dd / nf,
        .mean_nll_sd = sum_sd / nf,
        .mean_nll_ds = sum_ds / nf,
        .mean_nll_ss = sum_ss / nf,
        .pooled_nll_native = pool_nat / tf,
        .pooled_nll_dd = pool_dd / tf,
        .pooled_nll_sd = pool_sd / tf,
        .pooled_nll_ds = pool_ds / tf,
        .pooled_nll_ss = pool_ss / tf,
        .delta_architecture = t_arch,
        .delta_prefill = t_pref,
        .delta_dec = t_dec,
        .delta_int = t_int,
        .total_delta = t_tot,
        .identity_residual_mean = id_res_mean,
        .identity_residual_pooled = id_res_pooled,
        .max_window_identity_residual = max_win_res,
    };
}

// ============================================================================
// 2. State Fidelity Metrics, Exact Qwen3.8 GDN Gate Stats & Sketches (§3.3)
// ============================================================================

pub const TensorFidelityMetrics = struct {
    count: usize = 0,
    /// Relative L2 error `||A - B||_F / (||A||_F + eps)` (`eps = 1e-12`).
    rel_l2: f64 = 0.0,
    /// Cosine similarity `<A, B> / (||A||_F * ||B||_F + eps)`.
    cosine: f64 = 1.0,
    norm_ref: f64 = 0.0,
    norm_cand: f64 = 0.0,
    /// `(||B||_F + eps) / (||A||_F + eps)`.
    norm_ratio: f64 = 1.0,
    max_abs_err: f64 = 0.0,
    rms_err: f64 = 0.0,
    has_non_finite: bool = false,
};

pub fn computeTensorFidelity(ref: []const f32, cand: []const f32) OracleError!TensorFidelityMetrics {
    if (ref.len != cand.len) return error.DimensionMismatch;
    const eps: f64 = 1e-12;
    if (ref.len == 0) return .{};

    var dot: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var cand_sq: f64 = 0.0;
    var diff_sq: f64 = 0.0;
    var max_abs: f64 = 0.0;
    var non_finite = false;

    for (ref, cand) |rv_f32, cv_f32| {
        const rv: f64 = rv_f32;
        const cv: f64 = cv_f32;
        if (!std.math.isFinite(rv) or !std.math.isFinite(cv)) {
            non_finite = true;
            continue;
        }
        const d = rv - cv;
        const ad = @abs(d);
        if (ad > max_abs) max_abs = ad;
        dot += rv * cv;
        ref_sq += rv * rv;
        cand_sq += cv * cv;
        diff_sq += d * d;
    }

    const n_ref = @sqrt(ref_sq);
    const n_cand = @sqrt(cand_sq);
    const n_diff = @sqrt(diff_sq);
    const denom_cos = n_ref * n_cand + eps;
    const cos_val = if (n_ref == 0.0 and n_cand == 0.0) 1.0 else dot / denom_cos;

    return .{
        .count = ref.len,
        .rel_l2 = n_diff / (n_ref + eps),
        .cosine = cos_val,
        .norm_ref = n_ref,
        .norm_cand = n_cand,
        .norm_ratio = (n_cand + eps) / (n_ref + eps),
        .max_abs_err = max_abs,
        .rms_err = @sqrt(diff_sq / @as(f64, @floatFromInt(ref.len))),
        .has_non_finite = non_finite,
    };
}

pub const PerHeadFidelitySummary = struct {
    n_heads: usize = 0,
    global: TensorFidelityMetrics = .{},
    mean_rel_l2: f64 = 0.0,
    max_rel_l2: f64 = 0.0,
    worst_head_idx: usize = 0,
    mean_cosine: f64 = 1.0,
    min_cosine: f64 = 1.0,
    mean_norm_ratio: f64 = 1.0,
    min_norm_ratio: f64 = 1.0,
    max_norm_ratio: f64 = 1.0,
    max_abs_err: f64 = 0.0,
    has_non_finite: bool = false,
};

/// Computes both global and per-head fidelity for `[n_heads, head_elems]` contiguous tensors.
pub fn computePerHeadFidelityContiguous(
    ref: []const f32,
    cand: []const f32,
    n_heads: usize,
    head_elems: usize,
) OracleError!PerHeadFidelitySummary {
    if (n_heads == 0 or head_elems == 0) return error.NoComparableHeads;
    const expected = n_heads * head_elems;
    if (ref.len != expected or cand.len != expected) return error.DimensionMismatch;

    const global = try computeTensorFidelity(ref, cand);
    var sum_l2: f64 = 0.0;
    var max_l2: f64 = -1.0;
    var worst_h: usize = 0;
    var sum_cos: f64 = 0.0;
    var min_cos: f64 = 2.0;
    var sum_nr: f64 = 0.0;
    var min_nr: f64 = std.math.inf(f64);
    var max_nr: f64 = 0.0;
    var max_abs: f64 = 0.0;
    var non_finite = global.has_non_finite;

    for (0..n_heads) |h| {
        const start = h * head_elems;
        const hm = try computeTensorFidelity(ref[start .. start + head_elems], cand[start .. start + head_elems]);
        sum_l2 += hm.rel_l2;
        if (hm.rel_l2 > max_l2) {
            max_l2 = hm.rel_l2;
            worst_h = h;
        }
        sum_cos += hm.cosine;
        if (hm.cosine < min_cos) min_cos = hm.cosine;
        sum_nr += hm.norm_ratio;
        if (hm.norm_ratio < min_nr) min_nr = hm.norm_ratio;
        if (hm.norm_ratio > max_nr) max_nr = hm.norm_ratio;
        if (hm.max_abs_err > max_abs) max_abs = hm.max_abs_err;
        if (hm.has_non_finite) non_finite = true;
    }

    const hf: f64 = @floatFromInt(n_heads);
    return .{
        .n_heads = n_heads,
        .global = global,
        .mean_rel_l2 = sum_l2 / hf,
        .max_rel_l2 = max_l2,
        .worst_head_idx = worst_h,
        .mean_cosine = sum_cos / hf,
        .min_cosine = min_cos,
        .mean_norm_ratio = sum_nr / hf,
        .min_norm_ratio = min_nr,
        .max_norm_ratio = max_nr,
        .max_abs_err = max_abs,
        .has_non_finite = non_finite,
    };
}

/// Computes both global and per-head fidelity for `[seq_len, n_heads, head_dim]` strided tensors (e.g. K/V caches).
pub fn computePerHeadFidelityStrided(
    ref: []const f32,
    cand: []const f32,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) OracleError!PerHeadFidelitySummary {
    if (seq_len == 0 or n_heads == 0 or head_dim == 0) return error.NoComparableHeads;
    const expected = seq_len * n_heads * head_dim;
    if (ref.len != expected or cand.len != expected) return error.DimensionMismatch;

    const global = try computeTensorFidelity(ref, cand);
    const eps: f64 = 1e-12;
    const row_stride = n_heads * head_dim;

    var sum_l2: f64 = 0.0;
    var max_l2: f64 = -1.0;
    var worst_h: usize = 0;
    var sum_cos: f64 = 0.0;
    var min_cos: f64 = 2.0;
    var sum_nr: f64 = 0.0;
    var min_nr: f64 = std.math.inf(f64);
    var max_nr: f64 = 0.0;
    var max_abs: f64 = 0.0;
    var non_finite = global.has_non_finite;

    for (0..n_heads) |h| {
        var dot: f64 = 0.0;
        var rsq: f64 = 0.0;
        var csq: f64 = 0.0;
        var dsq: f64 = 0.0;
        var m_abs: f64 = 0.0;
        for (0..seq_len) |t| {
            const base = t * row_stride + h * head_dim;
            for (0..head_dim) |d| {
                const rv: f64 = ref[base + d];
                const cv: f64 = cand[base + d];
                if (!std.math.isFinite(rv) or !std.math.isFinite(cv)) {
                    non_finite = true;
                    continue;
                }
                const diff = rv - cv;
                const ad = @abs(diff);
                if (ad > m_abs) m_abs = ad;
                dot += rv * cv;
                rsq += rv * rv;
                csq += cv * cv;
                dsq += diff * diff;
            }
        }
        const nr = @sqrt(rsq);
        const nc = @sqrt(csq);
        const nd = @sqrt(dsq);
        const rl2 = nd / (nr + eps);
        const cos_v = if (nr == 0.0 and nc == 0.0) 1.0 else dot / (nr * nc + eps);
        const nrat = (nc + eps) / (nr + eps);

        sum_l2 += rl2;
        if (rl2 > max_l2) {
            max_l2 = rl2;
            worst_h = h;
        }
        sum_cos += cos_v;
        if (cos_v < min_cos) min_cos = cos_v;
        sum_nr += nrat;
        if (nrat < min_nr) min_nr = nrat;
        if (nrat > max_nr) max_nr = nrat;
        if (m_abs > max_abs) max_abs = m_abs;
    }

    const hf: f64 = @floatFromInt(n_heads);
    return .{
        .n_heads = n_heads,
        .global = global,
        .mean_rel_l2 = sum_l2 / hf,
        .max_rel_l2 = max_l2,
        .worst_head_idx = worst_h,
        .mean_cosine = sum_cos / hf,
        .min_cosine = min_cos,
        .mean_norm_ratio = sum_nr / hf,
        .min_norm_ratio = min_nr,
        .max_norm_ratio = max_nr,
        .max_abs_err = max_abs,
        .has_non_finite = non_finite,
    };
}

/// Exact Qwen3.8 GDN gate equations matching `kernels/qwen38_gdn.metal` (`qwen38_gdn_step_f32` L377-379, L426):
///   `beta[h]  = sigmoid(b[h]) = 1 / (1 + exp(-b[h]))`
///   `g_val[h] = -exp(a_log[h]) * softplus(a[h] + dt_bias[h])`
///   `decay[h] = exp(g_val[h])`
///   `silu(z)  = z / (1 + exp(-z))`
pub const Qwen38GdnGateComparison = struct {
    beta: TensorFidelityMetrics = .{},
    g_val: TensorFidelityMetrics = .{},
    decay: TensorFidelityMetrics = .{},
    silu_z: TensorFidelityMetrics = .{},
    mean_beta_ref: f64 = 0.0,
    mean_beta_cand: f64 = 0.0,
    mean_decay_ref: f64 = 0.0,
    mean_decay_cand: f64 = 0.0,
};

fn stableSoftplusF64(x: f64) f64 {
    if (x > 20.0) return x;
    if (x < -20.0) return @exp(x);
    return @log(1.0 + @exp(x));
}

fn sigmoidF64(x: f64) f64 {
    if (x >= 0.0) {
        return 1.0 / (1.0 + @exp(-x));
    } else {
        const e = @exp(x);
        return e / (1.0 + e);
    }
}

pub fn computeQwen38GdnGateComparison(
    allocator: std.mem.Allocator,
    a_log: []const f32,
    dt_bias: []const f32,
    a_ref: []const f32,
    b_ref: []const f32,
    z_ref: []const f32,
    a_cand: []const f32,
    b_cand: []const f32,
    z_cand: []const f32,
) !Qwen38GdnGateComparison {
    const hv = a_log.len;
    if (dt_bias.len != hv or a_ref.len != hv or b_ref.len != hv or a_cand.len != hv or b_cand.len != hv or z_ref.len != z_cand.len) {
        return error.DimensionMismatch;
    }
    const beta_ref = try allocator.alloc(f32, hv);
    defer allocator.free(beta_ref);
    const beta_cand = try allocator.alloc(f32, hv);
    defer allocator.free(beta_cand);
    const g_ref = try allocator.alloc(f32, hv);
    defer allocator.free(g_ref);
    const g_cand = try allocator.alloc(f32, hv);
    defer allocator.free(g_cand);
    const dec_ref = try allocator.alloc(f32, hv);
    defer allocator.free(dec_ref);
    const dec_cand = try allocator.alloc(f32, hv);
    defer allocator.free(dec_cand);

    var sb_ref: f64 = 0.0;
    var sb_cand: f64 = 0.0;
    var sd_ref: f64 = 0.0;
    var sd_cand: f64 = 0.0;

    for (0..hv) |h| {
        const exp_alog = @exp(@as(f64, a_log[h]));
        const dtb: f64 = dt_bias[h];

        const br = sigmoidF64(@as(f64, b_ref[h]));
        const bc = sigmoidF64(@as(f64, b_cand[h]));
        const gr = -exp_alog * stableSoftplusF64(@as(f64, a_ref[h]) + dtb);
        const gc = -exp_alog * stableSoftplusF64(@as(f64, a_cand[h]) + dtb);
        const dr = @exp(gr);
        const dc = @exp(gc);

        beta_ref[h] = @floatCast(br);
        beta_cand[h] = @floatCast(bc);
        g_ref[h] = @floatCast(gr);
        g_cand[h] = @floatCast(gc);
        dec_ref[h] = @floatCast(dr);
        dec_cand[h] = @floatCast(dc);

        sb_ref += br;
        sb_cand += bc;
        sd_ref += dr;
        sd_cand += dc;
    }

    const sz_ref = try allocator.alloc(f32, z_ref.len);
    defer allocator.free(sz_ref);
    const sz_cand = try allocator.alloc(f32, z_cand.len);
    defer allocator.free(sz_cand);
    for (0..z_ref.len) |i| {
        const zr: f64 = z_ref[i];
        const zc: f64 = z_cand[i];
        sz_ref[i] = @floatCast(zr * sigmoidF64(zr));
        sz_cand[i] = @floatCast(zc * sigmoidF64(zc));
    }

    const hvf: f64 = @floatFromInt(@max(hv, 1));
    return .{
        .beta = try computeTensorFidelity(beta_ref, beta_cand),
        .g_val = try computeTensorFidelity(g_ref, g_cand),
        .decay = try computeTensorFidelity(dec_ref, dec_cand),
        .silu_z = try computeTensorFidelity(sz_ref, sz_cand),
        .mean_beta_ref = sb_ref / hvf,
        .mean_beta_cand = sb_cand / hvf,
        .mean_decay_ref = sd_ref / hvf,
        .mean_decay_cand = sd_cand / hvf,
    };
}

pub const LogitFidelityMetrics = struct {
    logits: TensorFidelityMetrics = .{},
    kl_ref_to_cand: f64 = 0.0,
    kl_cand_to_ref: f64 = 0.0,
    js_divergence: f64 = 0.0,
    argmax_ref: u32 = 0,
    argmax_cand: u32 = 0,
    argmax_match: bool = true,
    nll_ref: f64 = 0.0,
    nll_cand: f64 = 0.0,
    nll_delta: f64 = 0.0,
};

pub fn computeLogitFidelity(
    ref_logits: []const f32,
    cand_logits: []const f32,
    target_opt: ?u32,
) OracleError!LogitFidelityMetrics {
    if (ref_logits.len != cand_logits.len or ref_logits.len == 0) return error.DimensionMismatch;
    const lm = try computeTensorFidelity(ref_logits, cand_logits);

    var max_r: f64 = -std.math.inf(f64);
    var max_c: f64 = -std.math.inf(f64);
    var arg_r: u32 = 0;
    var arg_c: u32 = 0;
    for (ref_logits, cand_logits, 0..) |rv, cv, i| {
        if (@as(f64, rv) > max_r) {
            max_r = rv;
            arg_r = @intCast(i);
        }
        if (@as(f64, cv) > max_c) {
            max_c = cv;
            arg_c = @intCast(i);
        }
    }
    var sum_er: f64 = 0.0;
    var sum_ec: f64 = 0.0;
    for (ref_logits, cand_logits) |rv, cv| {
        sum_er += @exp(@as(f64, rv) - max_r);
        sum_ec += @exp(@as(f64, cv) - max_c);
    }
    const lse_r = max_r + @log(sum_er);
    const lse_c = max_c + @log(sum_ec);

    var kl_rc: f64 = 0.0;
    var kl_cr: f64 = 0.0;
    var js: f64 = 0.0;
    for (ref_logits, cand_logits) |rv, cv| {
        const log_pr = @as(f64, rv) - lse_r;
        const log_pc = @as(f64, cv) - lse_c;
        const pr = @exp(log_pr);
        const pc = @exp(log_pc);
        if (pr > 0.0) kl_rc += pr * (log_pr - log_pc);
        if (pc > 0.0) kl_cr += pc * (log_pc - log_pr);
        const pm = 0.5 * (pr + pc);
        if (pm > 0.0) {
            const log_pm = @log(pm);
            if (pr > 0.0) js += 0.5 * pr * (log_pr - log_pm);
            if (pc > 0.0) js += 0.5 * pc * (log_pc - log_pm);
        }
    }

    var nll_r: f64 = 0.0;
    var nll_c: f64 = 0.0;
    if (target_opt) |t| {
        if (t < ref_logits.len) {
            nll_r = -(@as(f64, ref_logits[t]) - lse_r);
            nll_c = -(@as(f64, cand_logits[t]) - lse_c);
        }
    }

    return .{
        .logits = lm,
        .kl_ref_to_cand = @max(kl_rc, 0.0),
        .kl_cand_to_ref = @max(kl_cr, 0.0),
        .js_divergence = @max(js, 0.0),
        .argmax_ref = arg_r,
        .argmax_cand = arg_c,
        .argmax_match = (arg_r == arg_c),
        .nll_ref = nll_r,
        .nll_cand = nll_c,
        .nll_delta = nll_c - nll_r,
    };
}

/// Deterministic O(N) linear CountSketch (random hash bucket + Rademacher ±1 sign) for compact
/// cross-run fidelity estimation on large tensors. Preserves L2 norms, inner products, and
/// pairwise L2 differences in expectation (`sketch(A - B) == sketch(A) - sketch(B)`).
pub fn computeDeterministicCountSketch(
    allocator: std.mem.Allocator,
    vec: []const f32,
    sketch_dim: usize,
    seed: u64,
) ![]f32 {
    if (sketch_dim == 0) return error.InvalidSketchDim;
    const out = try allocator.alloc(f32, sketch_dim);
    @memset(out, 0.0);
    for (vec, 0..) |v, idx| {
        const h = splitMix64(seed ^ (@as(u64, @intCast(idx)) *% 0x9e3779b97f4a7c15));
        const bucket: usize = @intCast((h >> 1) % @as(u64, @intCast(sketch_dim)));
        const sign: f32 = if ((h & 1) == 0) 1.0 else -1.0;
        out[bucket] += sign * v;
    }
    return out;
}

// ============================================================================
// 3. State Fidelity Probe Positions & Depth/Length Drift Tracking (§3.3)
// ============================================================================

pub const ProbePositionKind = enum {
    prompt_log_spaced,
    prompt_tile_edge,
    first_target,
    decode_horizon,
};

pub const ProbePosition = struct {
    kind: ProbePositionKind,
    /// Total tokens processed before reading logits/state (prompt length for prefill probes,
    /// or `prompt_len + decode_step` for continuation probes).
    seq_len: usize,
    /// `0` for prompt probes; `H` (`64`, `256`, `512`, `1024`, ...) for decode horizon probes.
    decode_horizon: usize = 0,
};

/// Generates deterministic sorted probe positions covering log-spaced prompt positions,
/// SWA tile edges (`2048, 4096, ...`), first target (`prompt_len`), and decode horizons
/// (`H = 64, 256, 512, 1024` bounded by `cont_len`).
pub fn buildDefaultProbePositions(
    allocator: std.mem.Allocator,
    prompt_len: usize,
    cont_len: usize,
    swa_window: usize,
) ![]ProbePosition {
    var list: std.ArrayList(ProbePosition) = .empty;
    errdefer list.deinit(allocator);

    const addUnique = struct {
        fn run(alloc: std.mem.Allocator, l: *std.ArrayList(ProbePosition), item: ProbePosition) !void {
            for (l.items) |*existing| {
                if (existing.seq_len == item.seq_len and existing.decode_horizon == item.decode_horizon) {
                    if (item.kind == .prompt_tile_edge or item.kind == .first_target) {
                        existing.kind = item.kind;
                    }
                    return;
                }
            }
            try l.append(alloc, item);
        }
    }.run;

    // 1. Log-spaced prompt positions anchored around SWA boundary
    const w = @max(swa_window, 16);
    var p: usize = @max(w / 2, 16);
    while (p < prompt_len) {
        try addUnique(allocator, &list, .{ .kind = .prompt_log_spaced, .seq_len = p });
        if (p == w and w + 1 < prompt_len) {
            try addUnique(allocator, &list, .{ .kind = .prompt_log_spaced, .seq_len = w + 1 });
        }
        if (p > prompt_len / 2) break;
        p *= 2;
    }

    // 2. SWA prefill tile edges (2048, 4096, 8192, ...)
    const tile_step = metal.photon_runtime.SWA_PREFILL_TILE_TOKENS;
    var te: usize = tile_step;
    while (te < prompt_len) : (te += tile_step) {
        try addUnique(allocator, &list, .{ .kind = .prompt_tile_edge, .seq_len = te });
    }

    // 3. First target position (`prompt_len`)
    if (prompt_len >= 2) {
        try addUnique(allocator, &list, .{ .kind = .first_target, .seq_len = prompt_len });
    }

    // 4. Decode horizons H = 64, 256, 512, 1024 (strictly bounded by cont_len)
    const horizons = [_]usize{ 64, 256, 512, 1024 };
    for (horizons) |h| {
        if (h <= cont_len and h > 0) {
            try addUnique(allocator, &list, .{
                .kind = .decode_horizon,
                .seq_len = prompt_len + h,
                .decode_horizon = h,
            });
        }
    }

    std.mem.sort(ProbePosition, list.items, {}, struct {
        fn less(_: void, a: ProbePosition, b: ProbePosition) bool {
            if (a.seq_len != b.seq_len) return a.seq_len < b.seq_len;
            return a.decode_horizon < b.decode_horizon;
        }
    }.less);
    return list.toOwnedSlice(allocator);
}

/// Selects representative early/mid/late GDN and full-attention layers from `dec[1]`.
pub fn selectDefaultProbeLayers(allocator: std.mem.Allocator, cfg: *const photon.PhotonConfig) ![]usize {
    const n_layers = cfg.decLayersAt(0);
    const mask = if (cfg.has_gdn_layers) cfg.dec_gdn_mask[0] else 0;
    var gdn_ids: std.ArrayList(usize) = .empty;
    defer gdn_ids.deinit(allocator);
    var full_ids: std.ArrayList(usize) = .empty;
    defer full_ids.deinit(allocator);

    for (0..n_layers) |li| {
        const is_gdn = cfg.has_gdn_layers and li < 64 and ((mask & (@as(u64, 1) << @intCast(li))) != 0);
        if (is_gdn) {
            try gdn_ids.append(allocator, li);
        } else {
            try full_ids.append(allocator, li);
        }
    }

    var out: std.ArrayList(usize) = .empty;
    errdefer out.deinit(allocator);

    const pickSpread = struct {
        fn run(alloc: std.mem.Allocator, dst: *std.ArrayList(usize), src: []const usize, max_pick: usize) !void {
            if (src.len == 0) return;
            const k = @min(src.len, max_pick);
            for (0..k) |j| {
                const idx = if (k == 1) 0 else (j * (src.len - 1)) / (k - 1);
                const val = src[idx];
                var dup = false;
                for (dst.items) |ex| {
                    if (ex == val) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) try dst.append(alloc, val);
            }
        }
    }.run;

    try pickSpread(allocator, &out, gdn_ids.items, 4);
    try pickSpread(allocator, &out, full_ids.items, 4);
    std.mem.sort(usize, out.items, {}, std.sort.asc(usize));
    return out.toOwnedSlice(allocator);
}

pub const GdnLayerFidelityRecord = struct {
    layer_idx: usize,
    ssm_state: PerHeadFidelitySummary,
    conv_state: TensorFidelityMetrics,
    hidden_in: TensorFidelityMetrics,
    gdn_out: PerHeadFidelitySummary,
    layer_out: TensorFidelityMetrics,
    gates: Qwen38GdnGateComparison,
};

pub const FullAttnLayerFidelityRecord = struct {
    layer_idx: usize,
    retained_k: PerHeadFidelitySummary,
    retained_v: PerHeadFidelitySummary,
    hidden_in: TensorFidelityMetrics,
    attn_ctx: TensorFidelityMetrics,
    layer_out: TensorFidelityMetrics,
};

pub const HierarchyFidelityRecord = struct {
    level: usize,
    active_rec: TensorFidelityMetrics,
    active_conv: TensorFidelityMetrics,
    enc_k_last: ?TensorFidelityMetrics = null,
    enc_v_last: ?TensorFidelityMetrics = null,
};

pub const PositionStateFidelityReport = struct {
    allocator: std.mem.Allocator,
    pos: ProbePosition,
    gdn_layers: []GdnLayerFidelityRecord,
    full_attn_layers: []FullAttnLayerFidelityRecord,
    hierarchy_levels: []HierarchyFidelityRecord,
    logits: LogitFidelityMetrics,
    max_state_rel_l2: f64,
    first_drifted_layer: ?usize,

    pub fn deinit(self: *PositionStateFidelityReport) void {
        self.allocator.free(self.gdn_layers);
        self.allocator.free(self.full_attn_layers);
        self.allocator.free(self.hierarchy_levels);
    }
};

pub const DriftOnsetSummary = struct {
    first_drift_seq_len: ?usize = null,
    first_drift_layer: ?usize = null,
    early_layer_mean_rel_l2: f64 = 0.0,
    late_layer_mean_rel_l2: f64 = 0.0,
    accumulates_with_depth: bool = false,
    earliest_drifted_kl: f64 = 0.0,
    final_pos_kl: f64 = 0.0,
    accumulates_with_length: bool = false,
};

pub fn summarizeDriftOnset(reports: []const PositionStateFidelityReport) DriftOnsetSummary {
    var sum = DriftOnsetSummary{};
    const drift_thresh: f64 = 1e-5;
    var earliest_l2: f64 = 0.0;
    var final_l2: f64 = 0.0;

    for (reports) |*rep| {
        if (sum.first_drift_seq_len == null and (rep.max_state_rel_l2 > drift_thresh or rep.logits.kl_ref_to_cand > drift_thresh)) {
            sum.first_drift_seq_len = rep.pos.seq_len;
            sum.first_drift_layer = rep.first_drifted_layer;
            sum.earliest_drifted_kl = rep.logits.kl_ref_to_cand;
            earliest_l2 = rep.max_state_rel_l2;
        }
        sum.final_pos_kl = rep.logits.kl_ref_to_cand;
        final_l2 = rep.max_state_rel_l2;
    }

    if (reports.len > 0) {
        const last = &reports[reports.len - 1];
        // Depth comparison on final position (earliest vs latest probed layer)
        var min_layer: usize = std.math.maxInt(usize);
        var max_layer: usize = 0;
        for (last.gdn_layers) |g| {
            if (g.layer_idx < min_layer) min_layer = g.layer_idx;
            if (g.layer_idx > max_layer) max_layer = g.layer_idx;
        }
        for (last.full_attn_layers) |f| {
            if (f.layer_idx < min_layer) min_layer = f.layer_idx;
            if (f.layer_idx > max_layer) max_layer = f.layer_idx;
        }
        const mid_layer = if (max_layer > min_layer) (min_layer + max_layer) / 2 else min_layer;
        var early_sum: f64 = 0.0;
        var early_cnt: usize = 0;
        var late_sum: f64 = 0.0;
        var late_cnt: usize = 0;
        for (last.gdn_layers) |g| {
            if (g.layer_idx <= mid_layer) {
                early_sum += g.layer_out.rel_l2;
                early_cnt += 1;
            } else {
                late_sum += g.layer_out.rel_l2;
                late_cnt += 1;
            }
        }
        for (last.full_attn_layers) |f| {
            if (f.layer_idx <= mid_layer) {
                early_sum += f.layer_out.rel_l2;
                early_cnt += 1;
            } else {
                late_sum += f.layer_out.rel_l2;
                late_cnt += 1;
            }
        }
        if (early_cnt > 0) sum.early_layer_mean_rel_l2 = early_sum / @as(f64, @floatFromInt(early_cnt));
        if (late_cnt > 0) sum.late_layer_mean_rel_l2 = late_sum / @as(f64, @floatFromInt(late_cnt));
        sum.accumulates_with_depth = (late_cnt > 0 and early_cnt > 0 and sum.late_layer_mean_rel_l2 > sum.early_layer_mean_rel_l2 * 1.05);
    }

    if (sum.first_drift_seq_len != null) {
        sum.accumulates_with_length = (final_l2 > earliest_l2 * 1.05) or (sum.final_pos_kl > sum.earliest_drifted_kl * 1.05);
    }
    return sum;
}

/// Captures and compares full state fidelity between two synchronized `MetalSession` instances
/// (e.g., `DD` vs `SD`, or `DD` vs `HD`) at their current step position.
pub fn compareSessionsStateAtCurrentStep(
    allocator: std.mem.Allocator,
    ref_sess: *const MetalSession,
    cand_sess: *const MetalSession,
    ref_probe: *const MetalStateProbe,
    cand_probe: *const MetalStateProbe,
    layer_ids: []const usize,
    pos: ProbePosition,
    next_target_opt: ?u32,
) !PositionStateFidelityReport {
    const cfg = &ref_sess.weights.config;
    const mask = if (cfg.has_gdn_layers) cfg.dec_gdn_mask[0] else 0;

    var gdn_list: std.ArrayList(GdnLayerFidelityRecord) = .empty;
    errdefer gdn_list.deinit(allocator);
    var full_list: std.ArrayList(FullAttnLayerFidelityRecord) = .empty;
    errdefer full_list.deinit(allocator);
    var hier_list: std.ArrayList(HierarchyFidelityRecord) = .empty;
    errdefer hier_list.deinit(allocator);

    var max_rel_l2: f64 = 0.0;
    var first_drifted_layer: ?usize = null;
    const drift_thresh: f64 = 1e-5;

    for (layer_ids) |li| {
        if (li >= cfg.decLayersAt(0)) continue;
        const is_gdn = cfg.has_gdn_layers and li < 64 and ((mask & (@as(u64, 1) << @intCast(li))) != 0);
        const r_sl = ref_probe.slotForLayer(li) orelse continue;
        const c_sl = cand_probe.slotForLayer(li) orelse continue;

        if (is_gdn) {
            var r_st = try ref_sess.readSwaGdnLayerState(allocator, li);
            defer r_st.deinit();
            var c_st = try cand_sess.readSwaGdnLayerState(allocator, li);
            defer c_st.deinit();
            var gp = try ref_sess.readGdnLayerGateParams(allocator, li);
            defer gp.deinit();

            const hv = cfg.linear_num_value_heads;
            const d_k = cfg.linear_key_head_dim;
            const d_v = cfg.linear_value_head_dim;
            const ssm_fid = try computePerHeadFidelityContiguous(r_st.ssm_state, c_st.ssm_state, hv, d_k * d_v);
            const conv_fid = try computeTensorFidelity(r_st.conv_state, c_st.conv_state);
            const hin_fid = try computeTensorFidelity(try ref_probe.hiddenIn(r_sl), try cand_probe.hiddenIn(c_sl));
            const gout_fid = try computePerHeadFidelityContiguous(try ref_probe.gdnOut(r_sl), try cand_probe.gdnOut(c_sl), hv, d_v);
            const lout_fid = try computeTensorFidelity(try ref_probe.layerOut(r_sl), try cand_probe.layerOut(c_sl));
            const gates_fid = try computeQwen38GdnGateComparison(
                allocator,
                gp.a_log,
                gp.dt_bias,
                try ref_probe.gdnA(r_sl),
                try ref_probe.gdnB(r_sl),
                try ref_probe.gdnZ(r_sl),
                try cand_probe.gdnA(c_sl),
                try cand_probe.gdnB(c_sl),
                try cand_probe.gdnZ(c_sl),
            );

            const layer_max = @max(@max(ssm_fid.global.rel_l2, conv_fid.rel_l2), @max(gout_fid.global.rel_l2, lout_fid.rel_l2));
            if (layer_max > max_rel_l2) max_rel_l2 = layer_max;
            if (first_drifted_layer == null and layer_max > drift_thresh) first_drifted_layer = li;

            try gdn_list.append(allocator, .{
                .layer_idx = li,
                .ssm_state = ssm_fid,
                .conv_state = conv_fid,
                .hidden_in = hin_fid,
                .gdn_out = gout_fid,
                .layer_out = lout_fid,
                .gates = gates_fid,
            });
        } else {
            var r_ring = try ref_sess.readSwaRingKvLayer(allocator, li);
            defer r_ring.deinit();
            var c_ring = try cand_sess.readSwaRingKvLayer(allocator, li);
            defer c_ring.deinit();
            const n_kv = @min(r_ring.count, c_ring.count);
            const kv_dim = cfg.n_kv_heads * cfg.head_dim;
            const k_fid = if (n_kv > 0)
                try computePerHeadFidelityStrided(r_ring.k[0 .. n_kv * kv_dim], c_ring.k[0 .. n_kv * kv_dim], n_kv, cfg.n_kv_heads, cfg.head_dim)
            else
                PerHeadFidelitySummary{};
            const v_fid = if (n_kv > 0)
                try computePerHeadFidelityStrided(r_ring.v[0 .. n_kv * kv_dim], c_ring.v[0 .. n_kv * kv_dim], n_kv, cfg.n_kv_heads, cfg.head_dim)
            else
                PerHeadFidelitySummary{};
            const hin_fid = try computeTensorFidelity(try ref_probe.hiddenIn(r_sl), try cand_probe.hiddenIn(c_sl));
            const ctx_fid = try computeTensorFidelity(try ref_probe.attnCtx(r_sl), try cand_probe.attnCtx(c_sl));
            const lout_fid = try computeTensorFidelity(try ref_probe.layerOut(r_sl), try cand_probe.layerOut(c_sl));

            const layer_max = @max(@max(k_fid.global.rel_l2, v_fid.global.rel_l2), @max(ctx_fid.rel_l2, lout_fid.rel_l2));
            if (layer_max > max_rel_l2) max_rel_l2 = layer_max;
            if (first_drifted_layer == null and layer_max > drift_thresh) first_drifted_layer = li;

            try full_list.append(allocator, .{
                .layer_idx = li,
                .retained_k = k_fid,
                .retained_v = v_fid,
                .hidden_in = hin_fid,
                .attn_ctx = ctx_fid,
                .layer_out = lout_fid,
            });
        }
    }

    // Hierarchy encoder/converter states across all levels `0..L-1`
    for (0..cfg.num_levels) |lvl| {
        const r_rec = try ref_sess.readActiveRecState(allocator, lvl);
        defer allocator.free(r_rec);
        const c_rec = try cand_sess.readActiveRecState(allocator, lvl);
        defer allocator.free(c_rec);
        const r_conv = try ref_sess.readActiveConvPrefix(allocator, lvl);
        defer allocator.free(r_conv);
        const c_conv = try cand_sess.readActiveConvPrefix(allocator, lvl);
        defer allocator.free(c_conv);

        var enc_k_fid: ?TensorFidelityMetrics = null;
        var enc_v_fid: ?TensorFidelityMetrics = null;
        if (ref_sess.enc_kv[lvl].len > 0 and cand_sess.enc_kv[lvl].len > 0 and
            ref_sess.enc_kv[lvl].isAllocated() and cand_sess.enc_kv[lvl].isAllocated() and
            ref_sess.enc_kv[lvl].precision == .f32 and cand_sess.enc_kv[lvl].precision == .f32)
        {
            const last_row = @min(ref_sess.enc_kv[lvl].len, cand_sess.enc_kv[lvl].len) - 1;
            const n_el = cfg.encLayersAt(lvl);
            var enc_li: ?usize = null;
            for (0..n_el) |el| {
                if (ref_sess.enc_kv[lvl].hasLayer(el) and cand_sess.enc_kv[lvl].hasLayer(el)) {
                    enc_li = el;
                }
            }
            if (enc_li) |el| {
                var rk = try ref_sess.readEncKvLayer(allocator, lvl, el, last_row, 1);
                defer rk.deinit();
                var ck = try cand_sess.readEncKvLayer(allocator, lvl, el, last_row, 1);
                defer ck.deinit();
                enc_k_fid = try computeTensorFidelity(rk.k, ck.k);
                enc_v_fid = try computeTensorFidelity(rk.v, ck.v);
            }
        }

        try hier_list.append(allocator, .{
            .level = lvl,
            .active_rec = try computeTensorFidelity(r_rec, c_rec),
            .active_conv = try computeTensorFidelity(r_conv, c_conv),
            .enc_k_last = enc_k_fid,
            .enc_v_last = enc_v_fid,
        });
    }

    const r_logits = try ref_sess.nextLogits();
    const c_logits = try cand_sess.nextLogits();
    const logit_fid = try computeLogitFidelity(r_logits, c_logits, next_target_opt);

    return .{
        .allocator = allocator,
        .pos = pos,
        .gdn_layers = try gdn_list.toOwnedSlice(allocator),
        .full_attn_layers = try full_list.toOwnedSlice(allocator),
        .hierarchy_levels = try hier_list.toOwnedSlice(allocator),
        .logits = logit_fid,
        .max_state_rel_l2 = max_rel_l2,
        .first_drifted_layer = first_drifted_layer,
    };
}

// ============================================================================
// 4. Phase V G1 Oracle Runner & Machine-Readable JSONL Ledger Output
// ============================================================================

pub const Phase5Mode = enum {
    g1_oracle,
    g2_oracle,

    pub fn parse(s: []const u8) ?Phase5Mode {
        if (std.mem.eql(u8, s, "g1_oracle")) return .g1_oracle;
        if (std.mem.eql(u8, s, "g2_oracle")) return .g2_oracle;
        return null;
    }
};

pub const Phase5GenModeSelection = enum {
    rec_gen,
    hier_gen,
    both,

    pub fn parse(s: []const u8) ?Phase5GenModeSelection {
        if (std.mem.eql(u8, s, "rec_gen")) return .rec_gen;
        if (std.mem.eql(u8, s, "hier_gen")) return .hier_gen;
        if (std.mem.eql(u8, s, "both")) return .both;
        return null;
    }
};

pub const Phase5OracleConfig = struct {
    mode: Phase5Mode = .g1_oracle,
    hf_dir: []const u8 = "zig-out/hf-cache/Qwen3.8-27B",
    p4_base_dir: []const u8 = "zig-out/hf-cache/refract-phase4",
    manifest_path: ?[]const u8 = null,
    suite_name: []const u8 = "1k",
    photon_rfrt_path: ?[]const u8 = null,
    native_hint8_rfrt_path: ?[]const u8 = null,
    ledger_out_path: []const u8 = DEFAULT_PHASE5_LEDGER_PATH,
    run_id: []const u8 = "p5_g1_oracle",
    model_label: []const u8 = "p5_cand",
    gen_mode: Phase5GenModeSelection = .rec_gen,
    // Deployable operating point parameters used for DS and SS decode (and held constant across DD/SD/DS/SS)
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
    native_kv_precision: metal.KvPrecision = .f32,
    native_prefill_chunk: usize = 0,
    eval_windows_limit: usize = 0,
    per_domain_limit: usize = 0,
    bootstrap_resamples: usize = 2000,
    run_state_fidelity: bool = true,
    state_fidelity_windows: usize = 1,
    probe_layers_csv: ?[]const u8 = null,
    seed: u64 = 2026_1216,
    load_drafter: bool = false,
    // Phase V G2 causal hierarchical/sparse tiled prefill controls
    prefill_mode: Phase5PrefillMode = .legacy_swa,
    prefill_group_q: u32 = 32,
    local_swa_window_override: ?u32 = null,
    p5_pin_sink_blocks: u32 = 1,
    include_g2_cells: bool = false,
    // Phase V G3 extrema upper-bound router & bounded cache retention controls
    p5_router_mode: Phase5RouterMode = .legacy,
    p5_cache_policy: Phase5CachePolicy = .recency_ring,
    p5_miss_policy: ?CompressedKvMissPolicy = null,
    p5_max_visited_nodes: u32 = 256,
    p5_adaptive_k_min: u32 = 0,
    p5_adaptive_k_max: u32 = 0,
    p5_adaptive_mass_thresh: f32 = 0.0,
    p5_query_pool_len: u32 = 8,
    p5_max_bg_nodes: u32 = 64,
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

fn validateLedgerPath(path: []const u8) OracleError!void {
    if (std.mem.endsWith(u8, path, "phase4_ledger.jsonl")) {
        return error.Phase4LedgerProtected;
    }
}

fn appendLedgerLine(allocator: std.mem.Allocator, io: Io, path: []const u8, line: []const u8) !void {
    try validateLedgerPath(path);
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

fn parseUsizeCsv(allocator: std.mem.Allocator, csv: []const u8) ![]usize {
    var list: std.ArrayList(usize) = .empty;
    errdefer list.deinit(allocator);
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t");
        if (trimmed.len == 0) continue;
        try list.append(allocator, try std.fmt.parseInt(usize, trimmed, 10));
    }
    return list.toOwnedSlice(allocator);
}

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

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

fn elapsedMs(t0: i128) f64 {
    return @as(f64, @floatFromInt(nowNs() -| t0)) / 1_000_000.0;
}

pub const OracleCellEvalResult = struct {
    allocator: std.mem.Allocator,
    oracle_mode: Phase5OracleMode,
    gen_mode: generation.GenerationMode,
    n_windows: usize,
    total_targets: usize,
    target_hash: [64]u8,
    per_window_nll: []f64,
    per_window_targets: []usize,
    mean_nll: f64,
    ppl: f64,
    prefill_ms_median: f64,
    decode_tok_s: f64,
    lower_enc_decode_dispatches: u64,
    one_softmax_bg_dispatches: u64,
    compressed_kv_hits: u64,
    compressed_kv_misses: u64,
    compressed_kv_bg_demoted_misses: u64 = 0,
    p6_eligible_blocks_sum: u64 = 0,
    p6_shortlist_total: u64 = 0,
    p6_shortlist_resident: u64 = 0,
    p6_selected_total: u64 = 0,
    p6_selected_resident: u64 = 0,
    p6_selected_evicted: u64 = 0,
    p6_delivered_exact_blocks: u64 = 0,
    p6_delivered_bg_nodes: u64 = 0,
    p6_bg_overflow_drops: u64 = 0,
    host_phys_footprint_bytes: u64,
    metal_driver_bytes: u64,

    pub fn deinit(self: *OracleCellEvalResult) void {
        self.allocator.free(self.per_window_nll);
        self.allocator.free(self.per_window_targets);
    }
};

/// Evaluates one cell (`DD`, `SD`, `DS`, or `SS`) of the 2x2 factorial matrix on identical
/// matched windows under the exact same PHOTON checkpoint and fixed `GenerationMode`.
pub fn evalOracleCell(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    gpu_w: *const MetalPhotonWeights,
    windows: []const []const u32,
    prompt_len: usize,
    cont_len: usize,
    gen_mode: generation.GenerationMode,
    oracle_mode: Phase5OracleMode,
    cfg: Phase5OracleConfig,
) !OracleCellEvalResult {
    const max_ctx = @max(cfg.max_context_tokens, prompt_len + cont_len + 64);
    var sess = try MetalSession.init(allocator, device, photon_kernels, gpu_w, .{
        .mode = gen_mode,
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
        .phase5_oracle_mode = oracle_mode,
        .phase5_prefill_mode = cfg.prefill_mode,
        .prefill_group_q = cfg.prefill_group_q,
        .local_swa_window_override = cfg.local_swa_window_override,
        .p5_pin_sink_blocks = cfg.p5_pin_sink_blocks,
        .p5_router_mode = cfg.p5_router_mode,
        .p5_cache_policy = cfg.p5_cache_policy,
        .compressed_kv_miss_policy = cfg.p5_miss_policy,
        .p5_max_visited_nodes = cfg.p5_max_visited_nodes,
        .p5_adaptive_k_min = cfg.p5_adaptive_k_min,
        .p5_adaptive_k_max = cfg.p5_adaptive_k_max,
        .p5_adaptive_mass_thresh = cfg.p5_adaptive_mass_thresh,
        .p5_query_pool_len = cfg.p5_query_pool_len,
        .p5_max_bg_nodes = cfg.p5_max_bg_nodes,
    });
    defer sess.deinit();

    const nw = windows.len;
    const per_win = try allocator.alloc(f64, nw);
    errdefer allocator.free(per_win);
    const per_tgt = try allocator.alloc(usize, nw);
    errdefer allocator.free(per_tgt);
    const pref_ms = try allocator.alloc(f64, nw);
    defer allocator.free(pref_ms);

    var tgt_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var total_nll: f64 = 0.0;
    var total_targets: usize = 0;
    var total_dec_ns: i128 = 0;
    var total_dec_steps: usize = 0;
    var lower_disp: u64 = 0;
    var bg_disp: u64 = 0;
    var ckv_hits: u64 = 0;
    var ckv_misses: u64 = 0;
    var ckv_bg_demoted: u64 = 0;
    var p6_elig_sum: u64 = 0;
    var p6_sl_tot: u64 = 0;
    var p6_sl_res: u64 = 0;
    var p6_sel_tot: u64 = 0;
    var p6_sel_res: u64 = 0;
    var p6_sel_ev: u64 = 0;
    var p6_deliv_ex: u64 = 0;
    var p6_deliv_bg: u64 = 0;
    var p6_bg_ovf: u64 = 0;

    for (windows, 0..) |toks, wi| {
        const win_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(win_pool);
        if (toks.len < prompt_len + cont_len) return error.WindowTooShort;
        const prompt = toks[0..prompt_len];
        const cont = toks[prompt_len .. prompt_len + cont_len];
        tgt_hasher.update(std.mem.sliceAsBytes(cont));

        sess.gpu_stats.reset();
        const gs_before = sess.gpu_stats;
        const tp = nowNs();
        try sess.prefill(prompt);
        pref_ms[wi] = elapsedMs(tp);
        if (gen_mode == .rec_gen) {
            _ = sess.releaseLowerEncoders();
        }

        var w_nll: f64 = 0.0;
        for (0..cont_len) |step| {
            const lg = try sess.nextLogits();
            const nll = nllFromLogitsF64(lg, cont[step]);
            if (!std.math.isFinite(nll)) return error.NonFiniteLogits;
            w_nll += nll;
            if (step + 1 < cont_len) {
                const ts = nowNs();
                _ = try sess.stepForcedToken(cont[step]);
                total_dec_ns += nowNs() -| ts;
                total_dec_steps += 1;
            }
        }
        per_win[wi] = w_nll / @as(f64, @floatFromInt(cont_len));
        per_tgt[wi] = cont_len;
        total_nll += w_nll;
        total_targets += cont_len;
        const gs_win = try metal.photon_runtime.MetalGpuStats.diffChecked(sess.gpu_stats, gs_before);
        lower_disp += gs_win.lower_encoder_decode_dispatches;
        bg_disp += gs_win.one_softmax_bg_dispatches;
        ckv_hits += gs_win.compressed_kv_hits;
        ckv_misses += gs_win.compressed_kv_misses;
        ckv_bg_demoted += gs_win.compressed_kv_bg_demoted_misses;
        p6_elig_sum += gs_win.p6_eligible_blocks_sum;
        p6_sl_tot += gs_win.p6_shortlist_total;
        p6_sl_res += gs_win.p6_shortlist_resident;
        p6_sel_tot += gs_win.p6_selected_total;
        p6_sel_res += gs_win.p6_selected_resident;
        p6_sel_ev += gs_win.p6_selected_evicted;
        p6_deliv_ex += gs_win.p6_delivered_exact_blocks;
        p6_deliv_bg += gs_win.p6_delivered_bg_nodes;
        p6_bg_ovf += gs_win.p6_bg_overflow_drops;
    }

    var dig: [32]u8 = undefined;
    tgt_hasher.final(&dig);
    const hex = phase4_corpus.digestToHex(dig);
    std.mem.sort(f64, pref_ms, {}, std.sort.asc(f64));
    const med_pref = if (nw > 0) pref_ms[nw / 2] else 0.0;
    const dec_ms = @as(f64, @floatFromInt(total_dec_ns)) / 1_000_000.0;
    const mean_nll = total_nll / @as(f64, @floatFromInt(@max(total_targets, 1)));

    return .{
        .allocator = allocator,
        .oracle_mode = oracle_mode,
        .gen_mode = gen_mode,
        .n_windows = nw,
        .total_targets = total_targets,
        .target_hash = hex,
        .per_window_nll = per_win,
        .per_window_targets = per_tgt,
        .mean_nll = mean_nll,
        .ppl = @exp(mean_nll),
        .prefill_ms_median = med_pref,
        .decode_tok_s = if (dec_ms > 0.0) (@as(f64, @floatFromInt(total_dec_steps)) * 1000.0) / dec_ms else 0.0,
        .lower_enc_decode_dispatches = lower_disp,
        .one_softmax_bg_dispatches = bg_disp,
        .compressed_kv_hits = ckv_hits,
        .compressed_kv_misses = ckv_misses,
        .compressed_kv_bg_demoted_misses = ckv_bg_demoted,
        .p6_eligible_blocks_sum = p6_elig_sum,
        .p6_shortlist_total = p6_sl_tot,
        .p6_shortlist_resident = p6_sl_res,
        .p6_selected_total = p6_sel_tot,
        .p6_selected_resident = p6_sel_res,
        .p6_selected_evicted = p6_sel_ev,
        .p6_delivered_exact_blocks = p6_deliv_ex,
        .p6_delivered_bg_nodes = p6_deliv_bg,
        .p6_bg_overflow_drops = p6_bg_ovf,
        .host_phys_footprint_bytes = Device.hostPhysFootprintBytes(),
        .metal_driver_bytes = device.driverCurrentAllocatedBytes(),
    };
}

/// Runs synchronized `DD` vs `SD` (or `DD` vs `cand_mode`) state fidelity sweep across
/// log-spaced prompt positions, tile edges, first target, and decode horizons on one window.
pub fn runStateFidelitySweep(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    gpu_w: *const MetalPhotonWeights,
    tokens: []const u32,
    prompt_len: usize,
    cont_len: usize,
    gen_mode: generation.GenerationMode,
    ref_mode: Phase5OracleMode,
    cand_mode: Phase5OracleMode,
    layer_ids: []const usize,
    cfg: Phase5OracleConfig,
) !struct { reports: []PositionStateFidelityReport, summary: DriftOnsetSummary } {
    if (tokens.len < prompt_len + cont_len) return error.WindowTooShort;
    const max_ctx = @max(cfg.max_context_tokens, prompt_len + cont_len + 64);

    const eff_w: usize = cfg.local_swa_window_override orelse gpu_w.config.local_swa_window;
    const positions = try buildDefaultProbePositions(allocator, prompt_len, cont_len, eff_w);
    defer allocator.free(positions);

    var ref_probe = try MetalStateProbe.init(device, &gpu_w.config, layer_ids);
    defer ref_probe.deinit();
    var cand_probe = try MetalStateProbe.init(device, &gpu_w.config, layer_ids);
    defer cand_probe.deinit();

    const makeSessCfg = struct {
        fn run(c: Phase5OracleConfig, gm: generation.GenerationMode, om: Phase5OracleMode, mctx: usize) generation.SessionConfig {
            return .{
                .mode = gm,
                .max_context_tokens = mctx,
                .sampling = .{ .mode = .greedy },
                .sparse_recall_top_k_override = c.recall_k,
                .one_softmax_bg_mode = c.bg_mode,
                .bg_log_w_bias = c.bg_log_w_bias,
                .sparse_router_mode = c.router_mode,
                .router_seed = c.seed,
                .router_refresh_interval = c.router_refresh_interval,
                .router_inv_temp = c.router_inv_temp,
                .router_min_layer_frac = c.router_min_layer_frac,
                .use_fused_hint8_decode = c.use_fused_hint8_decode,
                .recall_repr_mode = c.recall_repr_mode,
                .recall_halo_blocks = c.recall_halo_blocks,
                .recall_kv_cache_cap_mib = c.recall_kv_cache_cap_mib,
                .bg_adaptive_top_m = c.bg_adaptive_top_m,
                .phase5_oracle_mode = om,
                .phase5_prefill_mode = c.prefill_mode,
                .prefill_group_q = c.prefill_group_q,
                .local_swa_window_override = c.local_swa_window_override,
                .p5_pin_sink_blocks = c.p5_pin_sink_blocks,
                .p5_router_mode = c.p5_router_mode,
                .p5_cache_policy = c.p5_cache_policy,
                .compressed_kv_miss_policy = c.p5_miss_policy,
                .p5_max_visited_nodes = c.p5_max_visited_nodes,
                .p5_adaptive_k_min = c.p5_adaptive_k_min,
                .p5_adaptive_k_max = c.p5_adaptive_k_max,
                .p5_adaptive_mass_thresh = c.p5_adaptive_mass_thresh,
                .p5_query_pool_len = c.p5_query_pool_len,
                .p5_max_bg_nodes = c.p5_max_bg_nodes,
            };
        }
    }.run;

    var ref_sess = try MetalSession.init(allocator, device, photon_kernels, gpu_w, makeSessCfg(cfg, gen_mode, ref_mode, max_ctx));
    defer ref_sess.deinit();
    var cand_sess = try MetalSession.init(allocator, device, photon_kernels, gpu_w, makeSessCfg(cfg, gen_mode, cand_mode, max_ctx));
    defer cand_sess.deinit();
    ref_sess.attachStateProbe(&ref_probe);
    cand_sess.attachStateProbe(&cand_probe);

    var reports: std.ArrayList(PositionStateFidelityReport) = .empty;
    errdefer {
        for (reports.items) |*r| r.deinit();
        reports.deinit(allocator);
    }

    // 1. Prompt positions strictly `< prompt_len` (each prefills `tokens[0..pos.seq_len]`)
    for (positions) |pos| {
        if (pos.decode_horizon > 0 or pos.seq_len >= prompt_len) continue;
        const pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);
        try ref_sess.prefill(tokens[0..pos.seq_len]);
        try cand_sess.prefill(tokens[0..pos.seq_len]);
        const next_tgt: ?u32 = if (pos.seq_len < tokens.len) tokens[pos.seq_len] else null;
        try reports.append(allocator, try compareSessionsStateAtCurrentStep(
            allocator,
            &ref_sess,
            &cand_sess,
            &ref_probe,
            &cand_probe,
            layer_ids,
            pos,
            next_tgt,
        ));
    }

    // 2. Full prompt prefill (`first_target` at `prompt_len`), then step through decode horizons
    try ref_sess.prefill(tokens[0..prompt_len]);
    try cand_sess.prefill(tokens[0..prompt_len]);
    if (gen_mode == .rec_gen) {
        _ = ref_sess.releaseLowerEncoders();
        _ = cand_sess.releaseLowerEncoders();
    }

    for (positions) |pos| {
        if (pos.kind == .first_target) {
            const next_tgt: ?u32 = if (prompt_len < tokens.len) tokens[prompt_len] else null;
            try reports.append(allocator, try compareSessionsStateAtCurrentStep(
                allocator,
                &ref_sess,
                &cand_sess,
                &ref_probe,
                &cand_probe,
                layer_ids,
                pos,
                next_tgt,
            ));
        }
    }

    var stepped: usize = 0;
    for (positions) |pos| {
        if (pos.decode_horizon == 0) continue;
        while (stepped < pos.decode_horizon) : (stepped += 1) {
            const tok = tokens[prompt_len + stepped];
            _ = try ref_sess.stepForcedToken(tok);
            _ = try cand_sess.stepForcedToken(tok);
        }
        const next_tgt: ?u32 = if (prompt_len + stepped < tokens.len) tokens[prompt_len + stepped] else null;
        try reports.append(allocator, try compareSessionsStateAtCurrentStep(
            allocator,
            &ref_sess,
            &cand_sess,
            &ref_probe,
            &cand_probe,
            layer_ids,
            pos,
            next_tgt,
        ));
    }

    const owned = try reports.toOwnedSlice(allocator);
    const summary = summarizeDriftOnset(owned);
    return .{ .reports = owned, .summary = summary };
}

fn loadPhotonWeights(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    rfrt_path: []const u8,
) !struct { weights: MetalPhotonWeights, manifest_sha: [64]u8 } {
    var file = try Io.Dir.cwd().openFile(io, rfrt_path, .{ .mode = .read_only });
    defer file.close(io);
    const stat = try file.stat(io);
    const map_len: usize = @intCast(stat.size);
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
    const msha = phase4_corpus.digestToHex(reader.validated.sha256);
    const w = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, device, &reader, .{
        .storage_mode = .shared,
    });
    return .{ .weights = w, .manifest_sha = msha };
}

fn appendF64ArrayJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), vals: []const f64) !void {
    try out.append(allocator, '[');
    for (vals, 0..) |v, i| {
        try out.print(allocator, "{s}{d:.6}", .{ if (i > 0) "," else "", v });
    }
    try out.append(allocator, ']');
}

fn appendTermCiJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), key: []const u8, t: TermDecompositionCi) !void {
    try out.print(
        allocator,
        "\"{s}\":{{\"mean_nats\":{d:.6},\"pooled_nats\":{d:.6},\"rel_ppl_pct\":{d:.4},\"pooled_rel_ppl_pct\":{d:.4},\"ci_lo_nats\":{d:.6},\"ci_hi_nats\":{d:.6},\"ci_lo_rel_ppl_pct\":{d:.4},\"ci_hi_rel_ppl_pct\":{d:.4}}}",
        .{ key, t.mean_nats, t.pooled_nats, t.rel_ppl_pct, t.pooled_rel_ppl_pct, t.ci_lo_nats, t.ci_hi_nats, t.ci_lo_rel_ppl_pct, t.ci_hi_rel_ppl_pct },
    );
}

pub fn runPhase5OraclePipeline(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: Phase5OracleConfig,
    out: *Io.Writer,
) !void {
    if (cfg.load_drafter) return error.DrafterMustBeDisabled;
    try validateLedgerPath(cfg.ledger_out_path);

    var ts_buf: [32]u8 = undefined;
    const ts_str = utcNowIso8601(&ts_buf);

    const ppath = cfg.photon_rfrt_path orelse return error.InvalidArguments;
    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.hf_dir});
    defer allocator.free(tok_path);
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited);
    defer allocator.free(tok_bytes);
    const tok_sha = phase3_eval.hashBytesHex(tok_bytes);

    const man_path = cfg.manifest_path orelse try std.fmt.allocPrint(allocator, "{s}/manifests/dev_manifest.json", .{cfg.p4_base_dir});
    defer if (cfg.manifest_path == null) allocator.free(man_path);

    // Detect Phase V schema v3 vs Phase IV manifest cleanly (both enforce non-confirmation access!)
    const man_bytes = try Io.Dir.cwd().readFileAlloc(io, man_path, allocator, .unlimited);
    defer allocator.free(man_bytes);
    const is_phase5_schema: bool = blk: {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, man_bytes, .{}) catch break :blk false;
        defer parsed.deinit();
        if (parsed.value != .object) break :blk false;
        if (parsed.value.object.get("schema_version")) |sv| {
            if (sv == .integer and sv.integer == phase5_corpus.PHASE5_SCHEMA_VERSION) break :blk true;
        }
        break :blk false;
    };

    var p4_suite_opt: ?phase4_corpus.LoadedEvalSuite = null;
    defer if (p4_suite_opt) |*s| s.deinit();
    var p5_suite_opt: ?phase5_corpus.LoadedPhase5EvalSuite = null;
    defer if (p5_suite_opt) |*s| s.deinit();

    var partition: phase4_corpus.PartitionKind = .development;
    var suite_name_loaded: []const u8 = cfg.suite_name;
    var manifest_sha: [64]u8 = @splat('0');
    var prompt_len: usize = 0;
    var cont_len: usize = 0;

    var all_toks: std.ArrayList([]const u32) = .empty;
    defer all_toks.deinit(allocator);
    var all_domains: std.ArrayList(phase4_corpus.DomainKind) = .empty;
    defer all_domains.deinit(allocator);
    var all_doc_wins: std.ArrayList(phase3_eval.DocumentWindow) = .empty;
    defer all_doc_wins.deinit(allocator);

    var p4_full_ws_opt: ?phase3_eval.DocumentWindowSet = null;
    defer if (p4_full_ws_opt) |*ws| ws.deinit();

    if (is_phase5_schema) {
        const assets = try phase5_corpus.hashQwen38TokenizerAssets(allocator, io, cfg.hf_dir);
        p5_suite_opt = try phase5_corpus.loadPhase5EvalSuite(
            allocator,
            io,
            man_path,
            cfg.suite_name,
            assets,
            .dev_tuning,
            null,
        );
        const s = &p5_suite_opt.?;
        partition = s.partition;
        suite_name_loaded = s.suite_name;
        manifest_sha = s.manifest_sha256;
        if (s.windows.len == 0) return error.EmptyWindowSet;
        prompt_len = s.windows[0].prompt_len;
        cont_len = s.windows[0].cont_len;
        for (s.windows) |w| {
            try all_toks.append(allocator, w.tokens);
            try all_domains.append(allocator, w.domain);
            try all_doc_wins.append(allocator, .{
                .doc_id = w.window_id,
                .source_file = w.window_id,
                .tokens = w.tokens,
                .slice_sha256 = w.window_sha256,
            });
        }
    } else {
        p4_suite_opt = try phase4_corpus.loadFrozenEvalSuite(allocator, io, man_path, cfg.suite_name, &tok_sha, .{
            .allow_confirmation = false,
        });
        const s = &p4_suite_opt.?;
        try phase5_lock.enforcePartitionAccess(.dev_tuning, s.partition);
        partition = s.partition;
        suite_name_loaded = s.suite_name;
        manifest_sha = s.manifest_sha256;
        if (s.windows.len == 0) return error.EmptyWindowSet;
        prompt_len = s.windows[0].prompt_len;
        cont_len = s.windows[0].cont_len;
        p4_full_ws_opt = try s.toDocumentWindowSet(allocator);
        for (s.windows, 0..) |w, wi| {
            try all_toks.append(allocator, w.tokens);
            try all_domains.append(allocator, w.domain);
            try all_doc_wins.append(allocator, p4_full_ws_opt.?.windows[wi]);
        }
    }

    // Select subset (balanced per-domain or prefix limit, or full dev suite)
    var sel_indices: std.ArrayList(usize) = .empty;
    defer sel_indices.deinit(allocator);
    if (cfg.per_domain_limit > 0) {
        var dom_cnt: [phase4_corpus.DomainKind.ALL.len]usize = @splat(0);
        for (all_domains.items, 0..) |dom, idx| {
            if (dom_cnt[dom.idx()] < cfg.per_domain_limit) {
                dom_cnt[dom.idx()] += 1;
                try sel_indices.append(allocator, idx);
            }
        }
    } else {
        const lim = if (cfg.eval_windows_limit > 0 and cfg.eval_windows_limit < all_toks.items.len)
            cfg.eval_windows_limit
        else
            all_toks.items.len;
        for (0..lim) |idx| try sel_indices.append(allocator, idx);
    }
    if (sel_indices.items.len == 0) return error.EmptyWindowSet;

    const n_eval = sel_indices.items.len;
    const sel_toks = try allocator.alloc([]const u32, n_eval);
    defer allocator.free(sel_toks);
    const sel_doc_wins = try allocator.alloc(phase3_eval.DocumentWindow, n_eval);
    defer allocator.free(sel_doc_wins);

    for (sel_indices.items, 0..) |src_i, dst_i| {
        sel_toks[dst_i] = all_toks.items[src_i];
        sel_doc_wins[dst_i] = all_doc_wins.items[src_i];
    }
    const sub_ws = phase3_eval.DocumentWindowSet{
        .allocator = allocator,
        .partition = .fw_dev,
        .corpus_dir = @constCast(man_path),
        .windows = sel_doc_wins,
        .combined_sha256 = manifest_sha,
        .files_scanned = 1,
    };

    try out.print("\n=== REFRACT Phase V P5-G1 2x2 Oracle | run_id={s} | suite={s} ({d}w, P={d}, C={d}) ===\n", .{
        cfg.run_id, suite_name_loaded, n_eval, prompt_len, cont_len,
    });

    var device = try Device.initDefault();
    defer device.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    // Optional Native reference on identical windows & target hashes
    var native_res: ?phase3_eval.MultiWindowEvalResult = null;
    defer if (native_res) |*nr| nr.deinit();
    if (cfg.native_hint8_rfrt_path) |npath| {
        native_res = try phase3_eval.evalMultiWindowNativeWithOpts(
            allocator,
            io,
            &device,
            &photon_kernels,
            npath,
            &sub_ws,
            prompt_len,
            cont_len,
            cfg.native_kv_precision,
            cfg.native_prefill_chunk,
        );
        try out.print("  [Native kv={s}] mean_nll={d:.6} PPL={d:.4} tgt_hash={s}\n", .{
            cfg.native_kv_precision.name(),
            native_res.?.mean_nll,
            native_res.?.ppl,
            native_res.?.target_hash[0..16],
        });
    }

    var loaded = try loadPhotonWeights(allocator, io, &device, ppath);
    defer loaded.weights.deinit();

    const gen_modes: []const generation.GenerationMode = switch (cfg.gen_mode) {
        .rec_gen => &.{.rec_gen},
        .hier_gen => &.{.hier_gen},
        .both => &.{ .rec_gen, .hier_gen },
    };

    for (gen_modes) |gm| {
        var r_dd = try evalOracleCell(allocator, &device, &photon_kernels, &loaded.weights, sel_toks, prompt_len, cont_len, gm, .dd, cfg);
        defer r_dd.deinit();
        var r_sd = try evalOracleCell(allocator, &device, &photon_kernels, &loaded.weights, sel_toks, prompt_len, cont_len, gm, .sd, cfg);
        defer r_sd.deinit();
        var r_ds = try evalOracleCell(allocator, &device, &photon_kernels, &loaded.weights, sel_toks, prompt_len, cont_len, gm, .ds, cfg);
        defer r_ds.deinit();
        var r_ss = try evalOracleCell(allocator, &device, &photon_kernels, &loaded.weights, sel_toks, prompt_len, cont_len, gm, .ss, cfg);
        defer r_ss.deinit();

        // Fail closed on any target hash mismatch across factorial cells or native reference
        if (!std.mem.eql(u8, &r_dd.target_hash, &r_sd.target_hash) or
            !std.mem.eql(u8, &r_dd.target_hash, &r_ds.target_hash) or
            !std.mem.eql(u8, &r_dd.target_hash, &r_ss.target_hash))
        {
            return error.TargetSequenceMismatch;
        }
        if (native_res) |*nr| {
            if (nr.total_targets != r_dd.total_targets or !std.mem.eql(u8, &nr.target_hash, &r_dd.target_hash)) {
                return error.TargetSequenceMismatch;
            }
        }

        const decomp = try computeFactorialNllDecomposition(
            allocator,
            if (native_res) |*nr| nr.per_window_nll else null,
            r_dd.per_window_nll,
            r_sd.per_window_nll,
            r_ds.per_window_nll,
            r_ss.per_window_nll,
            r_dd.per_window_targets,
            r_dd.target_hash,
            cfg.bootstrap_resamples,
            cfg.seed,
        );

        try out.print(
            "  [{s}] DD={d:.5} SD={d:.5} DS={d:.5} SS={d:.5} | d_arch={d:.5}({d:.2}%) d_prefill={d:.5}({d:.2}%) d_dec={d:.5}({d:.2}%) d_int={d:.5}({d:.2}%) | id_res={e:.2}\n",
            .{
                @tagName(gm),
                decomp.mean_nll_dd,
                decomp.mean_nll_sd,
                decomp.mean_nll_ds,
                decomp.mean_nll_ss,
                decomp.delta_architecture.mean_nats,
                decomp.delta_architecture.rel_ppl_pct,
                decomp.delta_prefill.mean_nats,
                decomp.delta_prefill.rel_ppl_pct,
                decomp.delta_dec.mean_nats,
                decomp.delta_dec.rel_ppl_pct,
                decomp.delta_int.mean_nats,
                decomp.delta_int.rel_ppl_pct,
                decomp.identity_residual_mean,
            },
        );

        var rec: std.ArrayList(u8) = .empty;
        defer rec.deinit(allocator);
        try rec.print(
            allocator,
            "{{\"run_id\":\"{s}\",\"gate\":\"P5-G1\",\"record_kind\":\"nll_decomposition\",\"utc\":\"{s}\",\"model\":\"{s}\",\"ckpt_manifest_sha\":\"{s}\",\"partition\":\"{s}\",\"suite\":\"{s}\",\"manifest_sha\":\"{s}\",\"gen_mode\":\"{s}\",\"router\":\"{s}\",\"k\":{d},\"bg\":\"{s}\",\"repr\":\"{s}\",\"load_drafter\":false,\"n_windows\":{d},\"prompt_len\":{d},\"cont_len\":{d},\"total_targets\":{d},\"target_hash\":\"{s}\",\"has_native\":{},\"mean_nll\":{{\"native\":{d:.6},\"DD\":{d:.6},\"SD\":{d:.6},\"DS\":{d:.6},\"SS\":{d:.6}}},\"pooled_nll\":{{\"native\":{d:.6},\"DD\":{d:.6},\"SD\":{d:.6},\"DS\":{d:.6},\"SS\":{d:.6}}},\"decomposition\":{{",
            .{
                cfg.run_id,
                ts_str,
                cfg.model_label,
                loaded.manifest_sha,
                @tagName(partition),
                suite_name_loaded,
                manifest_sha,
                @tagName(gm),
                @tagName(cfg.router_mode),
                cfg.recall_k,
                @tagName(cfg.bg_mode),
                @tagName(cfg.recall_repr_mode),
                n_eval,
                prompt_len,
                cont_len,
                decomp.total_targets,
                decomp.target_hash,
                decomp.has_native,
                decomp.mean_nll_native,
                decomp.mean_nll_dd,
                decomp.mean_nll_sd,
                decomp.mean_nll_ds,
                decomp.mean_nll_ss,
                decomp.pooled_nll_native,
                decomp.pooled_nll_dd,
                decomp.pooled_nll_sd,
                decomp.pooled_nll_ds,
                decomp.pooled_nll_ss,
            },
        );
        try appendTermCiJson(allocator, &rec, "delta_architecture", decomp.delta_architecture);
        try rec.append(allocator, ',');
        try appendTermCiJson(allocator, &rec, "delta_prefill", decomp.delta_prefill);
        try rec.append(allocator, ',');
        try appendTermCiJson(allocator, &rec, "delta_dec", decomp.delta_dec);
        try rec.append(allocator, ',');
        try appendTermCiJson(allocator, &rec, "delta_int", decomp.delta_int);
        try rec.append(allocator, ',');
        try appendTermCiJson(allocator, &rec, "total_delta", decomp.total_delta);
        try rec.print(
            allocator,
            "}},\"identity_residual_mean\":{e:.3},\"identity_residual_pooled\":{e:.3},\"max_window_identity_residual\":{e:.3},\"lower_enc_decode_dispatches\":{{\"DD\":{d},\"SD\":{d},\"DS\":{d},\"SS\":{d}}},\"bg_dispatches\":{{\"DD\":{d},\"SD\":{d},\"DS\":{d},\"SS\":{d}}},\"per_win_nll\":{{\"DD\":",
            .{
                decomp.identity_residual_mean,
                decomp.identity_residual_pooled,
                decomp.max_window_identity_residual,
                r_dd.lower_enc_decode_dispatches,
                r_sd.lower_enc_decode_dispatches,
                r_ds.lower_enc_decode_dispatches,
                r_ss.lower_enc_decode_dispatches,
                r_dd.one_softmax_bg_dispatches,
                r_sd.one_softmax_bg_dispatches,
                r_ds.one_softmax_bg_dispatches,
                r_ss.one_softmax_bg_dispatches,
            },
        );
        try appendF64ArrayJson(allocator, &rec, r_dd.per_window_nll);
        try rec.appendSlice(allocator, ",\"SD\":");
        try appendF64ArrayJson(allocator, &rec, r_sd.per_window_nll);
        try rec.appendSlice(allocator, ",\"DS\":");
        try appendF64ArrayJson(allocator, &rec, r_ds.per_window_nll);
        try rec.appendSlice(allocator, ",\"SS\":");
        try appendF64ArrayJson(allocator, &rec, r_ss.per_window_nll);
        if (native_res) |*nr| {
            try rec.appendSlice(allocator, ",\"native\":");
            try appendF64ArrayJson(allocator, &rec, nr.per_window_nll);
        }
        try rec.appendSlice(allocator, "}}");
        try appendLedgerLine(allocator, io, cfg.ledger_out_path, rec.items);

        // Optional P5-G2 cells (`HD` = causal hier prefill + dense decode; `HS` = causal hier prefill + sparse decode)
        const eval_g2 = (cfg.mode == .g2_oracle) or cfg.include_g2_cells;
        if (eval_g2) {
            var r_hd = try evalOracleCell(allocator, &device, &photon_kernels, &loaded.weights, sel_toks, prompt_len, cont_len, gm, .hd, cfg);
            defer r_hd.deinit();
            var r_hs = try evalOracleCell(allocator, &device, &photon_kernels, &loaded.weights, sel_toks, prompt_len, cont_len, gm, .hs, cfg);
            defer r_hs.deinit();

            if (!std.mem.eql(u8, &r_dd.target_hash, &r_hd.target_hash) or
                !std.mem.eql(u8, &r_dd.target_hash, &r_hs.target_hash))
            {
                return error.TargetSequenceMismatch;
            }

            const decomp_g2 = try computeFactorialNllDecomposition(
                allocator,
                if (native_res) |*nr| nr.per_window_nll else null,
                r_dd.per_window_nll,
                r_hd.per_window_nll,
                r_ds.per_window_nll,
                r_hs.per_window_nll,
                r_dd.per_window_targets,
                r_dd.target_hash,
                cfg.bootstrap_resamples,
                cfg.seed,
            );

            try out.print(
                "  [{s} P5-G2 Q={d}] HD={d:.5} HS={d:.5} | d_prefill_g2={d:.5}({d:.2}%) d_int_g2={d:.5}({d:.2}%) total_g2={d:.5}({d:.2}%) | prefill_ms HD={d:.1} HS={d:.1}\n",
                .{
                    @tagName(gm),
                    cfg.prefill_group_q,
                    r_hd.mean_nll,
                    r_hs.mean_nll,
                    decomp_g2.delta_prefill.mean_nats,
                    decomp_g2.delta_prefill.rel_ppl_pct,
                    decomp_g2.delta_int.mean_nats,
                    decomp_g2.delta_int.rel_ppl_pct,
                    decomp_g2.total_delta.mean_nats,
                    decomp_g2.total_delta.rel_ppl_pct,
                    r_hd.prefill_ms_median,
                    r_hs.prefill_ms_median,
                },
            );

            var g2rec: std.ArrayList(u8) = .empty;
            defer g2rec.deinit(allocator);
            try g2rec.print(
                allocator,
                "{{\"run_id\":\"{s}\",\"gate\":\"P5-G2\",\"record_kind\":\"nll_decomposition\",\"utc\":\"{s}\",\"model\":\"{s}\",\"ckpt_manifest_sha\":\"{s}\",\"partition\":\"{s}\",\"suite\":\"{s}\",\"manifest_sha\":\"{s}\",\"gen_mode\":\"{s}\",\"prefill_mode\":\"{s}\",\"group_q\":{d},\"router\":\"{s}\",\"k\":{d},\"bg\":\"{s}\",\"repr\":\"{s}\",\"n_windows\":{d},\"prompt_len\":{d},\"cont_len\":{d},\"total_targets\":{d},\"target_hash\":\"{s}\",\"mean_nll\":{{\"DD\":{d:.6},\"HD\":{d:.6},\"DS\":{d:.6},\"HS\":{d:.6}}},\"decomposition\":{{",
                .{
                    cfg.run_id,
                    ts_str,
                    cfg.model_label,
                    loaded.manifest_sha,
                    @tagName(partition),
                    suite_name_loaded,
                    manifest_sha,
                    @tagName(gm),
                    @tagName(if (cfg.prefill_mode == .legacy_swa) Phase5PrefillMode.causal_group_frontier else cfg.prefill_mode),
                    cfg.prefill_group_q,
                    @tagName(cfg.router_mode),
                    cfg.recall_k,
                    @tagName(cfg.bg_mode),
                    @tagName(cfg.recall_repr_mode),
                    n_eval,
                    prompt_len,
                    cont_len,
                    decomp_g2.total_targets,
                    decomp_g2.target_hash,
                    decomp_g2.mean_nll_dd,
                    decomp_g2.mean_nll_sd,
                    decomp_g2.mean_nll_ds,
                    decomp_g2.mean_nll_ss,
                },
            );
            try appendTermCiJson(allocator, &g2rec, "delta_prefill_g2", decomp_g2.delta_prefill);
            try g2rec.append(allocator, ',');
            try appendTermCiJson(allocator, &g2rec, "delta_dec", decomp_g2.delta_dec);
            try g2rec.append(allocator, ',');
            try appendTermCiJson(allocator, &g2rec, "delta_int_g2", decomp_g2.delta_int);
            try g2rec.append(allocator, ',');
            try appendTermCiJson(allocator, &g2rec, "total_delta_g2", decomp_g2.total_delta);
            try g2rec.print(
                allocator,
                "}},\"prefill_ms_median\":{{\"HD\":{d:.3},\"HS\":{d:.3}}},\"lower_enc_decode_dispatches\":{{\"HD\":{d},\"HS\":{d}}},\"per_win_nll\":{{\"HD\":",
                .{
                    r_hd.prefill_ms_median,
                    r_hs.prefill_ms_median,
                    r_hd.lower_enc_decode_dispatches,
                    r_hs.lower_enc_decode_dispatches,
                },
            );
            try appendF64ArrayJson(allocator, &g2rec, r_hd.per_window_nll);
            try g2rec.appendSlice(allocator, ",\"HS\":");
            try appendF64ArrayJson(allocator, &g2rec, r_hs.per_window_nll);
            try g2rec.appendSlice(allocator, "}}");
            try appendLedgerLine(allocator, io, cfg.ledger_out_path, g2rec.items);
        }

        // Optional §3.3 State Fidelity Sweep (DD vs SD, plus DD vs HD when G2 enabled)
        if (cfg.run_state_fidelity and cfg.state_fidelity_windows > 0) {
            const layer_ids = if (cfg.probe_layers_csv) |csv|
                try parseUsizeCsv(allocator, csv)
            else
                try selectDefaultProbeLayers(allocator, &loaded.weights.config);
            defer allocator.free(layer_ids);

            const cand_modes: []const Phase5OracleMode = if (eval_g2) &.{ .sd, .hd } else &.{.sd};
            const n_fid_w = @min(cfg.state_fidelity_windows, n_eval);
            for (cand_modes) |cand_om| {
            for (0..n_fid_w) |wi| {
                const sweep = try runStateFidelitySweep(
                    allocator,
                    &device,
                    &photon_kernels,
                    &loaded.weights,
                    sel_toks[wi],
                    prompt_len,
                    cont_len,
                    gm,
                    .dd,
                    cand_om,
                    layer_ids,
                    cfg,
                );
                defer {
                    for (sweep.reports) |*r| r.deinit();
                    allocator.free(sweep.reports);
                }

                var srec: std.ArrayList(u8) = .empty;
                defer srec.deinit(allocator);
                try srec.print(
                    allocator,
                    "{{\"run_id\":\"{s}\",\"gate\":\"{s}\",\"record_kind\":\"state_fidelity\",\"utc\":\"{s}\",\"model\":\"{s}\",\"gen_mode\":\"{s}\",\"ref_mode\":\"DD\",\"cand_mode\":\"{s}\",\"window_idx\":{d},\"first_drift_seq_len\":{d},\"accumulates_with_depth\":{},\"accumulates_with_length\":{},\"early_layer_rel_l2\":{d:.6},\"late_layer_rel_l2\":{d:.6},\"positions\":[",
                    .{
                        cfg.run_id,
                        if (cand_om == .hd) "P5-G2" else "P5-G1",
                        ts_str,
                        cfg.model_label,
                        @tagName(gm),
                        if (cand_om == .hd) "HD" else "SD",
                        wi,
                        sweep.summary.first_drift_seq_len orelse 0,
                        sweep.summary.accumulates_with_depth,
                        sweep.summary.accumulates_with_length,
                        sweep.summary.early_layer_mean_rel_l2,
                        sweep.summary.late_layer_mean_rel_l2,
                    },
                );
                for (sweep.reports, 0..) |*rep, pi| {
                    try srec.print(
                        allocator,
                        "{s}{{\"kind\":\"{s}\",\"seq_len\":{d},\"decode_horizon\":{d},\"max_state_rel_l2\":{d:.6},\"logit_rel_l2\":{d:.6},\"logit_cos\":{d:.6},\"logit_norm_ratio\":{d:.6},\"logit_max_abs\":{d:.6},\"kl_dd_sd\":{d:.6},\"argmax_match\":{},\"nll_delta\":{d:.6},\"gdn_layers\":[",
                        .{
                            if (pi > 0) "," else "",
                            @tagName(rep.pos.kind),
                            rep.pos.seq_len,
                            rep.pos.decode_horizon,
                            rep.max_state_rel_l2,
                            rep.logits.logits.rel_l2,
                            rep.logits.logits.cosine,
                            rep.logits.logits.norm_ratio,
                            rep.logits.logits.max_abs_err,
                            rep.logits.kl_ref_to_cand,
                            rep.logits.argmax_match,
                            rep.logits.nll_delta,
                        },
                    );
                    for (rep.gdn_layers, 0..) |g, gi| {
                        try srec.print(
                            allocator,
                            "{s}{{\"layer\":{d},\"ssm_rel_l2\":{d:.6},\"ssm_cos\":{d:.6},\"ssm_norm_ratio\":{d:.6},\"ssm_max_head_rel_l2\":{d:.6},\"ssm_max_abs\":{d:.6},\"conv_rel_l2\":{d:.6},\"hin_rel_l2\":{d:.6},\"gout_rel_l2\":{d:.6},\"lout_rel_l2\":{d:.6},\"beta_rel_l2\":{d:.6},\"decay_rel_l2\":{d:.6},\"silu_z_rel_l2\":{d:.6}}}",
                            .{
                                if (gi > 0) "," else "",
                                g.layer_idx,
                                g.ssm_state.global.rel_l2,
                                g.ssm_state.global.cosine,
                                g.ssm_state.global.norm_ratio,
                                g.ssm_state.max_rel_l2,
                                g.ssm_state.max_abs_err,
                                g.conv_state.rel_l2,
                                g.hidden_in.rel_l2,
                                g.gdn_out.global.rel_l2,
                                g.layer_out.rel_l2,
                                g.gates.beta.rel_l2,
                                g.gates.decay.rel_l2,
                                g.gates.silu_z.rel_l2,
                            },
                        );
                    }
                    try srec.appendSlice(allocator, "],\"full_attn_layers\":[");
                    for (rep.full_attn_layers, 0..) |f, fi| {
                        try srec.print(
                            allocator,
                            "{s}{{\"layer\":{d},\"k_rel_l2\":{d:.6},\"k_cos\":{d:.6},\"k_norm_ratio\":{d:.6},\"v_rel_l2\":{d:.6},\"v_cos\":{d:.6},\"v_norm_ratio\":{d:.6},\"hin_rel_l2\":{d:.6},\"ctx_rel_l2\":{d:.6},\"lout_rel_l2\":{d:.6}}}",
                            .{
                                if (fi > 0) "," else "",
                                f.layer_idx,
                                f.retained_k.global.rel_l2,
                                f.retained_k.global.cosine,
                                f.retained_k.global.norm_ratio,
                                f.retained_v.global.rel_l2,
                                f.retained_v.global.cosine,
                                f.retained_v.global.norm_ratio,
                                f.hidden_in.rel_l2,
                                f.attn_ctx.rel_l2,
                                f.layer_out.rel_l2,
                            },
                        );
                    }
                    try srec.appendSlice(allocator, "],\"hierarchy_levels\":[");
                    for (rep.hierarchy_levels, 0..) |hl, hi| {
                        try srec.print(
                            allocator,
                            "{s}{{\"level\":{d},\"rec_rel_l2\":{d:.6},\"rec_cos\":{d:.6},\"conv_rel_l2\":{d:.6},\"conv_cos\":{d:.6},\"enc_k_rel_l2\":{d:.6},\"enc_v_rel_l2\":{d:.6}}}",
                            .{
                                if (hi > 0) "," else "",
                                hl.level,
                                hl.active_rec.rel_l2,
                                hl.active_rec.cosine,
                                hl.active_conv.rel_l2,
                                hl.active_conv.cosine,
                                if (hl.enc_k_last) |ek| ek.rel_l2 else 0.0,
                                if (hl.enc_v_last) |ev| ev.rel_l2 else 0.0,
                            },
                        );
                    }
                    try srec.appendSlice(allocator, "]}");
                }
                try srec.appendSlice(allocator, "]}");
                try appendLedgerLine(allocator, io, cfg.ledger_out_path, srec.items);
            }
            }
        }
    }
    try out.flush();
}
