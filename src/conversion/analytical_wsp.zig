const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const reference = @import("../reference/mod.zig");
const teacher = @import("teacher.zig");
const conv_init = @import("init.zig");
const wsp = @import("wsp.zig");
const gdn_lift = @import("gdn_lift.zig");
const hier_attn = @import("hier_attn.zig");

const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const HostTensor = core.HostTensor;
const DeterministicRng = reference.DeterministicRng;

pub const Error = std.mem.Allocator.Error || photon.Error || wsp.Error || error{
    DimensionMismatch,
    EmptyData,
    NonFiniteValue,
};

// ---------------------------------------------------------------------------
// 1. Numerical & Distributional Evaluation Metrics (Directive §12)
// ---------------------------------------------------------------------------

pub const TensorErrorMetrics = struct {
    max_abs_err: f64,
    rel_l2_err: f64,
    cosine_sim: f64,
};

pub fn computeTensorErrorsF32(ref: []const f32, cand: []const f32) TensorErrorMetrics {
    std.debug.assert(ref.len == cand.len and ref.len > 0);
    var max_abs: f64 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var cand_sq: f64 = 0.0;
    var dot: f64 = 0.0;
    for (ref, cand) |r, c| {
        if (!std.math.isFinite(r) or !std.math.isFinite(c)) {
            return .{ .max_abs_err = std.math.inf(f64), .rel_l2_err = std.math.inf(f64), .cosine_sim = -1.0 };
        }
        const rf: f64 = r;
        const cf: f64 = c;
        const d = @abs(rf - cf);
        if (d > max_abs) max_abs = d;
        diff_sq += d * d;
        ref_sq += rf * rf;
        cand_sq += cf * cf;
        dot += rf * cf;
    }
    return .{
        .max_abs_err = max_abs,
        .rel_l2_err = @sqrt(diff_sq) / @max(@sqrt(ref_sq), 1e-12),
        .cosine_sim = dot / @max(@sqrt(ref_sq * cand_sq), 1e-12),
    };
}

pub fn computeTensorErrorsF64(ref: []const f64, cand: []const f64) TensorErrorMetrics {
    std.debug.assert(ref.len == cand.len and ref.len > 0);
    var max_abs: f64 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var cand_sq: f64 = 0.0;
    var dot: f64 = 0.0;
    for (ref, cand) |rf, cf| {
        if (!std.math.isFinite(rf) or !std.math.isFinite(cf)) {
            return .{ .max_abs_err = std.math.inf(f64), .rel_l2_err = std.math.inf(f64), .cosine_sim = -1.0 };
        }
        const d = @abs(rf - cf);
        if (d > max_abs) max_abs = d;
        diff_sq += d * d;
        ref_sq += rf * rf;
        cand_sq += cf * cf;
        dot += rf * cf;
    }
    return .{
        .max_abs_err = max_abs,
        .rel_l2_err = @sqrt(diff_sq) / @max(@sqrt(ref_sq), 1e-12),
        .cosine_sim = dot / @max(@sqrt(ref_sq * cand_sq), 1e-12),
    };
}

pub const LogitDistMetrics = struct {
    positions: usize,
    mean_kl: f64,
    max_kl: f64,
    top1_overlap: f64,
    top5_overlap: f64,
    ref_nll: f64,
    cand_nll: f64,
    ref_ppl: f64,
    cand_ppl: f64,
    rel_ppl_delta: f64,
    max_logit_abs_err: f64,
    mean_logit_rel_l2: f64,
};

/// Computes held-out source-vs-candidate KL(p || q), top-1/top-5 overlap, next-token NLL & PPL.
/// `ref_logits` and `cand_logits` have shape `[n_pos, vocab_size]`; `targets` has shape `[n_pos]`.
pub fn computeLogitDistMetrics(
    ref_logits: []const f32,
    cand_logits: []const f32,
    targets: []const u32,
    vocab_size: usize,
) LogitDistMetrics {
    const n_pos = targets.len;
    std.debug.assert(ref_logits.len == n_pos * vocab_size and cand_logits.len == n_pos * vocab_size);
    if (n_pos == 0) {
        return .{
            .positions = 0,
            .mean_kl = 0,
            .max_kl = 0,
            .top1_overlap = 1,
            .top5_overlap = 1,
            .ref_nll = 0,
            .cand_nll = 0,
            .ref_ppl = 1,
            .cand_ppl = 1,
            .rel_ppl_delta = 0,
            .max_logit_abs_err = 0,
            .mean_logit_rel_l2 = 0,
        };
    }

    var sum_kl: f64 = 0.0;
    var max_kl: f64 = 0.0;
    var top1_hits: usize = 0;
    var top5_hits: usize = 0;
    var sum_ref_nll: f64 = 0.0;
    var sum_cand_nll: f64 = 0.0;
    var max_abs: f64 = 0.0;
    var sum_rel_l2: f64 = 0.0;

    for (0..n_pos) |p| {
        const rl = ref_logits[p * vocab_size ..][0..vocab_size];
        const cl = cand_logits[p * vocab_size ..][0..vocab_size];
        const tgt: usize = @intCast(targets[p]);

        var max_r: f64 = -std.math.inf(f64);
        var max_c: f64 = -std.math.inf(f64);
        var argmax_r: usize = 0;
        var argmax_c: usize = 0;
        var top5_r_idx: [5]usize = @splat(0);
        var top5_r_val: [5]f64 = @splat(-std.math.inf(f64));
        var diff_sq: f64 = 0.0;
        var ref_sq: f64 = 0.0;

        for (0..vocab_size) |v| {
            const rv: f64 = rl[v];
            const cv: f64 = cl[v];
            if (rv > max_r) {
                max_r = rv;
                argmax_r = v;
            }
            if (cv > max_c) {
                max_c = cv;
                argmax_c = v;
            }
            const ad = @abs(rv - cv);
            if (ad > max_abs) max_abs = ad;
            diff_sq += ad * ad;
            ref_sq += rv * rv;

            if (rv > top5_r_val[4]) {
                var k: usize = 4;
                while (k > 0 and rv > top5_r_val[k - 1]) : (k -= 1) {
                    top5_r_val[k] = top5_r_val[k - 1];
                    top5_r_idx[k] = top5_r_idx[k - 1];
                }
                top5_r_val[k] = rv;
                top5_r_idx[k] = v;
            }
        }
        sum_rel_l2 += @sqrt(diff_sq) / @max(@sqrt(ref_sq), 1e-12);
        if (argmax_r == argmax_c) top1_hits += 1;
        for (top5_r_idx[0..@min(5, vocab_size)]) |ti| {
            if (ti == argmax_c) {
                top5_hits += 1;
                break;
            }
        }

        var se_r: f64 = 0.0;
        var se_c: f64 = 0.0;
        for (0..vocab_size) |v| {
            se_r += @exp(@as(f64, rl[v]) - max_r);
            se_c += @exp(@as(f64, cl[v]) - max_c);
        }
        const lse_r = max_r + @log(se_r);
        const lse_c = max_c + @log(se_c);

        var kl: f64 = 0.0;
        for (0..vocab_size) |v| {
            const lr = @as(f64, rl[v]) - lse_r;
            const lc = @as(f64, cl[v]) - lse_c;
            kl += @exp(lr) * (lr - lc);
        }
        if (kl < 0.0) kl = 0.0;
        sum_kl += kl;
        if (kl > max_kl) max_kl = kl;

        sum_ref_nll += -(@as(f64, rl[tgt]) - lse_r);
        sum_cand_nll += -(@as(f64, cl[tgt]) - lse_c);
    }

    const nf: f64 = @floatFromInt(n_pos);
    const ref_nll = sum_ref_nll / nf;
    const cand_nll = sum_cand_nll / nf;
    const ref_ppl = @exp(ref_nll);
    const cand_ppl = @exp(cand_nll);
    return .{
        .positions = n_pos,
        .mean_kl = sum_kl / nf,
        .max_kl = max_kl,
        .top1_overlap = @as(f64, @floatFromInt(top1_hits)) / nf,
        .top5_overlap = @as(f64, @floatFromInt(top5_hits)) / nf,
        .ref_nll = ref_nll,
        .cand_nll = cand_nll,
        .ref_ppl = ref_ppl,
        .cand_ppl = cand_ppl,
        .rel_ppl_delta = (cand_ppl - ref_ppl) / @max(ref_ppl, 1e-12),
        .max_logit_abs_err = max_abs,
        .mean_logit_rel_l2 = sum_rel_l2 / nf,
    };
}

// ---------------------------------------------------------------------------
// 2. Commutation Error, Linear Projection F_c = C F C^+, & Kernel-Inclusion Test (§8.1)
// ---------------------------------------------------------------------------

/// Computes normalized commutation error:
///   `E_comm = || F_c(C(H)) - C(F(H)) ||_F^2 / (|| C(F(H)) ||_F^2 + eps)`
pub fn computeCommutationError(fc_c_h: []const f32, c_f_h: []const f32) f64 {
    std.debug.assert(fc_c_h.len == c_f_h.len and fc_c_h.len > 0);
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (fc_c_h, c_f_h) |a, b| {
        const diff = @as(f64, a) - @as(f64, b);
        num += diff * diff;
        den += @as(f64, b) * @as(f64, b);
    }
    return num / (den + 1e-12);
}

pub const LinearProjectionResult = struct {
    allocator: std.mem.Allocator,
    m_c: usize,
    /// Projected coarse operator `F_c = C F C^+` (`[m_c, m_c]`, row-major)
    f_c: []f64,
    /// Exact right-pseudoinverse `C^+ = C^T (C C^T)^{-1}` (`[n_fine, m_c]`, row-major)
    c_pinv: []f64,
    /// Irreducible kernel-inclusion leakage `|| C F (I - C^+ C) ||_F / (|| C F ||_F + eps)`.
    /// Equals `0` iff `ker(C) subseteq ker(C F)` (exact factorization exists!).
    kernel_leakage_rel: f64,

    pub fn deinit(self: *LinearProjectionResult) void {
        self.allocator.free(self.f_c);
        self.allocator.free(self.c_pinv);
    }
};

fn choleskySolveF64(a_in: []const f64, b_inout: []f64, m: usize, rhs_cols: usize, allocator: std.mem.Allocator) std.mem.Allocator.Error!void {
    const a = try allocator.dupe(f64, a_in);
    defer allocator.free(a);
    // Cholesky A = L L^T
    for (0..m) |i| {
        for (0..i) |j| {
            var sum = a[i * m + j];
            for (0..j) |k| sum -= a[i * m + k] * a[j * m + k];
            a[i * m + j] = sum / a[j * m + j];
        }
        var diag = a[i * m + i];
        for (0..i) |k| diag -= a[i * m + k] * a[i * m + k];
        a[i * m + i] = @sqrt(@max(diag, 1e-18));
    }
    // Forward L Z = B
    for (0..m) |i| {
        for (0..i) |k| {
            const lik = a[i * m + k];
            for (0..rhs_cols) |q| b_inout[i * rhs_cols + q] -= lik * b_inout[k * rhs_cols + q];
        }
        const inv = 1.0 / a[i * m + i];
        for (0..rhs_cols) |q| b_inout[i * rhs_cols + q] *= inv;
    }
    // Back L^T X = Z
    var ii: usize = m;
    while (ii > 0) {
        ii -= 1;
        for (ii + 1..m) |k| {
            const lki = a[k * m + ii];
            for (0..rhs_cols) |q| b_inout[ii * rhs_cols + q] -= lki * b_inout[k * rhs_cols + q];
        }
        const inv = 1.0 / a[ii * m + ii];
        for (0..rhs_cols) |q| b_inout[ii * rhs_cols + q] *= inv;
    }
}

/// Computes exact projected linear operator `F_c = C F C^+` and tests the exact factorization
/// condition `ker(C) subseteq ker(C F)` (`C F = C F C^+ C`) for full-row-rank `C: [m_c, n_fine]`
/// and linear operator `F: [n_fine, n_fine]`.
pub fn projectLinearOperatorExact(
    allocator: std.mem.Allocator,
    c_mat: []const f64, // [m_c, n_fine]
    f_mat: []const f64, // [n_fine, n_fine]
    m_c: usize,
    n_fine: usize,
    ridge_eps: f64,
) Error!LinearProjectionResult {
    std.debug.assert(c_mat.len == m_c * n_fine and f_mat.len == n_fine * n_fine);
    // 1. G = C C^T + eps I (`[m_c, m_c]`)
    const g = try allocator.alloc(f64, m_c * m_c);
    defer allocator.free(g);
    for (0..m_c) |i| {
        for (i..m_c) |j| {
            var dot: f64 = 0.0;
            for (0..n_fine) |k| dot += c_mat[i * n_fine + k] * c_mat[j * n_fine + k];
            g[i * m_c + j] = dot;
            g[j * m_c + i] = dot;
        }
        g[i * m_c + i] += ridge_eps;
    }
    // Solve G * X = C -> X = (C C^T)^{-1} C (`[m_c, n_fine]`), so C^+ = X^T (`[n_fine, m_c]`)
    const x_sol = try allocator.dupe(f64, c_mat);
    defer allocator.free(x_sol);
    try choleskySolveF64(g, x_sol, m_c, n_fine, allocator);

    const c_pinv = try allocator.alloc(f64, n_fine * m_c);
    errdefer allocator.free(c_pinv);
    for (0..m_c) |i| {
        for (0..n_fine) |j| c_pinv[j * m_c + i] = x_sol[i * n_fine + j];
    }

    // 2. CF = C @ F (`[m_c, n_fine]`)
    const cf = try allocator.alloc(f64, m_c * n_fine);
    defer allocator.free(cf);
    for (0..m_c) |i| {
        for (0..n_fine) |j| {
            var acc: f64 = 0.0;
            for (0..n_fine) |k| acc += c_mat[i * n_fine + k] * f_mat[k * n_fine + j];
            cf[i * n_fine + j] = acc;
        }
    }

    // 3. F_c = CF @ C^+ (`[m_c, m_c]`)
    const f_c = try allocator.alloc(f64, m_c * m_c);
    errdefer allocator.free(f_c);
    for (0..m_c) |i| {
        for (0..m_c) |j| {
            var acc: f64 = 0.0;
            for (0..n_fine) |k| acc += cf[i * n_fine + k] * c_pinv[k * m_c + j];
            f_c[i * m_c + j] = acc;
        }
    }

    // 4. Kernel-inclusion leakage: || CF - F_c C ||_F / (|| CF ||_F + 1e-12)
    var leak_sq: f64 = 0.0;
    var cf_sq: f64 = 0.0;
    for (0..m_c) |i| {
        for (0..n_fine) |j| {
            var fc_c_ij: f64 = 0.0;
            for (0..m_c) |k| fc_c_ij += f_c[i * m_c + k] * c_mat[k * n_fine + j];
            const diff = cf[i * n_fine + j] - fc_c_ij;
            leak_sq += diff * diff;
            cf_sq += cf[i * n_fine + j] * cf[i * n_fine + j];
        }
    }

    return .{
        .allocator = allocator,
        .m_c = m_c,
        .f_c = f_c,
        .c_pinv = c_pinv,
        .kernel_leakage_rel = @sqrt(leak_sq) / (@sqrt(cf_sq) + 1e-12),
    };
}

/// Forward-only local linearization `J_c ≈ C J_F(x_0) C^+` using central finite-difference JVPs
/// (ZERO backpropagation!). Evaluates `F` along each column of `C^+` around `x_0`.
pub fn computeLocalLinearizationForwardOnly(
    allocator: std.mem.Allocator,
    ctx: anytype,
    eval_fn: fn (@TypeOf(ctx), []const f64, []f64) void,
    x0: []const f64, // [n_fine]
    c_mat: []const f64, // [m_c, n_fine]
    c_pinv: []const f64, // [n_fine, m_c]
    m_c: usize,
    n_fine: usize,
    fd_eps: f64,
    j_c_out: []f64, // [m_c, m_c]
    base_out: []f64, // [m_c] = C F(x_0)
) std.mem.Allocator.Error!void {
    const x_plus = try allocator.alloc(f64, n_fine);
    defer allocator.free(x_plus);
    const x_minus = try allocator.alloc(f64, n_fine);
    defer allocator.free(x_minus);
    const y0 = try allocator.alloc(f64, n_fine);
    defer allocator.free(y0);
    const y_plus = try allocator.alloc(f64, n_fine);
    defer allocator.free(y_plus);
    const y_minus = try allocator.alloc(f64, n_fine);
    defer allocator.free(y_minus);

    eval_fn(ctx, x0, y0);
    for (0..m_c) |i| {
        var acc: f64 = 0.0;
        for (0..n_fine) |k| acc += c_mat[i * n_fine + k] * y0[k];
        base_out[i] = acc;
    }

    const inv_2eps = 0.5 / fd_eps;
    for (0..m_c) |col| {
        for (0..n_fine) |k| {
            const v = c_pinv[k * m_c + col];
            x_plus[k] = x0[k] + fd_eps * v;
            x_minus[k] = x0[k] - fd_eps * v;
        }
        eval_fn(ctx, x_plus, y_plus);
        eval_fn(ctx, x_minus, y_minus);
        for (0..m_c) |row| {
            var acc: f64 = 0.0;
            for (0..n_fine) |k| {
                acc += c_mat[row * n_fine + k] * (y_plus[k] - y_minus[k]) * inv_2eps;
            }
            j_c_out[row * m_c + col] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Sample-Weighted Prior-Centered Ridge with Held-Out Lambda & Prior Fallback (§8.2)
// ---------------------------------------------------------------------------

pub const ValidatedRidgeReport = struct {
    chosen_lambda_rel: f64,
    chosen_lambda_abs: f64,
    kept_prior: bool,
    prior_val_mse: f64,
    best_val_mse: f64,
    train_mse_after: f64,
    gram_cond_est: f64,
};

/// Solves sample-weighted Prior-Centered Ridge Regression:
///   `min_{W, b} sum_i w_i || W x_i + b - y_i ||_2^2 + lambda_abs || W - W_0 ||_F^2`
/// by premultiplying weighted-centered inputs and residuals by `sqrt(w_i)` (Directive §8.2).
/// Returns training MSE and estimated condition number of the solved Gram matrix.
pub fn solveWeightedPriorCenteredRidge(
    allocator: std.mem.Allocator,
    x: []const f32, // [n_samples, in_dim]
    y: []const f32, // [n_samples, out_dim]
    sample_weights_opt: ?[]const f32, // optional positive weights [n_samples]
    w0_opt: ?[]const f32, // optional prior [out_dim, in_dim]
    n_samples: usize,
    in_dim: usize,
    out_dim: usize,
    lambda_abs: f64,
    w_out: []f32, // [out_dim, in_dim]
    b_out: []f32, // [out_dim]
) std.mem.Allocator.Error!struct { train_mse: f64, gram_cond_est: f64 } {
    if (n_samples == 0 or in_dim == 0 or out_dim == 0) {
        if (w0_opt) |w0| @memcpy(w_out, w0) else @memset(w_out, 0.0);
        @memset(b_out, 0.0);
        return .{ .train_mse = 0.0, .gram_cond_est = 1.0 };
    }

    // 1. Weighted means
    const x_mean = try allocator.alloc(f64, in_dim);
    defer allocator.free(x_mean);
    @memset(x_mean, 0.0);
    const y_mean = try allocator.alloc(f64, out_dim);
    defer allocator.free(y_mean);
    @memset(y_mean, 0.0);

    var w_sum: f64 = 0.0;
    for (0..n_samples) |n| {
        const w_i: f64 = if (sample_weights_opt) |sw| @max(@as(f64, sw[n]), 1e-8) else 1.0;
        w_sum += w_i;
        const xr = x[n * in_dim ..][0..in_dim];
        const yr = y[n * out_dim ..][0..out_dim];
        for (0..in_dim) |i| x_mean[i] += w_i * @as(f64, xr[i]);
        for (0..out_dim) |q| y_mean[q] += w_i * @as(f64, yr[q]);
    }
    const inv_w = 1.0 / w_sum;
    for (x_mean) |*v| v.* *= inv_w;
    for (y_mean) |*v| v.* *= inv_w;

    // 2. Premultiply centered X and residual R = (Y - y_mean) - (X - x_mean) W_0^T by sqrt(w_i)
    const xw = try allocator.alloc(f64, n_samples * in_dim);
    defer allocator.free(xw);
    const rw = try allocator.alloc(f64, n_samples * out_dim);
    defer allocator.free(rw);

    for (0..n_samples) |n| {
        const w_i: f64 = if (sample_weights_opt) |sw| @max(@as(f64, sw[n]), 1e-8) else 1.0;
        const sw_i = @sqrt(w_i);
        const xr = x[n * in_dim ..][0..in_dim];
        const yr = y[n * out_dim ..][0..out_dim];
        const xwr = xw[n * in_dim ..][0..in_dim];
        const rwr = rw[n * out_dim ..][0..out_dim];
        for (0..in_dim) |i| xwr[i] = sw_i * (@as(f64, xr[i]) - x_mean[i]);
        for (0..out_dim) |q| {
            var res = sw_i * (@as(f64, yr[q]) - y_mean[q]);
            if (w0_opt) |w0| {
                const w0_row = w0[q * in_dim ..][0..in_dim];
                var dot: f64 = 0.0;
                for (0..in_dim) |i| dot += xwr[i] * @as(f64, w0_row[i]);
                res -= dot;
            }
            rwr[q] = res;
        }
    }

    const lam = @max(lambda_abs, 1e-12);
    const use_dual = (n_samples < in_dim);
    var gram_cond: f64 = 1.0;

    if (use_dual) {
        const g = try allocator.alloc(f64, n_samples * n_samples);
        defer allocator.free(g);
        var max_diag: f64 = 0.0;
        for (0..n_samples) |i| {
            const xi = xw[i * in_dim ..][0..in_dim];
            for (i..n_samples) |j| {
                const xj = xw[j * in_dim ..][0..in_dim];
                var dot: f64 = 0.0;
                for (0..in_dim) |k| dot += xi[k] * xj[k];
                g[i * n_samples + j] = dot;
                g[j * n_samples + i] = dot;
            }
            g[i * n_samples + i] += lam;
            if (g[i * n_samples + i] > max_diag) max_diag = g[i * n_samples + i];
        }
        gram_cond = estimateSpdCondBound(g, n_samples, lam);
        try choleskySolveF64(g, rw, n_samples, out_dim, allocator);

        for (0..out_dim) |q| {
            var dot_xm: f64 = 0.0;
            const dst = w_out[q * in_dim ..][0..in_dim];
            const w0_row: ?[]const f32 = if (w0_opt) |w0| w0[q * in_dim ..][0..in_dim] else null;
            for (0..in_dim) |i| {
                var wqi: f64 = if (w0_row) |wr| @floatCast(wr[i]) else 0.0;
                for (0..n_samples) |n| wqi += rw[n * out_dim + q] * xw[n * in_dim + i];
                dst[i] = @floatCast(wqi);
                dot_xm += wqi * x_mean[i];
            }
            b_out[q] = @floatCast(y_mean[q] - dot_xm);
        }
    } else {
        const a = try allocator.alloc(f64, in_dim * in_dim);
        defer allocator.free(a);
        @memset(a, 0.0);
        const b = try allocator.alloc(f64, in_dim * out_dim);
        defer allocator.free(b);
        @memset(b, 0.0);
        for (0..n_samples) |n| {
            const xwr = xw[n * in_dim ..][0..in_dim];
            const rwr = rw[n * out_dim ..][0..out_dim];
            for (0..in_dim) |i| {
                for (i..in_dim) |j| a[i * in_dim + j] += xwr[i] * xwr[j];
                for (0..out_dim) |q| b[i * out_dim + q] += xwr[i] * rwr[q];
            }
        }
        for (0..in_dim) |i| {
            a[i * in_dim + i] += lam;
            for (i + 1..in_dim) |j| a[j * in_dim + i] = a[i * in_dim + j];
        }
        gram_cond = estimateSpdCondBound(a, in_dim, lam);
        try choleskySolveF64(a, b, in_dim, out_dim, allocator);

        for (0..out_dim) |q| {
            var dot_xm: f64 = 0.0;
            const dst = w_out[q * in_dim ..][0..in_dim];
            const w0_row: ?[]const f32 = if (w0_opt) |w0| w0[q * in_dim ..][0..in_dim] else null;
            for (0..in_dim) |i| {
                const wqi = b[i * out_dim + q] + (if (w0_row) |wr| @as(f64, wr[i]) else 0.0);
                dst[i] = @floatCast(wqi);
                dot_xm += wqi * x_mean[i];
            }
            b_out[q] = @floatCast(y_mean[q] - dot_xm);
        }
    }

    const mse = evalLinearMse(x, y, w_out, b_out, n_samples, in_dim, out_dim);
    return .{ .train_mse = mse, .gram_cond_est = gram_cond };
}

fn estimateSpdCondBound(mat: []const f64, m: usize, lambda_floor: f64) f64 {
    if (m == 0) return 1.0;
    // Upper bound on lambda_max via power iteration (8 steps); lower bound on lambda_min is `lambda_floor`.
    var v_stack: [2048]f64 = undefined;
    const cap = @min(m, v_stack.len);
    const inv_s = 1.0 / @sqrt(@as(f64, @floatFromInt(cap)));
    for (0..cap) |i| v_stack[i] = inv_s;

    var lam_max: f64 = lambda_floor;
    var tmp: [2048]f64 = undefined;
    for (0..8) |_| {
        var sq: f64 = 0.0;
        for (0..cap) |i| {
            var acc: f64 = 0.0;
            for (0..cap) |j| acc += mat[i * m + j] * v_stack[j];
            tmp[i] = acc;
            sq += acc * acc;
        }
        lam_max = @sqrt(sq);
        if (lam_max < 1e-18) break;
        const inv = 1.0 / lam_max;
        for (0..cap) |i| v_stack[i] = tmp[i] * inv;
    }
    return @max(lam_max / @max(lambda_floor, 1e-12), 1.0);
}

pub fn evalLinearMse(
    x: []const f32,
    y: []const f32,
    w: []const f32,
    b_opt: ?[]const f32,
    n_samples: usize,
    in_dim: usize,
    out_dim: usize,
) f64 {
    if (n_samples == 0 or out_dim == 0) return 0.0;
    var err_sq: f64 = 0.0;
    for (0..n_samples) |n| {
        const xr = x[n * in_dim ..][0..in_dim];
        const yr = y[n * out_dim ..][0..out_dim];
        for (0..out_dim) |q| {
            var pred: f64 = if (b_opt) |b| @floatCast(b[q]) else 0.0;
            const wr = w[q * in_dim ..][0..in_dim];
            for (0..in_dim) |i| pred += @as(f64, xr[i]) * @as(f64, wr[i]);
            const diff = pred - @as(f64, yr[q]);
            err_sq += diff * diff;
        }
    }
    return err_sq / @as(f64, @floatFromInt(n_samples * out_dim));
}

/// Sweeps candidate `lambda_rel_grid` on disjoint `(x_train, y_train)` / `(x_val, y_val)`,
/// choosing the regularization that minimizes held-out validation MSE, and automatically
/// falls back to the unedited prior `(w0, b0)` if no candidate improves held-out MSE!
pub fn selectLambdaAndFitPriorCenteredRidge(
    allocator: std.mem.Allocator,
    x_train: []const f32,
    y_train: []const f32,
    x_val: []const f32,
    y_val: []const f32,
    sample_weights_train_opt: ?[]const f32,
    w0_opt: ?[]const f32,
    b0_opt: ?[]const f32,
    n_train: usize,
    n_val: usize,
    in_dim: usize,
    out_dim: usize,
    lambda_rel_grid: []const f64,
    w_out: []f32,
    b_out: []f32,
) std.mem.Allocator.Error!ValidatedRidgeReport {
    // Compute trace scale on training set
    const x_mean = try allocator.alloc(f64, in_dim);
    defer allocator.free(x_mean);
    @memset(x_mean, 0.0);
    for (0..n_train) |n| {
        const xr = x_train[n * in_dim ..][0..in_dim];
        for (0..in_dim) |i| x_mean[i] += @floatCast(xr[i]);
    }
    if (n_train > 0) {
        const inv_n = 1.0 / @as(f64, @floatFromInt(n_train));
        for (x_mean) |*v| v.* *= inv_n;
    }
    var trace_x: f64 = 0.0;
    for (0..n_train) |n| {
        const xr = x_train[n * in_dim ..][0..in_dim];
        for (0..in_dim) |i| {
            const dx = @as(f64, xr[i]) - x_mean[i];
            trace_x += dx * dx;
        }
    }
    const avg_diag = trace_x / @as(f64, @floatFromInt(@max(in_dim, 1)));

    // Evaluate prior `(w0, b0)` on held-out validation
    const prior_w = try allocator.alloc(f32, out_dim * in_dim);
    defer allocator.free(prior_w);
    if (w0_opt) |w0| @memcpy(prior_w, w0) else @memset(prior_w, 0.0);
    const prior_b = try allocator.alloc(f32, out_dim);
    defer allocator.free(prior_b);
    if (b0_opt) |b0| @memcpy(prior_b, b0) else @memset(prior_b, 0.0);

    const prior_val_mse = if (n_val > 0)
        evalLinearMse(x_val, y_val, prior_w, prior_b, n_val, in_dim, out_dim)
    else
        std.math.inf(f64);

    var best_val_mse = prior_val_mse;
    var best_lam_rel: f64 = 0.0;
    var best_lam_abs: f64 = 0.0;
    var best_train_mse: f64 = if (n_train > 0) evalLinearMse(x_train, y_train, prior_w, prior_b, n_train, in_dim, out_dim) else 0.0;
    var best_cond: f64 = 1.0;
    var kept_prior = true;

    @memcpy(w_out, prior_w);
    @memcpy(b_out, prior_b);

    const cand_w = try allocator.alloc(f32, out_dim * in_dim);
    defer allocator.free(cand_w);
    const cand_b = try allocator.alloc(f32, out_dim);
    defer allocator.free(cand_b);

    for (lambda_rel_grid) |lrel| {
        const labs = @max(lrel * avg_diag, 1e-6);
        const res = try solveWeightedPriorCenteredRidge(
            allocator,
            x_train,
            y_train,
            sample_weights_train_opt,
            w0_opt,
            n_train,
            in_dim,
            out_dim,
            labs,
            cand_w,
            cand_b,
        );
        const val_mse = if (n_val > 0)
            evalLinearMse(x_val, y_val, cand_w, cand_b, n_val, in_dim, out_dim)
        else
            res.train_mse;
        if (std.math.isFinite(val_mse) and val_mse < best_val_mse) {
            best_val_mse = val_mse;
            best_lam_rel = lrel;
            best_lam_abs = labs;
            best_train_mse = res.train_mse;
            best_cond = res.gram_cond_est;
            kept_prior = false;
            @memcpy(w_out, cand_w);
            @memcpy(b_out, cand_b);
        }
    }

    return .{
        .chosen_lambda_rel = best_lam_rel,
        .chosen_lambda_abs = best_lam_abs,
        .kept_prior = kept_prior,
        .prior_val_mse = prior_val_mse,
        .best_val_mse = best_val_mse,
        .train_mse_after = best_train_mse,
        .gram_cond_est = best_cond,
    };
}

// ---------------------------------------------------------------------------
// 4. Weighted Embedding SVD with Exact D^{1/2} E Undo-Weighting (Directive §8.3)
// ---------------------------------------------------------------------------

pub const WeightedSvdResult = struct {
    allocator: std.mem.Allocator,
    /// Orthonormal right singular basis `V_k` (`[rank, d_model]`)
    v_basis: []f32,
    /// Weighted relative Frobenius reconstruction error `|| D^{1/2}(E - E V_k^T V_k) ||_F / || D^{1/2} E ||_F`
    weighted_rel_err: f64,
    /// Unweighted relative Frobenius reconstruction error `|| E - E V_k^T V_k ||_F / || E ||_F`
    unweighted_rel_err: f64,

    pub fn deinit(self: *WeightedSvdResult) void {
        self.allocator.free(self.v_basis);
    }
};

/// Computes exact row-weighted low-rank factorization of `E [vocab_size, d]` with positive row
/// weights `D = diag(max(w_v, floor))`:
///   1. Forms `C_w = E^T D E = (D^{1/2} E)^T (D^{1/2} E)` (`[d, d]`).
///   2. Extracts top-`rank` right singular vectors `V_k [rank, d]` via block subspace iteration.
///   3. Projects `E_enc = E V_k^T` (exact undo of `D^{1/2}` row weighting so `E_hat = E_enc V_k`
///      minimizes `|| D^{1/2}(E - E_hat) ||_F^2` globally!).
pub fn fitWeightedEmbeddingSvdExactUndo(
    allocator: std.mem.Allocator,
    embed_table: []const f32, // [vocab_size, d]
    row_weights: []const f32, // [vocab_size]
    weight_floor: f32,
    vocab_size: usize,
    d: usize,
    rank: usize,
    enc_embed_out: []f32, // [vocab_size, rank]
    power_iters: usize,
    seed: u64,
) std.mem.Allocator.Error!WeightedSvdResult {
    std.debug.assert(embed_table.len == vocab_size * d);
    std.debug.assert(row_weights.len == vocab_size);
    std.debug.assert(enc_embed_out.len == vocab_size * rank);
    std.debug.assert(rank <= d);

    // Special exact identity case when rank == d: copy directly with 0 error!
    if (rank == d) {
        @memcpy(enc_embed_out, embed_table);
        const eye = try allocator.alloc(f32, d * d);
        @memset(eye, 0.0);
        for (0..d) |i| eye[i * d + i] = 1.0;
        return .{
            .allocator = allocator,
            .v_basis = eye,
            .weighted_rel_err = 0.0,
            .unweighted_rel_err = 0.0,
        };
    }

    // Build C_w = sum_v max(w_v, floor) * e_v e_v^T (`[d, d]`) in FP64
    const cov_f64 = try allocator.alloc(f64, d * d);
    defer allocator.free(cov_f64);
    @memset(cov_f64, 0.0);

    var w_norm_sq: f64 = 0.0;
    var u_norm_sq: f64 = 0.0;
    for (0..vocab_size) |v| {
        const wv: f64 = @floatCast(@max(row_weights[v], weight_floor));
        const row = embed_table[v * d ..][0..d];
        for (0..d) |i| {
            const ei: f64 = row[i];
            u_norm_sq += ei * ei;
            w_norm_sq += wv * ei * ei;
            const wei = wv * ei;
            for (i..d) |j| cov_f64[i * d + j] += wei * @as(f64, row[j]);
        }
    }
    const cov = try allocator.alloc(f32, d * d);
    defer allocator.free(cov);
    for (0..d) |i| {
        for (i..d) |j| {
            const val: f32 = @floatCast(cov_f64[i * d + j]);
            cov[i * d + j] = val;
            cov[j * d + i] = val;
        }
    }

    // Block subspace iteration for top-`rank` eigenvectors `V_k [rank, d]`
    const basis = try allocator.alloc(f32, rank * d);
    errdefer allocator.free(basis);
    const next_b = try allocator.alloc(f32, rank * d);
    defer allocator.free(next_b);
    var rng = DeterministicRng.init(seed);
    for (basis) |*v| v.* = rng.nextNormal(1.0);
    orthonormalizeBasisRows(basis, rank, d, &rng);

    const iters = @max(power_iters, 10);
    for (0..iters) |_| {
        teacher.linearForwardParallel(basis, cov, null, rank, d, d, next_b, 8);
        @memcpy(basis, next_b);
        orthonormalizeBasisRows(basis, rank, d, &rng);
    }

    // Undo-weighted projection: `E_enc = E @ V_k^T` (no `D^{1/2}` distortion in rows!)
    teacher.linearForwardParallel(embed_table, basis, null, vocab_size, d, rank, enc_embed_out, 8);

    // Measure exact weighted & unweighted reconstruction error `|| D^{1/2}(E - E_enc V_k) ||_F`
    var w_err_sq: f64 = 0.0;
    var u_err_sq: f64 = 0.0;
    for (0..vocab_size) |v| {
        const wv: f64 = @floatCast(@max(row_weights[v], weight_floor));
        const e_row = embed_table[v * d ..][0..d];
        const z_row = enc_embed_out[v * rank ..][0..rank];
        var row_sq: f64 = 0.0;
        for (0..d) |j| {
            var rec: f64 = 0.0;
            for (0..rank) |r| rec += @as(f64, z_row[r]) * @as(f64, basis[r * d + j]);
            const diff = @as(f64, e_row[j]) - rec;
            row_sq += diff * diff;
        }
        u_err_sq += row_sq;
        w_err_sq += wv * row_sq;
    }

    return .{
        .allocator = allocator,
        .v_basis = basis,
        .weighted_rel_err = @sqrt(w_err_sq) / @max(@sqrt(w_norm_sq), 1e-12),
        .unweighted_rel_err = @sqrt(u_err_sq) / @max(@sqrt(u_norm_sq), 1e-12),
    };
}

fn orthonormalizeBasisRows(basis: []f32, k: usize, d: usize, rng: *DeterministicRng) void {
    for (0..k) |r| {
        const row = basis[r * d ..][0..d];
        for (0..2) |_| {
            for (0..r) |prev| {
                const p_row = basis[prev * d ..][0..d];
                var dot: f64 = 0.0;
                for (0..d) |j| dot += @as(f64, row[j]) * @as(f64, p_row[j]);
                const df: f32 = @floatCast(dot);
                for (0..d) |j| row[j] -= df * p_row[j];
            }
        }
        var nsq: f64 = 0.0;
        for (row) |v| nsq += @as(f64, v) * @as(f64, v);
        if (nsq < 1e-18) {
            for (row) |*v| v.* = rng.nextNormal(1.0);
            for (0..r) |prev| {
                const p_row = basis[prev * d ..][0..d];
                var dot: f64 = 0.0;
                for (0..d) |j| dot += @as(f64, row[j]) * @as(f64, p_row[j]);
                const df: f32 = @floatCast(dot);
                for (0..d) |j| row[j] -= df * p_row[j];
            }
            nsq = 0.0;
            for (row) |v| nsq += @as(f64, v) * @as(f64, v);
        }
        const inv: f32 = if (nsq > 0.0) @floatCast(1.0 / @sqrt(nsq)) else 0.0;
        for (row) |*v| v.* *= inv;
    }
}

// ---------------------------------------------------------------------------
// 5. Operator-Preserving Residual Fitting & RecGen Bottleneck Compiler (§8.3, §9)
// ---------------------------------------------------------------------------

pub const OperatorResidualFitReport = struct {
    comm_err_before: f64,
    comm_err_after_train: f64,
    comm_err_before_val: f64,
    comm_err_after_val: f64,
    ridge_report: ValidatedRidgeReport,
};

/// Fits an operator-preserving closed-form linear residual edit `Delta W_down` on the final
/// FFN down-projection `w_down` of a coarse PHOTON stack (`enc[l]`), using:
///   - Actual target-side SwiGLU intermediate activations `phi_x = SiLU(W_gate u) * (W_up u)` (`[n, d_ff]`)
///   - Projected source-operator outputs `y_src = C(F(H))` (`[n, d_model]`)
///   - Frozen pre-`w_down` residual stream `h_pre_down` (`[n, d_model]`)
/// Because `H_out = h_pre_down + phi_x @ W_down^T` is **exact linear** in `W_down`, solving
///   `min_{W_down} || phi_x @ W_down^T - (y_src - h_pre_down) ||_F^2 + lambda || W_down - W_down_0 ||_F^2`
/// with held-out validation `lambda` selection & automatic prior fallback directly minimizes
/// commutation error `E_comm` with zero backpropagation!
pub fn fitStackOutputResidualClosedForm(
    allocator: std.mem.Allocator,
    phi_train: []const f32, // [n_train, d_ff]
    h_pre_train: []const f32, // [n_train, d_model]
    y_src_train: []const f32, // [n_train, d_model]
    phi_val: []const f32, // [n_val, d_ff]
    h_pre_val: []const f32, // [n_val, d_model]
    y_src_val: []const f32, // [n_val, d_model]
    w_down_inout: []f32, // [d_model, d_ff] (prior on entry, updated in-place if val improves)
    n_train: usize,
    n_val: usize,
    d_ff: usize,
    d_model: usize,
    lambda_rel_grid: []const f64,
) std.mem.Allocator.Error!OperatorResidualFitReport {
    // Compute pre-edit predictions and residual targets `y_res = y_src - h_pre`
    const pred_tr_before = try allocator.alloc(f32, n_train * d_model);
    defer allocator.free(pred_tr_before);
    const pred_va_before = try allocator.alloc(f32, n_val * d_model);
    defer allocator.free(pred_va_before);
    const y_res_tr = try allocator.alloc(f32, n_train * d_model);
    defer allocator.free(y_res_tr);
    const y_res_va = try allocator.alloc(f32, n_val * d_model);
    defer allocator.free(y_res_va);

    photon.ops.linear(phi_train, w_down_inout, null, n_train, d_ff, d_model, pred_tr_before);
    for (0..n_train * d_model) |i| {
        pred_tr_before[i] += h_pre_train[i];
        y_res_tr[i] = y_src_train[i] - h_pre_train[i];
    }
    if (n_val > 0) {
        photon.ops.linear(phi_val, w_down_inout, null, n_val, d_ff, d_model, pred_va_before);
        for (0..n_val * d_model) |i| {
            pred_va_before[i] += h_pre_val[i];
            y_res_va[i] = y_src_val[i] - h_pre_val[i];
        }
    }

    const comm_tr_before = computeCommutationError(pred_tr_before, y_src_train);
    const comm_va_before = if (n_val > 0) computeCommutationError(pred_va_before, y_src_val) else comm_tr_before;

    const w0_copy = try allocator.dupe(f32, w_down_inout);
    defer allocator.free(w0_copy);
    const b_dummy = try allocator.alloc(f32, d_model);
    defer allocator.free(b_dummy);
    @memset(b_dummy, 0.0);

    // Since `w_down` has no bias term in SwiGLU, fit zero-bias prior-centered ridge by augmenting
    // no intercept: use `selectLambdaAndFitPriorCenteredRidge` and check zero-bias held-out MSE!
    const w_cand = try allocator.alloc(f32, d_model * d_ff);
    defer allocator.free(w_cand);

    // Compute trace scale
    var trace_x: f64 = 0.0;
    for (phi_train) |v| trace_x += @as(f64, v) * @as(f64, v);
    const avg_diag = trace_x / @as(f64, @floatFromInt(@max(d_ff, 1)));

    const prior_val_mse = if (n_val > 0) evalLinearMse(phi_val, y_res_va, w0_copy, null, n_val, d_ff, d_model) else std.math.inf(f64);
    var best_val_mse = prior_val_mse;
    var best_lam_rel: f64 = 0.0;
    var best_lam_abs: f64 = 0.0;
    var best_cond: f64 = 1.0;
    var kept_prior = true;

    for (lambda_rel_grid) |lrel| {
        const labs = @max(lrel * avg_diag, 1e-6);
        const cond = try solveZeroBiasPriorCenteredDualRidge(
            allocator,
            phi_train,
            y_res_tr,
            w0_copy,
            n_train,
            d_ff,
            d_model,
            labs,
            w_cand,
        );
        const vmse = if (n_val > 0)
            evalLinearMse(phi_val, y_res_va, w_cand, null, n_val, d_ff, d_model)
        else
            evalLinearMse(phi_train, y_res_tr, w_cand, null, n_train, d_ff, d_model);
        if (std.math.isFinite(vmse) and vmse < best_val_mse) {
            best_val_mse = vmse;
            best_lam_rel = lrel;
            best_lam_abs = labs;
            best_cond = cond;
            kept_prior = false;
            @memcpy(w_down_inout, w_cand);
        }
    }

    const pred_tr_after = try allocator.alloc(f32, n_train * d_model);
    defer allocator.free(pred_tr_after);
    photon.ops.linear(phi_train, w_down_inout, null, n_train, d_ff, d_model, pred_tr_after);
    for (0..n_train * d_model) |i| pred_tr_after[i] += h_pre_train[i];
    const comm_tr_after = computeCommutationError(pred_tr_after, y_src_train);

    var comm_va_after = comm_tr_after;
    if (n_val > 0) {
        const pred_va_after = try allocator.alloc(f32, n_val * d_model);
        defer allocator.free(pred_va_after);
        photon.ops.linear(phi_val, w_down_inout, null, n_val, d_ff, d_model, pred_va_after);
        for (0..n_val * d_model) |i| pred_va_after[i] += h_pre_val[i];
        comm_va_after = computeCommutationError(pred_va_after, y_src_val);
    }

    const train_mse_after = evalLinearMse(phi_train, y_res_tr, w_down_inout, null, n_train, d_ff, d_model);
    return .{
        .comm_err_before = comm_tr_before,
        .comm_err_after_train = comm_tr_after,
        .comm_err_before_val = comm_va_before,
        .comm_err_after_val = comm_va_after,
        .ridge_report = .{
            .chosen_lambda_rel = best_lam_rel,
            .chosen_lambda_abs = best_lam_abs,
            .kept_prior = kept_prior,
            .prior_val_mse = prior_val_mse,
            .best_val_mse = best_val_mse,
            .train_mse_after = train_mse_after,
            .gram_cond_est = best_cond,
        },
    };
}

/// Exact zero-bias Prior-Centered Ridge: `W^* = W_0 + (R^T X) (X^T X + lam I)^{-1}` (or dual when `n < p`).
fn solveZeroBiasPriorCenteredDualRidge(
    allocator: std.mem.Allocator,
    x: []const f32, // [n, p]
    y: []const f32, // [n, q]
    w0: []const f32, // [q, p]
    n: usize,
    p: usize,
    q: usize,
    lam: f64,
    w_out: []f32, // [q, p]
) std.mem.Allocator.Error!f64 {
    const res = try allocator.alloc(f64, n * q);
    defer allocator.free(res);
    for (0..n) |r| {
        const xr = x[r * p ..][0..p];
        const yr = y[r * q ..][0..q];
        for (0..q) |o| {
            var dot: f64 = 0.0;
            const w0r = w0[o * p ..][0..p];
            for (0..p) |k| dot += @as(f64, xr[k]) * @as(f64, w0r[k]);
            res[r * q + o] = @as(f64, yr[o]) - dot;
        }
    }

    if (n < p) {
        const g = try allocator.alloc(f64, n * n);
        defer allocator.free(g);
        for (0..n) |i| {
            const xi = x[i * p ..][0..p];
            for (i..n) |j| {
                const xj = x[j * p ..][0..p];
                var dot: f64 = 0.0;
                for (0..p) |k| dot += @as(f64, xi[k]) * @as(f64, xj[k]);
                g[i * n + j] = dot;
                g[j * n + i] = dot;
            }
            g[i * n + i] += lam;
        }
        const cond = estimateSpdCondBound(g, n, lam);
        try choleskySolveF64(g, res, n, q, allocator);
        for (0..q) |o| {
            const dst = w_out[o * p ..][0..p];
            const w0r = w0[o * p ..][0..p];
            for (0..p) |k| {
                var acc: f64 = w0r[k];
                for (0..n) |r| acc += res[r * q + o] * @as(f64, x[r * p + k]);
                dst[k] = @floatCast(acc);
            }
        }
        return cond;
    }

    const a = try allocator.alloc(f64, p * p);
    defer allocator.free(a);
    @memset(a, 0.0);
    const b = try allocator.alloc(f64, p * q);
    defer allocator.free(b);
    @memset(b, 0.0);
    for (0..n) |r| {
        const xr = x[r * p ..][0..p];
        const rr = res[r * q ..][0..q];
        for (0..p) |i| {
            const xi: f64 = xr[i];
            for (i..p) |j| a[i * p + j] += xi * @as(f64, xr[j]);
            for (0..q) |o| b[i * q + o] += xi * rr[o];
        }
    }
    for (0..p) |i| {
        a[i * p + i] += lam;
        for (i + 1..p) |j| a[j * p + i] = a[i * p + j];
    }
    const cond = estimateSpdCondBound(a, p, lam);
    try choleskySolveF64(a, b, p, q, allocator);
    for (0..q) |o| {
        const dst = w_out[o * p ..][0..p];
        const w0r = w0[o * p ..][0..p];
        for (0..p) |k| dst[k] = @floatCast(@as(f64, w0r[k]) + b[k * q + o]);
    }
    return cond;
}

pub const RecGenCompileReport = struct {
    e_rec_train_before: f64,
    e_rec_train_after: f64,
    e_rec_val_before: f64,
    e_rec_val_after: f64,
    ridge_report: ValidatedRidgeReport,
};

/// Workstream D (Gate G6) — Closed-form RecGen Bottleneck Compiler:
/// Targets the weaker sufficient condition for HierGen == RecGen equivalence (Directive §9):
///   `E_rec = sum_g || C^(L)(X_hat_{I_g}^(L-1)) - C^(L)(X_{I_g}^(L-1)) ||_2^2`
/// Collects strictly causal HierGen top-chunker inputs `X_true = X^(L-1)` (producing `A_true = C^(L)(X_true)`)
/// and strictly causal decoder-side reconstructions `X_hat = X_hat^(L-1)` (never using future tokens!),
/// then solves Prior-Centered Ridge with held-out validation `lambda` selection & prior fallback
/// for `chunker[L]` (`proj_weight`, `proj_bias`) so `C_rec^(L)(X_hat) ≈ A_true`!
pub fn compileRecGenTopChunkerClosedForm(
    allocator: std.mem.Allocator,
    weights: *PhotonWeights,
    train_windows: []const []const u32,
    val_windows: []const []const u32,
    lambda_rel_grid: []const f64,
) Error!RecGenCompileReport {
    const cfg = &weights.config;
    const top_lvl = cfg.num_levels - 1;
    if (cfg.chunkerTypeAt(top_lvl) == .concat) return error.DimensionMismatch;

    const c_top = cfg.chunk_sizes[top_lvl];
    const d_in = cfg.chunkerInputDim(top_lvl);
    const flat_in = c_top * d_in;
    const d_out = cfg.d_model;

    // Collect strictly causal `(x_hat_flat, a_true)` pairs on train and val splits
    const tr = try collectCausalRecGenChunkPairs(allocator, weights, train_windows);
    defer {
        allocator.free(tr.x_hat_normed);
        allocator.free(tr.a_true);
    }
    const va = try collectCausalRecGenChunkPairs(allocator, weights, val_windows);
    defer {
        allocator.free(va.x_hat_normed);
        allocator.free(va.a_true);
    }

    if (tr.n_chunks == 0) return error.EmptyData;

    const pw: []f32 = switch (weights.levels[top_lvl].chunker) {
        .rmsnorm_linear => |*cw| try cw.proj_weight.asSliceMut(f32),
        .pos_linear => |*cw| try cw.proj_weight.asSliceMut(f32),
        .linear => |*cw| try cw.proj_weight.asSliceMut(f32),
        .concat => unreachable,
    };
    const pb: []f32 = switch (weights.levels[top_lvl].chunker) {
        .rmsnorm_linear => |*cw| try cw.proj_bias.asSliceMut(f32),
        .pos_linear => |*cw| try cw.proj_bias.asSliceMut(f32),
        .linear => |*cw| try cw.proj_bias.asSliceMut(f32),
        .concat => unreachable,
    };

    const e_tr_before = evalLinearMse(tr.x_hat_normed, tr.a_true, pw, pb, tr.n_chunks, flat_in, d_out);
    const e_va_before = if (va.n_chunks > 0)
        evalLinearMse(va.x_hat_normed, va.a_true, pw, pb, va.n_chunks, flat_in, d_out)
    else
        e_tr_before;

    const w0 = try allocator.dupe(f32, pw);
    defer allocator.free(w0);
    const b0 = try allocator.dupe(f32, pb);
    defer allocator.free(b0);

    const ridge_rep = try selectLambdaAndFitPriorCenteredRidge(
        allocator,
        tr.x_hat_normed,
        tr.a_true,
        va.x_hat_normed,
        va.a_true,
        null,
        w0,
        b0,
        tr.n_chunks,
        va.n_chunks,
        flat_in,
        d_out,
        lambda_rel_grid,
        pw,
        pb,
    );

    const e_tr_after = evalLinearMse(tr.x_hat_normed, tr.a_true, pw, pb, tr.n_chunks, flat_in, d_out);
    const e_va_after = if (va.n_chunks > 0)
        evalLinearMse(va.x_hat_normed, va.a_true, pw, pb, va.n_chunks, flat_in, d_out)
    else
        e_tr_after;

    return .{
        .e_rec_train_before = e_tr_before,
        .e_rec_train_after = e_tr_after,
        .e_rec_val_before = e_va_before,
        .e_rec_val_after = e_va_after,
        .ridge_report = ridge_rep,
    };
}

fn collectCausalRecGenChunkPairs(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    windows: []const []const u32,
) Error!struct { x_hat_normed: []f32, a_true: []f32, n_chunks: usize } {
    const cfg = &weights.config;
    const top_lvl = cfg.num_levels - 1;
    const c_top = cfg.chunk_sizes[top_lvl];
    const d_in = cfg.chunkerInputDim(top_lvl);
    const flat_in = c_top * d_in;
    const d_out = cfg.d_model;
    const stride_top = try cfg.cumStride(cfg.num_levels);

    var total_chunks: usize = 0;
    for (windows) |win| total_chunks += win.len / stride_top;
    if (total_chunks == 0) {
        return .{
            .x_hat_normed = try allocator.alloc(f32, 0),
            .a_true = try allocator.alloc(f32, 0),
            .n_chunks = 0,
        };
    }

    const x_hat_normed = try allocator.alloc(f32, total_chunks * flat_in);
    errdefer allocator.free(x_hat_normed);
    const a_true = try allocator.alloc(f32, total_chunks * d_out);
    errdefer allocator.free(a_true);

    var cursor: usize = 0;
    for (windows) |win| {
        const q_top = win.len / stride_top;
        if (q_top == 0) continue;

        var fwd = try photon.forward.forward(allocator, weights, win, .{ .capture_trace = true });
        defer fwd.deinit();
        const tr = &fwd.trace.?;

        // Target: true bottom-up chunked summaries `A^(L) = C^(L)(X^(L-1))` (`[q_top, d_model]`)
        const agg_slice = try tr.levels[top_lvl].agg_summaries.asSliceConst(f32);
        // Causal decoder-side bottleneck reconstructions `X_hat^(L-1)` (`[n_{L-1}, d_in]`):
        // Strictly causal because `X_hat^(L-1)[g*c_top + k]` depends ONLY on `Z^(L)[g] = X^(L)[g-1]`
        // and earlier intra-chunk items `0..k-1`!
        const x_hat_slice = try tr.levels[top_lvl].dec_reconstructions.asSliceConst(f32);

        for (0..q_top) |g| {
            const dst_x = x_hat_normed[cursor * flat_in ..][0..flat_in];
            @memcpy(dst_x, x_hat_slice[g * flat_in ..][0..flat_in]);
            switch (weights.levels[top_lvl].chunker) {
                .rmsnorm_linear => |*cw| {
                    const nw = try cw.norm_weight.asSliceConst(f32);
                    photon.ops.rmsNormRows(dst_x, nw, cfg.norm_eps, 1, flat_in, dst_x);
                },
                .pos_linear => |*cw| {
                    const pe = try cw.pos_emb.asSliceConst(f32);
                    for (0..flat_in) |k| dst_x[k] += pe[k];
                },
                .linear, .concat => {},
            }
            @memcpy(a_true[cursor * d_out ..][0..d_out], agg_slice[g * d_out ..][0..d_out]);
            cursor += 1;
        }
    }

    return .{ .x_hat_normed = x_hat_normed, .a_true = a_true, .n_chunks = cursor };
}
