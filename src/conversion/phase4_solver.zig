const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const metal = @import("../metal/mod.zig");
const teacher = @import("teacher.zig");
const wsp = @import("wsp.zig");
const awsp = @import("analytical_wsp.zig");
const block_compile = @import("block_compile.zig");
const phase4_corpus = @import("phase4_corpus.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const TrainKernelLib = metal.TrainKernelLib;
const GdnKernelLib = metal.GdnKernelLib;
const TeacherConfig = teacher.TeacherConfig;
const StreamingSafetensors = wsp.StreamingSafetensors;
const StreamingQwen38LayerGpu = wsp.StreamingQwen38LayerGpu;

// ============================================================================
// System Apple Accelerate BLAS/LAPACK FFI (Built-in macOS SDK Framework)
// ============================================================================

const CBLAS_ORDER = enum(c_int) {
    RowMajor = 101,
    ColMajor = 102,
};
const CBLAS_TRANSPOSE = enum(c_int) {
    NoTrans = 111,
    Trans = 112,
};
const CBLAS_UPLO = enum(c_int) {
    Upper = 121,
    Lower = 122,
};
const CBLAS_SIDE = enum(c_int) {
    Left = 141,
    Right = 142,
};

extern "c" fn cblas_dsyrk(
    order: CBLAS_ORDER,
    uplo: CBLAS_UPLO,
    trans: CBLAS_TRANSPOSE,
    n: c_int,
    k: c_int,
    alpha: f64,
    a: [*]const f64,
    lda: c_int,
    beta: f64,
    c: [*]f64,
    ldc: c_int,
) void;

extern "c" fn cblas_sgemm(
    order: CBLAS_ORDER,
    trans_a: CBLAS_TRANSPOSE,
    trans_b: CBLAS_TRANSPOSE,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) void;

extern "c" fn cblas_dgemm(
    order: CBLAS_ORDER,
    trans_a: CBLAS_TRANSPOSE,
    trans_b: CBLAS_TRANSPOSE,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f64,
    a: [*]const f64,
    lda: c_int,
    b: [*]const f64,
    ldb: c_int,
    beta: f64,
    c: [*]f64,
    ldc: c_int,
) void;

extern "c" fn cblas_dsymm(
    order: CBLAS_ORDER,
    side: CBLAS_SIDE,
    uplo: CBLAS_UPLO,
    m: c_int,
    n: c_int,
    alpha: f64,
    a: [*]const f64,
    lda: c_int,
    b: [*]const f64,
    ldb: c_int,
    beta: f64,
    c: [*]f64,
    ldc: c_int,
) void;

extern "c" fn dpotrf_(
    uplo: *const u8,
    n: *const c_int,
    a: [*]f64,
    lda: *const c_int,
    info: *c_int,
) void;

extern "c" fn dpotrs_(
    uplo: *const u8,
    n: *const c_int,
    nrhs: *const c_int,
    a: [*]const f64,
    lda: *const c_int,
    b: [*]f64,
    ldb: *const c_int,
    info: *c_int,
) void;

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

fn elapsedMs(t0: i128) f64 {
    return @as(f64, @floatFromInt(nowNs() -| t0)) / 1_000_000.0;
}

pub const SolverBackend = enum {
    primal_exact,
    subspace_supervised,

    pub fn parse(s: []const u8) ?SolverBackend {
        if (std.mem.eql(u8, s, "primal_exact")) return .primal_exact;
        if (std.mem.eql(u8, s, "subspace_supervised")) return .subspace_supervised;
        return null;
    }
};

// ============================================================================
// Native Memory Planner (Bounded UMA Budget Enforcement)
// ============================================================================

pub const MemoryPlan = struct {
    hidden_states_bytes: u64,
    micro_batch_scratch_bytes: u64,
    solver_gram_bytes: u64,
    solver_rhs_bytes: u64,
    gpu_layer_est_bytes: u64,
    total_estimated_bytes: u64,
    budget_bytes: u64,

    pub fn estimate(
        n_total_forward_tokens: usize,
        micro_batch_tokens: usize,
        d_model: usize,
        d_ff: usize,
        backend: SolverBackend,
        subspace_rank: usize,
        budget_bytes: u64,
    ) MemoryPlan {
        // h_ref + h_cand for all forward tokens (FP32)
        const hidden_bytes: u64 = 2 * @as(u64, @intCast(n_total_forward_tokens)) * @as(u64, @intCast(d_model)) * 4;
        // Per-micro-batch scratch: h_tmp, h_mid, ffn_mb, pred0_mb, x_f64, r_f64
        const mb_f32: u64 = @as(u64, @intCast(micro_batch_tokens)) * (@as(u64, @intCast(d_model)) * 3 + @as(u64, @intCast(d_ff))) * 4;
        const mb_f64: u64 = @as(u64, @intCast(micro_batch_tokens)) * (@as(u64, @intCast(d_ff)) + @as(u64, @intCast(d_model))) * 8;
        const mb_bytes = mb_f32 + mb_f64;

        const eff_f: u64 = switch (backend) {
            .primal_exact => @intCast(d_ff),
            .subspace_supervised => @intCast(@min(subspace_rank, d_ff)),
        };
        // G_tr, G_va, G_work (3 x eff_f x eff_f x 8)
        const gram_bytes: u64 = 3 * eff_f * eff_f * 8;
        // C_tr, C_va, DeltaW, Gv_DeltaW (4 x eff_f x d x 8) + w0/w_out (2 x d x f x 4)
        const rhs_bytes: u64 = 4 * eff_f * @as(u64, @intCast(d_model)) * 8 +
            2 * @as(u64, @intCast(d_model)) * @as(u64, @intCast(d_ff)) * 4 +
            (if (backend == .subspace_supervised) @as(u64, @intCast(d_ff)) * eff_f * 8 * 2 else 0);
        // Single streamed GPU layer weights + Metal activation arena (~1.5 GiB on 27B)
        const gpu_est: u64 = if (d_model >= 4096) 2 * 1024 * 1024 * 1024 else 512 * 1024 * 1024;
        const total = hidden_bytes + mb_bytes + gram_bytes + rhs_bytes + gpu_est;

        return .{
            .hidden_states_bytes = hidden_bytes,
            .micro_batch_scratch_bytes = mb_bytes,
            .solver_gram_bytes = gram_bytes,
            .solver_rhs_bytes = rhs_bytes,
            .gpu_layer_est_bytes = gpu_est,
            .total_estimated_bytes = total,
            .budget_bytes = budget_bytes,
        };
    }

    pub fn check(self: MemoryPlan) !void {
        if (self.total_estimated_bytes > self.budget_bytes) {
            return error.MemoryBudgetExceeded;
        }
    }
};

// ============================================================================
// Streaming Primal Sufficient-Statistics Accumulator (O(f^2 + fd), Exact FP64)
// ============================================================================

pub const PrimalSolveReport = struct {
    comm_val_before: f64,
    comm_val_after: f64,
    chosen_lambda_rel: f64,
    kept_prior: bool,
    prior_fallback_channels: usize,
    total_channels: usize,
    trace_g_train: f64,
    delta_w_rel_frobenius: f64,
    n_train_rows: usize,
    n_val_rows: usize,
    solve_wall_ms: f64,
};

/// Accumulates exact FP64 weighted primal sufficient statistics for:
///   min_{dW} || D^{1/2} (X dW - R_0) ||_F^2 + lam || dW ||_F^2
/// where X is [N, f] (phi), R_0 is [N, d] (Y_src - H_mid - X W_0^T), and W = W_0 + dW^T ([d, f] row-major).
/// Stores ONLY O(f^2 + f*d) regardless of N (handles N=2K, 8K, 32K, 131K, 524K in constant RAM!).
pub const StreamingPrimalAccumulator = struct {
    allocator: std.mem.Allocator,
    f: usize,
    d: usize,
    /// Symmetric Gram matrix G_tr = sum X_j^T D_j X_j (`[f, f]`, row-major, upper+lower filled before solve)
    g_tr: []f64,
    /// Cross-covariance C_tr = sum X_j^T D_j R_j (`[f, d]`, row-major)
    c_tr: []f64,
    /// Held-out validation Gram G_va = sum X_v^T D_v X_v (`[f, f]`)
    g_va: []f64,
    /// Held-out validation cross-covariance C_va = sum X_v^T D_v R_v (`[f, d]`)
    c_va: []f64,
    /// Per-channel held-out prior residual energy e_{v,c} = sum w_i R_{ic}^2 (`[d]`)
    e_va_col: []f64,
    /// Total held-out target energy sum w_i Y_{ic}^2 for commutation denominator
    y_va_energy: f64 = 0.0,
    n_train_rows: usize = 0,
    n_val_rows: usize = 0,
    weight_sum_train: f64 = 0.0,
    weight_sum_val: f64 = 0.0,

    pub fn init(allocator: std.mem.Allocator, f: usize, d: usize) !StreamingPrimalAccumulator {
        const g_tr = try allocator.alloc(f64, f * f);
        errdefer allocator.free(g_tr);
        const c_tr = try allocator.alloc(f64, f * d);
        errdefer allocator.free(c_tr);
        const g_va = try allocator.alloc(f64, f * f);
        errdefer allocator.free(g_va);
        const c_va = try allocator.alloc(f64, f * d);
        errdefer allocator.free(c_va);
        const e_va_col = try allocator.alloc(f64, d);
        errdefer allocator.free(e_va_col);

        @memset(g_tr, 0.0);
        @memset(c_tr, 0.0);
        @memset(g_va, 0.0);
        @memset(c_va, 0.0);
        @memset(e_va_col, 0.0);

        return .{
            .allocator = allocator,
            .f = f,
            .d = d,
            .g_tr = g_tr,
            .c_tr = c_tr,
            .g_va = g_va,
            .c_va = c_va,
            .e_va_col = e_va_col,
        };
    }

    pub fn deinit(self: *StreamingPrimalAccumulator) void {
        self.allocator.free(self.g_tr);
        self.allocator.free(self.c_tr);
        self.allocator.free(self.g_va);
        self.allocator.free(self.c_va);
        self.allocator.free(self.e_va_col);
    }

    /// Accumulates a batch of `n_rows` samples (`phi [n_rows, f]`, `r0 [n_rows, d]`, optional `row_weights [n_rows]`)
    /// into either the training (`is_val == false`) or validation (`is_val == true`) normal equations.
    /// Uses Apple Accelerate FP64 `cblas_dsyrk` and `cblas_dgemm` for exact high-precision accumulation.
    pub fn addBatch(
        self: *StreamingPrimalAccumulator,
        phi_f32: []const f32, // [n_rows, f]
        h_mid_f32: []const f32, // [n_rows, d]
        y_src_f32: []const f32, // [n_rows, d]
        w0_f32: []const f32, // [d, f]
        row_weights_opt: ?[]const f64, // [n_rows], defaults to 1.0
        n_rows: usize,
        is_val: bool,
    ) !void {
        if (n_rows == 0) return;
        const f = self.f;
        const d = self.d;

        // Compute prior prediction `pred_0 = phi @ W_0^T` (`[n_rows, d]`) in FP32 via AMX-accelerated `cblas_sgemm`
        const pred_0 = try self.allocator.alloc(f32, n_rows * d);
        defer self.allocator.free(pred_0);
        cblas_sgemm(.RowMajor, .NoTrans, .Trans, @intCast(n_rows), @intCast(d), @intCast(f), 1.0, phi_f32.ptr, @intCast(f), w0_f32.ptr, @intCast(f), 0.0, pred_0.ptr, @intCast(d));

        // Form weighted X_w = D^{1/2} phi (`[n_rows, f]`) and R_w = D^{1/2} (y_src - h_mid - pred_0) (`[n_rows, d]`) in FP64
        const x_w = try self.allocator.alloc(f64, n_rows * f);
        defer self.allocator.free(x_w);
        const r_w = try self.allocator.alloc(f64, n_rows * d);
        defer self.allocator.free(r_w);

        var w_sum: f64 = 0.0;
        for (0..n_rows) |i| {
            const wi: f64 = if (row_weights_opt) |rw| rw[i] else 1.0;
            std.debug.assert(wi >= 0.0 and std.math.isFinite(wi));
            w_sum += wi;
            const sw = @sqrt(wi);
            const x_src = phi_f32[i * f ..][0..f];
            const x_dst = x_w[i * f ..][0..f];
            for (0..f) |k| x_dst[k] = @as(f64, x_src[k]) * sw;

            const hm_row = h_mid_f32[i * d ..][0..d];
            const ys_row = y_src_f32[i * d ..][0..d];
            const p0_row = pred_0[i * d ..][0..d];
            const r_dst = r_w[i * d ..][0..d];
            for (0..d) |c| {
                const yv: f64 = ys_row[c];
                const rv = yv - (@as(f64, hm_row[c]) + @as(f64, p0_row[c]));
                const rvw = rv * sw;
                r_dst[c] = rvw;
                if (is_val) {
                    self.e_va_col[c] += rvw * rvw;
                    self.y_va_energy += wi * yv * yv;
                }
            }
        }

        const g_dst = if (is_val) self.g_va else self.g_tr;
        const c_dst = if (is_val) self.c_va else self.c_tr;
        const f_i: c_int = @intCast(f);
        const d_i: c_int = @intCast(d);
        const n_i: c_int = @intCast(n_rows);

        // G += X_w^T @ X_w (lower triangle accumulated in RowMajor; symmetrized before solve)
        cblas_dsyrk(.RowMajor, .Lower, .Trans, f_i, n_i, 1.0, x_w.ptr, f_i, 1.0, g_dst.ptr, f_i);
        // C += X_w^T @ R_w (`[f, d]`)
        cblas_dgemm(.RowMajor, .Trans, .NoTrans, f_i, d_i, n_i, 1.0, x_w.ptr, f_i, r_w.ptr, d_i, 1.0, c_dst.ptr, d_i);

        if (is_val) {
            self.n_val_rows += n_rows;
            self.weight_sum_val += w_sum;
        } else {
            self.n_train_rows += n_rows;
            self.weight_sum_train += w_sum;
        }
    }

    fn symmetrizeFromLower(mat: []f64, n: usize) void {
        for (0..n) |i| {
            for (0..i) |j| {
                mat[j * n + i] = mat[i * n + j];
            }
        }
    }

    /// Solves `(G_tr + lam I_f) DeltaW = C_tr` across `lambda_rel_grid` using Accelerate Cholesky (`dpotrf_` + `dpotrs_`),
    /// evaluates exact held-out validation loss via sufficient statistics `e_v - 2 d^T C_v + d^T G_v d`,
    /// selects best lambda (per-channel with 0.995 prior-fallback threshold when `per_channel_lambda == true`),
    /// and materializes `W^* = W_0 + DeltaW^T` (`[d, f]` row-major).
    pub fn solve(
        self: *StreamingPrimalAccumulator,
        w0_f32: []const f32, // [d, f]
        lambda_rel_grid: []const f64,
        per_channel_lambda: bool,
        w_out_f32: []f32, // [d, f]
    ) !PrimalSolveReport {
        const t0 = nowNs();
        const f = self.f;
        const d = self.d;
        std.debug.assert(self.n_train_rows > 0 and self.n_val_rows > 0);

        symmetrizeFromLower(self.g_tr, f);
        symmetrizeFromLower(self.g_va, f);

        var trace_g: f64 = 0.0;
        for (0..f) |i| trace_g += self.g_tr[i * f + i];
        const avg_diag = trace_g / @as(f64, @floatFromInt(@max(f, 1)));

        var va_num_prior: f64 = 0.0;
        for (self.e_va_col) |ec| va_num_prior += ec;
        const comm_val_before = va_num_prior / (self.y_va_energy + 1e-12);

        // Allocate reusable solver workspaces
        // Note: LAPACK `dpotrf_`/`dpotrs_` use Column-Major layout!
        // Since G is symmetric (`G == G^T`), RowMajor `[f, f]` IS identical to ColMajor `[f, f]`!
        // For RHS `B`: ColMajor `[f, d]` has column `c` contiguous of length `f`, i.e., `B_col[c * f + k] = C[k * d + c]`.
        const g_work = try self.allocator.alloc(f64, f * f);
        defer self.allocator.free(g_work);
        const b_col = try self.allocator.alloc(f64, d * f);
        defer self.allocator.free(b_col);
        const best_dw_col = try self.allocator.alloc(f64, d * f);
        defer self.allocator.free(best_dw_col);
        @memset(best_dw_col, 0.0);
        // Temporary `M_col = G_va @ DeltaW_col` (ColMajor `[f, d]`, i.e. RowMajor `[d, f]`: `DeltaW_col [d, f] @ G_va [f, f]`)
        const m_col = try self.allocator.alloc(f64, d * f);
        defer self.allocator.free(m_col);
        // Pre-transpose `C_va` into `c_va_col [d, f]` for cache-friendly inner products
        const c_va_col = try self.allocator.alloc(f64, d * f);
        defer self.allocator.free(c_va_col);
        for (0..f) |k| {
            for (0..d) |c| c_va_col[c * f + k] = self.c_va[k * d + c];
        }
        const c_tr_col = try self.allocator.alloc(f64, d * f);
        defer self.allocator.free(c_tr_col);
        for (0..f) |k| {
            for (0..d) |c| c_tr_col[c * f + k] = self.c_tr[k * d + c];
        }

        const best_col_err = try self.allocator.dupe(f64, self.e_va_col);
        defer self.allocator.free(best_col_err);
        const best_col_lam = try self.allocator.alloc(f64, d);
        defer self.allocator.free(best_col_lam);
        @memset(best_col_lam, 0.0);

        var best_va_num = va_num_prior;
        var best_lam_rel: f64 = 0.0;
        var kept_prior = true;

        const f_i: c_int = @intCast(f);
        const d_i: c_int = @intCast(d);
        const uplo_l: u8 = 'L';

        for (lambda_rel_grid) |lrel| {
            const labs = @max(lrel * avg_diag, 1e-6);
            @memcpy(g_work, self.g_tr);
            for (0..f) |i| g_work[i * f + i] += labs;

            var info: c_int = 0;
            dpotrf_(&uplo_l, &f_i, g_work.ptr, &f_i, &info);
            if (info != 0) {
                // Retry with stronger diagonal floor if near-singular
                @memcpy(g_work, self.g_tr);
                const safe_lam = @max(labs, 1e-3 * @max(avg_diag, 1.0));
                for (0..f) |i| g_work[i * f + i] += safe_lam;
                dpotrf_(&uplo_l, &f_i, g_work.ptr, &f_i, &info);
                if (info != 0) continue;
            }

            @memcpy(b_col, c_tr_col);
            dpotrs_(&uplo_l, &f_i, &d_i, g_work.ptr, &f_i, b_col.ptr, &f_i, &info);
            if (info != 0) continue;

            // Compute M_col = DeltaW_col [d, f] @ G_va [f, f] using AMX-accelerated `cblas_dgemm` (G_va is already symmetrized!)
            cblas_dgemm(.RowMajor, .NoTrans, .NoTrans, d_i, f_i, f_i, 1.0, b_col.ptr, f_i, self.g_va.ptr, f_i, 0.0, m_col.ptr, f_i);

            if (per_channel_lambda) {
                for (0..d) |c| {
                    const dw_c = b_col[c * f ..][0..f];
                    const m_c = m_col[c * f ..][0..f];
                    const cv_c = c_va_col[c * f ..][0..f];
                    var lin_term: f64 = 0.0;
                    var quad_term: f64 = 0.0;
                    var finite = true;
                    for (0..f) |k| {
                        const dk = dw_c[k];
                        if (!std.math.isFinite(dk)) {
                            finite = false;
                            break;
                        }
                        lin_term += dk * cv_c[k];
                        quad_term += dk * m_c[k];
                    }
                    if (!finite or !std.math.isFinite(lin_term) or !std.math.isFinite(quad_term)) continue;
                    // Guard catastrophic cancellation: validation MSE is strictly nonnegative
                    const col_err = @max(0.0, self.e_va_col[c] - 2.0 * lin_term + quad_term);
                    if (col_err < best_col_err[c] * 0.995) {
                        best_col_err[c] = col_err;
                        best_col_lam[c] = lrel;
                        kept_prior = false;
                        @memcpy(best_dw_col[c * f ..][0..f], dw_c);
                    }
                }
            } else {
                var va_num: f64 = 0.0;
                var finite = true;
                for (0..d) |c| {
                    const dw_c = b_col[c * f ..][0..f];
                    const m_c = m_col[c * f ..][0..f];
                    const cv_c = c_va_col[c * f ..][0..f];
                    var lin_term: f64 = 0.0;
                    var quad_term: f64 = 0.0;
                    for (0..f) |k| {
                        const dk = dw_c[k];
                        if (!std.math.isFinite(dk)) {
                            finite = false;
                            break;
                        }
                        lin_term += dk * cv_c[k];
                        quad_term += dk * m_c[k];
                    }
                    if (!finite) break;
                    va_num += @max(0.0, self.e_va_col[c] - 2.0 * lin_term + quad_term);
                }
                if (finite and std.math.isFinite(va_num) and va_num < best_va_num) {
                    best_va_num = va_num;
                    best_lam_rel = lrel;
                    kept_prior = false;
                    @memcpy(best_dw_col, b_col);
                }
            }
        }

        var prior_fb_ch: usize = d;
        if (per_channel_lambda and !kept_prior) {
            best_va_num = 0.0;
            var lam_sum: f64 = 0.0;
            var lam_cnt: usize = 0;
            for (0..d) |c| {
                best_va_num += best_col_err[c];
                if (best_col_lam[c] > 0.0) {
                    lam_sum += best_col_lam[c];
                    lam_cnt += 1;
                }
            }
            prior_fb_ch = d - lam_cnt;
            best_lam_rel = if (lam_cnt > 0) lam_sum / @as(f64, @floatFromInt(lam_cnt)) else 0.0;
        } else if (!kept_prior) {
            prior_fb_ch = 0;
        }

        const comm_val_after = best_va_num / (self.y_va_energy + 1e-12);

        if (kept_prior) {
            @memcpy(w_out_f32, w0_f32);
            return .{
                .comm_val_before = comm_val_before,
                .comm_val_after = comm_val_before,
                .chosen_lambda_rel = 0.0,
                .kept_prior = true,
                .prior_fallback_channels = d,
                .total_channels = d,
                .trace_g_train = trace_g,
                .delta_w_rel_frobenius = 0.0,
                .n_train_rows = self.n_train_rows,
                .n_val_rows = self.n_val_rows,
                .solve_wall_ms = elapsedMs(t0),
            };
        }

        // Fold W^* = W_0 + DeltaW^T (note `best_dw_col` is ALREADY `[d, f]` row-major!)
        var dw_sq: f64 = 0.0;
        var w0_sq: f64 = 0.0;
        for (0..d * f) |i| {
            const w0v: f64 = w0_f32[i];
            const dwv: f64 = best_dw_col[i];
            w_out_f32[i] = @floatCast(w0v + dwv);
            dw_sq += dwv * dwv;
            w0_sq += w0v * w0v;
        }

        return .{
            .comm_val_before = comm_val_before,
            .comm_val_after = comm_val_after,
            .chosen_lambda_rel = best_lam_rel,
            .kept_prior = false,
            .prior_fallback_channels = prior_fb_ch,
            .total_channels = d,
            .trace_g_train = trace_g,
            .delta_w_rel_frobenius = @sqrt(dw_sq / @max(w0_sq, 1e-12)),
            .n_train_rows = self.n_train_rows,
            .n_val_rows = self.n_val_rows,
            .solve_wall_ms = elapsedMs(t0),
        };
    }
};

// ============================================================================
// Bounded-Rank Analytical Subspace Solver (Rank-r Orthonormal U, §4.4)
// ============================================================================

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// Computes an orthonormal rank-`r` basis `U` (`[f, r]` row-major) from streamed cross-covariance
/// `C_tr [f, d]` via deterministic randomized range finder (`Y = C_tr @ Omega`, Modified Gram-Schmidt).
/// Captures the exact supervised target-residual directions without ever allocating `[f, f]`!
pub fn buildSupervisedSubspaceBasis(
    allocator: std.mem.Allocator,
    c_tr: []const f64, // [f, d]
    f: usize,
    d: usize,
    rank: usize,
    seed: u64,
) ![]f64 {
    const r = @min(rank, @min(f, d));
    const omega = try allocator.alloc(f64, d * r);
    defer allocator.free(omega);
    var rng = splitMix64(seed);
    const inv_scale = 1.0 / @sqrt(@as(f64, @floatFromInt(r)));
    for (omega) |*v| {
        rng = splitMix64(rng);
        // Rademacher +/- 1 projection (deterministic, zero-mean, isotropic)
        v.* = if ((rng & 1) == 0) inv_scale else -inv_scale;
    }

    // Y = C_tr [f, d] @ Omega [d, r] -> [f, r]
    const y = try allocator.alloc(f64, f * r);
    errdefer allocator.free(y);
    cblas_dgemm(.RowMajor, .NoTrans, .NoTrans, @intCast(f), @intCast(r), @intCast(d), 1.0, c_tr.ptr, @intCast(d), omega.ptr, @intCast(r), 0.0, y.ptr, @intCast(r));

    // Modified Gram-Schmidt with re-orthogonalization on columns of Y (`[f, r]`) -> orthonormal `U [f, r]`
    // Work in transposed layout `U_t [r, f]` for contiguous SIMD/cache access, then transpose back.
    const u_t = try allocator.alloc(f64, r * f);
    defer allocator.free(u_t);
    for (0..f) |k| {
        for (0..r) |j| u_t[j * f + k] = y[k * r + j];
    }

    for (0..r) |j| {
        const vj = u_t[j * f ..][0..f];
        // Two passes of MGS for numerical orthogonality (< 1e-14)
        for (0..2) |_| {
            for (0..j) |p| {
                const vp = u_t[p * f ..][0..f];
                var dot: f64 = 0.0;
                for (0..f) |k| dot += vj[k] * vp[k];
                for (0..f) |k| vj[k] -= dot * vp[k];
            }
        }
        var norm_sq: f64 = 0.0;
        for (0..f) |k| norm_sq += vj[k] * vj[k];
        const norm = @sqrt(norm_sq);
        if (norm > 1e-12) {
            const inv = 1.0 / norm;
            for (0..f) |k| vj[k] *= inv;
        } else {
            @memset(vj, 0.0);
        }
    }

    for (0..f) |k| {
        for (0..r) |j| y[k * r + j] = u_t[j * f + k];
    }
    return y;
}

/// Solves the bounded-rank prior-centered ridge problem inside orthonormal subspace `U [f, r]`:
///   Z = X U,  A = (Z^T D Z + lam I_r)^{-1} Z^T D R,  DeltaW = U A,  W^* = W_0 + DeltaW^T.
/// Given already-accumulated primal sufficient stats or streaming directly into `[r, r]` / `[r, d]`:
/// here accepts `G_tr_proj = U^T G_tr U`, `C_tr_proj = U^T C_tr` (or direct streamed `Z` via `StreamingPrimalAccumulator` of dim `r`)!
pub fn solveSubspaceFromPrimalStats(
    allocator: std.mem.Allocator,
    acc: *StreamingPrimalAccumulator,
    w0_f32: []const f32,
    rank: usize,
    seed: u64,
    lambda_rel_grid: []const f64,
    per_channel_lambda: bool,
    w_out_f32: []f32,
) !PrimalSolveReport {
    const t0 = nowNs();
    const f = acc.f;
    const d = acc.d;
    const r = @min(rank, @min(f, d));
    StreamingPrimalAccumulator.symmetrizeFromLower(acc.g_tr, f);
    StreamingPrimalAccumulator.symmetrizeFromLower(acc.g_va, f);

    const u = try buildSupervisedSubspaceBasis(allocator, acc.c_tr, f, d, r, seed);
    defer allocator.free(u);

    // Project G_tr -> G_z = U^T G_tr U ([r, r]), C_tr -> C_z = U^T C_tr ([r, d])
    var sub_acc = try StreamingPrimalAccumulator.init(allocator, r, d);
    defer sub_acc.deinit();
    sub_acc.n_train_rows = acc.n_train_rows;
    sub_acc.n_val_rows = acc.n_val_rows;
    sub_acc.weight_sum_train = acc.weight_sum_train;
    sub_acc.weight_sum_val = acc.weight_sum_val;
    sub_acc.y_va_energy = acc.y_va_energy;
    @memcpy(sub_acc.e_va_col, acc.e_va_col);

    const tmp_fr = try allocator.alloc(f64, f * r);
    defer allocator.free(tmp_fr);

    const f_i: c_int = @intCast(f);
    const r_i: c_int = @intCast(r);
    const d_i: c_int = @intCast(d);

    // G_z_tr = U^T (G_tr U) via AMX-accelerated dgemm (G_tr is already symmetrized)
    cblas_dgemm(.RowMajor, .NoTrans, .NoTrans, f_i, r_i, f_i, 1.0, acc.g_tr.ptr, f_i, u.ptr, r_i, 0.0, tmp_fr.ptr, r_i);
    cblas_dgemm(.RowMajor, .Trans, .NoTrans, r_i, r_i, f_i, 1.0, u.ptr, r_i, tmp_fr.ptr, r_i, 0.0, sub_acc.g_tr.ptr, r_i);
    // C_z_tr = U^T C_tr
    cblas_dgemm(.RowMajor, .Trans, .NoTrans, r_i, d_i, f_i, 1.0, u.ptr, r_i, acc.c_tr.ptr, d_i, 0.0, sub_acc.c_tr.ptr, d_i);

    // G_z_va = U^T (G_va U)
    cblas_dgemm(.RowMajor, .NoTrans, .NoTrans, f_i, r_i, f_i, 1.0, acc.g_va.ptr, f_i, u.ptr, r_i, 0.0, tmp_fr.ptr, r_i);
    cblas_dgemm(.RowMajor, .Trans, .NoTrans, r_i, r_i, f_i, 1.0, u.ptr, r_i, tmp_fr.ptr, r_i, 0.0, sub_acc.g_va.ptr, r_i);
    // C_z_va = U^T C_va
    cblas_dgemm(.RowMajor, .Trans, .NoTrans, r_i, d_i, f_i, 1.0, u.ptr, r_i, acc.c_va.ptr, d_i, 0.0, sub_acc.c_va.ptr, d_i);

    // Solve in r-dimensional space with zero prior (`a_zero = 0`), then lift `DeltaW^T = A^T U^T` (`[d, f]`)
    const a_zero = try allocator.alloc(f32, d * r);
    defer allocator.free(a_zero);
    @memset(a_zero, 0.0);
    const a_sol_f32 = try allocator.alloc(f32, d * r);
    defer allocator.free(a_sol_f32);

    var rep = try sub_acc.solve(a_zero, lambda_rel_grid, per_channel_lambda, a_sol_f32);
    if (rep.kept_prior) {
        @memcpy(w_out_f32, w0_f32);
        rep.solve_wall_ms = elapsedMs(t0);
        return rep;
    }

    // Lift A^T [d, r] @ U^T [r, f] -> DeltaW^T [d, f]
    const a_sol_f64 = try allocator.alloc(f64, d * r);
    defer allocator.free(a_sol_f64);
    for (0..d * r) |i| a_sol_f64[i] = a_sol_f32[i];
    const dw_t = try allocator.alloc(f64, d * f);
    defer allocator.free(dw_t);
    cblas_dgemm(.RowMajor, .NoTrans, .Trans, d_i, f_i, r_i, 1.0, a_sol_f64.ptr, r_i, u.ptr, r_i, 0.0, dw_t.ptr, f_i);

    var dw_sq: f64 = 0.0;
    var w0_sq: f64 = 0.0;
    for (0..d * f) |i| {
        const w0v: f64 = w0_f32[i];
        const dwv: f64 = dw_t[i];
        w_out_f32[i] = @floatCast(w0v + dwv);
        dw_sq += dwv * dwv;
        w0_sq += w0v * w0v;
    }
    rep.delta_w_rel_frobenius = @sqrt(dw_sq / @max(w0_sq, 1e-12));
    rep.solve_wall_ms = elapsedMs(t0);
    return rep;
}

// ============================================================================
// Graph-Aware Memory-Bounded Streaming Macro-Block Compiler (§4.5)
// ============================================================================

pub const StreamingCompileOptions = struct {
    mode: block_compile.CompileMode = .absorb_prev_wdown,
    backend: SolverBackend = .primal_exact,
    subspace_rank: usize = 1024,
    per_channel_lambda: bool = true,
    domain_balanced_weights: bool = false,
    memory_budget_bytes: u64 = 90 * 1024 * 1024 * 1024, // 90 GiB conservative UMA cap on 128 GiB Mac
    precision: @import("metal_distill.zig").TrainPrecision = .bf16_nax,
    seed: u64 = 2026_0401,
};

pub const StreamingLayerEditReport = struct {
    teacher_layer: usize,
    is_gdn: bool,
    role: enum { absorb, heal },
    comm_val_before: f64,
    comm_val_after: f64,
    chosen_lambda_rel: f64,
    kept_prior: bool,
    prior_fallback_channels: usize,
    delta_w_rel_frob: f64,
    n_train_rows: usize,
    n_val_rows: usize,
    wall_ms: f64,
};

pub const StreamingCompiledResult = struct {
    allocator: std.mem.Allocator,
    mode: block_compile.CompileMode,
    backend: SolverBackend,
    memory_plan: MemoryPlan,
    total_teacher_layers: usize,
    kept_layers: []usize,
    removed_layers: []usize,
    w_down_overrides: []?[]f32,
    edits: []StreamingLayerEditReport,
    final_val_comm_err: f64,
    final_val_rel_l2: f64,
    final_val_cos: f64,
    peak_phys_bytes: u64,
    peak_driver_bytes: u64,
    wall_ms: f64,

    pub fn deinit(self: *StreamingCompiledResult) void {
        self.allocator.free(self.kept_layers);
        self.allocator.free(self.removed_layers);
        for (self.w_down_overrides) |opt| {
            if (opt) |b| self.allocator.free(b);
        }
        self.allocator.free(self.w_down_overrides);
        self.allocator.free(self.edits);
    }
};

fn forwardAllFitWindows(
    gpu_layer: *StreamingQwen38LayerGpu,
    li: usize,
    h_in: []const f32,
    h_out: []f32,
    n_wins: usize,
    seq_len: usize,
    d: usize,
    micro_batch: usize,
) !void {
    var w_off: usize = 0;
    while (w_off < n_wins) {
        const w_end = @min(w_off + micro_batch, n_wins);
        const mb = w_end - w_off;
        const out_mb = try gpu_layer.forwardLayerBatchEx(
            li,
            h_in[w_off * seq_len * d .. w_end * seq_len * d],
            mb,
            seq_len,
            false,
        );
        @memcpy(h_out[w_off * seq_len * d .. w_end * seq_len * d], out_mb.h_out);
        w_off = w_end;
    }
}

/// Memory-bounded, graph-aware streaming macro-block compiler (§4.3–§4.5).
/// Supports arbitrary `N` (2K, 8K, 32K, 131K, 524K) and long causal histories (e.g. 4K windows fitting on
/// trailing 512 rows) with constant `O(f^2 + fd)` solver memory, exact graph propagation of modified `W^*`,
/// and strict UMA memory planning + scoped Metal autorelease pools!
pub fn compileReducedBackboneStreaming(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    gdn_kernels: *const GdnKernelLib,
    stream: *const StreamingSafetensors,
    t_cfg: TeacherConfig,
    prefix: []const u8,
    cal_windows: []const phase4_corpus.LoadedFitWindow,
    val_windows: []const phase4_corpus.LoadedFitWindow,
    remove_mask: []const bool,
    opts: StreamingCompileOptions,
) !StreamingCompiledResult {
    const t0 = nowNs();
    const d = t_cfg.d_model;
    const ff = t_cfg.d_ff;
    const n_layers = t_cfg.n_layers;
    std.debug.assert(remove_mask.len == n_layers and !remove_mask[0]);
    std.debug.assert(cal_windows.len > 0 and val_windows.len > 0);

    const cal_seq_len = cal_windows[0].tokens.len;
    const val_seq_len = val_windows[0].tokens.len;
    for (cal_windows) |w| std.debug.assert(w.tokens.len == cal_seq_len);
    for (val_windows) |w| std.debug.assert(w.tokens.len == val_seq_len);

    const n_cal_w = cal_windows.len;
    const n_val_w = val_windows.len;
    const n_cal_fwd = n_cal_w * cal_seq_len;
    const n_val_fwd = n_val_w * val_seq_len;
    const micro_batch_cal: usize = if (cal_seq_len >= 2048) 1 else if (d >= 4096) @min(n_cal_w, 2) else @min(n_cal_w, 8);
    const micro_batch_val: usize = if (val_seq_len >= 2048) 1 else if (d >= 4096) @min(n_val_w, 2) else @min(n_val_w, 8);

    // 1. Run native memory planner BEFORE allocating!
    const plan = MemoryPlan.estimate(
        n_cal_fwd + n_val_fwd,
        @max(micro_batch_cal * cal_seq_len, micro_batch_val * val_seq_len),
        d,
        ff,
        opts.backend,
        opts.subspace_rank,
        opts.memory_budget_bytes,
    );
    try plan.check();
    std.debug.print("  [P4-G1 MemoryPlan] est_total={d:.2} GiB / budget={d:.2} GiB (hidden={d:.2} GiB, gram={d:.2} GiB, rhs={d:.2} GiB)\n", .{
        @as(f64, @floatFromInt(plan.total_estimated_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(plan.budget_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(plan.hidden_states_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(plan.solver_gram_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(plan.solver_rhs_bytes)) / (1024.0 * 1024.0 * 1024.0),
    });

    // Optional domain-balanced sample weights w_i = (pi_g / N_g) * N_tot
    var dom_counts: [phase4_corpus.DomainKind.ALL.len]usize = @splat(0);
    var total_fit_rows: usize = 0;
    for (cal_windows) |w| {
        dom_counts[w.domain.idx()] += w.fit_row_count;
        total_fit_rows += w.fit_row_count;
    }
    var dom_weights: [phase4_corpus.DomainKind.ALL.len]f64 = @splat(1.0);
    if (opts.domain_balanced_weights) {
        for (phase4_corpus.DomainKind.ALL) |dom| {
            const cnt = dom_counts[dom.idx()];
            if (cnt > 0) {
                dom_weights[dom.idx()] = dom.targetShare() * @as(f64, @floatFromInt(total_fit_rows)) / @as(f64, @floatFromInt(cnt));
            }
        }
    }

    var kept_list: std.ArrayList(usize) = .empty;
    errdefer kept_list.deinit(allocator);
    var rem_list: std.ArrayList(usize) = .empty;
    errdefer rem_list.deinit(allocator);
    for (0..n_layers) |li| {
        if (remove_mask[li]) try rem_list.append(allocator, li) else try kept_list.append(allocator, li);
    }
    const kept_layers = try kept_list.toOwnedSlice(allocator);
    errdefer allocator.free(kept_layers);
    const removed_layers = try rem_list.toOwnedSlice(allocator);
    errdefer allocator.free(removed_layers);

    const w_down_overrides = try allocator.alloc(?[]f32, kept_layers.len);
    for (w_down_overrides) |*o| o.* = null;
    errdefer {
        for (w_down_overrides) |o| if (o) |b| allocator.free(b);
        allocator.free(w_down_overrides);
    }
    var edits_list: std.ArrayList(StreamingLayerEditReport) = .empty;
    errdefer edits_list.deinit(allocator);

    // Allocate bounded hidden states (ZERO full-corpus `[N_tot, d_ff]` allocation!)
    const h_ref_cal = try allocator.alloc(f32, n_cal_fwd * d);
    defer allocator.free(h_ref_cal);
    const h_cand_cal = try allocator.alloc(f32, n_cal_fwd * d);
    defer allocator.free(h_cand_cal);
    const h_ref_val = try allocator.alloc(f32, n_val_fwd * d);
    defer allocator.free(h_ref_val);
    const h_cand_val = try allocator.alloc(f32, n_val_fwd * d);
    defer allocator.free(h_cand_val);
    const h_tmp_cal = try allocator.alloc(f32, n_cal_fwd * d);
    defer allocator.free(h_tmp_cal);
    const h_tmp_val = try allocator.alloc(f32, n_val_fwd * d);
    defer allocator.free(h_tmp_val);
    const w0_buf = try allocator.alloc(f32, d * ff);
    defer allocator.free(w0_buf);

    // Embed calibration and validation windows
    {
        var nb_emb: [192]u8 = undefined;
        const emb_name = std.fmt.bufPrint(&nb_emb, "{s}embed_tokens.weight", .{prefix}) catch return error.InvalidDimensions;
        var emb_t = try core.HostTensor.allocZeroed(allocator, .f32, &.{ t_cfg.vocab_size, d });
        defer emb_t.deinit();
        try stream.readCheckedHostTensor(emb_name, &emb_t);
        const emb_s = try emb_t.asSliceConst(f32);
        for (cal_windows, 0..) |w, wi| {
            try photon.ops.embedLookup(w.tokens, emb_s, t_cfg.vocab_size, d, h_ref_cal[wi * cal_seq_len * d ..][0 .. cal_seq_len * d]);
        }
        for (val_windows, 0..) |w, vi| {
            try photon.ops.embedLookup(w.tokens, emb_s, t_cfg.vocab_size, d, h_ref_val[vi * val_seq_len * d ..][0 .. val_seq_len * d]);
        }
        @memcpy(h_cand_cal, h_ref_cal);
        @memcpy(h_cand_val, h_ref_val);
    }

    var gpu_layer = try StreamingQwen38LayerGpu.init(allocator, device, train_kernels, photon_kernels, gdn_kernels, t_cfg, opts.precision);
    defer gpu_layer.deinit();

    const lam_grid = [_]f64{ 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0 };
    var nb: [192]u8 = undefined;
    var peak_phys: u64 = Device.hostPhysFootprintBytes();
    var peak_drv: u64 = device.driverCurrentAllocatedBytes();

    var seen_any_removal = false;
    var just_had_removal = false;

    for (kept_layers, 0..) |p_layer, ki| {
        const layer_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(layer_pool);

        const next_kept: usize = if (ki + 1 < kept_layers.len) kept_layers[ki + 1] else n_layers;
        const span_has_removed = (next_kept > p_layer + 1);
        const do_absorb = span_has_removed and (opts.mode != .raw_deletion);
        const do_heal = !do_absorb and seen_any_removal and switch (opts.mode) {
            .raw_deletion, .absorb_prev_wdown => false,
            .absorb_and_heal_next => just_had_removal,
            .absorb_and_heal_cascade => true,
        };

        try gpu_layer.loadLayerFromStream(stream, prefix, p_layer);

        if (!(do_absorb or do_heal)) {
            // No edit at this layer: advance h_ref (and h_cand if diverged) cleanly!
            if (!seen_any_removal) {
                try forwardAllFitWindows(&gpu_layer, p_layer, h_ref_cal, h_tmp_cal, n_cal_w, cal_seq_len, d, micro_batch_cal);
                try forwardAllFitWindows(&gpu_layer, p_layer, h_ref_val, h_tmp_val, n_val_w, val_seq_len, d, micro_batch_val);
                @memcpy(h_ref_cal, h_tmp_cal);
                @memcpy(h_cand_cal, h_tmp_cal);
                @memcpy(h_ref_val, h_tmp_val);
                @memcpy(h_cand_val, h_tmp_val);
            } else {
                try forwardAllFitWindows(&gpu_layer, p_layer, h_ref_cal, h_tmp_cal, n_cal_w, cal_seq_len, d, micro_batch_cal);
                try forwardAllFitWindows(&gpu_layer, p_layer, h_ref_val, h_tmp_val, n_val_w, val_seq_len, d, micro_batch_val);
                @memcpy(h_ref_cal, h_tmp_cal);
                @memcpy(h_ref_val, h_tmp_val);

                try forwardAllFitWindows(&gpu_layer, p_layer, h_cand_cal, h_tmp_cal, n_cal_w, cal_seq_len, d, micro_batch_cal);
                try forwardAllFitWindows(&gpu_layer, p_layer, h_cand_val, h_tmp_val, n_val_w, val_seq_len, d, micro_batch_val);
                @memcpy(h_cand_cal, h_tmp_cal);
                @memcpy(h_cand_val, h_tmp_val);
            }
            if (span_has_removed) {
                // raw_deletion: advance only h_ref through removed layers
                for (p_layer + 1..next_kept) |r_li| {
                    try gpu_layer.loadLayerFromStream(stream, prefix, r_li);
                    try forwardAllFitWindows(&gpu_layer, r_li, h_ref_cal, h_tmp_cal, n_cal_w, cal_seq_len, d, micro_batch_cal);
                    try forwardAllFitWindows(&gpu_layer, r_li, h_ref_val, h_tmp_val, n_val_w, val_seq_len, d, micro_batch_val);
                    @memcpy(h_ref_cal, h_tmp_cal);
                    @memcpy(h_ref_val, h_tmp_val);
                }
            }
        } else {
            // EDIT LAYER (`do_absorb` or `do_heal`):
            // Step A: Advance h_ref through p_layer AND any removed span -> h_ref now holds exact target Y_src!
            const t_ed = nowNs();
            try forwardAllFitWindows(&gpu_layer, p_layer, h_ref_cal, h_tmp_cal, n_cal_w, cal_seq_len, d, micro_batch_cal);
            try forwardAllFitWindows(&gpu_layer, p_layer, h_ref_val, h_tmp_val, n_val_w, val_seq_len, d, micro_batch_val);
            @memcpy(h_ref_cal, h_tmp_cal);
            @memcpy(h_ref_val, h_tmp_val);

            if (span_has_removed) {
                for (p_layer + 1..next_kept) |r_li| {
                    try gpu_layer.loadLayerFromStream(stream, prefix, r_li);
                    try forwardAllFitWindows(&gpu_layer, r_li, h_ref_cal, h_tmp_cal, n_cal_w, cal_seq_len, d, micro_batch_cal);
                    try forwardAllFitWindows(&gpu_layer, r_li, h_ref_val, h_tmp_val, n_val_w, val_seq_len, d, micro_batch_val);
                    @memcpy(h_ref_cal, h_tmp_cal);
                    @memcpy(h_ref_val, h_tmp_val);
                }
                // Reload p_layer for candidate streaming capture
                try gpu_layer.loadLayerFromStream(stream, prefix, p_layer);
            }

            // Step B: Stream candidate windows through p_layer in bounded micro-batches, accumulating
            // exact FP64 primal sufficient statistics (G_tr, C_tr, G_va, C_va) on ONLY selected fit rows!
            try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, p_layer, "mlp.down_proj.weight"), w0_buf);

            var acc = try StreamingPrimalAccumulator.init(allocator, ff, d);
            defer acc.deinit();

            // Stream calibration windows -> (G_tr, C_tr)
            {
                var w_off: usize = 0;
                while (w_off < n_cal_w) {
                    const w_end = @min(w_off + micro_batch_cal, n_cal_w);
                    const mb = w_end - w_off;
                    const out_mb = try gpu_layer.forwardLayerBatchEx(
                        p_layer,
                        h_cand_cal[w_off * cal_seq_len * d .. w_end * cal_seq_len * d],
                        mb,
                        cal_seq_len,
                        true,
                    );
                    for (0..mb) |bi| {
                        const wi = w_off + bi;
                        const fw = cal_windows[wi];
                        const r0 = fw.fit_row_start;
                        const rc = fw.fit_row_count;
                        const base_mb_d = (bi * cal_seq_len + r0) * d;
                        const base_mb_ff = (bi * cal_seq_len + r0) * ff;
                        const base_ref_d = (wi * cal_seq_len + r0) * d;
                        var rw_opt: ?[]f64 = null;
                        if (opts.domain_balanced_weights) {
                            const rw = try allocator.alloc(f64, rc);
                            @memset(rw, dom_weights[fw.domain.idx()]);
                            rw_opt = rw;
                        }
                        defer if (rw_opt) |rw| allocator.free(rw);
                        try acc.addBatch(
                            out_mb.ffn_hidden.?[base_mb_ff .. base_mb_ff + rc * ff],
                            out_mb.h_mid.?[base_mb_d .. base_mb_d + rc * d],
                            h_ref_cal[base_ref_d .. base_ref_d + rc * d],
                            w0_buf,
                            rw_opt,
                            rc,
                            false,
                        );
                    }
                    w_off = w_end;
                }
            }

            // Stream validation windows -> (G_va, C_va)
            {
                var w_off: usize = 0;
                while (w_off < n_val_w) {
                    const w_end = @min(w_off + micro_batch_val, n_val_w);
                    const mb = w_end - w_off;
                    const out_mb = try gpu_layer.forwardLayerBatchEx(
                        p_layer,
                        h_cand_val[w_off * val_seq_len * d .. w_end * val_seq_len * d],
                        mb,
                        val_seq_len,
                        true,
                    );
                    for (0..mb) |bi| {
                        const wi = w_off + bi;
                        const fw = val_windows[wi];
                        const r0 = fw.fit_row_start;
                        const rc = fw.fit_row_count;
                        const base_mb_d = (bi * val_seq_len + r0) * d;
                        const base_mb_ff = (bi * val_seq_len + r0) * ff;
                        const base_ref_d = (wi * val_seq_len + r0) * d;
                        try acc.addBatch(
                            out_mb.ffn_hidden.?[base_mb_ff .. base_mb_ff + rc * ff],
                            out_mb.h_mid.?[base_mb_d .. base_mb_d + rc * d],
                            h_ref_val[base_ref_d .. base_ref_d + rc * d],
                            w0_buf,
                            null,
                            rc,
                            true,
                        );
                    }
                    w_off = w_end;
                }
            }

            const cur_phys = Device.hostPhysFootprintBytes();
            const cur_drv = device.driverCurrentAllocatedBytes();
            if (cur_phys > peak_phys) peak_phys = cur_phys;
            if (cur_drv > peak_drv) peak_drv = cur_drv;

            // Step C: Analytical solve (exact primal OR supervised subspace)
            const w_new = try allocator.alloc(f32, d * ff);
            errdefer allocator.free(w_new);
            const rep = switch (opts.backend) {
                .primal_exact => try acc.solve(w0_buf, &lam_grid, opts.per_channel_lambda, w_new),
                .subspace_supervised => try solveSubspaceFromPrimalStats(
                    allocator,
                    &acc,
                    w0_buf,
                    opts.subspace_rank,
                    opts.seed + p_layer,
                    &lam_grid,
                    opts.per_channel_lambda,
                    w_new,
                ),
            };

            const w_eff: []const f32 = if (!rep.kept_prior) w_new else w0_buf;

            // Step D: Propagate ACTUAL modified candidate stream h_cand through p_layer with W_eff!
            // (Uses exact `h_mid + ffn @ W_eff^T` per micro-batch so zero stale teacher features carry downstream!)
            {
                const pred_mb = try allocator.alloc(f32, @max(micro_batch_cal * cal_seq_len, micro_batch_val * val_seq_len) * d);
                defer allocator.free(pred_mb);

                var w_off: usize = 0;
                while (w_off < n_cal_w) {
                    const w_end = @min(w_off + micro_batch_cal, n_cal_w);
                    const mb = w_end - w_off;
                    const out_mb = try gpu_layer.forwardLayerBatchEx(
                        p_layer,
                        h_cand_cal[w_off * cal_seq_len * d .. w_end * cal_seq_len * d],
                        mb,
                        cal_seq_len,
                        true,
                    );
                    const rows = mb * cal_seq_len;
                    cblas_sgemm(.RowMajor, .NoTrans, .Trans, @intCast(rows), @intCast(d), @intCast(ff), 1.0, out_mb.ffn_hidden.?.ptr, @intCast(ff), w_eff.ptr, @intCast(ff), 0.0, pred_mb.ptr, @intCast(d));
                    const dst = h_tmp_cal[w_off * cal_seq_len * d .. w_end * cal_seq_len * d];
                    for (0..rows * d) |idx| dst[idx] = out_mb.h_mid.?[idx] + pred_mb[idx];
                    w_off = w_end;
                }
                @memcpy(h_cand_cal, h_tmp_cal);

                w_off = 0;
                while (w_off < n_val_w) {
                    const w_end = @min(w_off + micro_batch_val, n_val_w);
                    const mb = w_end - w_off;
                    const out_mb = try gpu_layer.forwardLayerBatchEx(
                        p_layer,
                        h_cand_val[w_off * val_seq_len * d .. w_end * val_seq_len * d],
                        mb,
                        val_seq_len,
                        true,
                    );
                    const rows = mb * val_seq_len;
                    cblas_sgemm(.RowMajor, .NoTrans, .Trans, @intCast(rows), @intCast(d), @intCast(ff), 1.0, out_mb.ffn_hidden.?.ptr, @intCast(ff), w_eff.ptr, @intCast(ff), 0.0, pred_mb.ptr, @intCast(d));
                    const dst = h_tmp_val[w_off * val_seq_len * d .. w_end * val_seq_len * d];
                    for (0..rows * d) |idx| dst[idx] = out_mb.h_mid.?[idx] + pred_mb[idx];
                    w_off = w_end;
                }
                @memcpy(h_cand_val, h_tmp_val);
            }

            if (!rep.kept_prior) {
                w_down_overrides[ki] = w_new;
            } else {
                allocator.free(w_new);
            }

            const ed_ms = elapsedMs(t_ed);
            std.debug.print("    [Edit L{d: >2} ({s})] comm_val: {d:.5} -> {d:.5} | lam={d:.2} | prior_fb={d}/{d} | ||dW||/||W0||={d:.4} | N_tr={d} | {d:.1}s\n", .{
                p_layer,
                if (do_absorb) "absorb" else "heal",
                rep.comm_val_before,
                rep.comm_val_after,
                rep.chosen_lambda_rel,
                rep.prior_fallback_channels,
                rep.total_channels,
                rep.delta_w_rel_frobenius,
                rep.n_train_rows,
                ed_ms / 1000.0,
            });
            try edits_list.append(allocator, .{
                .teacher_layer = p_layer,
                .is_gdn = t_cfg.layerIsGdn(p_layer),
                .role = if (do_absorb) .absorb else .heal,
                .comm_val_before = rep.comm_val_before,
                .comm_val_after = rep.comm_val_after,
                .chosen_lambda_rel = rep.chosen_lambda_rel,
                .kept_prior = rep.kept_prior,
                .prior_fallback_channels = rep.prior_fallback_channels,
                .delta_w_rel_frob = rep.delta_w_rel_frobenius,
                .n_train_rows = rep.n_train_rows,
                .n_val_rows = rep.n_val_rows,
                .wall_ms = ed_ms,
            });
        }

        if (span_has_removed) {
            seen_any_removal = true;
            just_had_removal = true;
        } else {
            just_had_removal = false;
        }
    }

    const final_comm = awsp.computeCommutationError(h_cand_val, h_ref_val);
    const final_err = awsp.computeTensorErrorsF32(h_ref_val, h_cand_val);

    return .{
        .allocator = allocator,
        .mode = opts.mode,
        .backend = opts.backend,
        .memory_plan = plan,
        .total_teacher_layers = n_layers,
        .kept_layers = kept_layers,
        .removed_layers = removed_layers,
        .w_down_overrides = w_down_overrides,
        .edits = try edits_list.toOwnedSlice(allocator),
        .final_val_comm_err = final_comm,
        .final_val_rel_l2 = final_err.rel_l2_err,
        .final_val_cos = final_err.cosine_sim,
        .peak_phys_bytes = peak_phys,
        .peak_driver_bytes = peak_drv,
        .wall_ms = elapsedMs(t0),
    };
}
