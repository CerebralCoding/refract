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

extern "c" fn dgeqrf_(
    m: *const c_int,
    n: *const c_int,
    a: [*]f64,
    lda: *const c_int,
    tau: [*]f64,
    work: [*]f64,
    lwork: *const c_int,
    info: *c_int,
) void;

extern "c" fn dorgqr_(
    m: *const c_int,
    n: *const c_int,
    k: *const c_int,
    a: [*]f64,
    lda: *const c_int,
    tau: [*]const f64,
    work: [*]f64,
    lwork: *const c_int,
    info: *c_int,
) void;

extern "c" fn dgesvd_(
    jobu: *const u8,
    jobvt: *const u8,
    m: *const c_int,
    n: *const c_int,
    a: [*]f64,
    lda: *const c_int,
    s: [*]f64,
    u: [*]f64,
    ldu: *const c_int,
    vt: [*]f64,
    ldvt: *const c_int,
    work: [*]f64,
    lwork: *const c_int,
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
    /// Exact full primal normal equations O(f^2 + fd).
    primal_exact,
    /// True two-pass rank-bounded supervised range-sketch solver O(f(r+p) + r^2 + rd).
    /// Never materializes f x f Gram matrices or full f x d cross-covariance.
    subspace_supervised,
    /// Legacy Phase IV diagnostic mode: materializes full f x f primal stats then projects.
    /// Budgeted honestly with full f^2 memory.
    projected_full_primal,

    pub fn parse(s: []const u8) ?SolverBackend {
        if (std.mem.eql(u8, s, "primal_exact")) return .primal_exact;
        if (std.mem.eql(u8, s, "subspace_supervised")) return .subspace_supervised;
        if (std.mem.eql(u8, s, "projected_full_primal")) return .projected_full_primal;
        return null;
    }
};

pub const LambdaNormalization = enum {
    /// lambda = lambda_rel * tr(G_train) / f, where tr(G_train) = sum_i w_i ||x_i||_2^2
    /// is accumulated without forming G. Matches exact primal scaling at full rank.
    full_trace_avg,
    /// lambda = lambda_rel * tr(G_z_train) / r_eff (projected subspace trace normalization).
    projected_trace_avg,
};

fn satMulU64(a: u64, b: u64) u64 {
    return a *| b;
}

fn satAddU64(a: u64, b: u64) u64 {
    return a +| b;
}

/// Exact live-byte planner for the standalone two-pass supervised range-sketch solver.
/// Accounts for every simultaneously live buffer across Pass 1 (sketch), basis QR/SVD,
/// Pass 2 (replay), Cholesky solve, and bounded output-tile assembly.
pub const SubspaceSolverMemoryPlan = struct {
    f: usize,
    d: usize,
    effective_rank: usize,
    oversampling: usize,
    sketch_width: usize,
    max_batch_rows: usize,
    output_tile_cols: usize,
    pass1_sketch_bytes: u64,
    basis_orth_peak_bytes: u64,
    pass2_replay_bytes: u64,
    pass2_solve_bytes: u64,
    tile_assembly_peak_bytes: u64,
    solver_gram_bytes: u64,
    solver_rhs_bytes: u64,
    sketch_and_basis_bytes: u64,
    tile_buffer_bytes: u64,
    blas_workspace_bytes: u64,
    batch_scratch_bytes: u64,
    total_estimated_bytes: u64,
    budget_bytes: u64,

    pub fn sketchWidth(f: usize, d: usize, target_rank: usize, oversampling: usize) usize {
        const eff_r = @min(target_rank, @min(f, d));
        if (eff_r == 0) return 0;
        return eff_r + oversampling;
    }

    pub fn estimate(
        f: usize,
        d: usize,
        target_rank: usize,
        oversampling: usize,
        max_batch_rows: usize,
        output_tile_cols: usize,
        include_f32_pred0: bool,
        budget_bytes: u64,
    ) SubspaceSolverMemoryPlan {
        const eff_r = @min(target_rank, @min(f, d));
        const l = sketchWidth(f, d, target_rank, oversampling);
        const q = @min(f, l);
        const tile_d = if (d == 0) 0 else @min(@max(output_tile_cols, 1), d);

        const f64_f: u64 = @intCast(f);
        const f64_d: u64 = @intCast(d);
        const f64_r: u64 = @intCast(eff_r);
        const f64_l: u64 = @intCast(l);
        const f64_q: u64 = @intCast(q);
        const f64_mb: u64 = @intCast(max_batch_rows);
        const f64_tile: u64 = @intCast(tile_d);

        const pred0_bytes: u64 = if (include_f32_pred0) satMulU64(satMulU64(f64_mb, f64_d), 4) else 0;
        const pass1_batch_bytes = satAddU64(
            pred0_bytes,
            satMulU64(satMulU64(f64_mb, satAddU64(satAddU64(f64_f, f64_d), f64_l)), 8),
        );
        const pass2_batch_bytes = satAddU64(
            pred0_bytes,
            satMulU64(satMulU64(f64_mb, satAddU64(satAddU64(f64_f, f64_d), f64_r)), 8),
        );
        const batch_scratch_bytes = @max(pass1_batch_bytes, pass2_batch_bytes);

        // Pass 1 live: Omega [d, l] + Y_col [f, l] + pass1 batch scratch
        const omega_bytes = satMulU64(satMulU64(f64_d, f64_l), 8);
        const y_col_bytes = satMulU64(satMulU64(f64_f, f64_l), 8);
        const u_row_bytes = satMulU64(satMulU64(f64_f, f64_r), 8);
        const pass1_sketch_bytes = satAddU64(satAddU64(omega_bytes, y_col_bytes), pass1_batch_bytes);

        // Basis orthonormalization live (omega is freed BEFORE QR/SVD):
        // Stage 1: y_col [f, l] + tau [q] + r_mat [q, l] + u_r [q, q] + s_vals [q] + work_blas
        // Stage 2 (after r_mat & svd_work freed): y_col [f, l] + u_r [q, q] + u_row [f, r]
        // Stage 3 (after y_col & u_r freed): u_row [f, r] + m_gram [r, r]
        const lapack_work_elems: u64 = @max(
            satAddU64(satMulU64(f64_l, 256), satMulU64(f64_l, 8)),
            satAddU64(satMulU64(f64_q, 256), satMulU64(f64_q, 8)),
        );
        const blas_workspace_bytes = satMulU64(lapack_work_elems, 8);
        const r_mat_bytes = satMulU64(satMulU64(f64_q, f64_l), 8);
        const u_r_bytes = satMulU64(satMulU64(f64_q, f64_q), 8);
        const vec_q_bytes = satMulU64(satMulU64(2, f64_q), 8); // tau + s_vals
        const orth_stage1 = satAddU64(
            satAddU64(y_col_bytes, vec_q_bytes),
            satAddU64(satAddU64(r_mat_bytes, u_r_bytes), blas_workspace_bytes),
        );
        const orth_stage2 = satAddU64(satAddU64(y_col_bytes, u_r_bytes), u_row_bytes);
        const orth_stage3 = satAddU64(u_row_bytes, satMulU64(satMulU64(f64_r, f64_r), 8));
        const basis_orth_peak_bytes = @max(orth_stage1, @max(orth_stage2, orth_stage3));

        // Pass 2 persistent: U [f, r] + G_z_tr/va (2 r^2) + C_z_tr/va (2 r d) + e_va_col (d)
        const g_z_persist = satMulU64(satMulU64(2, satMulU64(f64_r, f64_r)), 8);
        const c_z_persist = satMulU64(satMulU64(2, satMulU64(f64_r, f64_d)), 8);
        const e_va_bytes = satMulU64(f64_d, 8);
        const pass2_persist = satAddU64(satAddU64(u_row_bytes, g_z_persist), satAddU64(c_z_persist, e_va_bytes));

        const pass2_replay_bytes = satAddU64(pass2_persist, pass2_batch_bytes);

        // Pass 2 solve live: pass2_persist + g_work [r, r] + 5 * [d, r] + 3 * [d] (4 * d total: e_va_col, best_cand_err, best_col_lam, best_col_jitter)
        const solver_gram_bytes = satMulU64(satMulU64(3, satMulU64(f64_r, f64_r)), 8);
        const solver_rhs_bytes = satAddU64(
            satMulU64(satMulU64(7, satMulU64(f64_r, f64_d)), 8),
            satMulU64(satMulU64(4, f64_d), 8),
        );
        const pass2_solve_bytes = satAddU64(u_row_bytes, satAddU64(solver_gram_bytes, solver_rhs_bytes));

        // Bounded output-tile assembly live (solve temporaries freed before dw_tile allocated):
        // pass2_persist + best_a_col [d, r] + dw_tile [tile_d, f]
        const tile_buffer_bytes = satMulU64(satMulU64(f64_tile, f64_f), 8);
        const tile_assembly_peak_bytes = satAddU64(
            satAddU64(pass2_persist, satMulU64(satMulU64(f64_d, f64_r), 8)),
            tile_buffer_bytes,
        );

        const sketch_and_basis_bytes = @max(satAddU64(omega_bytes, y_col_bytes), u_row_bytes);
        const total = @max(
            @max(pass1_sketch_bytes, basis_orth_peak_bytes),
            @max(pass2_replay_bytes, @max(pass2_solve_bytes, tile_assembly_peak_bytes)),
        );

        return .{
            .f = f,
            .d = d,
            .effective_rank = eff_r,
            .oversampling = oversampling,
            .sketch_width = l,
            .max_batch_rows = max_batch_rows,
            .output_tile_cols = tile_d,
            .pass1_sketch_bytes = pass1_sketch_bytes,
            .basis_orth_peak_bytes = basis_orth_peak_bytes,
            .pass2_replay_bytes = pass2_replay_bytes,
            .pass2_solve_bytes = pass2_solve_bytes,
            .tile_assembly_peak_bytes = tile_assembly_peak_bytes,
            .solver_gram_bytes = solver_gram_bytes,
            .solver_rhs_bytes = solver_rhs_bytes,
            .sketch_and_basis_bytes = sketch_and_basis_bytes,
            .tile_buffer_bytes = tile_buffer_bytes,
            .blas_workspace_bytes = blas_workspace_bytes,
            .batch_scratch_bytes = batch_scratch_bytes,
            .total_estimated_bytes = total,
            .budget_bytes = budget_bytes,
        };
    }

    pub fn check(self: SubspaceSolverMemoryPlan) !void {
        if (self.total_estimated_bytes > self.budget_bytes) {
            return error.MemoryBudgetExceeded;
        }
    }
};

// ============================================================================
// Native Memory Planner (Bounded UMA Budget Enforcement)
// ============================================================================

pub const MemoryPlanParams = struct {
    n_total_forward_tokens: usize,
    micro_batch_tokens: usize,
    d_model: usize,
    d_ff: usize,
    backend: SolverBackend,
    subspace_rank: usize = 1024,
    subspace_oversampling: usize = 16,
    output_tile_cols: usize = 256,
    n_edited_layers: usize = 0,
    export_buffer_bytes: u64 = 0,
    budget_bytes: u64 = 90 * 1024 * 1024 * 1024,
    allow_auto_reduce: bool = false,
    min_micro_batch_tokens: usize = 1,
    min_subspace_rank: usize = 64,
};

pub const FittedBudgetPlan = struct {
    plan: MemoryPlan,
    micro_batch_tokens: usize,
    subspace_rank: usize,
    output_tile_cols: usize,
    reduced: bool,
};

pub const MemoryPlan = struct {
    hidden_states_bytes: u64,
    micro_batch_scratch_bytes: u64,
    solver_gram_bytes: u64,
    solver_rhs_bytes: u64,
    gpu_layer_est_bytes: u64,
    total_estimated_bytes: u64,
    budget_bytes: u64,
    // Detailed simultaneous live terms (Phase V honest accounting)
    sketch_and_basis_bytes: u64 = 0,
    frozen_weights_bytes: u64 = 0,
    tile_assembly_bytes: u64 = 0,
    blas_workspace_bytes: u64 = 0,
    export_buffer_bytes: u64 = 0,
    effective_rank: usize = 0,
    oversampling: usize = 0,
    output_tile_cols: usize = 0,
    backend: SolverBackend = .primal_exact,

    pub fn estimate(
        n_total_forward_tokens: usize,
        micro_batch_tokens: usize,
        d_model: usize,
        d_ff: usize,
        backend: SolverBackend,
        subspace_rank: usize,
        budget_bytes: u64,
    ) MemoryPlan {
        return estimateDetailed(.{
            .n_total_forward_tokens = n_total_forward_tokens,
            .micro_batch_tokens = micro_batch_tokens,
            .d_model = d_model,
            .d_ff = d_ff,
            .backend = backend,
            .subspace_rank = subspace_rank,
            .budget_bytes = budget_bytes,
        });
    }

    pub fn estimateDetailed(params: MemoryPlanParams) MemoryPlan {
        const d_u64: u64 = @intCast(params.d_model);
        const f_u64: u64 = @intCast(params.d_ff);
        const n_fwd: u64 = @intCast(params.n_total_forward_tokens);
        const mb_u64: u64 = @intCast(params.micro_batch_tokens);

        // h_ref + h_cand + h_tmp for all forward tokens (3x FP32 live simultaneously)
        const hidden_bytes: u64 = satMulU64(satMulU64(3, n_fwd), satMulU64(d_u64, 4));
        // Frozen layer weight w0_buf + active output w_new + retained edited overrides
        const frozen_weights_bytes: u64 = satMulU64(
            satAddU64(2, @intCast(params.n_edited_layers)),
            satMulU64(satMulU64(d_u64, f_u64), 4),
        );
        // Single streamed GPU layer weights + Metal activation arena
        const gpu_est: u64 = if (params.d_model >= 4096) 2 * 1024 * 1024 * 1024 else 512 * 1024 * 1024;
        const step_d_pred_mb: u64 = satMulU64(satMulU64(mb_u64, d_u64), 4);

        switch (params.backend) {
            .primal_exact => {
                // Batch scratch during StreamingPrimalAccumulator.addBatch: pred_0 [mb, d] f32 + x_w [mb, f] f64 + r_w [mb, d] f64
                const mb_bytes = @max(
                    step_d_pred_mb,
                    satAddU64(
                        satMulU64(satMulU64(mb_u64, d_u64), 4),
                        satMulU64(satMulU64(mb_u64, satAddU64(f_u64, d_u64)), 8),
                    ),
                );
                // G_tr, G_va, G_work (3 x f x f x 8)
                const gram_bytes: u64 = satMulU64(satMulU64(3, satMulU64(f_u64, f_u64)), 8);
                // C_tr, C_va, b_col, best_dw_col, m_col, c_va_col, c_tr_col (7 x f x d x 8) + 3 x d x 8
                const rhs_bytes: u64 = satAddU64(
                    satMulU64(satMulU64(7, satMulU64(f_u64, d_u64)), 8),
                    satMulU64(satMulU64(3, d_u64), 8),
                );
                // Accumulate phase vs Solve phase (solve frees batch scratch, adds g_work + 5*f*d)
                const accum_solver = satAddU64(
                    satAddU64(
                        satMulU64(satMulU64(2, satMulU64(f_u64, f_u64)), 8),
                        satMulU64(satMulU64(2, satMulU64(f_u64, d_u64)), 8),
                    ),
                    satAddU64(satMulU64(d_u64, 8), mb_bytes),
                );
                const solve_solver = satAddU64(gram_bytes, rhs_bytes);
                const peak_solver = @max(accum_solver, solve_solver);
                const total = satAddU64(
                    satAddU64(hidden_bytes, frozen_weights_bytes),
                    satAddU64(satAddU64(peak_solver, gpu_est), params.export_buffer_bytes),
                );
                return .{
                    .hidden_states_bytes = hidden_bytes,
                    .micro_batch_scratch_bytes = mb_bytes,
                    .solver_gram_bytes = gram_bytes,
                    .solver_rhs_bytes = rhs_bytes,
                    .gpu_layer_est_bytes = gpu_est,
                    .total_estimated_bytes = total,
                    .budget_bytes = params.budget_bytes,
                    .sketch_and_basis_bytes = 0,
                    .frozen_weights_bytes = frozen_weights_bytes,
                    .tile_assembly_bytes = 0,
                    .blas_workspace_bytes = 0,
                    .export_buffer_bytes = params.export_buffer_bytes,
                    .effective_rank = params.d_ff,
                    .oversampling = 0,
                    .output_tile_cols = params.d_model,
                    .backend = .primal_exact,
                };
            },
            .projected_full_primal => {
                // Honestly budgets full f x f primal stats PLUS subspace projection & lift workspaces!
                const eff_r: usize = @min(params.subspace_rank, @min(params.d_ff, params.d_model));
                const r_u64: u64 = @intCast(eff_r);
                const mb_bytes = @max(
                    step_d_pred_mb,
                    satAddU64(
                        satMulU64(satMulU64(mb_u64, d_u64), 4),
                        satMulU64(satMulU64(mb_u64, satAddU64(f_u64, d_u64)), 8),
                    ),
                );
                // Full G_tr + G_va (2 f^2) + sub_acc G_z_tr/va/work (3 r^2)
                const gram_bytes: u64 = satAddU64(
                    satMulU64(satMulU64(2, satMulU64(f_u64, f_u64)), 8),
                    satMulU64(satMulU64(3, satMulU64(r_u64, r_u64)), 8),
                );
                // Full C_tr + C_va (2 f d) + sub_acc solve (7 r d) + lift dw_t (d f)
                const rhs_bytes: u64 = satAddU64(
                    satMulU64(satMulU64(2, satMulU64(f_u64, d_u64)), 8),
                    satAddU64(
                        satMulU64(satMulU64(7, satMulU64(r_u64, d_u64)), 8),
                        satMulU64(satMulU64(3, d_u64), 8),
                    ),
                );
                const sketch_basis_bytes: u64 = satMulU64(satMulU64(2, satMulU64(f_u64, r_u64)), 8);
                const lift_bytes: u64 = satMulU64(satMulU64(d_u64, f_u64), 8);
                const peak_solver = satAddU64(
                    satAddU64(gram_bytes, rhs_bytes),
                    satAddU64(sketch_basis_bytes, @max(mb_bytes, lift_bytes)),
                );
                const total = satAddU64(
                    satAddU64(hidden_bytes, frozen_weights_bytes),
                    satAddU64(satAddU64(peak_solver, gpu_est), params.export_buffer_bytes),
                );
                return .{
                    .hidden_states_bytes = hidden_bytes,
                    .micro_batch_scratch_bytes = mb_bytes,
                    .solver_gram_bytes = gram_bytes,
                    .solver_rhs_bytes = rhs_bytes,
                    .gpu_layer_est_bytes = gpu_est,
                    .total_estimated_bytes = total,
                    .budget_bytes = params.budget_bytes,
                    .sketch_and_basis_bytes = sketch_basis_bytes,
                    .frozen_weights_bytes = frozen_weights_bytes,
                    .tile_assembly_bytes = lift_bytes,
                    .blas_workspace_bytes = 0,
                    .export_buffer_bytes = params.export_buffer_bytes,
                    .effective_rank = eff_r,
                    .oversampling = 0,
                    .output_tile_cols = params.d_model,
                    .backend = .projected_full_primal,
                };
            },
            .subspace_supervised => {
                // True two-pass rank-bounded supervised range-sketch solver: ZERO f x f allocation!
                const sub_plan = SubspaceSolverMemoryPlan.estimate(
                    params.d_ff,
                    params.d_model,
                    params.subspace_rank,
                    params.subspace_oversampling,
                    params.micro_batch_tokens,
                    params.output_tile_cols,
                    true,
                    params.budget_bytes,
                );
                const peak_solver = @max(sub_plan.total_estimated_bytes, step_d_pred_mb);
                const total = satAddU64(
                    satAddU64(hidden_bytes, frozen_weights_bytes),
                    satAddU64(satAddU64(peak_solver, gpu_est), params.export_buffer_bytes),
                );
                return .{
                    .hidden_states_bytes = hidden_bytes,
                    .micro_batch_scratch_bytes = @max(sub_plan.batch_scratch_bytes, step_d_pred_mb),
                    .solver_gram_bytes = sub_plan.solver_gram_bytes,
                    .solver_rhs_bytes = sub_plan.solver_rhs_bytes,
                    .gpu_layer_est_bytes = gpu_est,
                    .total_estimated_bytes = total,
                    .budget_bytes = params.budget_bytes,
                    .sketch_and_basis_bytes = sub_plan.sketch_and_basis_bytes,
                    .frozen_weights_bytes = frozen_weights_bytes,
                    .tile_assembly_bytes = sub_plan.tile_buffer_bytes,
                    .blas_workspace_bytes = sub_plan.blas_workspace_bytes,
                    .export_buffer_bytes = params.export_buffer_bytes,
                    .effective_rank = sub_plan.effective_rank,
                    .oversampling = sub_plan.oversampling,
                    .output_tile_cols = sub_plan.output_tile_cols,
                    .backend = .subspace_supervised,
                };
            },
        }
    }

    pub fn fitToBudget(params: MemoryPlanParams) !FittedBudgetPlan {
        const base = estimateDetailed(params);
        if (base.total_estimated_bytes <= base.budget_bytes) {
            return .{
                .plan = base,
                .micro_batch_tokens = params.micro_batch_tokens,
                .subspace_rank = params.subspace_rank,
                .output_tile_cols = params.output_tile_cols,
                .reduced = false,
            };
        }
        if (!params.allow_auto_reduce) return error.MemoryBudgetExceeded;

        var cur = params;
        const min_mb = @max(params.min_micro_batch_tokens, 1);
        while (cur.micro_batch_tokens > min_mb) {
            cur.micro_batch_tokens = @max(min_mb, cur.micro_batch_tokens / 2);
            const p = estimateDetailed(cur);
            if (p.total_estimated_bytes <= p.budget_bytes) {
                return .{
                    .plan = p,
                    .micro_batch_tokens = cur.micro_batch_tokens,
                    .subspace_rank = cur.subspace_rank,
                    .output_tile_cols = cur.output_tile_cols,
                    .reduced = true,
                };
            }
        }
        if (cur.backend == .subspace_supervised) {
            while (cur.output_tile_cols > 32) {
                cur.output_tile_cols = @max(@as(usize, 32), cur.output_tile_cols / 2);
                const p = estimateDetailed(cur);
                if (p.total_estimated_bytes <= p.budget_bytes) {
                    return .{
                        .plan = p,
                        .micro_batch_tokens = cur.micro_batch_tokens,
                        .subspace_rank = cur.subspace_rank,
                        .output_tile_cols = cur.output_tile_cols,
                        .reduced = true,
                    };
                }
            }
            const min_r = @max(params.min_subspace_rank, 1);
            while (cur.subspace_rank > min_r) {
                cur.subspace_rank = @max(min_r, cur.subspace_rank / 2);
                const p = estimateDetailed(cur);
                if (p.total_estimated_bytes <= p.budget_bytes) {
                    return .{
                        .plan = p,
                        .micro_batch_tokens = cur.micro_batch_tokens,
                        .subspace_rank = cur.subspace_rank,
                        .output_tile_cols = cur.output_tile_cols,
                        .reduced = true,
                    };
                }
            }
        }
        return error.MemoryBudgetExceeded;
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

    /// Exact FP64 batch accumulation directly from `(X [n_rows, f], R [n_rows, d])`.
    /// Used for exact FP64 analytical parity tests without FP32 quantization.
    pub fn addBatchF64(
        self: *StreamingPrimalAccumulator,
        x_f64: []const f64, // [n_rows, f]
        r_f64: []const f64, // [n_rows, d]
        row_weights_opt: ?[]const f64, // [n_rows]
        n_rows: usize,
        is_val: bool,
    ) !void {
        if (n_rows == 0) return;
        const f = self.f;
        const d = self.d;
        std.debug.assert(x_f64.len >= n_rows * f and r_f64.len >= n_rows * d);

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
            const x_src = x_f64[i * f ..][0..f];
            const x_dst = x_w[i * f ..][0..f];
            for (0..f) |k| x_dst[k] = x_src[k] * sw;

            const r_src = r_f64[i * d ..][0..d];
            const r_dst = r_w[i * d ..][0..d];
            for (0..d) |c| {
                const rvw = r_src[c] * sw;
                r_dst[c] = rvw;
                if (is_val) {
                    self.e_va_col[c] += rvw * rvw;
                    self.y_va_energy += rvw * rvw;
                }
            }
        }

        const g_dst = if (is_val) self.g_va else self.g_tr;
        const c_dst = if (is_val) self.c_va else self.c_tr;
        const f_i: c_int = @intCast(f);
        const d_i: c_int = @intCast(d);
        const n_i: c_int = @intCast(n_rows);

        cblas_dsyrk(.RowMajor, .Lower, .Trans, f_i, n_i, 1.0, x_w.ptr, f_i, 1.0, g_dst.ptr, f_i);
        cblas_dgemm(.RowMajor, .Trans, .NoTrans, f_i, d_i, n_i, 1.0, x_w.ptr, f_i, r_w.ptr, d_i, 1.0, c_dst.ptr, d_i);

        if (is_val) {
            self.n_val_rows += n_rows;
            self.weight_sum_val += w_sum;
        } else {
            self.n_train_rows += n_rows;
            self.weight_sum_train += w_sum;
        }
    }

    /// Exact FP64 primal solve returning `DeltaW^T` (`[d, f]` row-major) in FP64.
    /// Uses exact `labs = lrel * trace(G_tr) / f` without a 1e-6 floor unless Cholesky fails.
    pub fn solveDeltaWF64(
        self: *StreamingPrimalAccumulator,
        lambda_rel_grid: []const f64,
        per_channel_lambda: bool,
        prior_improvement_factor: f64,
        dw_t_out_f64: []f64, // [d, f] row-major
    ) !PrimalSolveReport {
        const t0 = nowNs();
        const f = self.f;
        const d = self.d;
        std.debug.assert(self.n_train_rows > 0 and self.n_val_rows > 0);
        std.debug.assert(dw_t_out_f64.len == d * f);

        symmetrizeFromLower(self.g_tr, f);
        symmetrizeFromLower(self.g_va, f);

        var trace_g: f64 = 0.0;
        var max_diag: f64 = 0.0;
        for (0..f) |i| {
            const dg = self.g_tr[i * f + i];
            trace_g += dg;
            if (dg > max_diag) max_diag = dg;
        }
        const avg_diag = trace_g / @as(f64, @floatFromInt(@max(f, 1)));

        var va_num_prior: f64 = 0.0;
        for (self.e_va_col) |ec| va_num_prior += ec;
        const comm_val_before = va_num_prior / (self.y_va_energy + 1e-12);

        const g_work = try self.allocator.alloc(f64, f * f);
        defer self.allocator.free(g_work);
        const b_col = try self.allocator.alloc(f64, d * f);
        defer self.allocator.free(b_col);
        const best_dw_col = try self.allocator.alloc(f64, d * f);
        defer self.allocator.free(best_dw_col);
        @memset(best_dw_col, 0.0);
        const m_col = try self.allocator.alloc(f64, d * f);
        defer self.allocator.free(m_col);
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

        const best_cand_err = try self.allocator.alloc(f64, d);
        defer self.allocator.free(best_cand_err);
        @memset(best_cand_err, std.math.inf(f64));
        const best_col_lam = try self.allocator.alloc(f64, d);
        defer self.allocator.free(best_col_lam);
        @memset(best_col_lam, 0.0);
        const cand_dw_col = try self.allocator.alloc(f64, d * f);
        defer self.allocator.free(cand_dw_col);
        @memset(cand_dw_col, 0.0);

        var best_uniform_err = std.math.inf(f64);
        var best_lam_rel: f64 = 0.0;
        const abs_tol: f64 = 1e-12;
        const jitter_ladder = [_]f64{ 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2 };
        const jitter_scale = @max(avg_diag, @max(max_diag, 1.0));

        const f_i: c_int = @intCast(f);
        const d_i: c_int = @intCast(d);
        const uplo_l: u8 = 'L';

        for (lambda_rel_grid) |lrel| {
            const labs = lrel * avg_diag;
            @memcpy(g_work, self.g_tr);
            for (0..f) |i| g_work[i * f + i] += labs;

            var info: c_int = 0;
            dpotrf_(&uplo_l, &f_i, g_work.ptr, &f_i, &info);
            if (info != 0) {
                for (jitter_ladder) |jr| {
                    @memcpy(g_work, self.g_tr);
                    const add_diag = labs + jr * jitter_scale;
                    for (0..f) |i| g_work[i * f + i] += add_diag;
                    dpotrf_(&uplo_l, &f_i, g_work.ptr, &f_i, &info);
                    if (info == 0) break;
                }
                if (info != 0) continue;
            }

            @memcpy(b_col, c_tr_col);
            dpotrs_(&uplo_l, &f_i, &d_i, g_work.ptr, &f_i, b_col.ptr, &f_i, &info);
            if (info != 0) continue;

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
                    const raw_err = self.e_va_col[c] - 2.0 * lin_term + quad_term;
                    if (!std.math.isFinite(raw_err) or raw_err < -1e-6 * @max(1.0, self.e_va_col[c])) continue;
                    const col_err = @max(0.0, raw_err);
                    if (col_err < best_cand_err[c]) {
                        best_cand_err[c] = col_err;
                        best_col_lam[c] = lrel;
                        @memcpy(cand_dw_col[c * f ..][0..f], dw_c);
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
                    if (!finite or !std.math.isFinite(lin_term) or !std.math.isFinite(quad_term)) {
                        finite = false;
                        break;
                    }
                    const raw_err = self.e_va_col[c] - 2.0 * lin_term + quad_term;
                    if (!std.math.isFinite(raw_err) or raw_err < -1e-6 * @max(1.0, self.e_va_col[c])) {
                        finite = false;
                        break;
                    }
                    va_num += @max(0.0, raw_err);
                }
                if (finite and std.math.isFinite(va_num) and va_num < best_uniform_err) {
                    best_uniform_err = va_num;
                    best_lam_rel = lrel;
                    @memcpy(cand_dw_col, b_col);
                }
            }
        }

        var kept_prior = true;
        var prior_fb_ch: usize = d;
        var final_va_num: f64 = va_num_prior;
        if (per_channel_lambda) {
            final_va_num = 0.0;
            var lam_sum: f64 = 0.0;
            var edited_cnt: usize = 0;
            for (0..d) |c| {
                const prior_e = self.e_va_col[c];
                const cand_e = best_cand_err[c];
                const min_delta = abs_tol * prior_e + 1e-30;
                if (std.math.isFinite(cand_e) and cand_e < prior_e * prior_improvement_factor and (prior_e - cand_e) > min_delta) {
                    final_va_num += cand_e;
                    lam_sum += best_col_lam[c];
                    edited_cnt += 1;
                    kept_prior = false;
                    @memcpy(best_dw_col[c * f ..][0..f], cand_dw_col[c * f ..][0..f]);
                } else {
                    final_va_num += prior_e;
                }
            }
            prior_fb_ch = d - edited_cnt;
            best_lam_rel = if (edited_cnt > 0) lam_sum / @as(f64, @floatFromInt(edited_cnt)) else 0.0;
        } else {
            const min_delta = abs_tol * va_num_prior + 1e-30;
            if (std.math.isFinite(best_uniform_err) and best_uniform_err < va_num_prior * prior_improvement_factor and (va_num_prior - best_uniform_err) > min_delta) {
                final_va_num = best_uniform_err;
                kept_prior = false;
                prior_fb_ch = 0;
                @memcpy(best_dw_col, cand_dw_col);
            }
        }

        @memcpy(dw_t_out_f64, best_dw_col);
        var dw_sq: f64 = 0.0;
        for (best_dw_col) |v| dw_sq += v * v;
        return .{
            .comm_val_before = comm_val_before,
            .comm_val_after = final_va_num / (self.y_va_energy + 1e-12),
            .chosen_lambda_rel = if (kept_prior) 0.0 else best_lam_rel,
            .kept_prior = kept_prior,
            .prior_fallback_channels = prior_fb_ch,
            .total_channels = d,
            .trace_g_train = trace_g,
            .delta_w_rel_frobenius = @sqrt(dw_sq),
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
// True Two-Pass Rank-Bounded Supervised Range-Sketch Solver (P5-G0.2)
// ============================================================================

pub const SubspaceSolverOptions = struct {
    target_rank: usize = 1024,
    oversampling: usize = 16,
    seed: u64 = 2026_0401,
    rank_rel_tol: f64 = 1e-12,
    orth_tol: f64 = 1e-10,
    output_tile_cols: usize = 256,
    lambda_norm: LambdaNormalization = .full_trace_avg,
    max_batch_rows: usize = 1024,
    include_f32_pred0_in_plan: bool = true,
    memory_budget_bytes: u64 = std.math.maxInt(u64),
};

pub const SubspaceSolveOptions = struct {
    per_channel_lambda: bool = true,
    /// Candidate edit must beat no-edit prior by `< prior * prior_improvement_factor`
    /// AND by more than numerical tolerance `abs_improvement_tol * prior + 1e-30`.
    prior_improvement_factor: f64 = 0.995,
    abs_improvement_tol: f64 = 1e-12,
    /// Optional absolute floor on `lambda` (0.0 for exact FP64 solves; 1e-6 for Phase IV compat).
    min_lambda_abs: f64 = 0.0,
};

pub const SubspaceBasisDiagnostics = struct {
    requested_rank: usize,
    oversampling: usize,
    sketch_width: usize,
    actual_rank: usize,
    truncated_cols: usize,
    seed: u64,
    sigma_max: f64,
    sigma_min_kept: f64,
    sigma_first_dropped: f64,
    condition_number: f64,
    orth_max_abs_err: f64,
    orth_frob_err: f64,
    n_sketch_train_rows: usize,
    sketch_weight_sum_train: f64,
};

pub const SubspaceSolveReport = struct {
    comm_val_before: f64,
    comm_val_after: f64,
    val_mse_before: f64,
    val_mse_after: f64,
    chosen_lambda_rel: f64,
    kept_prior: bool,
    prior_fallback_channels: usize,
    total_channels: usize,
    trace_g_train_full: f64,
    trace_g_z_train: f64,
    lambda_norm: LambdaNormalization,
    delta_w_rel_frobenius: f64,
    n_train_rows: usize,
    n_val_rows: usize,
    basis: SubspaceBasisDiagnostics,
    cholesky_jitter_events: usize,
    cholesky_failed_lambdas: usize,
    chosen_jitter_abs: f64,
    used_cholesky_jitter: bool,
    memory_plan: SubspaceSolverMemoryPlan,
    solve_wall_ms: f64,
};

/// True two-pass rank-bounded supervised range-sketch solver for:
///   min_{A in R^{r x d}} || D^{1/2} (X U A - R) ||_F^2 + lam || U A ||_F^2,  U^T U = I_r.
///
/// Pass 1 (training rows ONLY; zero validation-target leakage into U):
///   Accumulates `Y = sum_j X_j^T D_j (R_j Omega)` in FP64 of shape `[f, r + p]` using
///   deterministic Rademacher `Omega in R^{d x (r + p)}`, NEVER forming `[f, d]` `C` or `[f, f]` `G`.
/// Orthonormalize:
///   Computes thin QR (`dgeqrf_` + `dorgqr_`) and small-matrix SVD (`dgesvd_` on `R`) to compress
///   the oversampled sketch into top-`r` orthonormal columns `U`, truncating numerically dependent
///   columns (`sigma_i <= rank_rel_tol * sigma_max`), and verifies `||U^T U - I||_max <= orth_tol`.
/// Pass 2 (exact sequential replay on immutable train & val streams):
///   Projects `Z_j = X_j U` per microbatch and accumulates separate train/val `G_z [r, r]`,
///   `C_z [r, d]`, validation prior residual energy `e_{v,c}`, and full `tr(G) = sum w_i ||x_i||_2^2`.
/// Solve & Bounded-Tile Assemble:
///   Solves `(G_z + lam I_r) A = C_z` via Accelerate Cholesky (`dpotrf_` + `dpotrs_`) with
///   documented jitter fallback only on failure, selects per-channel / uniform lambda on frozen val
///   vs no-edit `a_c = 0`, and assembles `W^* = W_0 + U A` in bounded output tiles `[tile_d, f]`.
pub const TwoPassSubspaceSolver = struct {
    pub const Phase = enum {
        pass1_sketch,
        pass2_replay,
    };

    allocator: std.mem.Allocator,
    f: usize,
    d: usize,
    opts: SubspaceSolverOptions,
    memory_plan: SubspaceSolverMemoryPlan,
    phase: Phase = .pass1_sketch,

    // Pass 1 buffers (freed at end of finalizeBasis before Pass 2 begins)
    sketch_width: usize,
    omega: ?[]f64 = null, // [d, sketch_width] row-major
    y_col: ?[]f64 = null, // [f, sketch_width] col-major (== Y^T [sketch_width, f] row-major)
    n_sketch_train_rows: usize = 0,
    sketch_weight_sum_train: f64 = 0.0,
    sketch_trace_g_train: f64 = 0.0,

    // Orthonormal basis & Pass 2 sufficient stats (allocated in finalizeBasis)
    basis_diag: ?SubspaceBasisDiagnostics = null,
    actual_rank: usize = 0,
    u_row: ?[]f64 = null, // [f, actual_rank] row-major
    g_z_tr: ?[]f64 = null, // [actual_rank, actual_rank]
    c_z_tr: ?[]f64 = null, // [actual_rank, d]
    g_z_va: ?[]f64 = null, // [actual_rank, actual_rank]
    c_z_va: ?[]f64 = null, // [actual_rank, d]
    e_va_col: ?[]f64 = null, // [d]
    y_va_energy: f64 = 0.0,
    n_train_rows: usize = 0,
    n_val_rows: usize = 0,
    weight_sum_train: f64 = 0.0,
    weight_sum_val: f64 = 0.0,
    replay_trace_g_train: f64 = 0.0,

    pub fn init(allocator: std.mem.Allocator, f: usize, d: usize, opts_in: SubspaceSolverOptions) !TwoPassSubspaceSolver {
        if (f == 0 or d == 0 or opts_in.target_rank == 0) return error.InvalidDimensions;
        var opts = opts_in;
        opts.output_tile_cols = @min(@max(opts.output_tile_cols, 1), d);
        opts.max_batch_rows = @max(opts.max_batch_rows, 1);

        const plan = SubspaceSolverMemoryPlan.estimate(
            f,
            d,
            opts.target_rank,
            opts.oversampling,
            opts.max_batch_rows,
            opts.output_tile_cols,
            opts.include_f32_pred0_in_plan,
            opts.memory_budget_bytes,
        );
        // Fail closed BEFORE allocating a single byte if budget is exceeded.
        try plan.check();

        const l = plan.sketch_width;
        const omega = try allocator.alloc(f64, d * l);
        errdefer allocator.free(omega);
        const y_col = try allocator.alloc(f64, f * l);
        errdefer allocator.free(y_col);
        @memset(y_col, 0.0);

        var rng = splitMix64(opts.seed);
        const inv_scale = 1.0 / @sqrt(@as(f64, @floatFromInt(l)));
        for (omega) |*v| {
            rng = splitMix64(rng);
            v.* = if ((rng & 1) == 0) inv_scale else -inv_scale;
        }

        return .{
            .allocator = allocator,
            .f = f,
            .d = d,
            .opts = opts,
            .memory_plan = plan,
            .phase = .pass1_sketch,
            .sketch_width = l,
            .omega = omega,
            .y_col = y_col,
        };
    }

    pub fn deinit(self: *TwoPassSubspaceSolver) void {
        if (self.omega) |b| self.allocator.free(b);
        if (self.y_col) |b| self.allocator.free(b);
        if (self.u_row) |b| self.allocator.free(b);
        if (self.g_z_tr) |b| self.allocator.free(b);
        if (self.c_z_tr) |b| self.allocator.free(b);
        if (self.g_z_va) |b| self.allocator.free(b);
        if (self.c_z_va) |b| self.allocator.free(b);
        if (self.e_va_col) |b| self.allocator.free(b);
        self.omega = null;
        self.y_col = null;
        self.u_row = null;
        self.g_z_tr = null;
        self.c_z_tr = null;
        self.g_z_va = null;
        self.c_z_va = null;
        self.e_va_col = null;
    }

    /// Pass 1 (training rows ONLY): accumulates `Y += X_w^T (R_w Omega)` from FP32 activations.
    pub fn addSketchTrainBatch(
        self: *TwoPassSubspaceSolver,
        phi_f32: []const f32, // [n_rows, f]
        h_mid_f32: []const f32, // [n_rows, d]
        y_src_f32: []const f32, // [n_rows, d]
        w0_f32: []const f32, // [d, f]
        row_weights_opt: ?[]const f64, // [n_rows]
        n_rows: usize,
    ) !void {
        if (self.phase != .pass1_sketch) return error.InvalidSolverPhase;
        if (n_rows == 0) return;
        const f = self.f;
        const d = self.d;
        const l = self.sketch_width;
        const omega = self.omega orelse return error.InvalidSolverPhase;
        const y_col = self.y_col orelse return error.InvalidSolverPhase;

        const max_chunk = self.opts.max_batch_rows;
        const alloc_rows = @min(n_rows, max_chunk);
        const pred_0 = try self.allocator.alloc(f32, alloc_rows * d);
        defer self.allocator.free(pred_0);
        const x_w = try self.allocator.alloc(f64, alloc_rows * f);
        defer self.allocator.free(x_w);
        const r_w = try self.allocator.alloc(f64, alloc_rows * d);
        defer self.allocator.free(r_w);
        const r_omega = try self.allocator.alloc(f64, alloc_rows * l);
        defer self.allocator.free(r_omega);

        var off: usize = 0;
        while (off < n_rows) {
            const cn = @min(max_chunk, n_rows - off);
            const phi_c = phi_f32[off * f ..][0 .. cn * f];
            const hm_c = h_mid_f32[off * d ..][0 .. cn * d];
            const ys_c = y_src_f32[off * d ..][0 .. cn * d];

            cblas_sgemm(.RowMajor, .NoTrans, .Trans, @intCast(cn), @intCast(d), @intCast(f), 1.0, phi_c.ptr, @intCast(f), w0_f32.ptr, @intCast(f), 0.0, pred_0.ptr, @intCast(d));

            var w_sum: f64 = 0.0;
            var tr_add: f64 = 0.0;
            for (0..cn) |i| {
                const wi: f64 = if (row_weights_opt) |rw| rw[off + i] else 1.0;
                std.debug.assert(wi >= 0.0 and std.math.isFinite(wi));
                w_sum += wi;
                const sw = @sqrt(wi);

                const x_src = phi_c[i * f ..][0..f];
                const x_dst = x_w[i * f ..][0..f];
                for (0..f) |k| {
                    const xvw = @as(f64, x_src[k]) * sw;
                    x_dst[k] = xvw;
                    tr_add += xvw * xvw;
                }

                const hm_row = hm_c[i * d ..][0..d];
                const ys_row = ys_c[i * d ..][0..d];
                const p0_row = pred_0[i * d ..][0..d];
                const r_dst = r_w[i * d ..][0..d];
                for (0..d) |c| {
                    const rv = @as(f64, ys_row[c]) - (@as(f64, hm_row[c]) + @as(f64, p0_row[c]));
                    r_dst[c] = rv * sw;
                }
            }

            // R_omega [cn, l] = R_w [cn, d] @ Omega [d, l]
            cblas_dgemm(.RowMajor, .NoTrans, .NoTrans, @intCast(cn), @intCast(l), @intCast(d), 1.0, r_w.ptr, @intCast(d), omega.ptr, @intCast(l), 0.0, r_omega.ptr, @intCast(l));
            // Y^T [l, f] (== Y_col [f, l] ColMajor) += R_omega^T [l, cn] @ X_w [cn, f]
            cblas_dgemm(.RowMajor, .Trans, .NoTrans, @intCast(l), @intCast(f), @intCast(cn), 1.0, r_omega.ptr, @intCast(l), x_w.ptr, @intCast(f), 1.0, y_col.ptr, @intCast(f));

            self.n_sketch_train_rows += cn;
            self.sketch_weight_sum_train += w_sum;
            self.sketch_trace_g_train += tr_add;
            off += cn;
        }
    }

    /// Pass 1 (training rows ONLY): exact FP64 accumulation directly from `(X [n_rows, f], R [n_rows, d])`.
    pub fn addSketchTrainBatchF64(
        self: *TwoPassSubspaceSolver,
        x_f64: []const f64, // [n_rows, f]
        r_f64: []const f64, // [n_rows, d]
        row_weights_opt: ?[]const f64, // [n_rows]
        n_rows: usize,
    ) !void {
        if (self.phase != .pass1_sketch) return error.InvalidSolverPhase;
        if (n_rows == 0) return;
        const f = self.f;
        const d = self.d;
        const l = self.sketch_width;
        std.debug.assert(x_f64.len >= n_rows * f and r_f64.len >= n_rows * d);
        const omega = self.omega orelse return error.InvalidSolverPhase;
        const y_col = self.y_col orelse return error.InvalidSolverPhase;

        const max_chunk = self.opts.max_batch_rows;
        const alloc_rows = @min(n_rows, max_chunk);
        const x_w = try self.allocator.alloc(f64, alloc_rows * f);
        defer self.allocator.free(x_w);
        const r_w = try self.allocator.alloc(f64, alloc_rows * d);
        defer self.allocator.free(r_w);
        const r_omega = try self.allocator.alloc(f64, alloc_rows * l);
        defer self.allocator.free(r_omega);

        var off: usize = 0;
        while (off < n_rows) {
            const cn = @min(max_chunk, n_rows - off);
            var w_sum: f64 = 0.0;
            var tr_add: f64 = 0.0;
            for (0..cn) |i| {
                const wi: f64 = if (row_weights_opt) |rw| rw[off + i] else 1.0;
                std.debug.assert(wi >= 0.0 and std.math.isFinite(wi));
                w_sum += wi;
                const sw = @sqrt(wi);

                const x_src = x_f64[(off + i) * f ..][0..f];
                const x_dst = x_w[i * f ..][0..f];
                for (0..f) |k| {
                    const xvw = x_src[k] * sw;
                    x_dst[k] = xvw;
                    tr_add += xvw * xvw;
                }

                const r_src = r_f64[(off + i) * d ..][0..d];
                const r_dst = r_w[i * d ..][0..d];
                for (0..d) |c| r_dst[c] = r_src[c] * sw;
            }

            cblas_dgemm(.RowMajor, .NoTrans, .NoTrans, @intCast(cn), @intCast(l), @intCast(d), 1.0, r_w.ptr, @intCast(d), omega.ptr, @intCast(l), 0.0, r_omega.ptr, @intCast(l));
            cblas_dgemm(.RowMajor, .Trans, .NoTrans, @intCast(l), @intCast(f), @intCast(cn), 1.0, r_omega.ptr, @intCast(l), x_w.ptr, @intCast(f), 1.0, y_col.ptr, @intCast(f));

            self.n_sketch_train_rows += cn;
            self.sketch_weight_sum_train += w_sum;
            self.sketch_trace_g_train += tr_add;
            off += cn;
        }
    }

    /// Finalizes Pass 1 by orthonormalizing `Y [f, l]` via thin QR + SVD of `R`, truncating
    /// numerically dependent columns, verifying `||U^T U - I||`, freeing Pass 1 sketch buffers,
    /// and allocating Pass 2 rank-bounded accumulators (`O(r^2 + r*d)`).
    pub fn finalizeBasis(self: *TwoPassSubspaceSolver) !SubspaceBasisDiagnostics {
        if (self.phase != .pass1_sketch) return error.InvalidSolverPhase;
        if (self.n_sketch_train_rows == 0) return error.InsufficientData;

        const f = self.f;
        const d = self.d;
        const l = self.sketch_width;
        const q = @min(f, l);
        const req_r = @min(self.opts.target_rank, @min(f, d));

        // Free Omega immediately before QR/SVD to minimize simultaneous peak bytes.
        if (self.omega) |om| {
            self.allocator.free(om);
            self.omega = null;
        }
        const y_col = self.y_col orelse return error.InvalidSolverPhase;
        defer {
            if (self.y_col) |yc| {
                self.allocator.free(yc);
                self.y_col = null;
            }
        }

        // Check for all-zero or non-finite sketch before LAPACK
        var max_y_abs: f64 = 0.0;
        for (y_col) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteSketch;
            const av = @abs(v);
            if (av > max_y_abs) max_y_abs = av;
        }

        var actual_rank: usize = 0;
        var sigma_max: f64 = 0.0;
        var sigma_min_kept: f64 = 0.0;
        var sigma_first_dropped: f64 = 0.0;
        var orth_max_abs_err: f64 = 0.0;
        var orth_frob_err: f64 = 0.0;
        var u_row_opt: ?[]f64 = null;
        errdefer if (u_row_opt) |u| self.allocator.free(u);

        if (max_y_abs > 1e-15 and q > 0) {
            const m_i: c_int = @intCast(f);
            const n_i: c_int = @intCast(l);
            const q_i: c_int = @intCast(q);

            const tau = try self.allocator.alloc(f64, q);
            var tau_alive = true;
            defer if (tau_alive) self.allocator.free(tau);

            // Workspace query for dgeqrf_ and dorgqr_
            var info: c_int = 0;
            var lwork_query: c_int = -1;
            var work_opt_qr: f64 = 0.0;
            dgeqrf_(&m_i, &n_i, y_col.ptr, &m_i, tau.ptr, @ptrCast(&work_opt_qr), &lwork_query, &info);
            if (info != 0) return error.QrFactorizationFailed;
            var work_opt_org: f64 = 0.0;
            dorgqr_(&m_i, &q_i, &q_i, y_col.ptr, &m_i, tau.ptr, @ptrCast(&work_opt_org), &lwork_query, &info);
            if (info != 0) return error.QrFactorizationFailed;

            const qr_lwork: usize = @max(
                @max(q, l),
                @as(usize, @intFromFloat(@ceil(@max(work_opt_qr, work_opt_org)))),
            );
            const qr_lwork_i: c_int = @intCast(qr_lwork);

            // Compute QR: Y = Q R, extract upper-triangular R [q, l] (ColMajor), then form Q [f, q] in-place.
            const r_mat = try self.allocator.alloc(f64, q * l);
            var r_mat_alive = true;
            defer if (r_mat_alive) self.allocator.free(r_mat);
            @memset(r_mat, 0.0);

            {
                const qr_work = try self.allocator.alloc(f64, qr_lwork);
                defer self.allocator.free(qr_work);

                dgeqrf_(&m_i, &n_i, y_col.ptr, &m_i, tau.ptr, qr_work.ptr, &qr_lwork_i, &info);
                if (info != 0) return error.QrFactorizationFailed;

                for (0..l) |col| {
                    const row_end = @min(col + 1, q);
                    for (0..row_end) |row| {
                        r_mat[col * q + row] = y_col[col * f + row];
                    }
                }

                dorgqr_(&m_i, &q_i, &q_i, y_col.ptr, &m_i, tau.ptr, qr_work.ptr, &qr_lwork_i, &info);
                if (info != 0) return error.QrFactorizationFailed;
            }

            // Free tau immediately after dorgqr_ before SVD and u_row allocation.
            self.allocator.free(tau);
            tau_alive = false;

            // SVD of tiny R [q, l] (q <= l): R = U_R * diag(S) * V_R^T
            const s_vals = try self.allocator.alloc(f64, q);
            var s_vals_alive = true;
            defer if (s_vals_alive) self.allocator.free(s_vals);
            const u_r = try self.allocator.alloc(f64, q * q);
            var u_r_alive = true;
            defer if (u_r_alive) self.allocator.free(u_r);

            {
                const jobu_s: u8 = 'S';
                const jobvt_n: u8 = 'N';
                var vt_dummy: [1]f64 = .{0.0};
                const one_i: c_int = 1;
                var work_opt_svd: f64 = 0.0;
                dgesvd_(&jobu_s, &jobvt_n, &q_i, &n_i, r_mat.ptr, &q_i, s_vals.ptr, u_r.ptr, &q_i, &vt_dummy, &one_i, @ptrCast(&work_opt_svd), &lwork_query, &info);
                if (info != 0) return error.SvdFactorizationFailed;

                const svd_lwork: usize = @max(5 * q, @as(usize, @intFromFloat(@ceil(work_opt_svd))));
                const svd_lwork_i: c_int = @intCast(svd_lwork);
                const svd_work = try self.allocator.alloc(f64, svd_lwork);
                defer self.allocator.free(svd_work);

                dgesvd_(&jobu_s, &jobvt_n, &q_i, &n_i, r_mat.ptr, &q_i, s_vals.ptr, u_r.ptr, &q_i, &vt_dummy, &one_i, svd_work.ptr, &svd_lwork_i, &info);
                if (info != 0) return error.SvdFactorizationFailed;
            }

            // Free r_mat BEFORE allocating u_row to keep peak live memory tight.
            self.allocator.free(r_mat);
            r_mat_alive = false;

            sigma_max = s_vals[0];
            if (std.math.isFinite(sigma_max) and sigma_max > 1e-15) {
                const thresh = self.opts.rank_rel_tol * sigma_max;
                var kept: usize = 0;
                while (kept < @min(req_r, q) and s_vals[kept] > thresh) : (kept += 1) {}
                actual_rank = kept;
                if (actual_rank > 0) {
                    sigma_min_kept = s_vals[actual_rank - 1];
                }
                if (actual_rank < q) {
                    sigma_first_dropped = s_vals[actual_rank];
                }
            }

            // Free s_vals immediately before allocating u_row / m_gram.
            self.allocator.free(s_vals);
            s_vals_alive = false;

            if (actual_rank > 0) {
                const u_row = try self.allocator.alloc(f64, f * actual_rank);
                errdefer self.allocator.free(u_row);
                // y_col[0..f*q] is Q ColMajor == Q^T RowMajor [q, f] (lda = f).
                // u_r[0..q*actual_rank] is U_R[:, 0..actual_rank] ColMajor == U_R_r^T RowMajor [actual_rank, q] (ldb = q).
                // U_row [f, actual_rank] = Q @ U_R_r = Trans(Q^T) @ Trans(U_R_r^T).
                cblas_dgemm(
                    .RowMajor,
                    .Trans,
                    .Trans,
                    @intCast(f),
                    @intCast(actual_rank),
                    @intCast(q),
                    1.0,
                    y_col.ptr,
                    @intCast(f),
                    u_r.ptr,
                    @intCast(q),
                    0.0,
                    u_row.ptr,
                    @intCast(actual_rank),
                );
                u_row_opt = u_row;
            }

            // Free u_r and y_col BEFORE orthogonality check & Pass 2 allocations.
            self.allocator.free(u_r);
            u_r_alive = false;
            self.allocator.free(y_col);
            self.y_col = null;

            // Verify ||U^T U - I_{r}||_max <= orth_tol
            if (u_row_opt) |u_row| {
                const r_i: c_int = @intCast(actual_rank);
                const m_gram = try self.allocator.alloc(f64, actual_rank * actual_rank);
                defer self.allocator.free(m_gram);
                @memset(m_gram, 0.0);
                cblas_dsyrk(.RowMajor, .Lower, .Trans, r_i, @intCast(f), 1.0, u_row.ptr, r_i, 0.0, m_gram.ptr, r_i);

                var frob_sq: f64 = 0.0;
                for (0..actual_rank) |i| {
                    const diag_err = @abs(m_gram[i * actual_rank + i] - 1.0);
                    if (diag_err > orth_max_abs_err) orth_max_abs_err = diag_err;
                    frob_sq += diag_err * diag_err;
                    for (0..i) |j| {
                        const off_err = @abs(m_gram[i * actual_rank + j]);
                        if (off_err > orth_max_abs_err) orth_max_abs_err = off_err;
                        frob_sq += 2.0 * off_err * off_err;
                    }
                }
                orth_frob_err = @sqrt(frob_sq);
                if (!std.math.isFinite(orth_max_abs_err) or orth_max_abs_err > self.opts.orth_tol) {
                    return error.BasisNotOrthonormal;
                }
            }
        } else {
            self.allocator.free(y_col);
            self.y_col = null;
        }

        // Allocate Pass 2 rank-bounded sufficient-statistics buffers (`O(r^2 + r*d)`)
        const e_va_col = try self.allocator.alloc(f64, d);
        errdefer self.allocator.free(e_va_col);
        @memset(e_va_col, 0.0);

        if (actual_rank > 0) {
            const g_z_tr = try self.allocator.alloc(f64, actual_rank * actual_rank);
            errdefer self.allocator.free(g_z_tr);
            const c_z_tr = try self.allocator.alloc(f64, actual_rank * d);
            errdefer self.allocator.free(c_z_tr);
            const g_z_va = try self.allocator.alloc(f64, actual_rank * actual_rank);
            errdefer self.allocator.free(g_z_va);
            const c_z_va = try self.allocator.alloc(f64, actual_rank * d);
            errdefer self.allocator.free(c_z_va);
            @memset(g_z_tr, 0.0);
            @memset(c_z_tr, 0.0);
            @memset(g_z_va, 0.0);
            @memset(c_z_va, 0.0);

            self.u_row = u_row_opt;
            self.g_z_tr = g_z_tr;
            self.c_z_tr = c_z_tr;
            self.g_z_va = g_z_va;
            self.c_z_va = c_z_va;
        }
        self.e_va_col = e_va_col;
        self.actual_rank = actual_rank;
        self.phase = .pass2_replay;

        const diag: SubspaceBasisDiagnostics = .{
            .requested_rank = req_r,
            .oversampling = self.opts.oversampling,
            .sketch_width = l,
            .actual_rank = actual_rank,
            .truncated_cols = @min(req_r, q) - actual_rank,
            .seed = self.opts.seed,
            .sigma_max = sigma_max,
            .sigma_min_kept = sigma_min_kept,
            .sigma_first_dropped = sigma_first_dropped,
            .condition_number = if (actual_rank > 0 and sigma_min_kept > 0.0) sigma_max / sigma_min_kept else std.math.inf(f64),
            .orth_max_abs_err = orth_max_abs_err,
            .orth_frob_err = orth_frob_err,
            .n_sketch_train_rows = self.n_sketch_train_rows,
            .sketch_weight_sum_train = self.sketch_weight_sum_train,
        };
        self.basis_diag = diag;
        return diag;
    }

    /// Pass 2: exact sequential replay on immutable train/val batches from FP32 activations.
    /// Forms `Z_w = X_w U` per bounded microbatch and accumulates `G_z [r, r]`, `C_z [r, d]`,
    /// `e_{v,c}`, and full `tr(G_tr)` without ever forming `[f, f]` `G`.
    pub fn addReplayBatch(
        self: *TwoPassSubspaceSolver,
        phi_f32: []const f32, // [n_rows, f]
        h_mid_f32: []const f32, // [n_rows, d]
        y_src_f32: []const f32, // [n_rows, d]
        w0_f32: []const f32, // [d, f]
        row_weights_opt: ?[]const f64, // [n_rows]
        n_rows: usize,
        is_val: bool,
    ) !void {
        if (self.phase != .pass2_replay) return error.InvalidSolverPhase;
        if (n_rows == 0) return;
        const f = self.f;
        const d = self.d;
        const r = self.actual_rank;
        const e_va_col = self.e_va_col orelse return error.InvalidSolverPhase;

        const max_chunk = self.opts.max_batch_rows;
        const alloc_rows = @min(n_rows, max_chunk);
        const pred_0 = try self.allocator.alloc(f32, alloc_rows * d);
        defer self.allocator.free(pred_0);
        const x_w = try self.allocator.alloc(f64, alloc_rows * f);
        defer self.allocator.free(x_w);
        const r_w = try self.allocator.alloc(f64, alloc_rows * d);
        defer self.allocator.free(r_w);
        const z_w = if (r > 0) try self.allocator.alloc(f64, alloc_rows * r) else null;
        defer if (z_w) |b| self.allocator.free(b);

        var off: usize = 0;
        while (off < n_rows) {
            const cn = @min(max_chunk, n_rows - off);
            const phi_c = phi_f32[off * f ..][0 .. cn * f];
            const hm_c = h_mid_f32[off * d ..][0 .. cn * d];
            const ys_c = y_src_f32[off * d ..][0 .. cn * d];

            cblas_sgemm(.RowMajor, .NoTrans, .Trans, @intCast(cn), @intCast(d), @intCast(f), 1.0, phi_c.ptr, @intCast(f), w0_f32.ptr, @intCast(f), 0.0, pred_0.ptr, @intCast(d));

            var w_sum: f64 = 0.0;
            var tr_add: f64 = 0.0;
            for (0..cn) |i| {
                const wi: f64 = if (row_weights_opt) |rw| rw[off + i] else 1.0;
                std.debug.assert(wi >= 0.0 and std.math.isFinite(wi));
                w_sum += wi;
                const sw = @sqrt(wi);

                const x_src = phi_c[i * f ..][0..f];
                const x_dst = x_w[i * f ..][0..f];
                for (0..f) |k| {
                    const xvw = @as(f64, x_src[k]) * sw;
                    x_dst[k] = xvw;
                    if (!is_val) tr_add += xvw * xvw;
                }

                const hm_row = hm_c[i * d ..][0..d];
                const ys_row = ys_c[i * d ..][0..d];
                const p0_row = pred_0[i * d ..][0..d];
                const r_dst = r_w[i * d ..][0..d];
                for (0..d) |c| {
                    const yv: f64 = ys_row[c];
                    const rv = yv - (@as(f64, hm_row[c]) + @as(f64, p0_row[c]));
                    const rvw = rv * sw;
                    r_dst[c] = rvw;
                    if (is_val) {
                        e_va_col[c] += rvw * rvw;
                        self.y_va_energy += wi * yv * yv;
                    }
                }
            }

            if (r > 0) {
                const u_row = self.u_row.?;
                const g_dst = if (is_val) self.g_z_va.? else self.g_z_tr.?;
                const c_dst = if (is_val) self.c_z_va.? else self.c_z_tr.?;
                const z_buf = z_w.?;

                // Z_w [cn, r] = X_w [cn, f] @ U [f, r]
                cblas_dgemm(.RowMajor, .NoTrans, .NoTrans, @intCast(cn), @intCast(r), @intCast(f), 1.0, x_w.ptr, @intCast(f), u_row.ptr, @intCast(r), 0.0, z_buf.ptr, @intCast(r));
                // G_z += Z_w^T Z_w (lower triangle)
                cblas_dsyrk(.RowMajor, .Lower, .Trans, @intCast(r), @intCast(cn), 1.0, z_buf.ptr, @intCast(r), 1.0, g_dst.ptr, @intCast(r));
                // C_z += Z_w^T R_w
                cblas_dgemm(.RowMajor, .Trans, .NoTrans, @intCast(r), @intCast(d), @intCast(cn), 1.0, z_buf.ptr, @intCast(r), r_w.ptr, @intCast(d), 1.0, c_dst.ptr, @intCast(d));
            }

            if (is_val) {
                self.n_val_rows += cn;
                self.weight_sum_val += w_sum;
            } else {
                self.n_train_rows += cn;
                self.weight_sum_train += w_sum;
                self.replay_trace_g_train += tr_add;
            }
            off += cn;
        }
    }

    /// Pass 2: exact FP64 sequential replay directly from `(X [n_rows, f], R [n_rows, d])`.
    pub fn addReplayBatchF64(
        self: *TwoPassSubspaceSolver,
        x_f64: []const f64, // [n_rows, f]
        r_f64: []const f64, // [n_rows, d]
        row_weights_opt: ?[]const f64, // [n_rows]
        n_rows: usize,
        is_val: bool,
    ) !void {
        if (self.phase != .pass2_replay) return error.InvalidSolverPhase;
        if (n_rows == 0) return;
        const f = self.f;
        const d = self.d;
        const r = self.actual_rank;
        std.debug.assert(x_f64.len >= n_rows * f and r_f64.len >= n_rows * d);
        const e_va_col = self.e_va_col orelse return error.InvalidSolverPhase;

        const max_chunk = self.opts.max_batch_rows;
        const alloc_rows = @min(n_rows, max_chunk);
        const x_w = try self.allocator.alloc(f64, alloc_rows * f);
        defer self.allocator.free(x_w);
        const r_w = try self.allocator.alloc(f64, alloc_rows * d);
        defer self.allocator.free(r_w);
        const z_w = if (r > 0) try self.allocator.alloc(f64, alloc_rows * r) else null;
        defer if (z_w) |b| self.allocator.free(b);

        var off: usize = 0;
        while (off < n_rows) {
            const cn = @min(max_chunk, n_rows - off);
            var w_sum: f64 = 0.0;
            var tr_add: f64 = 0.0;
            for (0..cn) |i| {
                const wi: f64 = if (row_weights_opt) |rw| rw[off + i] else 1.0;
                std.debug.assert(wi >= 0.0 and std.math.isFinite(wi));
                w_sum += wi;
                const sw = @sqrt(wi);

                const x_src = x_f64[(off + i) * f ..][0..f];
                const x_dst = x_w[i * f ..][0..f];
                for (0..f) |k| {
                    const xvw = x_src[k] * sw;
                    x_dst[k] = xvw;
                    if (!is_val) tr_add += xvw * xvw;
                }

                const r_src = r_f64[(off + i) * d ..][0..d];
                const r_dst = r_w[i * d ..][0..d];
                for (0..d) |c| {
                    const rvw = r_src[c] * sw;
                    r_dst[c] = rvw;
                    if (is_val) {
                        e_va_col[c] += rvw * rvw;
                        self.y_va_energy += rvw * rvw;
                    }
                }
            }

            if (r > 0) {
                const u_row = self.u_row.?;
                const g_dst = if (is_val) self.g_z_va.? else self.g_z_tr.?;
                const c_dst = if (is_val) self.c_z_va.? else self.c_z_tr.?;
                const z_buf = z_w.?;

                cblas_dgemm(.RowMajor, .NoTrans, .NoTrans, @intCast(cn), @intCast(r), @intCast(f), 1.0, x_w.ptr, @intCast(f), u_row.ptr, @intCast(r), 0.0, z_buf.ptr, @intCast(r));
                cblas_dsyrk(.RowMajor, .Lower, .Trans, @intCast(r), @intCast(cn), 1.0, z_buf.ptr, @intCast(r), 1.0, g_dst.ptr, @intCast(r));
                cblas_dgemm(.RowMajor, .Trans, .NoTrans, @intCast(r), @intCast(d), @intCast(cn), 1.0, z_buf.ptr, @intCast(r), r_w.ptr, @intCast(d), 1.0, c_dst.ptr, @intCast(d));
            }

            if (is_val) {
                self.n_val_rows += cn;
                self.weight_sum_val += w_sum;
            } else {
                self.n_train_rows += cn;
                self.weight_sum_train += w_sum;
                self.replay_trace_g_train += tr_add;
            }
            off += cn;
        }
    }

    const ProjectedSolveResult = struct {
        best_a_col: ?[]f64, // [d, r] row-major (A^T), null when kept_prior
        report: SubspaceSolveReport,
    };

    fn solveProjectedCore(
        self: *TwoPassSubspaceSolver,
        lambda_rel_grid: []const f64,
        solve_opts: SubspaceSolveOptions,
    ) !ProjectedSolveResult {
        const t0 = nowNs();
        if (self.phase != .pass2_replay) return error.InvalidSolverPhase;
        if (self.n_train_rows == 0 or self.n_val_rows == 0) return error.InsufficientData;

        const f = self.f;
        const d = self.d;
        const r = self.actual_rank;
        const e_va_col = self.e_va_col orelse return error.InvalidSolverPhase;
        const basis = self.basis_diag orelse return error.InvalidSolverPhase;

        var va_num_prior: f64 = 0.0;
        for (e_va_col) |ec| va_num_prior += ec;
        const comm_val_before = va_num_prior / (self.y_va_energy + 1e-12);

        if (r == 0 or lambda_rel_grid.len == 0) {
            return .{
                .best_a_col = null,
                .report = .{
                    .comm_val_before = comm_val_before,
                    .comm_val_after = comm_val_before,
                    .val_mse_before = va_num_prior,
                    .val_mse_after = va_num_prior,
                    .chosen_lambda_rel = 0.0,
                    .kept_prior = true,
                    .prior_fallback_channels = d,
                    .total_channels = d,
                    .trace_g_train_full = self.replay_trace_g_train,
                    .trace_g_z_train = 0.0,
                    .lambda_norm = self.opts.lambda_norm,
                    .delta_w_rel_frobenius = 0.0,
                    .n_train_rows = self.n_train_rows,
                    .n_val_rows = self.n_val_rows,
                    .basis = basis,
                    .cholesky_jitter_events = 0,
                    .cholesky_failed_lambdas = 0,
                    .chosen_jitter_abs = 0.0,
                    .used_cholesky_jitter = false,
                    .memory_plan = self.memory_plan,
                    .solve_wall_ms = elapsedMs(t0),
                },
            };
        }

        const g_z_tr = self.g_z_tr.?;
        const g_z_va = self.g_z_va.?;
        const c_z_tr = self.c_z_tr.?;
        const c_z_va = self.c_z_va.?;

        StreamingPrimalAccumulator.symmetrizeFromLower(g_z_tr, r);
        StreamingPrimalAccumulator.symmetrizeFromLower(g_z_va, r);

        var trace_g_z: f64 = 0.0;
        var max_diag_g_z: f64 = 0.0;
        for (0..r) |i| {
            const dg = g_z_tr[i * r + i];
            trace_g_z += dg;
            if (dg > max_diag_g_z) max_diag_g_z = dg;
        }
        const avg_diag: f64 = switch (self.opts.lambda_norm) {
            .full_trace_avg => self.replay_trace_g_train / @as(f64, @floatFromInt(@max(f, 1))),
            .projected_trace_avg => trace_g_z / @as(f64, @floatFromInt(@max(r, 1))),
        };

        const best_a_col = try self.allocator.alloc(f64, d * r);
        errdefer self.allocator.free(best_a_col);
        @memset(best_a_col, 0.0);

        var kept_prior = true;
        var prior_fb_ch: usize = d;
        var final_va_num: f64 = va_num_prior;
        var chosen_lam_rel: f64 = 0.0;
        var cholesky_jitter_events: usize = 0;
        var cholesky_failed_lambdas: usize = 0;
        var chosen_jitter_abs: f64 = 0.0;

        // Scoped block so ALL solve temporaries are freed BEFORE returning to tiled assembly!
        {
            const g_work = try self.allocator.alloc(f64, r * r);
            defer self.allocator.free(g_work);
            const b_col = try self.allocator.alloc(f64, d * r);
            defer self.allocator.free(b_col);
            const m_col = try self.allocator.alloc(f64, d * r);
            defer self.allocator.free(m_col);
            const c_va_col = try self.allocator.alloc(f64, d * r);
            defer self.allocator.free(c_va_col);
            const c_tr_col = try self.allocator.alloc(f64, d * r);
            defer self.allocator.free(c_tr_col);

            for (0..r) |k| {
                for (0..d) |c| {
                    c_va_col[c * r + k] = c_z_va[k * d + c];
                    c_tr_col[c * r + k] = c_z_tr[k * d + c];
                }
            }

            const best_cand_err = try self.allocator.alloc(f64, d);
            defer self.allocator.free(best_cand_err);
            @memset(best_cand_err, std.math.inf(f64));
            const best_col_lam = try self.allocator.alloc(f64, d);
            defer self.allocator.free(best_col_lam);
            @memset(best_col_lam, 0.0);
            const best_col_jitter = try self.allocator.alloc(f64, d);
            defer self.allocator.free(best_col_jitter);
            @memset(best_col_jitter, 0.0);

            var best_uniform_err = std.math.inf(f64);
            var best_uniform_lam: f64 = 0.0;
            var best_uniform_jitter: f64 = 0.0;

            const r_i: c_int = @intCast(r);
            const d_i: c_int = @intCast(d);
            const uplo_l: u8 = 'L';
            const jitter_rel_ladder = [_]f64{ 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2 };
            const jitter_scale = @max(avg_diag, @max(max_diag_g_z, 1.0));

            for (lambda_rel_grid) |lrel| {
                const labs = @max(lrel * avg_diag, solve_opts.min_lambda_abs);
                @memcpy(g_work, g_z_tr);
                for (0..r) |i| g_work[i * r + i] += labs;

                var info: c_int = 0;
                var lam_jitter: f64 = 0.0;
                dpotrf_(&uplo_l, &r_i, g_work.ptr, &r_i, &info);
                if (info != 0) {
                    for (jitter_rel_ladder) |jr| {
                        cholesky_jitter_events += 1;
                        const j_abs = jr * jitter_scale;
                        @memcpy(g_work, g_z_tr);
                        for (0..r) |i| g_work[i * r + i] += labs + j_abs;
                        dpotrf_(&uplo_l, &r_i, g_work.ptr, &r_i, &info);
                        if (info == 0) {
                            lam_jitter = j_abs;
                            break;
                        }
                    }
                    if (info != 0) {
                        cholesky_failed_lambdas += 1;
                        continue;
                    }
                }

                @memcpy(b_col, c_tr_col);
                dpotrs_(&uplo_l, &r_i, &d_i, g_work.ptr, &r_i, b_col.ptr, &r_i, &info);
                if (info != 0) {
                    cholesky_failed_lambdas += 1;
                    continue;
                }

                // M_col [d, r] = A^T [d, r] @ G_z_va [r, r]
                cblas_dgemm(.RowMajor, .NoTrans, .NoTrans, d_i, r_i, r_i, 1.0, b_col.ptr, r_i, g_z_va.ptr, r_i, 0.0, m_col.ptr, r_i);

                if (solve_opts.per_channel_lambda) {
                    for (0..d) |c| {
                        const a_c = b_col[c * r ..][0..r];
                        const m_c = m_col[c * r ..][0..r];
                        const cv_c = c_va_col[c * r ..][0..r];
                        var lin_term: f64 = 0.0;
                        var quad_term: f64 = 0.0;
                        var finite = true;
                        for (0..r) |k| {
                            const ak = a_c[k];
                            if (!std.math.isFinite(ak)) {
                                finite = false;
                                break;
                            }
                            lin_term += ak * cv_c[k];
                            quad_term += ak * m_c[k];
                        }
                        if (!finite or !std.math.isFinite(lin_term) or !std.math.isFinite(quad_term)) continue;
                        const raw_err = e_va_col[c] - 2.0 * lin_term + quad_term;
                        if (!std.math.isFinite(raw_err) or raw_err < -1e-6 * @max(1.0, e_va_col[c])) continue;
                        const col_err = @max(0.0, raw_err);
                        if (col_err < best_cand_err[c]) {
                            best_cand_err[c] = col_err;
                            best_col_lam[c] = lrel;
                            best_col_jitter[c] = lam_jitter;
                            @memcpy(best_a_col[c * r ..][0..r], a_c);
                        }
                    }
                } else {
                    var va_num: f64 = 0.0;
                    var finite = true;
                    for (0..d) |c| {
                        const a_c = b_col[c * r ..][0..r];
                        const m_c = m_col[c * r ..][0..r];
                        const cv_c = c_va_col[c * r ..][0..r];
                        var lin_term: f64 = 0.0;
                        var quad_term: f64 = 0.0;
                        for (0..r) |k| {
                            const ak = a_c[k];
                            if (!std.math.isFinite(ak)) {
                                finite = false;
                                break;
                            }
                            lin_term += ak * cv_c[k];
                            quad_term += ak * m_c[k];
                        }
                        if (!finite or !std.math.isFinite(lin_term) or !std.math.isFinite(quad_term)) {
                            finite = false;
                            break;
                        }
                        const raw_err = e_va_col[c] - 2.0 * lin_term + quad_term;
                        if (!std.math.isFinite(raw_err) or raw_err < -1e-6 * @max(1.0, e_va_col[c])) {
                            finite = false;
                            break;
                        }
                        va_num += @max(0.0, raw_err);
                    }
                    if (finite and std.math.isFinite(va_num) and va_num < best_uniform_err) {
                        best_uniform_err = va_num;
                        best_uniform_lam = lrel;
                        best_uniform_jitter = lam_jitter;
                        @memcpy(best_a_col, b_col);
                    }
                }
            }

            // Gate selected candidate against no-edit prior (a_c = 0) with numerical tolerance
            if (solve_opts.per_channel_lambda) {
                final_va_num = 0.0;
                var lam_sum: f64 = 0.0;
                var edited_cnt: usize = 0;
                for (0..d) |c| {
                    const prior_e = e_va_col[c];
                    const cand_e = best_cand_err[c];
                    const min_delta = solve_opts.abs_improvement_tol * prior_e + 1e-30;
                    if (std.math.isFinite(cand_e) and
                        cand_e < prior_e * solve_opts.prior_improvement_factor and
                        (prior_e - cand_e) > min_delta)
                    {
                        final_va_num += cand_e;
                        lam_sum += best_col_lam[c];
                        if (best_col_jitter[c] > chosen_jitter_abs) chosen_jitter_abs = best_col_jitter[c];
                        edited_cnt += 1;
                        kept_prior = false;
                    } else {
                        final_va_num += prior_e;
                        @memset(best_a_col[c * r ..][0..r], 0.0);
                    }
                }
                prior_fb_ch = d - edited_cnt;
                chosen_lam_rel = if (edited_cnt > 0) lam_sum / @as(f64, @floatFromInt(edited_cnt)) else 0.0;
            } else {
                const min_delta = solve_opts.abs_improvement_tol * va_num_prior + 1e-30;
                if (std.math.isFinite(best_uniform_err) and
                    best_uniform_err < va_num_prior * solve_opts.prior_improvement_factor and
                    (va_num_prior - best_uniform_err) > min_delta)
                {
                    final_va_num = best_uniform_err;
                    chosen_lam_rel = best_uniform_lam;
                    chosen_jitter_abs = best_uniform_jitter;
                    prior_fb_ch = 0;
                    kept_prior = false;
                } else {
                    @memset(best_a_col, 0.0);
                }
            }
        }

        const comm_val_after = final_va_num / (self.y_va_energy + 1e-12);
        if (kept_prior) {
            self.allocator.free(best_a_col);
            return .{
                .best_a_col = null,
                .report = .{
                    .comm_val_before = comm_val_before,
                    .comm_val_after = comm_val_before,
                    .val_mse_before = va_num_prior,
                    .val_mse_after = va_num_prior,
                    .chosen_lambda_rel = 0.0,
                    .kept_prior = true,
                    .prior_fallback_channels = d,
                    .total_channels = d,
                    .trace_g_train_full = self.replay_trace_g_train,
                    .trace_g_z_train = trace_g_z,
                    .lambda_norm = self.opts.lambda_norm,
                    .delta_w_rel_frobenius = 0.0,
                    .n_train_rows = self.n_train_rows,
                    .n_val_rows = self.n_val_rows,
                    .basis = basis,
                    .cholesky_jitter_events = cholesky_jitter_events,
                    .cholesky_failed_lambdas = cholesky_failed_lambdas,
                    .chosen_jitter_abs = 0.0,
                    .used_cholesky_jitter = cholesky_jitter_events > 0,
                    .memory_plan = self.memory_plan,
                    .solve_wall_ms = elapsedMs(t0),
                },
            };
        }

        return .{
            .best_a_col = best_a_col,
            .report = .{
                .comm_val_before = comm_val_before,
                .comm_val_after = comm_val_after,
                .val_mse_before = va_num_prior,
                .val_mse_after = final_va_num,
                .chosen_lambda_rel = chosen_lam_rel,
                .kept_prior = false,
                .prior_fallback_channels = prior_fb_ch,
                .total_channels = d,
                .trace_g_train_full = self.replay_trace_g_train,
                .trace_g_z_train = trace_g_z,
                .lambda_norm = self.opts.lambda_norm,
                .delta_w_rel_frobenius = 0.0,
                .n_train_rows = self.n_train_rows,
                .n_val_rows = self.n_val_rows,
                .basis = basis,
                .cholesky_jitter_events = cholesky_jitter_events,
                .cholesky_failed_lambdas = cholesky_failed_lambdas,
                .chosen_jitter_abs = chosen_jitter_abs,
                .used_cholesky_jitter = cholesky_jitter_events > 0,
                .memory_plan = self.memory_plan,
                .solve_wall_ms = elapsedMs(t0),
            },
        };
    }

    /// Solves in rank-`r` subspace and assembles `W^* = W_0 + (U A)^T` (`[d, f]` FP32)
    /// in bounded output tiles of width `opts.output_tile_cols` (never allocating full `[d, f]` FP64).
    pub fn solveTiledF32(
        self: *TwoPassSubspaceSolver,
        w0_f32: []const f32, // [d, f]
        lambda_rel_grid: []const f64,
        solve_opts: SubspaceSolveOptions,
        w_out_f32: []f32, // [d, f]
    ) !SubspaceSolveReport {
        const t0 = nowNs();
        const f = self.f;
        const d = self.d;
        std.debug.assert(w0_f32.len == d * f and w_out_f32.len == d * f);

        var solved = try self.solveProjectedCore(lambda_rel_grid, solve_opts);
        if (solved.best_a_col == null) {
            @memcpy(w_out_f32, w0_f32);
            solved.report.solve_wall_ms = elapsedMs(t0);
            return solved.report;
        }
        const best_a_col = solved.best_a_col.?;
        defer self.allocator.free(best_a_col);

        const r = self.actual_rank;
        const u_row = self.u_row.?;
        const tile_d = @min(@max(self.opts.output_tile_cols, 1), d);
        const dw_tile = try self.allocator.alloc(f64, tile_d * f);
        defer self.allocator.free(dw_tile);

        var dw_sq: f64 = 0.0;
        var w0_sq: f64 = 0.0;
        var c0: usize = 0;
        while (c0 < d) {
            const tc = @min(tile_d, d - c0);
            // dw_tile [tc, f] = best_a_col[c0..c0+tc, :] [tc, r] @ U^T [r, f]
            cblas_dgemm(
                .RowMajor,
                .NoTrans,
                .Trans,
                @intCast(tc),
                @intCast(f),
                @intCast(r),
                1.0,
                best_a_col.ptr + c0 * r,
                @intCast(r),
                u_row.ptr,
                @intCast(r),
                0.0,
                dw_tile.ptr,
                @intCast(f),
            );
            const base = c0 * f;
            for (0..tc * f) |idx| {
                const w0v: f64 = w0_f32[base + idx];
                const dwv: f64 = dw_tile[idx];
                if (!std.math.isFinite(dwv)) return error.NonFiniteSolution;
                const w_new_v = w0v + dwv;
                if (!std.math.isFinite(w_new_v)) return error.NonFiniteSolution;
                w_out_f32[base + idx] = @floatCast(w_new_v);
                dw_sq += dwv * dwv;
                w0_sq += w0v * w0v;
            }
            c0 += tc;
        }

        solved.report.delta_w_rel_frobenius = @sqrt(dw_sq / @max(w0_sq, 1e-12));
        solved.report.solve_wall_ms = elapsedMs(t0);
        return solved.report;
    }

    /// Exact FP64 solve & bounded output-tile assembly into `[d, f]` FP64.
    /// If `w0_f64_opt` is null, writes `DeltaW^T = A^T U^T`; otherwise writes `W_0 + A^T U^T`.
    pub fn solveTiledF64(
        self: *TwoPassSubspaceSolver,
        w0_f64_opt: ?[]const f64, // optional [d, f]
        lambda_rel_grid: []const f64,
        solve_opts: SubspaceSolveOptions,
        w_out_f64: []f64, // [d, f]
    ) !SubspaceSolveReport {
        const t0 = nowNs();
        const f = self.f;
        const d = self.d;
        std.debug.assert(w_out_f64.len == d * f);
        if (w0_f64_opt) |w0| std.debug.assert(w0.len == d * f);

        var solved = try self.solveProjectedCore(lambda_rel_grid, solve_opts);
        if (solved.best_a_col == null) {
            if (w0_f64_opt) |w0| {
                @memcpy(w_out_f64, w0);
            } else {
                @memset(w_out_f64, 0.0);
            }
            solved.report.solve_wall_ms = elapsedMs(t0);
            return solved.report;
        }
        const best_a_col = solved.best_a_col.?;
        defer self.allocator.free(best_a_col);

        const r = self.actual_rank;
        const u_row = self.u_row.?;
        const tile_d = @min(@max(self.opts.output_tile_cols, 1), d);
        const dw_tile = try self.allocator.alloc(f64, tile_d * f);
        defer self.allocator.free(dw_tile);

        var dw_sq: f64 = 0.0;
        var w0_sq: f64 = 0.0;
        var c0: usize = 0;
        while (c0 < d) {
            const tc = @min(tile_d, d - c0);
            cblas_dgemm(
                .RowMajor,
                .NoTrans,
                .Trans,
                @intCast(tc),
                @intCast(f),
                @intCast(r),
                1.0,
                best_a_col.ptr + c0 * r,
                @intCast(r),
                u_row.ptr,
                @intCast(r),
                0.0,
                dw_tile.ptr,
                @intCast(f),
            );
            const base = c0 * f;
            for (0..tc * f) |idx| {
                const w0v: f64 = if (w0_f64_opt) |w0| w0[base + idx] else 0.0;
                const dwv: f64 = dw_tile[idx];
                if (!std.math.isFinite(dwv)) return error.NonFiniteSolution;
                const w_new_v = w0v + dwv;
                if (!std.math.isFinite(w_new_v)) return error.NonFiniteSolution;
                w_out_f64[base + idx] = w_new_v;
                dw_sq += dwv * dwv;
                w0_sq += w0v * w0v;
            }
            c0 += tc;
        }

        solved.report.delta_w_rel_frobenius = if (w0_f64_opt != null)
            @sqrt(dw_sq / @max(w0_sq, 1e-12))
        else
            @sqrt(dw_sq);
        solved.report.solve_wall_ms = elapsedMs(t0);
        return solved.report;
    }
};

// ============================================================================
// Graph-Aware Memory-Bounded Streaming Macro-Block Compiler (§4.5)
// ============================================================================

pub const StreamingCompileOptions = struct {
    mode: block_compile.CompileMode = .absorb_prev_wdown,
    backend: SolverBackend = .primal_exact,
    subspace_rank: usize = 1024,
    subspace_oversampling: usize = 16,
    output_tile_cols: usize = 256,
    lambda_norm: LambdaNormalization = .full_trace_avg,
    per_channel_lambda: bool = true,
    domain_balanced_weights: bool = false,
    memory_budget_bytes: u64 = 90 * 1024 * 1024 * 1024, // 90 GiB conservative UMA cap on 128 GiB Mac
    export_buffer_bytes: u64 = 0,
    auto_fit_budget: bool = false,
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
    // Subspace / solver diagnostics (populated for subspace_supervised; defaults for primal)
    requested_rank: usize = 0,
    actual_rank: usize = 0,
    oversampling: usize = 0,
    basis_seed: u64 = 0,
    basis_orth_err: f64 = 0.0,
    basis_cond: f64 = 0.0,
    cholesky_jitter_events: usize = 0,
    chosen_jitter_abs: f64 = 0.0,
    lambda_norm: LambdaNormalization = .full_trace_avg,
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
    var micro_batch_cal: usize = if (cal_seq_len >= 2048) 1 else if (d >= 4096) @min(n_cal_w, 2) else @min(n_cal_w, 8);
    var micro_batch_val: usize = if (val_seq_len >= 2048) 1 else if (d >= 4096) @min(n_val_w, 2) else @min(n_val_w, 8);

    // Count edited layers without heap allocation so MemoryPlan includes retained overrides.
    var planned_edited_layers: usize = 0;
    {
        var seen_rem = false;
        var just_rem = false;
        var li: usize = 0;
        while (li < n_layers) : (li += 1) {
            if (remove_mask[li]) continue;
            var next_k = li + 1;
            while (next_k < n_layers and remove_mask[next_k]) : (next_k += 1) {}
            const span_rem = (next_k > li + 1);
            const do_abs = span_rem and (opts.mode != .raw_deletion);
            const do_hl = !do_abs and seen_rem and switch (opts.mode) {
                .raw_deletion, .absorb_prev_wdown => false,
                .absorb_and_heal_next => just_rem,
                .absorb_and_heal_cascade => true,
            };
            if (do_abs or do_hl) planned_edited_layers += 1;
            if (span_rem) {
                seen_rem = true;
                just_rem = true;
            } else {
                just_rem = false;
            }
        }
    }

    // 1. Run honest native memory planner BEFORE allocating a single byte!
    const fitted = try MemoryPlan.fitToBudget(.{
        .n_total_forward_tokens = n_cal_fwd + n_val_fwd,
        .micro_batch_tokens = @max(micro_batch_cal * cal_seq_len, micro_batch_val * val_seq_len),
        .d_model = d,
        .d_ff = ff,
        .backend = opts.backend,
        .subspace_rank = opts.subspace_rank,
        .subspace_oversampling = opts.subspace_oversampling,
        .output_tile_cols = opts.output_tile_cols,
        .n_edited_layers = planned_edited_layers,
        .export_buffer_bytes = opts.export_buffer_bytes,
        .budget_bytes = opts.memory_budget_bytes,
        .allow_auto_reduce = opts.auto_fit_budget,
        .min_micro_batch_tokens = @max(cal_seq_len, val_seq_len),
    });
    const plan = fitted.plan;
    try plan.check();
    if (fitted.reduced) {
        micro_batch_cal = @max(@as(usize, 1), @min(micro_batch_cal, fitted.micro_batch_tokens / @max(cal_seq_len, 1)));
        micro_batch_val = @max(@as(usize, 1), @min(micro_batch_val, fitted.micro_batch_tokens / @max(val_seq_len, 1)));
    }
    const eff_subspace_rank = fitted.subspace_rank;
    const eff_output_tile_cols = fitted.output_tile_cols;
    std.debug.print("  [P5-G0 MemoryPlan] backend={s} est_total={d:.2} GiB / budget={d:.2} GiB (hidden={d:.2} GiB, weights={d:.2} GiB, sketch={d:.2} GiB, gram={d:.2} GiB, rhs={d:.2} GiB, tile={d:.2} GiB, rank={d})\n", .{
        @tagName(opts.backend),
        @as(f64, @floatFromInt(plan.total_estimated_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(plan.budget_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(plan.hidden_states_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(plan.frozen_weights_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(plan.sketch_and_basis_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(plan.solver_gram_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(plan.solver_rhs_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(plan.tile_assembly_bytes)) / (1024.0 * 1024.0 * 1024.0),
        plan.effective_rank,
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

            // Step B & C: Backend-specific streaming accumulation and analytical solve.
            try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, p_layer, "mlp.down_proj.weight"), w0_buf);

            const w_new = try allocator.alloc(f32, d * ff);
            errdefer allocator.free(w_new);

            var edit_comm_before: f64 = 0.0;
            var edit_comm_after: f64 = 0.0;
            var edit_lam_rel: f64 = 0.0;
            var edit_kept_prior: bool = true;
            var edit_prior_fb_ch: usize = d;
            var edit_total_ch: usize = d;
            var edit_dw_rel_frob: f64 = 0.0;
            var edit_n_tr: usize = 0;
            var edit_n_va: usize = 0;
            var edit_req_rank: usize = 0;
            var edit_act_rank: usize = 0;
            var edit_oversamp: usize = 0;
            var edit_basis_seed: u64 = 0;
            var edit_orth_err: f64 = 0.0;
            var edit_basis_cond: f64 = 0.0;
            var edit_jitter_events: usize = 0;
            var edit_jitter_abs: f64 = 0.0;
            var edit_lam_norm: LambdaNormalization = opts.lambda_norm;

            switch (opts.backend) {
                .subspace_supervised => {
                    // True two-pass rank-bounded supervised range-sketch backend:
                    // NEVER instantiates StreamingPrimalAccumulator(ff, d) or any [ff, ff] matrix!
                    var max_fit_rc: usize = 1;
                    for (cal_windows) |w| max_fit_rc = @max(max_fit_rc, w.fit_row_count);
                    for (val_windows) |w| max_fit_rc = @max(max_fit_rc, w.fit_row_count);

                    var sub_solver = try TwoPassSubspaceSolver.init(allocator, ff, d, .{
                        .target_rank = eff_subspace_rank,
                        .oversampling = opts.subspace_oversampling,
                        .seed = opts.seed +% p_layer,
                        .output_tile_cols = eff_output_tile_cols,
                        .lambda_norm = opts.lambda_norm,
                        .max_batch_rows = max_fit_rc,
                        .include_f32_pred0_in_plan = true,
                        .memory_budget_bytes = opts.memory_budget_bytes,
                    });
                    defer sub_solver.deinit();

                    // Pass 1 (training rows ONLY — zero validation-target leakage into U!)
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
                                try sub_solver.addSketchTrainBatch(
                                    out_mb.ffn_hidden.?[base_mb_ff .. base_mb_ff + rc * ff],
                                    out_mb.h_mid.?[base_mb_d .. base_mb_d + rc * d],
                                    h_ref_cal[base_ref_d .. base_ref_d + rc * d],
                                    w0_buf,
                                    rw_opt,
                                    rc,
                                );
                            }
                            w_off = w_end;
                        }
                    }

                    // Orthonormalize U [ff, r_eff], verify ||U^T U - I||, free Pass 1 sketch buffers.
                    _ = try sub_solver.finalizeBasis();

                    // Pass 2 (exact sequential replay on immutable train and validation windows)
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
                                try sub_solver.addReplayBatch(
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
                                try sub_solver.addReplayBatch(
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

                    const sub_rep = try sub_solver.solveTiledF32(
                        w0_buf,
                        &lam_grid,
                        .{
                            .per_channel_lambda = opts.per_channel_lambda,
                            .min_lambda_abs = 1e-6,
                        },
                        w_new,
                    );
                    edit_comm_before = sub_rep.comm_val_before;
                    edit_comm_after = sub_rep.comm_val_after;
                    edit_lam_rel = sub_rep.chosen_lambda_rel;
                    edit_kept_prior = sub_rep.kept_prior;
                    edit_prior_fb_ch = sub_rep.prior_fallback_channels;
                    edit_total_ch = sub_rep.total_channels;
                    edit_dw_rel_frob = sub_rep.delta_w_rel_frobenius;
                    edit_n_tr = sub_rep.n_train_rows;
                    edit_n_va = sub_rep.n_val_rows;
                    edit_req_rank = sub_rep.basis.requested_rank;
                    edit_act_rank = sub_rep.basis.actual_rank;
                    edit_oversamp = sub_rep.basis.oversampling;
                    edit_basis_seed = sub_rep.basis.seed;
                    edit_orth_err = sub_rep.basis.orth_max_abs_err;
                    edit_basis_cond = sub_rep.basis.condition_number;
                    edit_jitter_events = sub_rep.cholesky_jitter_events;
                    edit_jitter_abs = sub_rep.chosen_jitter_abs;
                    edit_lam_norm = sub_rep.lambda_norm;
                },
                .primal_exact, .projected_full_primal => {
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

                    const rep = switch (opts.backend) {
                        .primal_exact => try acc.solve(w0_buf, &lam_grid, opts.per_channel_lambda, w_new),
                        .projected_full_primal => try solveSubspaceFromPrimalStats(
                            allocator,
                            &acc,
                            w0_buf,
                            eff_subspace_rank,
                            opts.seed +% p_layer,
                            &lam_grid,
                            opts.per_channel_lambda,
                            w_new,
                        ),
                        .subspace_supervised => unreachable,
                    };
                    edit_comm_before = rep.comm_val_before;
                    edit_comm_after = rep.comm_val_after;
                    edit_lam_rel = rep.chosen_lambda_rel;
                    edit_kept_prior = rep.kept_prior;
                    edit_prior_fb_ch = rep.prior_fallback_channels;
                    edit_total_ch = rep.total_channels;
                    edit_dw_rel_frob = rep.delta_w_rel_frobenius;
                    edit_n_tr = rep.n_train_rows;
                    edit_n_va = rep.n_val_rows;
                    edit_req_rank = if (opts.backend == .projected_full_primal) @min(eff_subspace_rank, @min(ff, d)) else ff;
                    edit_act_rank = edit_req_rank;
                    edit_basis_seed = opts.seed +% p_layer;
                },
            }

            const w_eff: []const f32 = if (!edit_kept_prior) w_new else w0_buf;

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

            if (!edit_kept_prior) {
                w_down_overrides[ki] = w_new;
            } else {
                allocator.free(w_new);
            }

            const ed_ms = elapsedMs(t_ed);
            std.debug.print("    [Edit L{d: >2} ({s})] comm_val: {d:.5} -> {d:.5} | lam={d:.2} | prior_fb={d}/{d} | rank={d} | jitter={d} | ||dW||/||W0||={d:.4} | N_tr={d} | {d:.1}s\n", .{
                p_layer,
                if (do_absorb) "absorb" else "heal",
                edit_comm_before,
                edit_comm_after,
                edit_lam_rel,
                edit_prior_fb_ch,
                edit_total_ch,
                edit_act_rank,
                edit_jitter_events,
                edit_dw_rel_frob,
                edit_n_tr,
                ed_ms / 1000.0,
            });
            try edits_list.append(allocator, .{
                .teacher_layer = p_layer,
                .is_gdn = t_cfg.layerIsGdn(p_layer),
                .role = if (do_absorb) .absorb else .heal,
                .comm_val_before = edit_comm_before,
                .comm_val_after = edit_comm_after,
                .chosen_lambda_rel = edit_lam_rel,
                .kept_prior = edit_kept_prior,
                .prior_fallback_channels = edit_prior_fb_ch,
                .delta_w_rel_frob = edit_dw_rel_frob,
                .n_train_rows = edit_n_tr,
                .n_val_rows = edit_n_va,
                .wall_ms = ed_ms,
                .requested_rank = edit_req_rank,
                .actual_rank = edit_act_rank,
                .oversampling = edit_oversamp,
                .basis_seed = edit_basis_seed,
                .basis_orth_err = edit_orth_err,
                .basis_cond = edit_basis_cond,
                .cholesky_jitter_events = edit_jitter_events,
                .chosen_jitter_abs = edit_jitter_abs,
                .lambda_norm = edit_lam_norm,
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
