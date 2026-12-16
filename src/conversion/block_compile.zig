const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const metal = @import("../metal/mod.zig");
const teacher = @import("teacher.zig");
const wsp = @import("wsp.zig");
const awsp = @import("analytical_wsp.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const TrainKernelLib = metal.TrainKernelLib;
const GdnKernelLib = metal.GdnKernelLib;
const TeacherConfig = teacher.TeacherConfig;
const StreamingSafetensors = wsp.StreamingSafetensors;
const StreamingQwen38LayerGpu = wsp.StreamingQwen38LayerGpu;

pub const CompileMode = enum {
    /// Control: delete specified layers with zero weight compensation.
    raw_deletion,
    /// Compile removed span residual into the immediately preceding retained layer's SwiGLU `w_down`.
    absorb_prev_wdown,
    /// Compile into preceding `w_down` + heal the immediately following retained layer's `w_down` on shifted `h_cand`.
    absorb_and_heal_next,
    /// Compile into preceding `w_down` + sequential graph-propagated healing of all downstream retained layers
    /// (with strict validation-MSE gating and automatic prior fallback per layer).
    absorb_and_heal_cascade,

    pub fn parse(s: []const u8) ?CompileMode {
        if (std.mem.eql(u8, s, "raw_deletion")) return .raw_deletion;
        if (std.mem.eql(u8, s, "absorb_prev_wdown")) return .absorb_prev_wdown;
        if (std.mem.eql(u8, s, "absorb_and_heal_next")) return .absorb_and_heal_next;
        if (std.mem.eql(u8, s, "absorb_and_heal_cascade")) return .absorb_and_heal_cascade;
        return null;
    }

    pub fn name(self: CompileMode) []const u8 {
        return @tagName(self);
    }
};

pub const LayerEditReport = struct {
    teacher_layer: usize,
    is_gdn: bool,
    role: enum { absorb, heal },
    comm_val_before: f64,
    comm_val_after: f64,
    chosen_lambda_rel: f64,
    kept_prior: bool,
    wall_ms: f64,
};

pub const CompiledBackboneResult = struct {
    allocator: std.mem.Allocator,
    mode: CompileMode,
    total_teacher_layers: usize,
    kept_layers: []usize,
    removed_layers: []usize,
    /// Length `kept_layers.len`; non-null entry `[i]` is compiled `w_down [d_model, d_ff]` for `kept_layers[i]`.
    w_down_overrides: []?[]f32,
    edits: []LayerEditReport,
    /// Final residual stream commutation error on validation split (compiled M-layer vs N-layer native).
    final_val_comm_err: f64,
    final_val_rel_l2: f64,
    final_val_cos: f64,
    /// Exact standalone reduced-backbone NLL & PPL on validation split (before PHOTON wrapping).
    standalone_val_nll: f64,
    standalone_val_ppl: f64,
    native_val_nll: f64,
    native_val_ppl: f64,
    standalone_rel_ppl_delta: f64,
    /// Saved token-rate GDN and Full-Attention layer counts.
    removed_gdn_layers: usize,
    removed_full_layers: usize,
    wall_ms: f64,

    pub fn deinit(self: *CompiledBackboneResult) void {
        self.allocator.free(self.kept_layers);
        self.allocator.free(self.removed_layers);
        for (self.w_down_overrides) |opt| {
            if (opt) |buf| self.allocator.free(buf);
        }
        self.allocator.free(self.w_down_overrides);
        self.allocator.free(self.edits);
    }
};

pub const LayerSensitivityEntry = struct {
    layer_idx: usize,
    is_gdn: bool,
    block_influence: f64,
    raw_del_comm_val: f64,
    compiled_comm_val: f64,
    compiled_lambda_rel: f64,
    reduction_ratio: f64,
};

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

fn elapsedMs(t0: i128) f64 {
    return @as(f64, @floatFromInt(nowNs() -| t0)) / 1_000_000.0;
}

fn choleskySolveF64Parallel(
    allocator: std.mem.Allocator,
    a_in: []const f64,
    b_inout: []f64,
    m: usize,
    rhs_cols: usize,
) !void {
    const a = try allocator.dupe(f64, a_in);
    defer allocator.free(a);

    // SIMD-accelerated Cholesky A = L L^T (lower triangle in-place, ~4-8x faster on Apple Silicon NEON)
    const Vec4 = @Vector(4, f64);
    for (0..m) |i| {
        const ai = a[i * m ..];
        for (0..i) |j| {
            const aj = a[j * m ..];
            var vsum: Vec4 = @splat(0.0);
            var k: usize = 0;
            while (k + 4 <= j) : (k += 4) {
                const vi: Vec4 = ai[k..][0..4].*;
                const vj: Vec4 = aj[k..][0..4].*;
                vsum += vi * vj;
            }
            var sum = ai[j] - (vsum[0] + vsum[1] + vsum[2] + vsum[3]);
            while (k < j) : (k += 1) sum -= ai[k] * aj[k];
            ai[j] = sum / aj[j];
        }
        var vdiag: Vec4 = @splat(0.0);
        var k: usize = 0;
        while (k + 4 <= i) : (k += 4) {
            const vi: Vec4 = ai[k..][0..4].*;
            vdiag += vi * vi;
        }
        var diag = ai[i] - (vdiag[0] + vdiag[1] + vdiag[2] + vdiag[3]);
        while (k < i) : (k += 1) diag -= ai[k] * ai[k];
        ai[i] = @sqrt(@max(diag, 1e-18));
    }

    // Parallelize across RHS columns (q = 5120 on 27B -> 8x speedup!)
    const n_threads: usize = @min(@as(usize, 8), @max(@as(usize, 1), rhs_cols / 64));
    const Worker = struct {
        l_mat: []const f64,
        b: []f64,
        m: usize,
        rhs_cols: usize,
        q_start: usize,
        q_end: usize,

        fn run(ctx: @This()) void {
            const m_l = ctx.m;
            const rc = ctx.rhs_cols;
            // Forward L Z = B
            for (0..m_l) |i| {
                const l_row = ctx.l_mat[i * m_l ..];
                const b_row = ctx.b[i * rc ..];
                for (0..i) |k| {
                    const lik = l_row[k];
                    const bk_row = ctx.b[k * rc ..];
                    for (ctx.q_start..ctx.q_end) |q| b_row[q] -= lik * bk_row[q];
                }
                const inv = 1.0 / l_row[i];
                for (ctx.q_start..ctx.q_end) |q| b_row[q] *= inv;
            }
            // Back L^T X = Z
            var ii: usize = m_l;
            while (ii > 0) {
                ii -= 1;
                const b_row = ctx.b[ii * rc ..];
                for (ii + 1..m_l) |k| {
                    const lki = ctx.l_mat[k * m_l + ii];
                    const bk_row = ctx.b[k * rc ..];
                    for (ctx.q_start..ctx.q_end) |q| b_row[q] -= lki * bk_row[q];
                }
                const inv = 1.0 / ctx.l_mat[ii * m_l + ii];
                for (ctx.q_start..ctx.q_end) |q| b_row[q] *= inv;
            }
        }
    };

    if (n_threads <= 1) {
        Worker.run(.{ .l_mat = a, .b = b_inout, .m = m, .rhs_cols = rhs_cols, .q_start = 0, .q_end = rhs_cols });
        return;
    }

    var handles: [8]?std.Thread = @splat(null);
    const chunk = (rhs_cols + n_threads - 1) / n_threads;
    for (1..n_threads) |t| {
        const qs = t * chunk;
        if (qs >= rhs_cols) break;
        const qe = @min(qs + chunk, rhs_cols);
        handles[t] = std.Thread.spawn(.{}, Worker.run, .{Worker{
            .l_mat = a,
            .b = b_inout,
            .m = m,
            .rhs_cols = rhs_cols,
            .q_start = qs,
            .q_end = qe,
        }}) catch null;
        if (handles[t] == null) {
            Worker.run(.{ .l_mat = a, .b = b_inout, .m = m, .rhs_cols = rhs_cols, .q_start = qs, .q_end = qe });
        }
    }
    Worker.run(.{ .l_mat = a, .b = b_inout, .m = m, .rhs_cols = rhs_cols, .q_start = 0, .q_end = @min(chunk, rhs_cols) });
    for (1..n_threads) |t| {
        if (handles[t]) |h| h.join();
    }
}

pub const FastDualRidgeResult = struct {
    comm_val_before: f64,
    comm_val_after: f64,
    chosen_lambda_rel: f64,
    kept_prior: bool,
};

/// Fast exact zero-bias Prior-Centered Dual Ridge (`n_train < d_ff`):
///   `W^* = W_0 + A^T X_train`, where `(X_train X_train^T + lam I) A = Y_res_train - X_train W_0^T`
/// Evaluates the entire `lambda_rel_grid` in dual space (`G_val = X_val X_train^T`) WITHOUT
/// materializing `[d_model, d_ff]` per lambda, and only materializes `W^*` ONCE for the winning
/// lambda (if validation MSE strictly improves over the prior `W_0`)!
/// Also fills `pred_train_out` and `pred_val_out` (`h_pre + X W^{*T}`) directly in dual space!
pub fn fitWDownDualRidgeFast(
    allocator: std.mem.Allocator,
    phi_train: []const f32, // [n_train, d_ff]
    h_pre_train: []const f32, // [n_train, d_model]
    y_src_train: []const f32, // [n_train, d_model]
    phi_val: []const f32, // [n_val, d_ff]
    h_pre_val: []const f32, // [n_val, d_model]
    y_src_val: []const f32, // [n_val, d_model]
    w0: []const f32, // [d_model, d_ff]
    n_train: usize,
    n_val: usize,
    d_ff: usize,
    d_model: usize,
    lambda_rel_grid: []const f64,
    w_out_opt: ?[]f32, // [d_model, d_ff], filled only if non-null
    h_out_train_opt: ?[]f32, // [n_train, d_model], updated with compiled output if non-null
    h_out_val_opt: ?[]f32, // [n_val, d_model], updated with compiled output if non-null
) !FastDualRidgeResult {
    return fitWDownDualRidgeFastEx(allocator, phi_train, h_pre_train, y_src_train, phi_val, h_pre_val, y_src_val, w0, n_train, n_val, d_ff, d_model, lambda_rel_grid, false, w_out_opt, h_out_train_opt, h_out_val_opt);
}

/// Extended fast dual-space prior-centered ridge solver supporting exact per-channel validation
/// lambda selection (`per_channel_lambda = true`, including per-channel exact prior fallback `lam = inf`),
/// preventing a few large-norm outlier channels from hijacking regularization for semantic channels!
pub fn fitWDownDualRidgeFastEx(
    allocator: std.mem.Allocator,
    phi_train: []const f32, // [n_train, d_ff]
    h_pre_train: []const f32, // [n_train, d_model]
    y_src_train: []const f32, // [n_train, d_model]
    phi_val: []const f32, // [n_val, d_ff]
    h_pre_val: []const f32, // [n_val, d_model]
    y_src_val: []const f32, // [n_val, d_model]
    w0: []const f32, // [d_model, d_ff]
    n_train: usize,
    n_val: usize,
    d_ff: usize,
    d_model: usize,
    lambda_rel_grid: []const f64,
    per_channel_lambda: bool,
    w_out_opt: ?[]f32, // [d_model, d_ff], filled only if non-null
    h_out_train_opt: ?[]f32, // [n_train, d_model], updated with compiled output if non-null
    h_out_val_opt: ?[]f32, // [n_val, d_model], updated with compiled output if non-null
) !FastDualRidgeResult {
    std.debug.assert(n_train > 0 and n_val > 0);

    // 1. Compute prior predictions `pred_tr_0 = phi_train @ W0^T` and `pred_va_0 = phi_val @ W0^T`
    const pred_tr_0 = try allocator.alloc(f32, n_train * d_model);
    defer allocator.free(pred_tr_0);
    const pred_va_0 = try allocator.alloc(f32, n_val * d_model);
    defer allocator.free(pred_va_0);

    teacher.linearForwardParallel(phi_train, w0, null, n_train, d_ff, d_model, pred_tr_0, 8);
    teacher.linearForwardParallel(phi_val, w0, null, n_val, d_ff, d_model, pred_va_0, 8);

    // Prior residuals R_0 = (y_src - h_pre) - pred_0 = y_src - (h_pre + pred_0)
    const r0_tr = try allocator.alloc(f64, n_train * d_model);
    defer allocator.free(r0_tr);
    for (0..n_train * d_model) |i| {
        r0_tr[i] = @as(f64, y_src_train[i]) - (@as(f64, h_pre_train[i]) + @as(f64, pred_tr_0[i]));
    }

    const r0_va = try allocator.alloc(f64, n_val * d_model);
    defer allocator.free(r0_va);
    var va_num_prior: f64 = 0.0;
    var va_den: f64 = 0.0;
    for (0..n_val * d_model) |i| {
        const yv: f64 = y_src_val[i];
        const rv = yv - (@as(f64, h_pre_val[i]) + @as(f64, pred_va_0[i]));
        r0_va[i] = rv;
        va_num_prior += rv * rv;
        va_den += yv * yv;
    }
    const comm_val_before = va_num_prior / (va_den + 1e-12);

    // 2. Form dual Gram matrices ONCE using parallel GEMM:
    //    G_tr = phi_train @ phi_train^T (`[n_train, n_train]`)
    //    G_va = phi_val   @ phi_train^T (`[n_val,   n_train]`)
    const g_tr_f32 = try allocator.alloc(f32, n_train * n_train);
    defer allocator.free(g_tr_f32);
    const g_va_f32 = try allocator.alloc(f32, n_val * n_train);
    defer allocator.free(g_va_f32);

    teacher.linearForwardParallel(phi_train, phi_train, null, n_train, d_ff, n_train, g_tr_f32, 8);
    teacher.linearForwardParallel(phi_val, phi_train, null, n_val, d_ff, n_train, g_va_f32, 8);

    // Symmetrize & upcast `G_tr` to f64, compute exact trace scale
    const g_tr_base = try allocator.alloc(f64, n_train * n_train);
    defer allocator.free(g_tr_base);
    var trace_x: f64 = 0.0;
    for (0..n_train) |i| {
        trace_x += @as(f64, g_tr_f32[i * n_train + i]);
        for (i..n_train) |j| {
            const sym = 0.5 * (@as(f64, g_tr_f32[i * n_train + j]) + @as(f64, g_tr_f32[j * n_train + i]));
            g_tr_base[i * n_train + j] = sym;
            g_tr_base[j * n_train + i] = sym;
        }
    }
    const avg_diag = trace_x / @as(f64, @floatFromInt(@max(d_ff, 1)));

    // 3. Sweep lambda grid purely in dual space!
    const g_work = try allocator.alloc(f64, n_train * n_train);
    defer allocator.free(g_work);
    const a_cand = try allocator.alloc(f64, n_train * d_model);
    defer allocator.free(a_cand);
    const a_best = try allocator.alloc(f64, n_train * d_model);
    defer allocator.free(a_best);
    @memset(a_best, 0.0);
    const delta_va_f32 = try allocator.alloc(f32, n_val * d_model);
    defer allocator.free(delta_va_f32);
    const a_t_f32 = try allocator.alloc(f32, d_model * n_train);
    defer allocator.free(a_t_f32);

    const best_col_err = try allocator.alloc(f64, d_model);
    defer allocator.free(best_col_err);
    const best_col_lam = try allocator.alloc(f64, d_model);
    defer allocator.free(best_col_lam);
    @memset(best_col_err, 0.0);
    @memset(best_col_lam, 0.0);
    for (0..n_val) |i| {
        for (0..d_model) |c| {
            const rv = r0_va[i * d_model + c];
            best_col_err[c] += rv * rv;
        }
    }

    var best_va_num = va_num_prior;
    var best_lam_rel: f64 = 0.0;
    var kept_prior = true;

    for (lambda_rel_grid) |lrel| {
        const labs = @max(lrel * avg_diag, 1e-6);
        @memcpy(g_work, g_tr_base);
        for (0..n_train) |i| g_work[i * n_train + i] += labs;
        @memcpy(a_cand, r0_tr);

        try choleskySolveF64Parallel(allocator, g_work, a_cand, n_train, d_model);

        // Compute `delta_va = G_va @ A_cand` (`[n_val, d_model]`) via `linearForwardParallel(G_va, A_cand^T, ...)`
        for (0..n_train) |r| {
            for (0..d_model) |o| a_t_f32[o * n_train + r] = @floatCast(a_cand[r * d_model + o]);
        }
        teacher.linearForwardParallel(g_va_f32, a_t_f32, null, n_val, n_train, d_model, delta_va_f32, 8);

        if (per_channel_lambda) {
            for (0..d_model) |c| {
                var col_err: f64 = 0.0;
                var finite = true;
                for (0..n_val) |i| {
                    const dv = delta_va_f32[i * d_model + c];
                    if (!std.math.isFinite(dv)) {
                        finite = false;
                        break;
                    }
                    const err = r0_va[i * d_model + c] - @as(f64, dv);
                    col_err += err * err;
                }
                if (finite and col_err < best_col_err[c] * 0.995) {
                    best_col_err[c] = col_err;
                    best_col_lam[c] = lrel;
                    kept_prior = false;
                    for (0..n_train) |r| a_best[r * d_model + c] = a_cand[r * d_model + c];
                }
            }
        } else {
            var va_num: f64 = 0.0;
            var finite = true;
            for (0..n_val * d_model) |i| {
                const dv = delta_va_f32[i];
                if (!std.math.isFinite(dv)) {
                    finite = false;
                    break;
                }
                const err = r0_va[i] - @as(f64, dv);
                va_num += err * err;
            }
            if (finite and va_num < best_va_num) {
                best_va_num = va_num;
                best_lam_rel = lrel;
                kept_prior = false;
                @memcpy(a_best, a_cand);
            }
        }
    }

    if (per_channel_lambda and !kept_prior) {
        best_va_num = 0.0;
        var lam_sum: f64 = 0.0;
        var lam_cnt: usize = 0;
        for (0..d_model) |c| {
            best_va_num += best_col_err[c];
            if (best_col_lam[c] > 0.0) {
                lam_sum += best_col_lam[c];
                lam_cnt += 1;
            }
        }
        best_lam_rel = if (lam_cnt > 0) lam_sum / @as(f64, @floatFromInt(lam_cnt)) else 0.0;
    }

    const comm_val_after = best_va_num / (va_den + 1e-12);

    if (kept_prior) {
        if (w_out_opt) |wo| @memcpy(wo, w0);
        if (h_out_train_opt) |ht| {
            for (0..n_train * d_model) |i| ht[i] = h_pre_train[i] + pred_tr_0[i];
        }
        if (h_out_val_opt) |hv| {
            for (0..n_val * d_model) |i| hv[i] = h_pre_val[i] + pred_va_0[i];
        }
        return .{
            .comm_val_before = comm_val_before,
            .comm_val_after = comm_val_before,
            .chosen_lambda_rel = 0.0,
            .kept_prior = true,
        };
    }

    // 4. Materialize winning `W^* = W_0 + A_best^T @ phi_train` ONLY ONCE!
    for (0..n_train) |r| {
        for (0..d_model) |o| a_t_f32[o * n_train + r] = @floatCast(a_best[r * d_model + o]);
    }

    if (w_out_opt) |wo| {
        // Compute `delta_W = A_best^T @ phi_train` (`[d_model, d_ff]`)
        // `linearForwardParallel(X [M, K], W [N, K]) -> X @ W^T [M, N]`.
        // Here we want `A_best^T [d_model, n_train] @ phi_train [n_train, d_ff]`,
        // so transpose `phi_train` -> `phi_t [d_ff, n_train]` and run parallel GEMM!
        const phi_t = try allocator.alloc(f32, d_ff * n_train);
        defer allocator.free(phi_t);
        for (0..n_train) |r| {
            const src = phi_train[r * d_ff ..][0..d_ff];
            for (0..d_ff) |k| phi_t[k * n_train + r] = src[k];
        }
        teacher.linearForwardParallel(a_t_f32, phi_t, null, d_model, n_train, d_ff, wo, 8);
        for (0..d_model * d_ff) |i| wo[i] += w0[i];
    }

    if (h_out_train_opt) |ht| {
        const delta_tr = try allocator.alloc(f32, n_train * d_model);
        defer allocator.free(delta_tr);
        teacher.linearForwardParallel(g_tr_f32, a_t_f32, null, n_train, n_train, d_model, delta_tr, 8);
        for (0..n_train * d_model) |i| ht[i] = h_pre_train[i] + pred_tr_0[i] + delta_tr[i];
    }
    if (h_out_val_opt) |hv| {
        teacher.linearForwardParallel(g_va_f32, a_t_f32, null, n_val, n_train, d_model, delta_va_f32, 8);
        for (0..n_val * d_model) |i| hv[i] = h_pre_val[i] + pred_va_0[i] + delta_va_f32[i];
    }

    return .{
        .comm_val_before = comm_val_before,
        .comm_val_after = comm_val_after,
        .chosen_lambda_rel = best_lam_rel,
        .kept_prior = false,
    };
}

/// Evaluates exact NLL/PPL from final hidden states `h_final [n_wins, seq_len, d_model]`
/// using `norm.weight` and chunked `lm_head` streaming (bounded RAM even at 27B!).
fn evalHiddenStatesNll(
    allocator: std.mem.Allocator,
    stream: *const StreamingSafetensors,
    t_cfg: TeacherConfig,
    prefix: []const u8,
    windows: []const []const u32,
    h_final: []const f32,
) !struct { nll: f64, ppl: f64 } {
    const d = t_cfg.d_model;
    const v = t_cfg.vocab_size;
    const n_wins = windows.len;
    const seq_len = windows[0].len;
    const n_rows = n_wins * (seq_len - 1);

    const final_norm = try allocator.alloc(f32, d);
    defer allocator.free(final_norm);
    var nb: [192]u8 = undefined;
    const norm_name = std.fmt.bufPrint(&nb, "{s}norm.weight", .{prefix}) catch return error.InvalidDimensions;
    try stream.readTensorAsF32FoldPlusOne(norm_name, final_norm, t_cfg.fold_plus_one_norms);

    const h_norm = try allocator.alloc(f32, n_rows * d);
    defer allocator.free(h_norm);
    const targets = try allocator.alloc(u32, n_rows);
    defer allocator.free(targets);
    var r_idx: usize = 0;
    for (windows, 0..) |win, wi| {
        const hw = h_final[wi * seq_len * d ..][0 .. seq_len * d];
        for (0..seq_len - 1) |p| {
            photon.ops.rmsNormVec(hw[p * d ..][0..d], final_norm, t_cfg.norm_eps, h_norm[r_idx * d ..][0..d]);
            targets[r_idx] = win[p + 1];
            r_idx += 1;
        }
    }

    var nb_emb: [192]u8 = undefined;
    const emb_name = std.fmt.bufPrint(&nb_emb, "{s}embed_tokens.weight", .{prefix}) catch return error.InvalidDimensions;
    var nb_lm: [192]u8 = undefined;
    const lm_name: []const u8 = if (stream.findTensor("lm_head.weight") != null)
        "lm_head.weight"
    else blk: {
        const alt = std.fmt.bufPrint(&nb_lm, "{s}lm_head.weight", .{prefix}) catch return error.InvalidDimensions;
        if (stream.findTensor(alt) != null) break :blk alt;
        break :blk emb_name;
    };

    const v_chunk: usize = 4096;
    const w_chunk = try allocator.alloc(f32, v_chunk * d);
    defer allocator.free(w_chunk);
    const logits_c = try allocator.alloc(f32, n_rows * v_chunk);
    defer allocator.free(logits_c);
    const row_max = try allocator.alloc(f64, n_rows);
    defer allocator.free(row_max);
    @memset(row_max, -std.math.inf(f64));
    const row_se = try allocator.alloc(f64, n_rows);
    defer allocator.free(row_se);
    @memset(row_se, 0.0);
    const row_tgt = try allocator.alloc(f64, n_rows);
    defer allocator.free(row_tgt);
    @memset(row_tgt, 0.0);

    var v_off: usize = 0;
    while (v_off < v) {
        const v_take = @min(v_chunk, v - v_off);
        try stream.readTensorSliceAsF32(lm_name, v_off * d, w_chunk[0 .. v_take * d]);
        teacher.linearForwardParallel(h_norm, w_chunk[0 .. v_take * d], null, n_rows, d, v_take, logits_c[0 .. n_rows * v_take], 8);
        for (0..n_rows) |r| {
            const lr = logits_c[r * v_take ..][0..v_take];
            var cm: f64 = -std.math.inf(f64);
            for (lr) |lv| {
                if (@as(f64, lv) > cm) cm = lv;
            }
            var cse: f64 = 0.0;
            for (lr) |lv| cse += @exp(@as(f64, lv) - cm);
            const mn = @max(row_max[r], cm);
            const old_s = if (row_se[r] > 0.0) row_se[r] * @exp(row_max[r] - mn) else 0.0;
            row_se[r] = old_s + cse * @exp(cm - mn);
            row_max[r] = mn;
            const tgt: usize = @intCast(targets[r]);
            if (tgt >= v_off and tgt < v_off + v_take) row_tgt[r] = lr[tgt - v_off];
        }
        v_off += v_take;
    }

    var nll_sum: f64 = 0.0;
    for (0..n_rows) |r| {
        const lse = row_max[r] + @log(row_se[r]);
        nll_sum += -(row_tgt[r] - lse);
    }
    const nll = nll_sum / @as(f64, @floatFromInt(n_rows));
    return .{ .nll = nll, .ppl = @exp(nll) };
}

fn forwardLayerAllWindows(
    gpu_layer: *StreamingQwen38LayerGpu,
    li: usize,
    h_in: []const f32,
    h_out: []f32,
    h_mid_out: ?[]f32,
    ffn_out: ?[]f32,
    n_tot: usize,
    seq_len: usize,
    d: usize,
    ff: usize,
    micro_batch: usize,
) !void {
    const capture_ffn = (h_mid_out != null and ffn_out != null);
    var w_off: usize = 0;
    while (w_off < n_tot) {
        const w_end = @min(w_off + micro_batch, n_tot);
        const mb = w_end - w_off;
        const out_mb = try gpu_layer.forwardLayerBatchEx(
            li,
            h_in[w_off * seq_len * d .. w_end * seq_len * d],
            mb,
            seq_len,
            capture_ffn,
        );
        @memcpy(h_out[w_off * seq_len * d .. w_end * seq_len * d], out_mb.h_out);
        if (capture_ffn) {
            @memcpy(h_mid_out.?[w_off * seq_len * d .. w_end * seq_len * d], out_mb.h_mid.?);
            @memcpy(ffn_out.?[w_off * seq_len * ff .. w_end * seq_len * ff], out_mb.ffn_hidden.?);
        }
        w_off = w_end;
    }
}

/// Profiles EVERY interior layer `li in 1 .. N-2` in a single streaming pass (< 2 GiB GPU UMA),
/// measuring Block Influence `BI`, raw deletion commutation error, and SwiGLU-compiled commutation error
/// when absorbing layer `li` into `w_down[li - 1]`! Strictly uses Calibration for fitting and
/// Validation for scoring (never touches Test!).
pub fn profileLayerCompilability(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    gdn_kernels: *const GdnKernelLib,
    stream: *const StreamingSafetensors,
    t_cfg: TeacherConfig,
    prefix: []const u8,
    cal_windows: []const []const u32,
    val_windows: []const []const u32,
    precision: @import("metal_distill.zig").TrainPrecision,
) ![]LayerSensitivityEntry {
    const d = t_cfg.d_model;
    const ff = t_cfg.d_ff;
    const n_layers = t_cfg.n_layers;
    const seq_len = cal_windows[0].len;
    const n_cal_w = cal_windows.len;
    const n_val_w = val_windows.len;
    const n_tot_w = n_cal_w + n_val_w;
    const n_cal_rows = n_cal_w * seq_len;
    const n_val_rows = n_val_w * seq_len;
    const n_tot_rows = n_tot_w * seq_len;

    const h_cur = try allocator.alloc(f32, n_tot_rows * d);
    defer allocator.free(h_cur);
    const h_next = try allocator.alloc(f32, n_tot_rows * d);
    defer allocator.free(h_next);
    const prev_h_mid = try allocator.alloc(f32, n_tot_rows * d);
    defer allocator.free(prev_h_mid);
    const prev_ffn = try allocator.alloc(f32, n_tot_rows * ff);
    defer allocator.free(prev_ffn);
    const prev_w_down = try allocator.alloc(f32, d * ff);
    defer allocator.free(prev_w_down);

    // Embed all calibration + validation windows
    {
        var nb_emb: [192]u8 = undefined;
        const emb_name = std.fmt.bufPrint(&nb_emb, "{s}embed_tokens.weight", .{prefix}) catch return error.InvalidDimensions;
        var emb_t = try core.HostTensor.allocZeroed(allocator, .f32, &.{ t_cfg.vocab_size, d });
        defer emb_t.deinit();
        try stream.readCheckedHostTensor(emb_name, &emb_t);
        const emb_s = try emb_t.asSliceConst(f32);
        for (cal_windows, 0..) |win, wi| {
            try photon.ops.embedLookup(win, emb_s, t_cfg.vocab_size, d, h_cur[wi * seq_len * d ..][0 .. seq_len * d]);
        }
        for (val_windows, 0..) |win, vi| {
            try photon.ops.embedLookup(win, emb_s, t_cfg.vocab_size, d, h_cur[(n_cal_w + vi) * seq_len * d ..][0 .. seq_len * d]);
        }
    }

    var gpu_layer = try StreamingQwen38LayerGpu.init(allocator, device, train_kernels, photon_kernels, gdn_kernels, t_cfg, precision);
    defer gpu_layer.deinit();

    const entries = try allocator.alloc(LayerSensitivityEntry, n_layers);
    errdefer allocator.free(entries);

    const micro_batch: usize = if (d >= 4096) @min(n_tot_w, 2) else @min(n_tot_w, 8);
    const lam_grid = [_]f64{ 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0 };
    var nb: [192]u8 = undefined;

    for (0..n_layers) |li| {
        const layer_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(layer_pool);
        try gpu_layer.loadLayerFromStream(stream, prefix, li);
        // Capture `h_mid` and `ffn_hidden` for `li` into temporary buffers after computing `li`'s fit against `li-1`
        const cur_h_mid = try allocator.alloc(f32, n_tot_rows * d);
        defer allocator.free(cur_h_mid);
        const cur_ffn = try allocator.alloc(f32, n_tot_rows * ff);
        defer allocator.free(cur_ffn);

        try forwardLayerAllWindows(&gpu_layer, li, h_cur, h_next, cur_h_mid, cur_ffn, n_tot_w, seq_len, d, ff, micro_batch);

        const bi = wsp.computeBlockInfluence(h_cur[n_cal_rows * d ..], h_next[n_cal_rows * d ..], n_val_rows, d);
        const raw_comm = awsp.computeCommutationError(h_cur[n_cal_rows * d ..], h_next[n_cal_rows * d ..]);

        var comp_comm = raw_comm;
        var comp_lam: f64 = 0.0;
        if (li >= 1 and li + 1 < n_layers) {
            const fit = try fitWDownDualRidgeFast(
                allocator,
                prev_ffn[0 .. n_cal_rows * ff],
                prev_h_mid[0 .. n_cal_rows * d],
                h_next[0 .. n_cal_rows * d],
                prev_ffn[n_cal_rows * ff ..],
                prev_h_mid[n_cal_rows * d ..],
                h_next[n_cal_rows * d ..],
                prev_w_down,
                n_cal_rows,
                n_val_rows,
                ff,
                d,
                &lam_grid,
                null,
                null,
                null,
            );
            comp_comm = fit.comm_val_after;
            comp_lam = fit.chosen_lambda_rel;
        }

        entries[li] = .{
            .layer_idx = li,
            .is_gdn = t_cfg.layerIsGdn(li),
            .block_influence = bi,
            .raw_del_comm_val = raw_comm,
            .compiled_comm_val = comp_comm,
            .compiled_lambda_rel = comp_lam,
            .reduction_ratio = if (comp_comm > 1e-12) raw_comm / comp_comm else 1.0,
        };

        // Shift `cur` -> `prev` for next layer's absorption test
        @memcpy(h_cur, h_next);
        @memcpy(prev_h_mid, cur_h_mid);
        @memcpy(prev_ffn, cur_ffn);
        try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, li, "mlp.down_proj.weight"), prev_w_down);
    }

    return entries;
}

/// Compiles a strictly reduced-depth backbone (removing the teacher layers marked `true` in `remove_mask`)
/// using ONLY forward-only activations and closed-form prior-centered ridge on `w_down` (zero gradient descent!).
/// Propagates the ACTUAL modified candidate stream `h_cand` forward so downstream layers see the real shifted
/// distribution, and evaluates exact standalone validation NLL/PPL against unmodified native BF16!
pub fn compileReducedBackbone(
    allocator: std.mem.Allocator,
    device: *Device,
    train_kernels: *const TrainKernelLib,
    photon_kernels: *const PhotonKernelLib,
    gdn_kernels: *const GdnKernelLib,
    stream: *const StreamingSafetensors,
    t_cfg: TeacherConfig,
    prefix: []const u8,
    cal_windows: []const []const u32,
    val_windows: []const []const u32,
    remove_mask: []const bool,
    mode: CompileMode,
    precision: @import("metal_distill.zig").TrainPrecision,
) !CompiledBackboneResult {
    const t0 = nowNs();
    const d = t_cfg.d_model;
    const ff = t_cfg.d_ff;
    const n_layers = t_cfg.n_layers;
    std.debug.assert(remove_mask.len == n_layers);
    // Layer 0 must always be kept so every removed layer has a preceding retained layer for absorption.
    std.debug.assert(!remove_mask[0]);

    const seq_len = cal_windows[0].len;
    const n_cal_w = cal_windows.len;
    const n_val_w = val_windows.len;
    const n_tot_w = n_cal_w + n_val_w;
    const n_cal_rows = n_cal_w * seq_len;
    const n_val_rows = n_val_w * seq_len;
    const n_tot_rows = n_tot_w * seq_len;

    var kept_list: std.ArrayList(usize) = .empty;
    errdefer kept_list.deinit(allocator);
    var rem_list: std.ArrayList(usize) = .empty;
    errdefer rem_list.deinit(allocator);
    var rem_gdn: usize = 0;
    var rem_full: usize = 0;
    for (0..n_layers) |li| {
        if (remove_mask[li]) {
            try rem_list.append(allocator, li);
            if (t_cfg.layerIsGdn(li)) rem_gdn += 1 else rem_full += 1;
        } else {
            try kept_list.append(allocator, li);
        }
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

    var edits_list: std.ArrayList(LayerEditReport) = .empty;
    errdefer edits_list.deinit(allocator);

    // Stream embeddings into both `h_ref` (unmodified source) and `h_cand` (compiled reduced graph)
    const h_ref = try allocator.alloc(f32, n_tot_rows * d);
    defer allocator.free(h_ref);
    const h_cand = try allocator.alloc(f32, n_tot_rows * d);
    defer allocator.free(h_cand);
    const h_tmp = try allocator.alloc(f32, n_tot_rows * d);
    defer allocator.free(h_tmp);
    const h_mid = try allocator.alloc(f32, n_tot_rows * d);
    defer allocator.free(h_mid);
    const ffn_buf = try allocator.alloc(f32, n_tot_rows * ff);
    defer allocator.free(ffn_buf);
    const w0_buf = try allocator.alloc(f32, d * ff);
    defer allocator.free(w0_buf);

    {
        var nb_emb: [192]u8 = undefined;
        const emb_name = std.fmt.bufPrint(&nb_emb, "{s}embed_tokens.weight", .{prefix}) catch return error.InvalidDimensions;
        var emb_t = try core.HostTensor.allocZeroed(allocator, .f32, &.{ t_cfg.vocab_size, d });
        defer emb_t.deinit();
        try stream.readCheckedHostTensor(emb_name, &emb_t);
        const emb_s = try emb_t.asSliceConst(f32);
        for (cal_windows, 0..) |win, wi| {
            try photon.ops.embedLookup(win, emb_s, t_cfg.vocab_size, d, h_ref[wi * seq_len * d ..][0 .. seq_len * d]);
        }
        for (val_windows, 0..) |win, vi| {
            try photon.ops.embedLookup(win, emb_s, t_cfg.vocab_size, d, h_ref[(n_cal_w + vi) * seq_len * d ..][0 .. seq_len * d]);
        }
        @memcpy(h_cand, h_ref);
    }

    var gpu_layer = try StreamingQwen38LayerGpu.init(allocator, device, train_kernels, photon_kernels, gdn_kernels, t_cfg, precision);
    defer gpu_layer.deinit();

    const micro_batch: usize = if (d >= 4096) @min(n_tot_w, 2) else @min(n_tot_w, 8);
    const lam_grid = [_]f64{ 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0 };
    var nb: [192]u8 = undefined;

    var seen_any_removal = false;
    var just_had_removal = false;

    for (kept_layers, 0..) |p_layer, ki| {
        const layer_pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(layer_pool);
        const next_kept: usize = if (ki + 1 < kept_layers.len) kept_layers[ki + 1] else n_layers;
        const span_has_removed = (next_kept > p_layer + 1);

        // 1. Load kept layer `p_layer`
        try gpu_layer.loadLayerFromStream(stream, prefix, p_layer);

        // Determine whether this kept layer needs `w_down` fitting:
        // - `absorb`: immediately precedes a removed span (and mode != .raw_deletion)
        // - `heal`: immediately follows a removed span (`.absorb_and_heal_next`) OR anywhere after first removal (`.absorb_and_heal_cascade`)
        const do_absorb = span_has_removed and (mode != .raw_deletion);
        const do_heal = !do_absorb and seen_any_removal and switch (mode) {
            .raw_deletion, .absorb_prev_wdown => false,
            .absorb_and_heal_next => just_had_removal,
            .absorb_and_heal_cascade => true,
        };

        // Advance `h_cand` through layer `p_layer` (capturing `h_mid`, `ffn_buf` if we will compile/heal it!)
        if (!seen_any_removal) {
            // Before the first removal, `h_cand == h_ref` identically — run ONCE!
            try forwardLayerAllWindows(
                &gpu_layer,
                p_layer,
                h_ref,
                h_tmp,
                if (do_absorb) h_mid else null,
                if (do_absorb) ffn_buf else null,
                n_tot_w,
                seq_len,
                d,
                ff,
                micro_batch,
            );
            @memcpy(h_ref, h_tmp);
            @memcpy(h_cand, h_tmp);
        } else {
            // Streams have diverged: advance `h_ref` and `h_cand` separately on the loaded layer!
            try forwardLayerAllWindows(&gpu_layer, p_layer, h_ref, h_tmp, null, null, n_tot_w, seq_len, d, ff, micro_batch);
            @memcpy(h_ref, h_tmp);

            try forwardLayerAllWindows(
                &gpu_layer,
                p_layer,
                h_cand,
                h_tmp,
                if (do_absorb or do_heal) h_mid else null,
                if (do_absorb or do_heal) ffn_buf else null,
                n_tot_w,
                seq_len,
                d,
                ff,
                micro_batch,
            );
            @memcpy(h_cand, h_tmp);
        }

        // 2. If `span_has_removed`, advance ONLY `h_ref` through the removed layers `p_layer+1 .. next_kept-1`
        //    so `h_ref` now holds the exact source target AFTER the removed span!
        if (span_has_removed) {
            for (p_layer + 1..next_kept) |r_li| {
                try gpu_layer.loadLayerFromStream(stream, prefix, r_li);
                try forwardLayerAllWindows(&gpu_layer, r_li, h_ref, h_tmp, null, null, n_tot_w, seq_len, d, ff, micro_batch);
                @memcpy(h_ref, h_tmp);
            }
        }

        // 3. If compiling (`do_absorb`) or healing (`do_heal`), solve closed-form Prior-Centered Dual Ridge
        //    for `w_down` of `p_layer` targeting `h_ref - h_mid`!
        if (do_absorb or do_heal) {
            const t_ed = nowNs();
            try stream.readTensorAsF32(StreamingSafetensors.fmtPrefixedLayerName(&nb, prefix, p_layer, "mlp.down_proj.weight"), w0_buf);
            const w_new = try allocator.alloc(f32, d * ff);
            errdefer allocator.free(w_new);

            const fit = try fitWDownDualRidgeFastEx(
                allocator,
                ffn_buf[0 .. n_cal_rows * ff],
                h_mid[0 .. n_cal_rows * d],
                h_ref[0 .. n_cal_rows * d],
                ffn_buf[n_cal_rows * ff ..],
                h_mid[n_cal_rows * d ..],
                h_ref[n_cal_rows * d ..],
                w0_buf,
                n_cal_rows,
                n_val_rows,
                ff,
                d,
                &lam_grid,
                true,
                w_new,
                h_cand[0 .. n_cal_rows * d],
                h_cand[n_cal_rows * d ..],
            );

            if (!fit.kept_prior) {
                w_down_overrides[ki] = w_new;
            } else {
                allocator.free(w_new);
            }

            try edits_list.append(allocator, .{
                .teacher_layer = p_layer,
                .is_gdn = t_cfg.layerIsGdn(p_layer),
                .role = if (do_absorb) .absorb else .heal,
                .comm_val_before = fit.comm_val_before,
                .comm_val_after = fit.comm_val_after,
                .chosen_lambda_rel = fit.chosen_lambda_rel,
                .kept_prior = fit.kept_prior,
                .wall_ms = elapsedMs(t_ed),
            });
        }

        if (span_has_removed) {
            seen_any_removal = true;
            just_had_removal = true;
        } else {
            just_had_removal = false;
        }
    }

    // 4. Measure final validation commutation error AND exact standalone validation PPL!
    const val_ref = h_ref[n_cal_rows * d ..];
    const val_cand = h_cand[n_cal_rows * d ..];
    const final_comm = awsp.computeCommutationError(val_cand, val_ref);
    const final_err = awsp.computeTensorErrorsF32(val_ref, val_cand);

    const native_eval = try evalHiddenStatesNll(allocator, stream, t_cfg, prefix, val_windows, val_ref);
    const cand_eval = try evalHiddenStatesNll(allocator, stream, t_cfg, prefix, val_windows, val_cand);
    const rel_delta = (cand_eval.ppl / @max(native_eval.ppl, 1e-12)) - 1.0;

    return .{
        .allocator = allocator,
        .mode = mode,
        .total_teacher_layers = n_layers,
        .kept_layers = kept_layers,
        .removed_layers = removed_layers,
        .w_down_overrides = w_down_overrides,
        .edits = try edits_list.toOwnedSlice(allocator),
        .final_val_comm_err = final_comm,
        .final_val_rel_l2 = final_err.rel_l2_err,
        .final_val_cos = final_err.cosine_sim,
        .standalone_val_nll = cand_eval.nll,
        .standalone_val_ppl = cand_eval.ppl,
        .native_val_nll = native_eval.nll,
        .native_val_ppl = native_eval.ppl,
        .standalone_rel_ppl_delta = rel_delta,
        .removed_gdn_layers = rem_gdn,
        .removed_full_layers = rem_full,
        .wall_ms = elapsedMs(t0),
    };
}
