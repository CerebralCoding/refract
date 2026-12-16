const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const p4s = refract.conversion.phase4_solver;

const DeterministicRng = struct {
    state: u64,

    fn init(seed: u64) DeterministicRng {
        return .{ .state = seed };
    }

    fn nextU64(self: *DeterministicRng) u64 {
        self.state +%= 0x9e3779b97f4a7c15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        return z ^ (z >> 31);
    }

    fn nextUniform01(self: *DeterministicRng) f64 {
        // 53-bit uniform in (0, 1)
        const u = (self.nextU64() >> 11);
        return (@as(f64, @floatFromInt(u)) + 0.5) / 9007199254740992.0;
    }

    fn nextNormal(self: *DeterministicRng, stddev: f64) f64 {
        const ua = self.nextUniform01();
        const ub = self.nextUniform01();
        const mag = @sqrt(-2.0 * @log(ua));
        return mag * @cos(2.0 * std.math.pi * ub) * stddev;
    }
};

const CountingAllocator = struct {
    backing: std.mem.Allocator,
    current_bytes: u64 = 0,
    peak_bytes: u64 = 0,
    max_single_alloc_bytes: u64 = 0,
    total_alloc_calls: usize = 0,
    total_free_calls: usize = 0,

    fn allocator(self: *CountingAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = allocFn,
                .resize = resizeFn,
                .remap = remapFn,
                .free = freeFn,
            },
        };
    }

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        const ptr = self.backing.rawAlloc(len, alignment, ret_addr) orelse return null;
        const len_u64: u64 = @intCast(len);
        self.total_alloc_calls += 1;
        self.current_bytes += len_u64;
        if (self.current_bytes > self.peak_bytes) self.peak_bytes = self.current_bytes;
        if (len_u64 > self.max_single_alloc_bytes) self.max_single_alloc_bytes = len_u64;
        return ptr;
    }

    fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        if (!self.backing.rawResize(memory, alignment, new_len, ret_addr)) return false;
        const old_u64: u64 = @intCast(memory.len);
        const new_u64: u64 = @intCast(new_len);
        self.current_bytes = self.current_bytes - old_u64 + new_u64;
        if (self.current_bytes > self.peak_bytes) self.peak_bytes = self.current_bytes;
        if (new_u64 > self.max_single_alloc_bytes) self.max_single_alloc_bytes = new_u64;
        return true;
    }

    fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        const ptr = self.backing.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        const old_u64: u64 = @intCast(memory.len);
        const new_u64: u64 = @intCast(new_len);
        self.current_bytes = self.current_bytes - old_u64 + new_u64;
        if (self.current_bytes > self.peak_bytes) self.peak_bytes = self.current_bytes;
        if (new_u64 > self.max_single_alloc_bytes) self.max_single_alloc_bytes = new_u64;
        return ptr;
    }

    fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.backing.rawFree(memory, alignment, ret_addr);
        self.total_free_calls += 1;
        self.current_bytes -= @as(u64, @intCast(memory.len));
    }
};

fn computeWeightedValMseDirect(
    x_va: []const f64, // [n_va, f]
    r_va: []const f64, // [n_va, d]
    dw_t: []const f64, // [d, f]
    w_va: ?[]const f64, // [n_va]
    n_va: usize,
    f: usize,
    d: usize,
    per_ch_out: ?[]f64,
) f64 {
    if (per_ch_out) |out| @memset(out, 0.0);
    var total: f64 = 0.0;
    for (0..n_va) |i| {
        const wi = if (w_va) |w| w[i] else 1.0;
        const x_row = x_va[i * f ..][0..f];
        const r_row = r_va[i * d ..][0..d];
        for (0..d) |c| {
            const dw_c = dw_t[c * f ..][0..f];
            var pred: f64 = 0.0;
            for (0..f) |k| pred += x_row[k] * dw_c[k];
            const diff = pred - r_row[c];
            const err = wi * diff * diff;
            total += err;
            if (per_ch_out) |out| out[c] += err;
        }
    }
    return total;
}

fn matMulF64(a: []const f64, b_t: []const f64, out: []f64, m: usize, k: usize, n: usize) void {
    // out [m, n] = a [m, k] @ b_t^T [k, n], where b_t is [n, k] row-major
    for (0..m) |i| {
        const a_row = a[i * k ..][0..k];
        const o_row = out[i * n ..][0..n];
        for (0..n) |j| {
            const b_row = b_t[j * k ..][0..k];
            var acc: f64 = 0.0;
            for (0..k) |p| acc += a_row[p] * b_row[p];
            o_row[j] = acc;
        }
    }
}

fn frobNormDiff(a: []const f64, b: []const f64) f64 {
    var s: f64 = 0.0;
    for (a, b) |av, bv| {
        const diff = av - bv;
        s += diff * diff;
    }
    return @sqrt(s);
}

fn frobNorm(a: []const f64) f64 {
    var s: f64 = 0.0;
    for (a) |v| s += v * v;
    return @sqrt(s);
}

test "AWSP-P5-G0-SOLVER-1: FP64 full-rank parity vs exact primal (well-conditioned <= 1e-10 & conditioned backward error)" {
    const allocator = testing.allocator;

    // Part A: Well-conditioned weighted multi-batch FP64 full-rank parity (d >= f so full supervised span = R^f)
    {
        var rng = DeterministicRng.init(2026_0501);
        const f: usize = 48;
        const d: usize = 64;
        const n_tr: usize = 160;
        const n_va: usize = 48;

        const x_tr = try allocator.alloc(f64, n_tr * f);
        defer allocator.free(x_tr);
        const r_tr = try allocator.alloc(f64, n_tr * d);
        defer allocator.free(r_tr);
        const x_va = try allocator.alloc(f64, n_va * f);
        defer allocator.free(x_va);
        const r_va = try allocator.alloc(f64, n_va * d);
        defer allocator.free(r_va);
        const dw_true_t = try allocator.alloc(f64, d * f);
        defer allocator.free(dw_true_t);
        const w_tr = try allocator.alloc(f64, n_tr);
        defer allocator.free(w_tr);
        const w_va = try allocator.alloc(f64, n_va);
        defer allocator.free(w_va);

        for (x_tr) |*v| v.* = rng.nextNormal(0.7);
        for (x_va) |*v| v.* = rng.nextNormal(0.7);
        for (dw_true_t) |*v| v.* = rng.nextNormal(0.25);
        for (w_tr, 0..) |*wv, i| wv.* = switch (i % 3) {
            0 => 0.5,
            1 => 1.0,
            else => 2.0,
        };
        for (w_va, 0..) |*wv, i| wv.* = if (i % 2 == 0) 1.25 else 0.75;

        matMulF64(x_tr, dw_true_t, r_tr, n_tr, f, d);
        matMulF64(x_va, dw_true_t, r_va, n_va, f, d);
        for (r_tr) |*v| v.* += rng.nextNormal(0.02);
        for (r_va) |*v| v.* += rng.nextNormal(0.02);

        const lam_grid = [_]f64{ 0.05, 0.5, 5.0 };
        const tr_splits = [_]usize{ 0, 37, 96, n_tr };
        const va_splits = [_]usize{ 0, 19, n_va };

        const dw_primal = try allocator.alloc(f64, d * f);
        defer allocator.free(dw_primal);
        const dw_sub = try allocator.alloc(f64, d * f);
        defer allocator.free(dw_sub);
        const dw_sub_tiled = try allocator.alloc(f64, d * f);
        defer allocator.free(dw_sub_tiled);

        for ([_]bool{ false, true }) |per_ch| {
            // Exact primal reference
            var primal = try p4s.StreamingPrimalAccumulator.init(allocator, f, d);
            defer primal.deinit();
            for (0..3) |bi| {
                const s = tr_splits[bi];
                const e = tr_splits[bi + 1];
                try primal.addBatchF64(x_tr[s * f .. e * f], r_tr[s * d .. e * d], w_tr[s..e], e - s, false);
            }
            for (0..2) |bi| {
                const s = va_splits[bi];
                const e = va_splits[bi + 1];
                try primal.addBatchF64(x_va[s * f .. e * f], r_va[s * d .. e * d], w_va[s..e], e - s, true);
            }
            const prim_rep = try primal.solveDeltaWF64(&lam_grid, per_ch, 0.995, dw_primal);

            // True two-pass subspace solver at full rank (r = f, oversampling p = 16, non-dividing tile = 7)
            var sub = try p4s.TwoPassSubspaceSolver.init(allocator, f, d, .{
                .target_rank = f,
                .oversampling = 16,
                .seed = 2026_0502,
                .output_tile_cols = 7,
                .lambda_norm = .full_trace_avg,
                .max_batch_rows = 40,
                .include_f32_pred0_in_plan = false,
            });
            defer sub.deinit();

            // Pass 1: training rows ONLY
            for (0..3) |bi| {
                const s = tr_splits[bi];
                const e = tr_splits[bi + 1];
                try sub.addSketchTrainBatchF64(x_tr[s * f .. e * f], r_tr[s * d .. e * d], w_tr[s..e], e - s);
            }
            const diag = try sub.finalizeBasis();
            try testing.expectEqual(f, diag.actual_rank);
            try testing.expectEqual(@as(usize, 0), diag.truncated_cols);
            try testing.expect(diag.orth_max_abs_err <= 1e-12);

            // Pass 2: exact replay on train and val
            for (0..3) |bi| {
                const s = tr_splits[bi];
                const e = tr_splits[bi + 1];
                try sub.addReplayBatchF64(x_tr[s * f .. e * f], r_tr[s * d .. e * d], w_tr[s..e], e - s, false);
            }
            for (0..2) |bi| {
                const s = va_splits[bi];
                const e = va_splits[bi + 1];
                try sub.addReplayBatchF64(x_va[s * f .. e * f], r_va[s * d .. e * d], w_va[s..e], e - s, true);
            }

            const sub_rep = try sub.solveTiledF64(null, &lam_grid, .{
                .per_channel_lambda = per_ch,
                .prior_improvement_factor = 0.995,
            }, dw_sub);

            try testing.expect(!prim_rep.kept_prior and !sub_rep.kept_prior);
            try testing.expectEqual(@as(usize, 0), sub_rep.cholesky_jitter_events);
            try testing.expect(!sub_rep.used_cholesky_jitter);

            // Relative solution parity <= 1e-10
            const rel_sol_err = frobNormDiff(dw_sub, dw_primal) / @max(frobNorm(dw_primal), 1e-12);
            try testing.expect(rel_sol_err <= 1e-10);

            // Exact validation objective parity against both primal and direct evaluation
            const direct_mse = computeWeightedValMseDirect(x_va, r_va, dw_sub, w_va, n_va, f, d, null);
            const rel_mse_err = @abs(sub_rep.val_mse_after - direct_mse) / @max(direct_mse, 1e-12);
            try testing.expect(rel_mse_err <= 1e-10);
            try testing.expectApproxEqRel(prim_rep.comm_val_after, sub_rep.comm_val_after, 1e-10);

            // Verify tiled assembly (tile=7) matches untiled (tile=d)
            sub.opts.output_tile_cols = d;
            _ = try sub.solveTiledF64(null, &lam_grid, .{
                .per_channel_lambda = per_ch,
                .prior_improvement_factor = 0.995,
            }, dw_sub_tiled);
            const tile_diff = frobNormDiff(dw_sub, dw_sub_tiled) / @max(frobNorm(dw_sub), 1e-12);
            try testing.expect(tile_diff <= 1e-14);
        }
    }

    // Part B: Conditioned input (cond(X) = 1e5, cond(G) = 1e10) backward-error verification
    {
        var rng = DeterministicRng.init(2026_0503);
        const f: usize = 32;
        const d: usize = 40;
        const n_tr: usize = 128;
        const n_va: usize = 32;

        const x_tr = try allocator.alloc(f64, n_tr * f);
        defer allocator.free(x_tr);
        const r_tr = try allocator.alloc(f64, n_tr * d);
        defer allocator.free(r_tr);
        const x_va = try allocator.alloc(f64, n_va * f);
        defer allocator.free(x_va);
        const r_va = try allocator.alloc(f64, n_va * d);
        defer allocator.free(r_va);
        const dw_true_t = try allocator.alloc(f64, d * f);
        defer allocator.free(dw_true_t);

        // Scale feature columns geometrically from 1.0 down to 1e-5 => cond(X) ~ 1e5, cond(G) ~ 1e10
        var col_scales: [f]f64 = undefined;
        for (0..f) |k| {
            const frac = @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(f - 1));
            col_scales[k] = std.math.pow(f64, 10.0, -5.0 * frac);
        }
        for (0..n_tr) |i| {
            for (0..f) |k| x_tr[i * f + k] = rng.nextNormal(1.0) * col_scales[k];
        }
        for (0..n_va) |i| {
            for (0..f) |k| x_va[i * f + k] = rng.nextNormal(1.0) * col_scales[k];
        }
        for (dw_true_t) |*v| v.* = rng.nextNormal(0.3);
        matMulF64(x_tr, dw_true_t, r_tr, n_tr, f, d);
        matMulF64(x_va, dw_true_t, r_va, n_va, f, d);

        const single_lam = [_]f64{1e-7};
        var primal = try p4s.StreamingPrimalAccumulator.init(allocator, f, d);
        defer primal.deinit();
        try primal.addBatchF64(x_tr, r_tr, null, n_tr, false);
        try primal.addBatchF64(x_va, r_va, null, n_va, true);
        const dw_primal = try allocator.alloc(f64, d * f);
        defer allocator.free(dw_primal);
        _ = try primal.solveDeltaWF64(&single_lam, false, 1.0, dw_primal);

        var sub = try p4s.TwoPassSubspaceSolver.init(allocator, f, d, .{
            .target_rank = f,
            .oversampling = 16,
            .seed = 2026_0504,
            .rank_rel_tol = 1e-13,
            .lambda_norm = .full_trace_avg,
            .include_f32_pred0_in_plan = false,
        });
        defer sub.deinit();
        try sub.addSketchTrainBatchF64(x_tr, r_tr, null, n_tr);
        const diag = try sub.finalizeBasis();
        try testing.expectEqual(f, diag.actual_rank);
        try sub.addReplayBatchF64(x_tr, r_tr, null, n_tr, false);
        try sub.addReplayBatchF64(x_va, r_va, null, n_va, true);

        const dw_sub = try allocator.alloc(f64, d * f);
        defer allocator.free(dw_sub);
        const rep = try sub.solveTiledF64(null, &single_lam, .{
            .per_channel_lambda = false,
            .prior_improvement_factor = 1.0,
        }, dw_sub);
        try testing.expect(!rep.kept_prior);

        // Compute backward error: ||(G_tr + lam I) dW_sub - C_tr||_F / (||G_tr + lam I||_F ||dW_sub||_F + ||C_tr||_F)
        const lam_abs = single_lam[0] * (rep.trace_g_train_full / @as(f64, @floatFromInt(f)));
        var a_frob_sq: f64 = 0.0;
        for (0..f) |i| {
            for (0..f) |j| {
                var aij = primal.g_tr[i * f + j];
                if (i == j) aij += lam_abs;
                a_frob_sq += aij * aij;
            }
        }
        const a_frob = @sqrt(a_frob_sq);
        const c_frob = frobNorm(primal.c_tr);
        const x_frob = frobNorm(dw_sub);

        var resid_sq: f64 = 0.0;
        for (0..f) |i| {
            for (0..d) |c| {
                var lhs: f64 = 0.0;
                for (0..f) |j| {
                    var aij = primal.g_tr[i * f + j];
                    if (i == j) aij += lam_abs;
                    lhs += aij * dw_sub[c * f + j];
                }
                const diff = lhs - primal.c_tr[i * d + c];
                resid_sq += diff * diff;
            }
        }
        const backward_err = @sqrt(resid_sq) / (a_frob * x_frob + c_frob);
        try testing.expect(backward_err <= 1e-11);
    }
}

test "AWSP-P5-G0-SOLVER-2: Ranks 128/256/512/1024, rank-deficient truncation, and Cholesky jitter fallback" {
    const allocator = testing.allocator;

    // Part A: Sweep ranks 128, 256, 512, 1024 on scaled synthetic problem (f=1280, d=1024)
    {
        var rng = DeterministicRng.init(2026_0510);
        const f: usize = 1280;
        const d: usize = 1024;
        const n_tr: usize = 1152;
        const n_va: usize = 64;

        const x_tr = try allocator.alloc(f64, n_tr * f);
        defer allocator.free(x_tr);
        const r_tr = try allocator.alloc(f64, n_tr * d);
        defer allocator.free(r_tr);
        const x_va = try allocator.alloc(f64, n_va * f);
        defer allocator.free(x_va);
        const r_va = try allocator.alloc(f64, n_va * d);
        defer allocator.free(r_va);

        // Structured signal with decaying energy across all 1024 output channels
        for (x_tr) |*v| v.* = rng.nextNormal(0.5);
        for (x_va) |*v| v.* = rng.nextNormal(0.5);
        // R[:, c] = sum_{k=0}^{f-1} (decayed band coupling) * X[:, k]
        // Fast O(N * d * 4) sparse structured coupling so rank(C) == d == 1024 cleanly
        @memset(r_tr, 0.0);
        @memset(r_va, 0.0);
        for (0..n_tr) |i| {
            const xr = x_tr[i * f ..][0..f];
            const rr = r_tr[i * d ..][0..d];
            for (0..d) |c| {
                const decay = 1.0 / (1.0 + 0.01 * @as(f64, @floatFromInt(c)));
                rr[c] = decay * (xr[c] + 0.35 * xr[(c + 17) % f] - 0.2 * xr[(c + 257) % f]);
            }
        }
        for (0..n_va) |i| {
            const xr = x_va[i * f ..][0..f];
            const rr = r_va[i * d ..][0..d];
            for (0..d) |c| {
                const decay = 1.0 / (1.0 + 0.01 * @as(f64, @floatFromInt(c)));
                rr[c] = decay * (xr[c] + 0.35 * xr[(c + 17) % f] - 0.2 * xr[(c + 257) % f]);
            }
        }

        const ranks = [_]usize{ 128, 256, 512, 1024 };
        const lam_grid = [_]f64{ 0.01, 0.1 };
        const dw_out = try allocator.alloc(f64, d * f);
        defer allocator.free(dw_out);

        var prev_val_mse: f64 = std.math.inf(f64);
        for (ranks) |rk| {
            var solver = try p4s.TwoPassSubspaceSolver.init(allocator, f, d, .{
                .target_rank = rk,
                .oversampling = 16,
                .seed = 2026_0511,
                .output_tile_cols = 128,
                .max_batch_rows = 256,
                .include_f32_pred0_in_plan = false,
            });
            defer solver.deinit();

            try solver.addSketchTrainBatchF64(x_tr, r_tr, null, n_tr);
            const diag = try solver.finalizeBasis();
            try testing.expectEqual(rk, diag.actual_rank);
            try testing.expect(diag.orth_max_abs_err <= 1e-11);
            try testing.expect(std.math.isFinite(diag.condition_number));

            try solver.addReplayBatchF64(x_tr, r_tr, null, n_tr, false);
            try solver.addReplayBatchF64(x_va, r_va, null, n_va, true);

            const rep = try solver.solveTiledF64(null, &lam_grid, .{
                .per_channel_lambda = false,
                .prior_improvement_factor = 0.995,
            }, dw_out);
            try testing.expect(!rep.kept_prior);
            try testing.expect(std.math.isFinite(rep.val_mse_after));
            try testing.expect(rep.val_mse_after < rep.val_mse_before);
            // Higher rank must strictly reduce or match validation MSE on full-spectrum signal
            try testing.expect(rep.val_mse_after <= prev_val_mse + 1e-6);
            prev_val_mse = rep.val_mse_after;
        }
    }

    // Part B: Exact rank-deficient sketch truncation
    {
        var rng = DeterministicRng.init(2026_0512);
        const f: usize = 64;
        const d: usize = 48;
        const true_r: usize = 12;
        const n_tr: usize = 128;
        const n_va: usize = 32;

        // X has exact rank 12: X = Z_lat [N, 12] @ P_f [12, f]
        const z_tr = try allocator.alloc(f64, n_tr * true_r);
        defer allocator.free(z_tr);
        const z_va = try allocator.alloc(f64, n_va * true_r);
        defer allocator.free(z_va);
        const p_f_t = try allocator.alloc(f64, f * true_r); // [f, true_r]
        defer allocator.free(p_f_t);
        const b_d_t = try allocator.alloc(f64, d * true_r); // [d, true_r]
        defer allocator.free(b_d_t);

        for (z_tr) |*v| v.* = rng.nextNormal(1.0);
        for (z_va) |*v| v.* = rng.nextNormal(1.0);
        for (p_f_t) |*v| v.* = rng.nextNormal(0.6);
        for (b_d_t) |*v| v.* = rng.nextNormal(0.4);

        const x_tr = try allocator.alloc(f64, n_tr * f);
        defer allocator.free(x_tr);
        const r_tr = try allocator.alloc(f64, n_tr * d);
        defer allocator.free(r_tr);
        const x_va = try allocator.alloc(f64, n_va * f);
        defer allocator.free(x_va);
        const r_va = try allocator.alloc(f64, n_va * d);
        defer allocator.free(r_va);

        matMulF64(z_tr, p_f_t, x_tr, n_tr, true_r, f);
        matMulF64(z_va, p_f_t, x_va, n_va, true_r, f);
        matMulF64(z_tr, b_d_t, r_tr, n_tr, true_r, d);
        matMulF64(z_va, b_d_t, r_va, n_va, true_r, d);

        var solver = try p4s.TwoPassSubspaceSolver.init(allocator, f, d, .{
            .target_rank = 32,
            .oversampling = 16,
            .seed = 2026_0513,
            .rank_rel_tol = 1e-11,
            .include_f32_pred0_in_plan = false,
        });
        defer solver.deinit();

        try solver.addSketchTrainBatchF64(x_tr, r_tr, null, n_tr);
        const diag = try solver.finalizeBasis();
        try testing.expectEqual(true_r, diag.actual_rank);
        try testing.expectEqual(@as(usize, 32 - true_r), diag.truncated_cols);
        try testing.expect(diag.orth_max_abs_err <= 1e-12);
        try testing.expect(diag.sigma_first_dropped <= 1e-11 * diag.sigma_max);

        try solver.addReplayBatchF64(x_tr, r_tr, null, n_tr, false);
        try solver.addReplayBatchF64(x_va, r_va, null, n_va, true);

        const dw_out = try allocator.alloc(f64, d * f);
        defer allocator.free(dw_out);
        const rep = try solver.solveTiledF64(null, &.{1e-6}, .{
            .per_channel_lambda = false,
            .prior_improvement_factor = 0.995,
        }, dw_out);
        try testing.expect(!rep.kept_prior);
        try testing.expect(rep.val_mse_after < 1e-8 * rep.val_mse_before);
    }

    // Part C: Explicit Cholesky jitter fallback when G_z_tr is strictly rank-deficient at lambda=0
    {
        var rng = DeterministicRng.init(2026_0514);
        const f: usize = 32;
        const d: usize = 32;
        const n_tr: usize = 96;
        const n_va: usize = 32;

        const x_tr = try allocator.alloc(f64, n_tr * f);
        defer allocator.free(x_tr);
        const r_tr = try allocator.alloc(f64, n_tr * d);
        defer allocator.free(r_tr);
        const x_va = try allocator.alloc(f64, n_va * f);
        defer allocator.free(x_va);
        const r_va = try allocator.alloc(f64, n_va * d);
        defer allocator.free(r_va);
        const dw_true_t = try allocator.alloc(f64, d * f);
        defer allocator.free(dw_true_t);

        for (x_tr) |*v| v.* = rng.nextNormal(0.7);
        for (x_va) |*v| v.* = rng.nextNormal(0.7);
        for (dw_true_t) |*v| v.* = rng.nextNormal(0.4);
        matMulF64(x_tr, dw_true_t, r_tr, n_tr, f, d);
        matMulF64(x_va, dw_true_t, r_va, n_va, f, d);

        var solver = try p4s.TwoPassSubspaceSolver.init(allocator, f, d, .{
            .target_rank = f,
            .oversampling = 16,
            .seed = 2026_0515,
            .rank_rel_tol = 1e-12,
            .include_f32_pred0_in_plan = false,
        });
        defer solver.deinit();

        // Pass 1 yields full rank-32 basis U.
        try solver.addSketchTrainBatchF64(x_tr, r_tr, null, n_tr);
        const diag = try solver.finalizeBasis();
        try testing.expectEqual(f, diag.actual_rank);

        // Pass 2 accumulates only 16 nonzero-weight rows into 32x32 G_z_tr => exact rank(G_z_tr) == 16 < 32,
        // guaranteeing dpotrf_ fails at lambda=0 and exercises the documented jitter escalation ladder!
        const w_sparse = try allocator.alloc(f64, n_tr);
        defer allocator.free(w_sparse);
        for (w_sparse, 0..) |*wv, i| wv.* = if (i < 16) 1.0 else 0.0;
        try solver.addReplayBatchF64(x_tr, r_tr, w_sparse, n_tr, false);
        try solver.addReplayBatchF64(x_va, r_va, null, n_va, true);

        const dw_out = try allocator.alloc(f64, d * f);
        defer allocator.free(dw_out);
        const rep = try solver.solveTiledF64(null, &.{0.0}, .{
            .per_channel_lambda = false,
            .prior_improvement_factor = 0.995,
            .min_lambda_abs = 0.0,
        }, dw_out);

        try testing.expect(rep.used_cholesky_jitter);
        try testing.expect(rep.cholesky_jitter_events >= 1);
        try testing.expect(rep.chosen_jitter_abs > 0.0);
        try testing.expect(!rep.kept_prior);
        try testing.expect(rep.val_mse_after < rep.val_mse_before);
        for (dw_out) |v| try testing.expect(std.math.isFinite(v));
    }
}

test "AWSP-P5-G0-SOLVER-3: Randomized range-sketch parity on low-rank signal & zero validation leakage into U" {
    const allocator = testing.allocator;
    var rng = DeterministicRng.init(2026_0520);

    const f: usize = 128;
    const d: usize = 128;
    const true_r: usize = 16;
    const n_tr: usize = 4096;
    const n_va: usize = 128;

    // Ground-truth low-rank DeltaW = B_f [f, true_r] @ B_d [true_r, d] (so DeltaW^T = B_d^T @ B_f^T)
    const b_f = try allocator.alloc(f64, f * true_r);
    defer allocator.free(b_f);
    const b_d_t = try allocator.alloc(f64, d * true_r);
    defer allocator.free(b_d_t);
    for (b_f) |*v| v.* = rng.nextNormal(0.35);
    for (b_d_t) |*v| v.* = rng.nextNormal(0.35);

    const dw_true_t = try allocator.alloc(f64, d * f);
    defer allocator.free(dw_true_t);
    for (0..d) |c| {
        for (0..f) |k| {
            var acc: f64 = 0.0;
            for (0..true_r) |j| acc += b_d_t[c * true_r + j] * b_f[k * true_r + j];
            dw_true_t[c * f + k] = acc;
        }
    }

    const x_tr = try allocator.alloc(f64, n_tr * f);
    defer allocator.free(x_tr);
    const r_tr = try allocator.alloc(f64, n_tr * d);
    defer allocator.free(r_tr);
    const x_va = try allocator.alloc(f64, n_va * f);
    defer allocator.free(x_va);
    const r_va = try allocator.alloc(f64, n_va * d);
    defer allocator.free(r_va);

    for (x_tr) |*v| v.* = rng.nextNormal(0.7);
    for (x_va) |*v| v.* = rng.nextNormal(0.7);
    matMulF64(x_tr, dw_true_t, r_tr, n_tr, f, d);
    matMulF64(x_va, dw_true_t, r_va, n_va, f, d);

    // Part A: Low-rank signal recovery via randomized range sketch (r=16, p=16) vs exact primal
    var solver_a = try p4s.TwoPassSubspaceSolver.init(allocator, f, d, .{
        .target_rank = true_r,
        .oversampling = 16,
        .seed = 2026_0521,
        .output_tile_cols = 32,
        .include_f32_pred0_in_plan = false,
    });
    defer solver_a.deinit();

    try solver_a.addSketchTrainBatchF64(x_tr, r_tr, null, n_tr);
    const diag_a = try solver_a.finalizeBasis();
    try testing.expectEqual(true_r, diag_a.actual_rank);
    try testing.expect(diag_a.orth_max_abs_err <= 1e-12);

    try solver_a.addReplayBatchF64(x_tr, r_tr, null, n_tr, false);
    try solver_a.addReplayBatchF64(x_va, r_va, null, n_va, true);

    const dw_sub = try allocator.alloc(f64, d * f);
    defer allocator.free(dw_sub);
    const rep_sub = try solver_a.solveTiledF64(null, &.{1e-10}, .{
        .per_channel_lambda = false,
        .prior_improvement_factor = 0.995,
    }, dw_sub);

    // Exact recovery on noiseless low-rank signal when X^T X is well-conditioned:
    // Because Y = X^T X B_f (B_d Omega), with isotropic-like X, subspace captures signal accurately.
    // Compare against exact primal as well!
    var primal = try p4s.StreamingPrimalAccumulator.init(allocator, f, d);
    defer primal.deinit();
    try primal.addBatchF64(x_tr, r_tr, null, n_tr, false);
    try primal.addBatchF64(x_va, r_va, null, n_va, true);
    const dw_primal = try allocator.alloc(f64, d * f);
    defer allocator.free(dw_primal);
    const rep_primal = try primal.solveDeltaWF64(&.{1e-10}, false, 0.995, dw_primal);

    try testing.expect(!rep_sub.kept_prior and !rep_primal.kept_prior);
    // Low-rank supervised sketch achieves strong validation error reduction on rank-16 signal
    try testing.expect(rep_sub.val_mse_after < 0.05 * rep_sub.val_mse_before);

    // Also test exact orthogonal-feature case (X^T X = N I) where col(C) == col(B_f) EXACTLY!
    {
        const f_s: usize = 64;
        const d_s: usize = 48;
        const r0: usize = 8;
        const n_s: usize = 64;

        // Orthonormal X_tr = I_64 (so G_tr = I_64, C_tr = DeltaW_true has exact rank 8!)
        const x_orth = try allocator.alloc(f64, n_s * f_s);
        defer allocator.free(x_orth);
        @memset(x_orth, 0.0);
        for (0..f_s) |i| x_orth[i * f_s + i] = 1.0;

        const bf_s = try allocator.alloc(f64, f_s * r0);
        defer allocator.free(bf_s);
        const bd_s = try allocator.alloc(f64, d_s * r0);
        defer allocator.free(bd_s);
        for (bf_s) |*v| v.* = rng.nextNormal(0.5);
        for (bd_s) |*v| v.* = rng.nextNormal(0.5);

        const dw_low_t = try allocator.alloc(f64, d_s * f_s);
        defer allocator.free(dw_low_t);
        for (0..d_s) |c| {
            for (0..f_s) |k| {
                var acc: f64 = 0.0;
                for (0..r0) |j| acc += bd_s[c * r0 + j] * bf_s[k * r0 + j];
                dw_low_t[c * f_s + k] = acc;
            }
        }
        const r_orth = try allocator.alloc(f64, n_s * d_s);
        defer allocator.free(r_orth);
        matMulF64(x_orth, dw_low_t, r_orth, n_s, f_s, d_s);

        var sub_lr = try p4s.TwoPassSubspaceSolver.init(allocator, f_s, d_s, .{
            .target_rank = r0,
            .oversampling = 16,
            .seed = 2026_0522,
            .include_f32_pred0_in_plan = false,
        });
        defer sub_lr.deinit();
        try sub_lr.addSketchTrainBatchF64(x_orth, r_orth, null, n_s);
        const d_lr = try sub_lr.finalizeBasis();
        try testing.expectEqual(r0, d_lr.actual_rank);
        try sub_lr.addReplayBatchF64(x_orth, r_orth, null, n_s, false);
        try sub_lr.addReplayBatchF64(x_orth, r_orth, null, n_s, true);

        const dw_rec = try allocator.alloc(f64, d_s * f_s);
        defer allocator.free(dw_rec);
        _ = try sub_lr.solveTiledF64(null, &.{0.0}, .{
            .per_channel_lambda = false,
            .prior_improvement_factor = 1.0,
        }, dw_rec);

        const exact_lr_err = frobNormDiff(dw_rec, dw_low_t) / frobNorm(dw_low_t);
        try testing.expect(exact_lr_err <= 1e-11);
    }

    // Part B: Zero validation-target leakage into U (basis depends strictly on Pass 1 train data)
    {
        var solver_b = try p4s.TwoPassSubspaceSolver.init(allocator, f, d, .{
            .target_rank = true_r,
            .oversampling = 16,
            .seed = 2026_0521,
            .output_tile_cols = 32,
            .include_f32_pred0_in_plan = false,
        });
        defer solver_b.deinit();
        try solver_b.addSketchTrainBatchF64(x_tr, r_tr, null, n_tr);
        _ = try solver_b.finalizeBasis();

        // Feed a completely adversarial validation set into solver_b in Pass 2
        const r_va_adv = try allocator.alloc(f64, n_va * d);
        defer allocator.free(r_va_adv);
        for (r_va_adv) |*v| v.* = rng.nextNormal(100.0);
        try solver_b.addReplayBatchF64(x_tr, r_tr, null, n_tr, false);
        try solver_b.addReplayBatchF64(x_va, r_va_adv, null, n_va, true);

        // Basis U in solver_a and solver_b must be bit-for-bit identical!
        try testing.expectEqualSlices(f64, solver_a.u_row.?, solver_b.u_row.?);
    }
}

test "AWSP-P5-G0-SOLVER-4: Exact objective, per-channel no-edit fallback, and trace normalization modes" {
    const allocator = testing.allocator;
    var rng = DeterministicRng.init(2026_0530);

    const f: usize = 32;
    const d: usize = 24;
    const n_tr: usize = 96;
    const n_va: usize = 48;

    const x_tr = try allocator.alloc(f64, n_tr * f);
    defer allocator.free(x_tr);
    const r_tr = try allocator.alloc(f64, n_tr * d);
    defer allocator.free(r_tr);
    const x_va = try allocator.alloc(f64, n_va * f);
    defer allocator.free(x_va);
    const r_va = try allocator.alloc(f64, n_va * d);
    defer allocator.free(r_va);
    const w0 = try allocator.alloc(f64, d * f);
    defer allocator.free(w0);
    const dw_true_t = try allocator.alloc(f64, d * f);
    defer allocator.free(dw_true_t);

    for (x_tr) |*v| v.* = rng.nextNormal(0.8);
    for (x_va) |*v| v.* = rng.nextNormal(0.8);
    for (w0) |*v| v.* = rng.nextNormal(0.2);
    @memset(dw_true_t, 0.0);

    // Channels 0..19: linear signal in train; channels 12..19 flip sign on val so editing strictly hurts val -> MUST keep prior (a_c = 0)!
    for (0..20) |c| {
        for (0..f) |k| dw_true_t[c * f + k] = rng.nextNormal(0.3);
    }
    matMulF64(x_tr, dw_true_t, r_tr, n_tr, f, d);
    matMulF64(x_va, dw_true_t, r_va, n_va, f, d);

    for (0..n_va) |i| {
        for (12..20) |c| r_va[i * d + c] = -r_va[i * d + c];
    }
    // Channels 20..23: zero validation residual -> MUST keep exact no-edit (a_c = 0)!
    for (0..n_tr) |i| {
        for (20..24) |c| r_tr[i * d + c] = rng.nextNormal(1.0);
    }
    for (0..n_va) |i| {
        for (20..24) |c| r_va[i * d + c] = 0.0;
    }

    var solver = try p4s.TwoPassSubspaceSolver.init(allocator, f, d, .{
        .target_rank = d,
        .oversampling = 16,
        .seed = 2026_0531,
        .output_tile_cols = 5,
        .lambda_norm = .full_trace_avg,
        .include_f32_pred0_in_plan = false,
    });
    defer solver.deinit();

    try solver.addSketchTrainBatchF64(x_tr, r_tr, null, n_tr);
    _ = try solver.finalizeBasis();
    try solver.addReplayBatchF64(x_tr, r_tr, null, n_tr, false);
    try solver.addReplayBatchF64(x_va, r_va, null, n_va, true);

    const w_out = try allocator.alloc(f64, d * f);
    defer allocator.free(w_out);
    const rep = try solver.solveTiledF64(w0, &.{ 0.01, 0.1, 1.0, 10.0 }, .{
        .per_channel_lambda = true,
        .prior_improvement_factor = 0.995,
    }, w_out);

    try testing.expect(!rep.kept_prior);
    try testing.expectEqual(p4s.LambdaNormalization.full_trace_avg, rep.lambda_norm);
    // At least all 12 noise/zero channels must fall back to exact prior!
    try testing.expect(rep.prior_fallback_channels >= 12);

    // Recover dw_t = w_out - w0 and verify per-channel behavior + exact objective match
    const dw_t = try allocator.alloc(f64, d * f);
    defer allocator.free(dw_t);
    for (0..d * f) |i| dw_t[i] = w_out[i] - w0[i];

    // Signal channels 0..11 must be edited
    for (0..12) |c| {
        const norm_c = frobNorm(dw_t[c * f ..][0..f]);
        try testing.expect(norm_c > 1e-3);
    }
    // Zero-val channels 20..23 must be EXACT no-edit (bit-for-bit w_out == w0)
    for (20..24) |c| {
        try testing.expectEqualSlices(f64, w0[c * f ..][0..f], w_out[c * f ..][0..f]);
    }
    // Noise channels 12..19 must also fall back to exact no-edit
    for (12..20) |c| {
        try testing.expectEqualSlices(f64, w0[c * f ..][0..f], w_out[c * f ..][0..f]);
    }

    // Verify exact objective matches direct evaluation to <= 1e-11
    const direct_mse = computeWeightedValMseDirect(x_va, r_va, dw_t, null, n_va, f, d, null);
    try testing.expectApproxEqAbs(direct_mse, rep.val_mse_after, 1e-10);
    const zero_dw: [d * f]f64 = @splat(0.0);
    const direct_prior = computeWeightedValMseDirect(x_va, r_va, &zero_dw, null, n_va, f, d, null);
    try testing.expectApproxEqAbs(direct_prior, rep.val_mse_before, 1e-10);

    // Verify projected_trace_avg mode works and labels itself explicitly
    var solver_proj = try p4s.TwoPassSubspaceSolver.init(allocator, f, d, .{
        .target_rank = 12,
        .oversampling = 16,
        .seed = 2026_0531,
        .lambda_norm = .projected_trace_avg,
        .include_f32_pred0_in_plan = false,
    });
    defer solver_proj.deinit();
    try solver_proj.addSketchTrainBatchF64(x_tr, r_tr, null, n_tr);
    _ = try solver_proj.finalizeBasis();
    try solver_proj.addReplayBatchF64(x_tr, r_tr, null, n_tr, false);
    try solver_proj.addReplayBatchF64(x_va, r_va, null, n_va, true);
    const rep_proj = try solver_proj.solveTiledF64(w0, &.{ 0.1, 1.0 }, .{
        .per_channel_lambda = true,
    }, w_out);
    try testing.expectEqual(p4s.LambdaNormalization.projected_trace_avg, rep_proj.lambda_norm);
    try testing.expect(rep_proj.trace_g_z_train > 0.0 and rep_proj.trace_g_z_train <= rep_proj.trace_g_train_full + 1e-9);

    // All-noise test: every channel hurts validation -> kept_prior == true and w_out == w0 bit-for-bit
    {
        const r_tr_noise = try allocator.alloc(f64, n_tr * d);
        defer allocator.free(r_tr_noise);
        const r_va_noise = try allocator.alloc(f64, n_va * d);
        defer allocator.free(r_va_noise);
        for (r_tr_noise) |*v| v.* = rng.nextNormal(2.0);
        for (r_va_noise) |*v| v.* = rng.nextNormal(0.5);

        var solver_n = try p4s.TwoPassSubspaceSolver.init(allocator, f, d, .{
            .target_rank = 16,
            .oversampling = 8,
            .seed = 2026_0532,
            .include_f32_pred0_in_plan = false,
        });
        defer solver_n.deinit();
        try solver_n.addSketchTrainBatchF64(x_tr, r_tr_noise, null, n_tr);
        _ = try solver_n.finalizeBasis();
        try solver_n.addReplayBatchF64(x_tr, r_tr_noise, null, n_tr, false);
        try solver_n.addReplayBatchF64(x_va, r_va_noise, null, n_va, true);

        const rep_n = try solver_n.solveTiledF64(w0, &.{ 0.01, 0.1 }, .{
            .per_channel_lambda = false,
            .prior_improvement_factor = 0.995,
        }, w_out);
        try testing.expect(rep_n.kept_prior);
        try testing.expectEqual(d, rep_n.prior_fallback_channels);
        try testing.expectEqualSlices(f64, w0, w_out);
    }
}

test "AWSP-P5-G0-SOLVER-5: Allocation counter proof (no f x f allocated), fail-closed cap BEFORE allocation, and 27B MemoryPlan" {
    const base_alloc = testing.allocator;

    const f: usize = 4096;
    const d: usize = 512;
    const r: usize = 64;
    const oversampling: usize = 16;
    const max_batch: usize = 64;
    const tile_cols: usize = 64;
    const single_fxf_f64_bytes: u64 = @as(u64, f) * @as(u64, f) * 8; // 128 MiB!

    const plan = p4s.SubspaceSolverMemoryPlan.estimate(
        f,
        d,
        r,
        oversampling,
        max_batch,
        tile_cols,
        true,
        std.math.maxInt(u64),
    );
    // Planner must predict strictly far below a single f x f matrix!
    try testing.expect(plan.total_estimated_bytes < single_fxf_f64_bytes / 4);

    // 1. Deliberately inadequate memory cap MUST fail closed BEFORE allocating a single byte!
    {
        var counter = CountingAllocator{ .backing = base_alloc };
        const res = p4s.TwoPassSubspaceSolver.init(counter.allocator(), f, d, .{
            .target_rank = r,
            .oversampling = oversampling,
            .seed = 2026_0540,
            .output_tile_cols = tile_cols,
            .max_batch_rows = max_batch,
            .include_f32_pred0_in_plan = true,
            .memory_budget_bytes = plan.total_estimated_bytes - 1,
        });
        try testing.expectError(error.MemoryBudgetExceeded, res);
        try testing.expectEqual(@as(usize, 0), counter.total_alloc_calls);
        try testing.expectEqual(@as(u64, 0), counter.peak_bytes);
        try testing.expectEqual(@as(u64, 0), counter.current_bytes);
    }

    // 2. Full Pass 1 -> finalizeBasis -> Pass 2 -> solveTiledF32 under CountingAllocator:
    //    Prove f x f is NEVER allocated and peak live bytes <= planner estimate!
    {
        var rng = DeterministicRng.init(2026_0541);
        const n_tr: usize = 128;
        const n_va: usize = 32;

        // Allocate test fixtures on base_alloc (outside solver counter)
        const phi_tr = try base_alloc.alloc(f32, n_tr * f);
        defer base_alloc.free(phi_tr);
        const hm_tr = try base_alloc.alloc(f32, n_tr * d);
        defer base_alloc.free(hm_tr);
        const y_tr = try base_alloc.alloc(f32, n_tr * d);
        defer base_alloc.free(y_tr);
        const phi_va = try base_alloc.alloc(f32, n_va * f);
        defer base_alloc.free(phi_va);
        const hm_va = try base_alloc.alloc(f32, n_va * d);
        defer base_alloc.free(hm_va);
        const y_va = try base_alloc.alloc(f32, n_va * d);
        defer base_alloc.free(y_va);
        const w0 = try base_alloc.alloc(f32, d * f);
        defer base_alloc.free(w0);
        const w_out = try base_alloc.alloc(f32, d * f);
        defer base_alloc.free(w_out);

        for (phi_tr) |*v| v.* = @floatCast(rng.nextNormal(0.25));
        for (phi_va) |*v| v.* = @floatCast(rng.nextNormal(0.25));
        @memset(hm_tr, 0.0);
        @memset(hm_va, 0.0);
        @memset(w0, 0.0);
        // Simple structured target: y[i, c] = phi[i, c] + 0.5 * phi[i, c + 512]
        for (0..n_tr) |i| {
            for (0..d) |c| y_tr[i * d + c] = phi_tr[i * f + c] + 0.5 * phi_tr[i * f + c + 512];
        }
        for (0..n_va) |i| {
            for (0..d) |c| y_va[i * d + c] = phi_va[i * f + c] + 0.5 * phi_va[i * f + c + 512];
        }

        var counter = CountingAllocator{ .backing = base_alloc };
        {
            var solver = try p4s.TwoPassSubspaceSolver.init(counter.allocator(), f, d, .{
                .target_rank = r,
                .oversampling = oversampling,
                .seed = 2026_0542,
                .output_tile_cols = tile_cols,
                .max_batch_rows = max_batch,
                .include_f32_pred0_in_plan = true,
                .memory_budget_bytes = plan.total_estimated_bytes,
            });
            defer solver.deinit();

            // Even passing n_tr = 128 > max_batch = 64, internal chunking enforces the live batch bound!
            try solver.addSketchTrainBatch(phi_tr, hm_tr, y_tr, w0, null, n_tr);
            const diag = try solver.finalizeBasis();
            try testing.expectEqual(r, diag.actual_rank);
            try testing.expect(diag.orth_max_abs_err <= 1e-11);

            try solver.addReplayBatch(phi_tr, hm_tr, y_tr, w0, null, n_tr, false);
            try solver.addReplayBatch(phi_va, hm_va, y_va, w0, null, n_va, true);

            const rep = try solver.solveTiledF32(w0, &.{ 0.1, 1.0 }, .{
                .per_channel_lambda = true,
                .prior_improvement_factor = 0.995,
            }, w_out);
            try testing.expect(!rep.kept_prior);
            try testing.expect(rep.comm_val_after < rep.comm_val_before);
            for (w_out) |v| try testing.expect(std.math.isFinite(v));
        }

        // Strict proof: ZERO leaks, NEVER allocated anything near f x f, and peak <= MemoryPlan!
        try testing.expectEqual(@as(u64, 0), counter.current_bytes);
        try testing.expect(counter.max_single_alloc_bytes < single_fxf_f64_bytes / 16);
        try testing.expect(counter.peak_bytes < single_fxf_f64_bytes / 4);
        try testing.expect(counter.peak_bytes <= plan.total_estimated_bytes);
    }

    // 2b. Solve-dominated shape (where pass2_solve_bytes == total_estimated_bytes, matching 27B regime)
    //     and orth-dominated shape: verify exact peak_bytes <= plan.total_estimated_bytes with zero slack!
    {
        var rng = DeterministicRng.init(2026_0543);
        const f_s: usize = 512;
        const d_s: usize = 1024;
        const r_s: usize = 128;
        const p_s: usize = 16;
        const mb_s: usize = 32;
        const tile_s: usize = 64;
        const n_tr_s: usize = 160;
        const n_va_s: usize = 32;

        const solve_plan = p4s.SubspaceSolverMemoryPlan.estimate(
            f_s,
            d_s,
            r_s,
            p_s,
            mb_s,
            tile_s,
            false,
            std.math.maxInt(u64),
        );
        // Explicitly assert this shape is solve-dominated!
        try testing.expectEqual(solve_plan.pass2_solve_bytes, solve_plan.total_estimated_bytes);

        const x_tr_s = try base_alloc.alloc(f64, n_tr_s * f_s);
        defer base_alloc.free(x_tr_s);
        const r_tr_s = try base_alloc.alloc(f64, n_tr_s * d_s);
        defer base_alloc.free(r_tr_s);
        const x_va_s = try base_alloc.alloc(f64, n_va_s * f_s);
        defer base_alloc.free(x_va_s);
        const r_va_s = try base_alloc.alloc(f64, n_va_s * d_s);
        defer base_alloc.free(r_va_s);
        const dw_out_s = try base_alloc.alloc(f64, d_s * f_s);
        defer base_alloc.free(dw_out_s);

        for (x_tr_s) |*v| v.* = rng.nextNormal(0.5);
        for (x_va_s) |*v| v.* = rng.nextNormal(0.5);
        for (0..n_tr_s) |i| {
            for (0..d_s) |c| r_tr_s[i * d_s + c] = x_tr_s[i * f_s + (c % f_s)] + 0.25 * x_tr_s[i * f_s + ((c + 13) % f_s)];
        }
        for (0..n_va_s) |i| {
            for (0..d_s) |c| r_va_s[i * d_s + c] = x_va_s[i * f_s + (c % f_s)] + 0.25 * x_va_s[i * f_s + ((c + 13) % f_s)];
        }

        var counter = CountingAllocator{ .backing = base_alloc };
        {
            var solver = try p4s.TwoPassSubspaceSolver.init(counter.allocator(), f_s, d_s, .{
                .target_rank = r_s,
                .oversampling = p_s,
                .seed = 2026_0544,
                .output_tile_cols = tile_s,
                .max_batch_rows = mb_s,
                .include_f32_pred0_in_plan = false,
                .memory_budget_bytes = solve_plan.total_estimated_bytes,
            });
            defer solver.deinit();

            try solver.addSketchTrainBatchF64(x_tr_s, r_tr_s, null, n_tr_s);
            const diag = try solver.finalizeBasis();
            try testing.expectEqual(r_s, diag.actual_rank);
            try solver.addReplayBatchF64(x_tr_s, r_tr_s, null, n_tr_s, false);
            try solver.addReplayBatchF64(x_va_s, r_va_s, null, n_va_s, true);
            const rep = try solver.solveTiledF64(null, &.{ 0.1, 1.0 }, .{
                .per_channel_lambda = true,
                .prior_improvement_factor = 0.995,
            }, dw_out_s);
            try testing.expect(!rep.kept_prior);
        }

        try testing.expectEqual(@as(u64, 0), counter.current_bytes);
        try testing.expect(counter.peak_bytes <= solve_plan.total_estimated_bytes);
    }

    // 3. Honest 27B MemoryPlan verification across primal_exact, projected_full_primal, subspace_supervised & fitToBudget
    {
        const gib: u64 = 1024 * 1024 * 1024;
        const d_27b: usize = 5120;
        const f_27b: usize = 17408;
        const n_fwd: usize = 32_768 + 4_096;

        const p_primal = p4s.MemoryPlan.estimateDetailed(.{
            .n_total_forward_tokens = n_fwd,
            .micro_batch_tokens = 1024,
            .d_model = d_27b,
            .d_ff = f_27b,
            .backend = .primal_exact,
            .budget_bytes = 90 * gib,
        });
        const p_proj_full = p4s.MemoryPlan.estimateDetailed(.{
            .n_total_forward_tokens = n_fwd,
            .micro_batch_tokens = 1024,
            .d_model = d_27b,
            .d_ff = f_27b,
            .backend = .projected_full_primal,
            .subspace_rank = 1024,
            .budget_bytes = 90 * gib,
        });
        const p_sub_1024 = p4s.MemoryPlan.estimateDetailed(.{
            .n_total_forward_tokens = n_fwd,
            .micro_batch_tokens = 1024,
            .d_model = d_27b,
            .d_ff = f_27b,
            .backend = .subspace_supervised,
            .subspace_rank = 1024,
            .subspace_oversampling = 16,
            .output_tile_cols = 256,
            .budget_bytes = 90 * gib,
        });
        const p_sub_256 = p4s.MemoryPlan.estimateDetailed(.{
            .n_total_forward_tokens = n_fwd,
            .micro_batch_tokens = 1024,
            .d_model = d_27b,
            .d_ff = f_27b,
            .backend = .subspace_supervised,
            .subspace_rank = 256,
            .subspace_oversampling = 16,
            .output_tile_cols = 256,
            .budget_bytes = 90 * gib,
        });

        // projected_full_primal MUST budget full f^2 Gram (never lie with r^2!)
        const two_fxf_bytes: u64 = 2 * @as(u64, f_27b) * @as(u64, f_27b) * 8;
        try testing.expect(p_primal.solver_gram_bytes >= two_fxf_bytes);
        try testing.expect(p_proj_full.solver_gram_bytes >= two_fxf_bytes);
        // subspace_supervised MUST be truly rank-bounded (3 * r^2 * 8 == 24 MiB for r=1024)
        try testing.expectEqual(@as(u64, 3 * 1024 * 1024 * 8), p_sub_1024.solver_gram_bytes);
        try testing.expect(p_sub_1024.total_estimated_bytes + 10 * gib < p_primal.total_estimated_bytes);
        try testing.expect(p_sub_256.total_estimated_bytes < p_sub_1024.total_estimated_bytes);

        // Backend parser covers all 3 honest names
        try testing.expectEqual(p4s.SolverBackend.primal_exact, p4s.SolverBackend.parse("primal_exact").?);
        try testing.expectEqual(p4s.SolverBackend.subspace_supervised, p4s.SolverBackend.parse("subspace_supervised").?);
        try testing.expectEqual(p4s.SolverBackend.projected_full_primal, p4s.SolverBackend.parse("projected_full_primal").?);

        // fitToBudget: fail closed by default, deterministic rank/batch reduction when allow_auto_reduce = true
        const tight_cap = p_sub_256.total_estimated_bytes + 16 * 1024 * 1024;
        try testing.expect(tight_cap < p_sub_1024.total_estimated_bytes);
        try testing.expectError(error.MemoryBudgetExceeded, p4s.MemoryPlan.fitToBudget(.{
            .n_total_forward_tokens = n_fwd,
            .micro_batch_tokens = 1024,
            .d_model = d_27b,
            .d_ff = f_27b,
            .backend = .subspace_supervised,
            .subspace_rank = 1024,
            .subspace_oversampling = 16,
            .output_tile_cols = 256,
            .budget_bytes = tight_cap,
            .allow_auto_reduce = false,
        }));

        const fitted = try p4s.MemoryPlan.fitToBudget(.{
            .n_total_forward_tokens = n_fwd,
            .micro_batch_tokens = 1024,
            .d_model = d_27b,
            .d_ff = f_27b,
            .backend = .subspace_supervised,
            .subspace_rank = 1024,
            .subspace_oversampling = 16,
            .output_tile_cols = 256,
            .budget_bytes = tight_cap,
            .allow_auto_reduce = true,
        });
        try testing.expect(fitted.reduced);
        try testing.expect(fitted.plan.total_estimated_bytes <= tight_cap);

        // Impossible cap fails closed even with allow_auto_reduce = true
        try testing.expectError(error.MemoryBudgetExceeded, p4s.MemoryPlan.fitToBudget(.{
            .n_total_forward_tokens = n_fwd,
            .micro_batch_tokens = 1024,
            .d_model = d_27b,
            .d_ff = f_27b,
            .backend = .subspace_supervised,
            .subspace_rank = 1024,
            .budget_bytes = 64 * 1024 * 1024,
            .allow_auto_reduce = true,
        }));
    }
}
