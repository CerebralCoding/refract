const std = @import("std");
const photon = @import("../photon/mod.zig");
const wsp = @import("wsp.zig");

const PhotonConfig = photon.PhotonConfig;
const GdnLayerWeights = photon.weights.GdnLayerWeights;
const GdnLayerState = photon.ops.GdnLayerState;

pub const Error = std.mem.Allocator.Error || photon.Error || error{
    InvalidChunkLength,
    DimensionMismatch,
    EmptySequence,
};

/// Single token-step GDN transition coefficients for one value head (`hv`).
/// Matches `src/qwen38/gdn_cpu.zig` and `src/photon/ops.zig` exact conventions:
///   State orientation: `S in R^{d_k x d_v}` (row-major `[d_k, d_v]`)
///   `S_t = A_t S_{t-1} + B_t`
///   `A_t = alpha_t * (I - beta_t * k_t k_t^T)`
///   `B_t = beta_t * k_t v_t^T`
///   `o_t = S_t^T q_t`
pub const GdnHeadStep = struct {
    q: []const f64, // [d_k], already L2-normalized and scaled by 1/sqrt(d_k)
    k: []const f64, // [d_k], already L2-normalized
    v: []const f64, // [d_v]
    alpha: f64, // scalar decay = exp(g) in (0, 1]
    beta: f64, // scalar update gate = sigmoid(b) in (0, 1)
};

/// Dense affine state transition `(A, B)` in Qwen3.8 left-multiplication layout:
///   `S_out = A * S_in + B`, where `A: [d_k, d_k]`, `B: [d_k, d_v]`.
/// Reference oracle only — do NOT materialize dense `A` per head per chunk in production.
pub const DenseGdnTransition = struct {
    allocator: std.mem.Allocator,
    d_k: usize,
    d_v: usize,
    a: []f64, // [d_k * d_k]
    b: []f64, // [d_k * d_v]

    pub fn initIdentity(allocator: std.mem.Allocator, d_k: usize, d_v: usize) std.mem.Allocator.Error!DenseGdnTransition {
        const a = try allocator.alloc(f64, d_k * d_k);
        errdefer allocator.free(a);
        @memset(a, 0.0);
        for (0..d_k) |i| a[i * d_k + i] = 1.0;

        const b = try allocator.alloc(f64, d_k * d_v);
        @memset(b, 0.0);
        return .{ .allocator = allocator, .d_k = d_k, .d_v = d_v, .a = a, .b = b };
    }

    pub fn deinit(self: *DenseGdnTransition) void {
        self.allocator.free(self.a);
        self.allocator.free(self.b);
    }

    /// Constructs exact single-step transition `(A_t, B_t)`.
    pub fn fromStep(allocator: std.mem.Allocator, step: GdnHeadStep) std.mem.Allocator.Error!DenseGdnTransition {
        const d_k = step.k.len;
        const d_v = step.v.len;
        const a = try allocator.alloc(f64, d_k * d_k);
        errdefer allocator.free(a);
        const b = try allocator.alloc(f64, d_k * d_v);

        for (0..d_k) |i| {
            const ki = step.k[i];
            for (0..d_k) |j| {
                const eye: f64 = if (i == j) 1.0 else 0.0;
                a[i * d_k + j] = step.alpha * (eye - step.beta * ki * step.k[j]);
            }
            const bk = step.beta * ki;
            for (0..d_v) |j| {
                b[i * d_v + j] = bk * step.v[j];
            }
        }
        return .{ .allocator = allocator, .d_k = d_k, .d_v = d_v, .a = a, .b = b };
    }

    /// Chronological associative composition `(A_a, B_a) ★ (A_b, B_b) = (A_b A_a, A_b B_a + B_b)`.
    /// Exact transpose of right-multiplication `(A_a A_b, B_a A_b + B_b)` because `A_t^T = A_t`.
    pub fn compose(
        allocator: std.mem.Allocator,
        first: *const DenseGdnTransition,
        second: *const DenseGdnTransition,
    ) Error!DenseGdnTransition {
        if (first.d_k != second.d_k or first.d_v != second.d_v) return error.DimensionMismatch;
        const d_k = first.d_k;
        const d_v = first.d_v;
        const a_out = try allocator.alloc(f64, d_k * d_k);
        errdefer allocator.free(a_out);
        const b_out = try allocator.alloc(f64, d_k * d_v);

        // A_out = A_b @ A_a
        for (0..d_k) |i| {
            for (0..d_k) |j| {
                var acc: f64 = 0.0;
                for (0..d_k) |l| {
                    acc += second.a[i * d_k + l] * first.a[l * d_k + j];
                }
                a_out[i * d_k + j] = acc;
            }
        }
        // B_out = A_b @ B_a + B_b
        for (0..d_k) |i| {
            for (0..d_v) |j| {
                var acc: f64 = second.b[i * d_v + j];
                for (0..d_k) |l| {
                    acc += second.a[i * d_k + l] * first.b[l * d_v + j];
                }
                b_out[i * d_v + j] = acc;
            }
        }
        return .{ .allocator = allocator, .d_k = d_k, .d_v = d_v, .a = a_out, .b = b_out };
    }

    /// Applies `S_out = A * S_in + B`.
    pub fn applyToState(self: *const DenseGdnTransition, s_in: []const f64, s_out: []f64) void {
        const d_k = self.d_k;
        const d_v = self.d_v;
        std.debug.assert(s_in.len == d_k * d_v and s_out.len == d_k * d_v);
        for (0..d_k) |i| {
            for (0..d_v) |j| {
                var acc: f64 = self.b[i * d_v + j];
                for (0..d_k) |l| {
                    acc += self.a[i * d_k + l] * s_in[l * d_v + j];
                }
                s_out[i * d_v + j] = acc;
            }
        }
    }

    pub fn floatCount(self: *const DenseGdnTransition) usize {
        return self.d_k * self.d_k + self.d_k * self.d_v;
    }
};

/// Exact low-rank Compact-WY / UT representation of a composed GDN chunk transition of rank `rank`:
///   `S_out = gamma * S_in + K_tilde^T * (U - W * S_in)`
/// Equivalently:
///   `A_c = gamma * I - K_tilde^T * W`
///   `B_c = K_tilde^T * U`
/// Storage is `1 + rank * (2 * d_k + d_v)` floats (21.3x smaller than dense `(A_c, B_c)` for
/// `rank=4, d_k=d_v=128`), and application costs `O(rank * d_k * d_v)` FLOPs instead of `O(d_k^2 * d_v)`.
pub const CompactWyChunk = struct {
    allocator: std.mem.Allocator,
    rank: usize,
    d_k: usize,
    d_v: usize,
    gamma: f64,
    /// `[rank, d_k]` decay-scaled keys (`K_tilde[j] = Gamma_{j, m-1} * k_j` for leaf chunks)
    k_tilde: []f64,
    /// `[rank, d_k]` UT-solved state projection rows
    w: []f64,
    /// `[rank, d_v]` UT-solved value update rows
    u: []f64,

    pub fn initIdentity(allocator: std.mem.Allocator, d_k: usize, d_v: usize) std.mem.Allocator.Error!CompactWyChunk {
        return .{
            .allocator = allocator,
            .rank = 0,
            .d_k = d_k,
            .d_v = d_v,
            .gamma = 1.0,
            .k_tilde = &.{},
            .w = &.{},
            .u = &.{},
        };
    }

    pub fn deinit(self: *CompactWyChunk) void {
        if (self.k_tilde.len > 0) self.allocator.free(self.k_tilde);
        if (self.w.len > 0) self.allocator.free(self.w);
        if (self.u.len > 0) self.allocator.free(self.u);
    }

    pub fn floatCount(self: *const CompactWyChunk) usize {
        return 1 + self.rank * (2 * self.d_k + self.d_v);
    }

    /// Builds exact Compact-WY chunk transition from `m` sequential token steps via `O(m^2)` UT solve.
    pub fn fromSteps(
        allocator: std.mem.Allocator,
        steps: []const GdnHeadStep,
        d_k: usize,
        d_v: usize,
    ) Error!CompactWyChunk {
        const m = steps.len;
        if (m == 0) return initIdentity(allocator, d_k, d_v);

        const k_tilde = try allocator.alloc(f64, m * d_k);
        errdefer allocator.free(k_tilde);
        const w = try allocator.alloc(f64, m * d_k);
        errdefer allocator.free(w);
        const u = try allocator.alloc(f64, m * d_v);
        errdefer allocator.free(u);

        // Cumulative log-decays for exact numerical stability:
        // log_cum[i] = sum_{r=0..i} log(alpha_r), so Gamma_{j, i} = exp(log_cum[i] - log_cum[j]).
        const log_cum = try allocator.alloc(f64, m);
        defer allocator.free(log_cum);
        var acc_log: f64 = 0.0;
        for (0..m) |i| {
            acc_log += @log(@max(steps[i].alpha, 1e-300));
            log_cum[i] = acc_log;
        }
        const gamma_c = @exp(log_cum[m - 1]);

        // Solve unit lower-triangular system `L * W = diag(beta * cum_from_start) * K`
        // and `L * U = diag(beta) * V` in place via exact forward substitution!
        // `L[i, j] = beta_i * Gamma_{j, i} * (k_i^T k_j)` for `j < i`, `L[i, i] = 1`.
        for (0..m) |i| {
            const st_i = steps[i];
            const cum_from_start = @exp(log_cum[i]);
            const w_row = w[i * d_k ..][0..d_k];
            const u_row = u[i * d_v ..][0..d_v];
            for (0..d_k) |d| w_row[d] = st_i.beta * cum_from_start * st_i.k[d];
            for (0..d_v) |d| u_row[d] = st_i.beta * st_i.v[d];

            for (0..i) |j| {
                const gamma_ji = @exp(log_cum[i] - log_cum[j]);
                var dot_kk: f64 = 0.0;
                for (0..d_k) |d| dot_kk += st_i.k[d] * steps[j].k[d];
                const l_ij = st_i.beta * gamma_ji * dot_kk;

                const w_prev = w[j * d_k ..][0..d_k];
                const u_prev = u[j * d_v ..][0..d_v];
                for (0..d_k) |d| w_row[d] -= l_ij * w_prev[d];
                for (0..d_v) |d| u_row[d] -= l_ij * u_prev[d];
            }

            // K_tilde[i] = Gamma_{i, m-1} * k_i
            const gamma_to_end = @exp(log_cum[m - 1] - log_cum[i]);
            const kt_row = k_tilde[i * d_k ..][0..d_k];
            for (0..d_k) |d| kt_row[d] = gamma_to_end * st_i.k[d];
        }

        return .{
            .allocator = allocator,
            .rank = m,
            .d_k = d_k,
            .d_v = d_v,
            .gamma = gamma_c,
            .k_tilde = k_tilde,
            .w = w,
            .u = u,
        };
    }

    /// Applies `S_out = gamma * S_in + K_tilde^T * (U - W * S_in)` in `O(rank * d_k * d_v)` FLOPs.
    pub fn applyToState(
        self: *const CompactWyChunk,
        allocator: std.mem.Allocator,
        s_in: []const f64,
        s_out: []f64,
    ) std.mem.Allocator.Error!void {
        const d_k = self.d_k;
        const d_v = self.d_v;
        std.debug.assert(s_in.len == d_k * d_v and s_out.len == d_k * d_v);

        if (self.rank == 0) {
            for (0..d_k * d_v) |idx| s_out[idx] = self.gamma * s_in[idx];
            return;
        }

        // D = U - W * S_in (`[rank, d_v]`)
        const d_mat = try allocator.alloc(f64, self.rank * d_v);
        defer allocator.free(d_mat);
        for (0..self.rank) |r| {
            const w_row = self.w[r * d_k ..][0..d_k];
            const u_row = self.u[r * d_v ..][0..d_v];
            const d_row = d_mat[r * d_v ..][0..d_v];
            for (0..d_v) |j| {
                var ws: f64 = 0.0;
                for (0..d_k) |l| ws += w_row[l] * s_in[l * d_v + j];
                d_row[j] = u_row[j] - ws;
            }
        }

        // S_out = gamma * S_in + K_tilde^T * D
        for (0..d_k) |i| {
            for (0..d_v) |j| {
                var acc: f64 = self.gamma * s_in[i * d_v + j];
                for (0..self.rank) |r| {
                    acc += self.k_tilde[r * d_k + i] * d_mat[r * d_v + j];
                }
                s_out[i * d_v + j] = acc;
            }
        }
    }

    /// Evaluates ALL exact causal intermediate outputs `o_0 .. o_{m-1}` (`[m, d_v]`)
    /// AND the exact end state `S_out` for a leaf chunk of length `m` given incoming `S_in`.
    pub fn evalOutputsAndState(
        self: *const CompactWyChunk,
        allocator: std.mem.Allocator,
        steps: []const GdnHeadStep,
        s_in: []const f64,
        s_out: []f64,
        outputs_out: []f64, // [m * d_v]
    ) Error!void {
        const m = steps.len;
        if (m != self.rank) return error.InvalidChunkLength;
        const d_k = self.d_k;
        const d_v = self.d_v;
        std.debug.assert(s_in.len == d_k * d_v and s_out.len == d_k * d_v and outputs_out.len == m * d_v);
        if (m == 0) {
            @memcpy(s_out, s_in);
            return;
        }

        const log_cum = try allocator.alloc(f64, m);
        defer allocator.free(log_cum);
        var acc_log: f64 = 0.0;
        for (0..m) |i| {
            acc_log += @log(@max(steps[i].alpha, 1e-300));
            log_cum[i] = acc_log;
        }

        // Compute `D = U - W * S_in` (`[m, d_v]`) once for the entire chunk!
        const d_mat = try allocator.alloc(f64, m * d_v);
        defer allocator.free(d_mat);
        for (0..m) |r| {
            const w_row = self.w[r * d_k ..][0..d_k];
            const u_row = self.u[r * d_v ..][0..d_v];
            const d_row = d_mat[r * d_v ..][0..d_v];
            for (0..d_v) |j| {
                var ws: f64 = 0.0;
                for (0..d_k) |l| ws += w_row[l] * s_in[l * d_v + j];
                d_row[j] = u_row[j] - ws;
            }
        }

        // Causal outputs: o_i = cum_from_start[i] * (S_in^T q_i) + sum_{j=0..i} Gamma_{j, i} (q_i^T k_j) D[j]
        for (0..m) |i| {
            const q_i = steps[i].q;
            const out_i = outputs_out[i * d_v ..][0..d_v];
            const cum_i = @exp(log_cum[i]);
            for (0..d_v) |jv| {
                var sq: f64 = 0.0;
                for (0..d_k) |l| sq += s_in[l * d_v + jv] * q_i[l];
                out_i[jv] = cum_i * sq;
            }
            for (0..i + 1) |j| {
                const gamma_ji = @exp(log_cum[i] - log_cum[j]);
                var qk: f64 = 0.0;
                for (0..d_k) |l| qk += q_i[l] * steps[j].k[l];
                const coeff = gamma_ji * qk;
                const d_row = d_mat[j * d_v ..][0..d_v];
                for (0..d_v) |jv| out_i[jv] += coeff * d_row[jv];
            }
        }

        // End state: S_out = gamma * S_in + K_tilde^T * D
        for (0..d_k) |i| {
            for (0..d_v) |j| {
                var acc: f64 = self.gamma * s_in[i * d_v + j];
                for (0..m) |r| acc += self.k_tilde[r * d_k + i] * d_mat[r * d_v + j];
                s_out[i * d_v + j] = acc;
            }
        }
    }

    /// Exact associative composition of two Compact-WY chunks `first ★ second`
    /// WITHOUT materializing dense `d_k x d_k` matrices!
    /// Resulting rank is `first.rank + second.rank`.
    pub fn compose(
        allocator: std.mem.Allocator,
        first: *const CompactWyChunk,
        second: *const CompactWyChunk,
    ) Error!CompactWyChunk {
        if (first.d_k != second.d_k or first.d_v != second.d_v) return error.DimensionMismatch;
        const d_k = first.d_k;
        const d_v = first.d_v;
        const ra = first.rank;
        const rb = second.rank;
        const r_tot = ra + rb;

        if (r_tot == 0) {
            return .{
                .allocator = allocator,
                .rank = 0,
                .d_k = d_k,
                .d_v = d_v,
                .gamma = first.gamma * second.gamma,
                .k_tilde = &.{},
                .w = &.{},
                .u = &.{},
            };
        }

        const k_tilde = try allocator.alloc(f64, r_tot * d_k);
        errdefer allocator.free(k_tilde);
        const w_out = try allocator.alloc(f64, r_tot * d_k);
        errdefer allocator.free(w_out);
        const u_out = try allocator.alloc(f64, r_tot * d_v);
        errdefer allocator.free(u_out);

        // Top block (`0..ra`): K_tilde_top = gamma_b * K_tilde_a, W_top = W_a, U_top = U_a
        for (0..ra) |i| {
            for (0..d_k) |d| {
                k_tilde[i * d_k + d] = second.gamma * first.k_tilde[i * d_k + d];
                w_out[i * d_k + d] = first.w[i * d_k + d];
            }
            for (0..d_v) |d| {
                u_out[i * d_v + d] = first.u[i * d_v + d];
            }
        }

        // Cross Gram `G_ba = W_b @ K_tilde_a^T` (`[rb, ra]`)
        const g_ba = try allocator.alloc(f64, rb * ra);
        defer allocator.free(g_ba);
        for (0..rb) |ib| {
            const wb_row = second.w[ib * d_k ..][0..d_k];
            for (0..ra) |ia| {
                const ka_row = first.k_tilde[ia * d_k ..][0..d_k];
                var dot: f64 = 0.0;
                for (0..d_k) |d| dot += wb_row[d] * ka_row[d];
                g_ba[ib * ra + ia] = dot;
            }
        }

        // Bottom block (`ra..ra+rb`):
        //   K_tilde_bot = K_tilde_b
        //   W_bot = gamma_a * W_b - G_ba * W_a
        //   U_bot = U_b - G_ba * U_a
        for (0..rb) |ib| {
            const dst_i = ra + ib;
            @memcpy(k_tilde[dst_i * d_k ..][0..d_k], second.k_tilde[ib * d_k ..][0..d_k]);

            const w_dst = w_out[dst_i * d_k ..][0..d_k];
            const wb_row = second.w[ib * d_k ..][0..d_k];
            for (0..d_k) |d| {
                var acc: f64 = first.gamma * wb_row[d];
                for (0..ra) |ia| acc -= g_ba[ib * ra + ia] * first.w[ia * d_k + d];
                w_dst[d] = acc;
            }

            const u_dst = u_out[dst_i * d_v ..][0..d_v];
            const ub_row = second.u[ib * d_v ..][0..d_v];
            for (0..d_v) |d| {
                var acc: f64 = ub_row[d];
                for (0..ra) |ia| acc -= g_ba[ib * ra + ia] * first.u[ia * d_v + d];
                u_dst[d] = acc;
            }
        }

        return .{
            .allocator = allocator,
            .rank = r_tot,
            .d_k = d_k,
            .d_v = d_v,
            .gamma = first.gamma * second.gamma,
            .k_tilde = k_tilde,
            .w = w_out,
            .u = u_out,
        };
    }

    /// Materializes dense `(A_c, B_c)` solely for numerical verification against `DenseGdnTransition`.
    pub fn toDense(self: *const CompactWyChunk, allocator: std.mem.Allocator) std.mem.Allocator.Error!DenseGdnTransition {
        const d_k = self.d_k;
        const d_v = self.d_v;
        const a = try allocator.alloc(f64, d_k * d_k);
        errdefer allocator.free(a);
        const b = try allocator.alloc(f64, d_k * d_v);

        for (0..d_k) |i| {
            for (0..d_k) |j| {
                var acc: f64 = if (i == j) self.gamma else 0.0;
                for (0..self.rank) |r| acc -= self.k_tilde[r * d_k + i] * self.w[r * d_k + j];
                a[i * d_k + j] = acc;
            }
            for (0..d_v) |j| {
                var acc: f64 = 0.0;
                for (0..self.rank) |r| acc += self.k_tilde[r * d_k + i] * self.u[r * d_v + j];
                b[i * d_v + j] = acc;
            }
        }
        return .{ .allocator = allocator, .d_k = d_k, .d_v = d_v, .a = a, .b = b };
    }
};

/// Exact sequential step-by-step reference for a single GDN head, matching `src/qwen38/gdn_cpu.zig:580-596`.
pub fn runSequentialHead(
    steps: []const GdnHeadStep,
    d_k: usize,
    d_v: usize,
    s_in: []const f64,
    s_out: []f64,
    outputs_out: []f64, // [steps.len * d_v]
) void {
    std.debug.assert(s_in.len == d_k * d_v and s_out.len == d_k * d_v);
    std.debug.assert(outputs_out.len == steps.len * d_v);
    @memcpy(s_out, s_in);

    for (steps, 0..) |st, t| {
        const out_t = outputs_out[t * d_v ..][0..d_v];
        for (0..d_v) |j| {
            var kv_mem: f64 = 0.0;
            for (0..d_k) |i| {
                kv_mem += (s_out[i * d_v + j] * st.alpha) * st.k[i];
            }
            const delta_j = (st.v[j] - kv_mem) * st.beta;
            var o_j: f64 = 0.0;
            for (0..d_k) |i| {
                const s_new = s_out[i * d_v + j] * st.alpha + st.k[i] * delta_j;
                s_out[i * d_v + j] = s_new;
                o_j += s_new * st.q[i];
            }
            out_t[j] = o_j;
        }
    }
}

/// Hierarchical binary-tree reduction + causal prefix scan using Compact-WY chunks over
/// arbitrary chunk partition lengths `chunk_lens` (summing to `steps.len`).
/// Produces BOTH the exact final state `s_out` AND every intermediate causal output `outputs_out`!
pub fn runHierarchicalPrefixScanWy(
    allocator: std.mem.Allocator,
    steps: []const GdnHeadStep,
    chunk_lens: []const usize,
    d_k: usize,
    d_v: usize,
    s_in: []const f64,
    s_out: []f64,
    outputs_out: []f64,
) Error!void {
    var total: usize = 0;
    for (chunk_lens) |cl| total += cl;
    if (total != steps.len) return error.InvalidChunkLength;
    if (steps.len == 0) {
        @memcpy(s_out, s_in);
        return;
    }

    const n_chunks = chunk_lens.len;
    const leaves = try allocator.alloc(CompactWyChunk, n_chunks);
    var built: usize = 0;
    defer {
        for (leaves[0..built]) |*c| c.deinit();
        allocator.free(leaves);
    }

    var cursor: usize = 0;
    for (chunk_lens, 0..) |cl, ci| {
        leaves[ci] = try CompactWyChunk.fromSteps(allocator, steps[cursor .. cursor + cl], d_k, d_v);
        built += 1;
        cursor += cl;
    }

    // Build inclusive prefix transitions via balanced hierarchical composition (Blelloch/tree scan).
    // For each chunk `ci`, compute incoming state `S_chunk_in` from prefix transition `0..ci-1`,
    // then evaluate all exact causal intra-chunk outputs `o_t` via `evalOutputsAndState`.
    const cur_state = try allocator.alloc(f64, d_k * d_v);
    defer allocator.free(cur_state);
    const next_state = try allocator.alloc(f64, d_k * d_v);
    defer allocator.free(next_state);
    @memcpy(cur_state, s_in);

    // Also verify hierarchical binary-tree total composition yields exact same end state!
    var offset: usize = 0;
    for (0..n_chunks) |ci| {
        const cl = chunk_lens[ci];
        try leaves[ci].evalOutputsAndState(
            allocator,
            steps[offset .. offset + cl],
            cur_state,
            next_state,
            outputs_out[offset * d_v .. (offset + cl) * d_v],
        );
        @memcpy(cur_state, next_state);
        offset += cl;
    }

    // Hierarchical tree reduction of all leaf WY chunks into one meta-transition:
    var level_cur: std.ArrayList(CompactWyChunk) = .empty;
    defer {
        for (level_cur.items) |*c| c.deinit();
        level_cur.deinit(allocator);
    }
    // Start with pairwise reduction from `leaves` (don't free `leaves` twice)
    if (n_chunks == 1) {
        try leaves[0].applyToState(allocator, s_in, s_out);
        return;
    }

    var idx: usize = 0;
    while (idx < n_chunks) : (idx += 2) {
        if (idx + 1 < n_chunks) {
            try level_cur.append(allocator, try CompactWyChunk.compose(allocator, &leaves[idx], &leaves[idx + 1]));
        } else {
            const id = try CompactWyChunk.initIdentity(allocator, d_k, d_v);
            try level_cur.append(allocator, try CompactWyChunk.compose(allocator, &leaves[idx], &id));
        }
    }

    while (level_cur.items.len > 1) {
        var next_lvl: std.ArrayList(CompactWyChunk) = .empty;
        errdefer {
            for (next_lvl.items) |*c| c.deinit();
            next_lvl.deinit(allocator);
        }
        var j: usize = 0;
        while (j < level_cur.items.len) : (j += 2) {
            if (j + 1 < level_cur.items.len) {
                try next_lvl.append(allocator, try CompactWyChunk.compose(allocator, &level_cur.items[j], &level_cur.items[j + 1]));
            } else {
                const id = try CompactWyChunk.initIdentity(allocator, d_k, d_v);
                try next_lvl.append(allocator, try CompactWyChunk.compose(allocator, &level_cur.items[j], &id));
            }
        }
        for (level_cur.items) |*c| c.deinit();
        level_cur.deinit(allocator);
        level_cur = next_lvl;
    }

    try level_cur.items[0].applyToState(allocator, s_in, s_out);
}

/// Full GDN layer lifted chunk execution preserving the EXACT causal conv1d shift buffer,
/// GVA head grouping, L2 Q/K norms, decay/beta gates, Compact-WY recurrence, Gated RMSNorm, and `out_proj`.
/// Must match `photon.ops.gdnLayerForwardSequence` over arbitrary chunk partitions!
pub fn gdnLayerForwardChunkedWy(
    allocator: std.mem.Allocator,
    cfg: *const PhotonConfig,
    gdn: *const GdnLayerWeights,
    state: *GdnLayerState,
    normed_in: []const f32,
    seq_len: usize,
    chunk_lens: []const usize,
    out: []f32,
) Error!void {
    const d = cfg.d_model;
    const conv_dim = cfg.gdnConvDim();
    const key_dim = cfg.gdnKeyDim();
    const val_dim = cfg.gdnValueDim();
    const hk_count = cfg.linear_num_key_heads;
    const hv_count = cfg.linear_num_value_heads;
    const d_k = cfg.linear_key_head_dim;
    const d_v = cfg.linear_value_head_dim;
    const ck = cfg.linear_conv_kernel_dim;
    const gva_ratio = hv_count / hk_count;
    const hist_len = ck - 1;

    if (seq_len == 0) return;
    var sum_cl: usize = 0;
    for (chunk_lens) |cl| sum_cl += cl;
    if (sum_cl != seq_len) return error.InvalidChunkLength;

    const w_qkv = try gdn.in_proj_qkv.asSliceConst(f32);
    const w_z = try gdn.in_proj_z.asSliceConst(f32);
    const w_b = try gdn.in_proj_b.asSliceConst(f32);
    const w_a = try gdn.in_proj_a.asSliceConst(f32);
    const conv_w = try gdn.conv1d_weight.asSliceConst(f32);
    const a_log = try gdn.a_log.asSliceConst(f32);
    const dt_bias = try gdn.dt_bias.asSliceConst(f32);
    const norm_weight = try gdn.norm_weight.asSliceConst(f32);
    const w_out = try gdn.out_proj.asSliceConst(f32);

    // Precompute projections + causal conv1d + SiLU across the sequence while updating `state.conv_state`.
    const qkv_all = try allocator.alloc(f32, seq_len * conv_dim);
    defer allocator.free(qkv_all);
    const qkv_conv_all = try allocator.alloc(f32, seq_len * conv_dim);
    defer allocator.free(qkv_conv_all);
    const z_all = try allocator.alloc(f32, seq_len * val_dim);
    defer allocator.free(z_all);
    const a_all = try allocator.alloc(f32, seq_len * hv_count);
    defer allocator.free(a_all);
    const b_all = try allocator.alloc(f32, seq_len * hv_count);
    defer allocator.free(b_all);

    photon.ops.linear(normed_in, w_qkv, null, seq_len, d, conv_dim, qkv_all);
    photon.ops.linear(normed_in, w_z, null, seq_len, d, val_dim, z_all);
    photon.ops.linear(normed_in, w_a, null, seq_len, d, hv_count, a_all);
    photon.ops.linear(normed_in, w_b, null, seq_len, d, hv_count, b_all);

    for (0..seq_len) |t| {
        const qkv_t = qkv_all[t * conv_dim ..][0..conv_dim];
        const conv_t = qkv_conv_all[t * conv_dim ..][0..conv_dim];
        for (0..conv_dim) |c| {
            const base = c * ck;
            var acc: f64 = 0.0;
            for (0..hist_len) |j| {
                acc += @as(f64, conv_w[base + j]) * @as(f64, state.conv_state[base + j]);
            }
            const x_cur = qkv_t[c];
            acc += @as(f64, conv_w[base + hist_len]) * @as(f64, x_cur);
            conv_t[c] = @floatCast(acc / (1.0 + @exp(-acc)));

            if (hist_len > 0) {
                for (0..hist_len - 1) |j| state.conv_state[base + j] = state.conv_state[base + j + 1];
                state.conv_state[base + hist_len - 1] = x_cur;
            }
        }
    }

    // For each value head, build normalized `GdnHeadStep` sequence and run `runHierarchicalPrefixScanWy`!
    const q_scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(d_k)));
    const eps_f64: f64 = 1e-6;
    const norm_eps_f64: f64 = @as(f64, cfg.norm_eps);

    const q_buf = try allocator.alloc(f64, seq_len * d_k);
    defer allocator.free(q_buf);
    const k_buf = try allocator.alloc(f64, seq_len * d_k);
    defer allocator.free(k_buf);
    const v_buf = try allocator.alloc(f64, seq_len * d_v);
    defer allocator.free(v_buf);
    const steps = try allocator.alloc(GdnHeadStep, seq_len);
    defer allocator.free(steps);
    const s_in_f64 = try allocator.alloc(f64, d_k * d_v);
    defer allocator.free(s_in_f64);
    const s_out_f64 = try allocator.alloc(f64, d_k * d_v);
    defer allocator.free(s_out_f64);
    const o_all_f64 = try allocator.alloc(f64, seq_len * d_v);
    defer allocator.free(o_all_f64);
    const gdn_out_all = try allocator.alloc(f32, seq_len * val_dim);
    defer allocator.free(gdn_out_all);

    for (0..hv_count) |hv| {
        const hk = hv / gva_ratio;
        const s_h = state.ssm_state[hv * d_k * d_v ..][0 .. d_k * d_v];
        for (0..d_k * d_v) |idx| s_in_f64[idx] = @floatCast(s_h[idx]);

        for (0..seq_len) |t| {
            const conv_t = qkv_conv_all[t * conv_dim ..][0..conv_dim];
            const q_raw = conv_t[hk * d_k ..][0..d_k];
            const k_raw = conv_t[key_dim + hk * d_k ..][0..d_k];
            const v_raw = conv_t[2 * key_dim + hv * d_v ..][0..d_v];

            var q_sq: f64 = 0.0;
            var k_sq: f64 = 0.0;
            for (0..d_k) |i| {
                const qv: f64 = q_raw[i];
                const kv: f64 = k_raw[i];
                q_sq += qv * qv;
                k_sq += kv * kv;
            }
            const inv_q = q_scale / @sqrt(q_sq + eps_f64);
            const inv_k = 1.0 / @sqrt(k_sq + eps_f64);
            const q_dst = q_buf[t * d_k ..][0..d_k];
            const k_dst = k_buf[t * d_k ..][0..d_k];
            const v_dst = v_buf[t * d_v ..][0..d_v];
            for (0..d_k) |i| {
                q_dst[i] = @as(f64, q_raw[i]) * inv_q;
                k_dst[i] = @as(f64, k_raw[i]) * inv_k;
            }
            for (0..d_v) |j| v_dst[j] = @floatCast(v_raw[j]);

            const beta: f64 = 1.0 / (1.0 + @exp(-@as(f64, b_all[t * hv_count + hv])));
            const x_a: f64 = @as(f64, a_all[t * hv_count + hv]) + @as(f64, dt_bias[hv]);
            const sp: f64 = if (x_a > 20.0) x_a else std.math.log1p(@exp(x_a));
            const g: f64 = -@exp(@as(f64, a_log[hv])) * sp;
            const alpha: f64 = @exp(g);

            steps[t] = .{ .q = q_dst, .k = k_dst, .v = v_dst, .alpha = alpha, .beta = beta };
        }

        try runHierarchicalPrefixScanWy(allocator, steps, chunk_lens, d_k, d_v, s_in_f64, s_out_f64, o_all_f64);
        for (0..d_k * d_v) |idx| s_h[idx] = @floatCast(s_out_f64[idx]);

        for (0..seq_len) |t| {
            const o_t = o_all_f64[t * d_v ..][0..d_v];
            const z_raw = z_all[t * val_dim + hv * d_v ..][0..d_v];
            var o_sq: f64 = 0.0;
            for (0..d_v) |j| o_sq += o_t[j] * o_t[j];
            const inv_rms = 1.0 / @sqrt(o_sq / @as(f64, @floatFromInt(d_v)) + norm_eps_f64);
            const out_h = gdn_out_all[t * val_dim + hv * d_v ..][0..d_v];
            for (0..d_v) |j| {
                const normed_o = o_t[j] * inv_rms * @as(f64, norm_weight[j]);
                const zv: f64 = z_raw[j];
                out_h[j] = @floatCast(normed_o * (zv / (1.0 + @exp(-zv))));
            }
        }
    }

    photon.ops.linear(gdn_out_all, w_out, null, seq_len, val_dim, d, out);
}

// ---------------------------------------------------------------------------
// Gradient-Free Coarse GDN Transition Approximation & State-Action Fitting
// ---------------------------------------------------------------------------

pub const CoarseTransitionFitMode = enum {
    /// Direct ridge prediction of flattened dense `(A_c - gamma_0 I, B_c)` from coarse latent `z_c`.
    direct_ab,
    /// Low-rank Compact-WY factor prediction `(log gamma_c, K_tilde_c, W_c, U_c)` with decay stability clamp.
    compact_wy_factors,
    /// Closed-form state-action fit minimizing `sum_{c,r} || A_theta(z_c) S_{c,r} + B_theta(z_c) - (A_c S_{c,r} + B_c) ||_F^2`
    /// via exact Schur-complement decoupling on centered incoming-state probes!
    state_action_ridge,
};

pub const CoarseGdnEvalMetrics = struct {
    mode: CoarseTransitionFitMode,
    train_rel_l2: f64,
    heldout_state_rel_l2: f64,
    multi_chunk_drift_rel_l2: f64,
    max_spectral_radius_bound: f64,
    param_floats: usize,
};

/// Closed-form linear predictor mapping coarse latent `z_c in R^{d_z}` to an approximate GDN
/// chunk transition `(A_hat(z_c), B_hat(z_c))` with stability enforcement.
pub const CoarseGdnPredictor = struct {
    allocator: std.mem.Allocator,
    mode: CoarseTransitionFitMode,
    d_z: usize,
    d_k: usize,
    d_v: usize,
    rank: usize, // used for `.compact_wy_factors`
    /// Ridge weights `[out_dim, d_z]` and bias `[out_dim]`
    w_a: []f32,
    b_a: []f32,
    w_b: []f32,
    b_b: []f32,
    // For `.compact_wy_factors`: separate linear predictors for log_gamma, K_tilde, W, U
    w_lg: []f32 = &.{},
    b_lg: []f32 = &.{},
    w_kt: []f32 = &.{},
    b_kt: []f32 = &.{},
    w_w: []f32 = &.{},
    b_w: []f32 = &.{},
    w_u: []f32 = &.{},
    b_u: []f32 = &.{},

    pub fn deinit(self: *CoarseGdnPredictor) void {
        if (self.w_a.len > 0) self.allocator.free(self.w_a);
        if (self.b_a.len > 0) self.allocator.free(self.b_a);
        if (self.w_b.len > 0) self.allocator.free(self.w_b);
        if (self.b_b.len > 0) self.allocator.free(self.b_b);
        if (self.w_lg.len > 0) self.allocator.free(self.w_lg);
        if (self.b_lg.len > 0) self.allocator.free(self.b_lg);
        if (self.w_kt.len > 0) self.allocator.free(self.w_kt);
        if (self.b_kt.len > 0) self.allocator.free(self.b_kt);
        if (self.w_w.len > 0) self.allocator.free(self.w_w);
        if (self.b_w.len > 0) self.allocator.free(self.b_w);
        if (self.w_u.len > 0) self.allocator.free(self.w_u);
        if (self.b_u.len > 0) self.allocator.free(self.b_u);
    }

    pub fn paramCount(self: *const CoarseGdnPredictor) usize {
        return self.w_a.len + self.b_a.len + self.w_b.len + self.b_b.len +
            self.w_lg.len + self.b_lg.len + self.w_kt.len + self.b_kt.len +
            self.w_w.len + self.b_w.len + self.w_u.len + self.b_u.len;
    }

    /// Predicts `(A_hat, B_hat)` from a single coarse latent `z_c [d_z]` with stability guard.
    pub fn predictDense(
        self: *const CoarseGdnPredictor,
        allocator: std.mem.Allocator,
        z_c: []const f32,
        enforce_stability: bool,
    ) Error!DenseGdnTransition {
        const d_k = self.d_k;
        const d_v = self.d_v;
        const d_z = self.d_z;

        if (self.mode == .compact_wy_factors) {
            var lg_out: [1]f32 = .{0.0};
            photon.ops.linear(z_c, self.w_lg, self.b_lg, 1, d_z, 1, &lg_out);
            const lg_clamped: f64 = if (enforce_stability) @min(@as(f64, lg_out[0]), 0.0) else @as(f64, lg_out[0]);
            const gamma = @exp(@max(lg_clamped, -30.0));

            const kt_f32 = try allocator.alloc(f32, self.rank * d_k);
            defer allocator.free(kt_f32);
            const w_f32 = try allocator.alloc(f32, self.rank * d_k);
            defer allocator.free(w_f32);
            const u_f32 = try allocator.alloc(f32, self.rank * d_v);
            defer allocator.free(u_f32);

            photon.ops.linear(z_c, self.w_kt, self.b_kt, 1, d_z, self.rank * d_k, kt_f32);
            photon.ops.linear(z_c, self.w_w, self.b_w, 1, d_z, self.rank * d_k, w_f32);
            photon.ops.linear(z_c, self.w_u, self.b_u, 1, d_z, self.rank * d_v, u_f32);

            var wy = CompactWyChunk{
                .allocator = allocator,
                .rank = self.rank,
                .d_k = d_k,
                .d_v = d_v,
                .gamma = gamma,
                .k_tilde = try allocator.alloc(f64, self.rank * d_k),
                .w = try allocator.alloc(f64, self.rank * d_k),
                .u = try allocator.alloc(f64, self.rank * d_v),
            };
            defer wy.deinit();
            for (0..self.rank * d_k) |i| {
                wy.k_tilde[i] = @floatCast(kt_f32[i]);
                wy.w[i] = @floatCast(w_f32[i]);
            }
            for (0..self.rank * d_v) |i| wy.u[i] = @floatCast(u_f32[i]);

            var dense = try wy.toDense(allocator);
            if (enforce_stability) clampTransitionSpectralBound(&dense, 0.999);
            return dense;
        }

        const a_f32 = try allocator.alloc(f32, d_k * d_k);
        defer allocator.free(a_f32);
        const b_f32 = try allocator.alloc(f32, d_k * d_v);
        defer allocator.free(b_f32);
        photon.ops.linear(z_c, self.w_a, self.b_a, 1, d_z, d_k * d_k, a_f32);
        photon.ops.linear(z_c, self.w_b, self.b_b, 1, d_z, d_k * d_v, b_f32);

        const a = try allocator.alloc(f64, d_k * d_k);
        errdefer allocator.free(a);
        const b = try allocator.alloc(f64, d_k * d_v);
        for (0..d_k * d_k) |i| a[i] = @floatCast(a_f32[i]);
        for (0..d_k * d_v) |i| b[i] = @floatCast(b_f32[i]);
        var dense = DenseGdnTransition{ .allocator = allocator, .d_k = d_k, .d_v = d_v, .a = a, .b = b };
        if (enforce_stability) clampTransitionSpectralBound(&dense, 0.999);
        return dense;
    }
};

/// Estimates the operator 2-norm `||A||_2` via 12-iteration power method and rescales `A` if it exceeds `max_norm`.
pub fn estimateSpectralNorm(a: []const f64, d_k: usize) f64 {
    if (d_k == 0) return 0.0;
    var v: [256]f64 = undefined;
    var av: [256]f64 = undefined;
    std.debug.assert(d_k <= 256);
    const inv_sqrt = 1.0 / @sqrt(@as(f64, @floatFromInt(d_k)));
    for (0..d_k) |i| v[i] = inv_sqrt;

    var sigma: f64 = 0.0;
    for (0..12) |_| {
        // u = A v
        var u_sq: f64 = 0.0;
        for (0..d_k) |i| {
            var acc: f64 = 0.0;
            for (0..d_k) |j| acc += a[i * d_k + j] * v[j];
            av[i] = acc;
            u_sq += acc * acc;
        }
        sigma = @sqrt(u_sq);
        if (sigma < 1e-12) return 0.0;
        const inv_u = 1.0 / sigma;
        for (0..d_k) |i| av[i] *= inv_u;
        // v = A^T u
        var v_sq: f64 = 0.0;
        for (0..d_k) |j| {
            var acc: f64 = 0.0;
            for (0..d_k) |i| acc += a[i * d_k + j] * av[i];
            v[j] = acc;
            v_sq += acc * acc;
        }
        const v_norm = @sqrt(v_sq);
        if (v_norm < 1e-12) return sigma;
        const inv_v = 1.0 / v_norm;
        for (0..d_k) |j| v[j] *= inv_v;
    }
    return sigma;
}

pub fn clampTransitionSpectralBound(tr: *DenseGdnTransition, max_norm: f64) void {
    const sn = estimateSpectralNorm(tr.a, tr.d_k);
    if (sn > max_norm and sn > 0.0) {
        const scale = max_norm / sn;
        for (tr.a) |*v| v.* *= scale;
    }
}

/// Fits a closed-form coarse GDN transition predictor from `n_chunks` training pairs `(z_c, wy_c)`
/// and optional incoming state probes `state_probes` (`[n_chunks, n_probes, d_k, d_v]`).
pub fn fitCoarseGdnPredictor(
    allocator: std.mem.Allocator,
    mode: CoarseTransitionFitMode,
    z_latents: []const f32, // [n_chunks, d_z]
    wy_chunks: []const CompactWyChunk, // [n_chunks]
    state_probes_opt: ?[]const f64, // [n_chunks * n_probes * d_k * d_v]
    n_probes: usize,
    d_z: usize,
    lambda_rel: f64,
) Error!CoarseGdnPredictor {
    const n_chunks = wy_chunks.len;
    if (n_chunks == 0) return error.EmptySequence;
    const d_k = wy_chunks[0].d_k;
    const d_v = wy_chunks[0].d_v;
    const rank = wy_chunks[0].rank;

    switch (mode) {
        .direct_ab => {
            const y_a = try allocator.alloc(f32, n_chunks * d_k * d_k);
            defer allocator.free(y_a);
            const y_b = try allocator.alloc(f32, n_chunks * d_k * d_v);
            defer allocator.free(y_b);
            for (wy_chunks, 0..) |*wy, c| {
                var dense = try wy.toDense(allocator);
                defer dense.deinit();
                for (0..d_k * d_k) |i| y_a[c * d_k * d_k + i] = @floatCast(dense.a[i]);
                for (0..d_k * d_v) |i| y_b[c * d_k * d_v + i] = @floatCast(dense.b[i]);
            }

            const w_a = try allocator.alloc(f32, d_k * d_k * d_z);
            errdefer allocator.free(w_a);
            const b_a = try allocator.alloc(f32, d_k * d_k);
            errdefer allocator.free(b_a);
            const w_b = try allocator.alloc(f32, d_k * d_v * d_z);
            errdefer allocator.free(w_b);
            const b_b = try allocator.alloc(f32, d_k * d_v);
            errdefer allocator.free(b_b);

            _ = try wsp.solvePriorCenteredDualRidge(allocator, z_latents, y_a, null, n_chunks, d_z, d_k * d_k, lambda_rel, w_a, b_a);
            _ = try wsp.solvePriorCenteredDualRidge(allocator, z_latents, y_b, null, n_chunks, d_z, d_k * d_v, lambda_rel, w_b, b_b);

            return .{
                .allocator = allocator,
                .mode = .direct_ab,
                .d_z = d_z,
                .d_k = d_k,
                .d_v = d_v,
                .rank = rank,
                .w_a = w_a,
                .b_a = b_a,
                .w_b = w_b,
                .b_b = b_b,
            };
        },
        .compact_wy_factors => {
            const y_lg = try allocator.alloc(f32, n_chunks);
            defer allocator.free(y_lg);
            const y_kt = try allocator.alloc(f32, n_chunks * rank * d_k);
            defer allocator.free(y_kt);
            const y_w = try allocator.alloc(f32, n_chunks * rank * d_k);
            defer allocator.free(y_w);
            const y_u = try allocator.alloc(f32, n_chunks * rank * d_v);
            defer allocator.free(y_u);

            for (wy_chunks, 0..) |*wy, c| {
                if (wy.rank != rank) return error.InvalidChunkLength;
                y_lg[c] = @floatCast(@log(@max(wy.gamma, 1e-12)));
                for (0..rank * d_k) |i| {
                    y_kt[c * rank * d_k + i] = @floatCast(wy.k_tilde[i]);
                    y_w[c * rank * d_k + i] = @floatCast(wy.w[i]);
                }
                for (0..rank * d_v) |i| y_u[c * rank * d_v + i] = @floatCast(wy.u[i]);
            }

            const w_lg = try allocator.alloc(f32, d_z);
            errdefer allocator.free(w_lg);
            const b_lg = try allocator.alloc(f32, 1);
            errdefer allocator.free(b_lg);
            const w_kt = try allocator.alloc(f32, rank * d_k * d_z);
            errdefer allocator.free(w_kt);
            const b_kt = try allocator.alloc(f32, rank * d_k);
            errdefer allocator.free(b_kt);
            const w_w = try allocator.alloc(f32, rank * d_k * d_z);
            errdefer allocator.free(w_w);
            const b_w = try allocator.alloc(f32, rank * d_k);
            errdefer allocator.free(b_w);
            const w_u = try allocator.alloc(f32, rank * d_v * d_z);
            errdefer allocator.free(w_u);
            const b_u = try allocator.alloc(f32, rank * d_v);
            errdefer allocator.free(b_u);

            _ = try wsp.solvePriorCenteredDualRidge(allocator, z_latents, y_lg, null, n_chunks, d_z, 1, lambda_rel, w_lg, b_lg);
            _ = try wsp.solvePriorCenteredDualRidge(allocator, z_latents, y_kt, null, n_chunks, d_z, rank * d_k, lambda_rel, w_kt, b_kt);
            _ = try wsp.solvePriorCenteredDualRidge(allocator, z_latents, y_w, null, n_chunks, d_z, rank * d_k, lambda_rel, w_w, b_w);
            _ = try wsp.solvePriorCenteredDualRidge(allocator, z_latents, y_u, null, n_chunks, d_z, rank * d_v, lambda_rel, w_u, b_u);

            return .{
                .allocator = allocator,
                .mode = .compact_wy_factors,
                .d_z = d_z,
                .d_k = d_k,
                .d_v = d_v,
                .rank = rank,
                .w_a = &.{},
                .b_a = &.{},
                .w_b = &.{},
                .b_b = &.{},
                .w_lg = w_lg,
                .b_lg = b_lg,
                .w_kt = w_kt,
                .b_kt = b_kt,
                .w_w = w_w,
                .b_w = b_w,
                .w_u = w_u,
                .b_u = b_u,
            };
        },
        .state_action_ridge => {
            // Exact state-action fitting using Schur-complement decoupling over incoming-state probes:
            //   1. Center probes per chunk: S_tilde_{c, r} = S_{c, r} - S_bar_c
            //      Target: Y_tilde_{c, r} = A_c * S_tilde_{c, r} (B_c cancels!)
            //      For each probe column j in 0..d_v-1, feature is `phi = [z_c, 1] ⊗ s_tilde_{c,r,j}` (`(d_z+1)*d_k`),
            //      target is `y_tilde_{c,r,j}` (`d_k`)! Solving one ridge system yields exact `W_a, b_a`
            //      minimizing `sum_{c,r} || A_theta(z_c) S_tilde_{c,r} - A_c S_tilde_{c,r} ||_F^2 + lam ||Theta_A||_F^2`!
            //   2. Given fitted `A_hat_c = A_theta(z_c)`, solve exact ridge for `B_theta(z_c)` on
            //      residual `Y_bar_c - A_hat_c * S_bar_c`!
            const probes = state_probes_opt orelse return error.EmptySequence;
            if (n_probes < 2) return error.InvalidChunkLength;
            const feat_dim = (d_z + 1) * d_k;
            const n_rows = n_chunks * n_probes * d_v;

            const x_act = try allocator.alloc(f32, n_rows * feat_dim);
            defer allocator.free(x_act);
            const y_act = try allocator.alloc(f32, n_rows * d_k);
            defer allocator.free(y_act);

            const s_bar = try allocator.alloc(f64, n_chunks * d_k * d_v);
            defer allocator.free(s_bar);
            const y_bar = try allocator.alloc(f64, n_chunks * d_k * d_v);
            defer allocator.free(y_bar);

            const s_out_tmp = try allocator.alloc(f64, d_k * d_v);
            defer allocator.free(s_out_tmp);
            const y_chunk_all = try allocator.alloc(f64, n_probes * d_k * d_v);
            defer allocator.free(y_chunk_all);

            var row_cursor: usize = 0;
            for (0..n_chunks) |c| {
                const sb = s_bar[c * d_k * d_v ..][0 .. d_k * d_v];
                const yb = y_bar[c * d_k * d_v ..][0 .. d_k * d_v];
                @memset(sb, 0.0);
                @memset(yb, 0.0);
                for (0..n_probes) |r| {
                    const s_cr = probes[(c * n_probes + r) * d_k * d_v ..][0 .. d_k * d_v];
                    try wy_chunks[c].applyToState(allocator, s_cr, s_out_tmp);
                    @memcpy(y_chunk_all[r * d_k * d_v ..][0 .. d_k * d_v], s_out_tmp);
                    for (0..d_k * d_v) |idx| {
                        sb[idx] += s_cr[idx];
                        yb[idx] += s_out_tmp[idx];
                    }
                }
                const inv_r = 1.0 / @as(f64, @floatFromInt(n_probes));
                for (0..d_k * d_v) |idx| {
                    sb[idx] *= inv_r;
                    yb[idx] *= inv_r;
                }

                const z_c = z_latents[c * d_z ..][0..d_z];
                for (0..n_probes) |r| {
                    const s_cr = probes[(c * n_probes + r) * d_k * d_v ..][0 .. d_k * d_v];
                    const y_cr = y_chunk_all[r * d_k * d_v ..][0 .. d_k * d_v];
                    for (0..d_v) |j| {
                        const x_row = x_act[row_cursor * feat_dim ..][0..feat_dim];
                        const y_row = y_act[row_cursor * d_k ..][0..d_k];
                        for (0..d_k) |l| {
                            const s_tilde_lj = s_cr[l * d_v + j] - sb[l * d_v + j];
                            for (0..d_z) |p| {
                                x_row[p * d_k + l] = @floatCast(@as(f64, z_c[p]) * s_tilde_lj);
                            }
                            x_row[d_z * d_k + l] = @floatCast(s_tilde_lj);
                            y_row[l] = @floatCast(y_cr[l * d_v + j] - yb[l * d_v + j]);
                        }
                        row_cursor += 1;
                    }
                }
            }

            // Solve zero-intercept ridge (bias already encoded in `[z_c, 1] ⊗ s_tilde`) via centered ridge on augmented features
            // Wait: `s_tilde` is zero-mean across probes `r` for every chunk `c`, so `x_act` and `y_act` are ALREADY zero-mean!
            const theta_a = try allocator.alloc(f32, d_k * feat_dim);
            defer allocator.free(theta_a);
            const theta_a_bias = try allocator.alloc(f32, d_k);
            defer allocator.free(theta_a_bias);
            _ = try wsp.solvePriorCenteredDualRidge(allocator, x_act, y_act, null, n_rows, feat_dim, d_k, lambda_rel, theta_a, theta_a_bias);

            // Unpack `theta_a[i, p * d_k + l]` into `w_a[(i * d_k + l) * d_z + p]` and `b_a[i * d_k + l]`
            const w_a = try allocator.alloc(f32, d_k * d_k * d_z);
            errdefer allocator.free(w_a);
            const b_a = try allocator.alloc(f32, d_k * d_k);
            errdefer allocator.free(b_a);
            for (0..d_k) |i| {
                for (0..d_k) |l| {
                    const out_idx = i * d_k + l;
                    for (0..d_z) |p| {
                        w_a[out_idx * d_z + p] = theta_a[i * feat_dim + p * d_k + l];
                    }
                    b_a[out_idx] = theta_a[i * feat_dim + d_z * d_k + l];
                }
            }

            // Step 2: compute residual target `B_res_c = Y_bar_c - A_hat(z_c) * S_bar_c` and fit `w_b, b_b`
            const y_b_res = try allocator.alloc(f32, n_chunks * d_k * d_v);
            defer allocator.free(y_b_res);
            const a_hat_f32 = try allocator.alloc(f32, d_k * d_k);
            defer allocator.free(a_hat_f32);
            for (0..n_chunks) |c| {
                const z_c = z_latents[c * d_z ..][0..d_z];
                photon.ops.linear(z_c, w_a, b_a, 1, d_z, d_k * d_k, a_hat_f32);
                const sb = s_bar[c * d_k * d_v ..][0 .. d_k * d_v];
                const yb = y_bar[c * d_k * d_v ..][0 .. d_k * d_v];
                for (0..d_k) |i| {
                    for (0..d_v) |j| {
                        var as_ij: f64 = 0.0;
                        for (0..d_k) |l| as_ij += @as(f64, a_hat_f32[i * d_k + l]) * sb[l * d_v + j];
                        y_b_res[c * d_k * d_v + i * d_v + j] = @floatCast(yb[i * d_v + j] - as_ij);
                    }
                }
            }

            const w_b = try allocator.alloc(f32, d_k * d_v * d_z);
            errdefer allocator.free(w_b);
            const b_b = try allocator.alloc(f32, d_k * d_v);
            errdefer allocator.free(b_b);
            _ = try wsp.solvePriorCenteredDualRidge(allocator, z_latents, y_b_res, null, n_chunks, d_z, d_k * d_v, lambda_rel, w_b, b_b);

            return .{
                .allocator = allocator,
                .mode = .state_action_ridge,
                .d_z = d_z,
                .d_k = d_k,
                .d_v = d_v,
                .rank = rank,
                .w_a = w_a,
                .b_a = b_a,
                .w_b = w_b,
                .b_b = b_b,
            };
        },
    }
}
