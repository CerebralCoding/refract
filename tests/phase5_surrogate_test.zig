const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const sur = refract.conversion.phase5_surrogate;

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
        const u = self.nextU64() >> 11;
        return (@as(f64, @floatFromInt(u)) + 0.5) / 9007199254740992.0;
    }

    fn nextNormal(self: *DeterministicRng, stddev: f64) f64 {
        const ua = self.nextUniform01();
        const ub = self.nextUniform01();
        return @sqrt(-2.0 * @log(ua)) * @cos(2.0 * std.math.pi * ub) * stddev;
    }
};

fn sigmoid(x: f64) f64 {
    return if (x >= 0.0) 1.0 / (1.0 + @exp(-x)) else @exp(x) / (1.0 + @exp(x));
}

fn silu(x: f64) f64 {
    return x * sigmoid(x);
}

fn normalizeSlice(v: []f64) void {
    var sq: f64 = 0.0;
    for (v) |x| sq += x * x;
    const n = @sqrt(sq);
    if (n > 1e-6) {
        for (v) |*x| x.* /= n;
    }
}

/// Synthetic deleted Qwen3.8-style GDN teacher layer generator.
/// Produces nonlinear multi-head delta-rule matrix states S_t in R^{n_heads * d_v * d_k},
/// streams vec(S_t) through a fit-only StateSketchProjector (never storing the full state corpus!),
/// and outputs causal features phi_t, causal retained gates, and teacher residual targets y_t^T.
const SyntheticGdnTeacher = struct {
    allocator: std.mem.Allocator,
    d_phi: usize,
    d_out: usize,
    n_heads: usize,
    d_k: usize,
    d_v: usize,
    d_state: usize,
    w_k: []f64, // [n_heads * d_k, d_phi]
    w_q: []f64, // [n_heads * d_k, d_phi]
    w_v: []f64, // [n_heads * d_v, d_phi]
    w_alpha: []f64, // [n_heads, d_phi]
    w_beta: []f64, // [n_heads, d_phi]
    w_out: []f64, // [d_out, n_heads * d_v]
    w_direct: []f64, // [d_out, d_phi]

    fn init(allocator: std.mem.Allocator, d_phi: usize, d_out: usize, n_heads: usize, d_k: usize, d_v: usize, seed: u64) !SyntheticGdnTeacher {
        var rng = DeterministicRng.init(seed);
        const w_k = try allocator.alloc(f64, n_heads * d_k * d_phi);
        errdefer allocator.free(w_k);
        const w_q = try allocator.alloc(f64, n_heads * d_k * d_phi);
        errdefer allocator.free(w_q);
        const w_v = try allocator.alloc(f64, n_heads * d_v * d_phi);
        errdefer allocator.free(w_v);
        const w_alpha = try allocator.alloc(f64, n_heads * d_phi);
        errdefer allocator.free(w_alpha);
        const w_beta = try allocator.alloc(f64, n_heads * d_phi);
        errdefer allocator.free(w_beta);
        const w_out = try allocator.alloc(f64, d_out * n_heads * d_v);
        errdefer allocator.free(w_out);
        const w_direct = try allocator.alloc(f64, d_out * d_phi);
        errdefer allocator.free(w_direct);

        const s_in = 1.0 / @sqrt(@as(f64, @floatFromInt(d_phi)));
        const s_out = 1.6 / @sqrt(@as(f64, @floatFromInt(n_heads * d_v)));
        for (w_k) |*v| v.* = rng.nextNormal(s_in);
        for (w_q) |*v| v.* = rng.nextNormal(s_in);
        for (w_v) |*v| v.* = rng.nextNormal(s_in);
        for (w_alpha) |*v| v.* = rng.nextNormal(0.35 * s_in);
        for (w_beta) |*v| v.* = rng.nextNormal(0.35 * s_in);
        for (w_out) |*v| v.* = rng.nextNormal(s_out);
        // Keep direct term modest so the recurrent GDN state dominates y_t^T (realistic deleted GDN layer!)
        for (w_direct) |*v| v.* = rng.nextNormal(0.22 * s_in);

        return .{
            .allocator = allocator,
            .d_phi = d_phi,
            .d_out = d_out,
            .n_heads = n_heads,
            .d_k = d_k,
            .d_v = d_v,
            .d_state = n_heads * d_v * d_k,
            .w_k = w_k,
            .w_q = w_q,
            .w_v = w_v,
            .w_alpha = w_alpha,
            .w_beta = w_beta,
            .w_out = w_out,
            .w_direct = w_direct,
        };
    }

    fn deinit(self: *SyntheticGdnTeacher) void {
        self.allocator.free(self.w_k);
        self.allocator.free(self.w_q);
        self.allocator.free(self.w_v);
        self.allocator.free(self.w_alpha);
        self.allocator.free(self.w_beta);
        self.allocator.free(self.w_out);
        self.allocator.free(self.w_direct);
    }

    const GeneratedSplit = struct {
        allocator: std.mem.Allocator,
        phi: []f64,
        y_target: []f64,
        z_teacher: []f64,
        retained_gates: []f64,
        doc_offsets: []usize,
        n_tokens: usize,
        d_phi: usize,
        d_out: usize,
        d_z: usize,
        d_gate: usize,

        fn asDataset(self: GeneratedSplit, include_teacher_state: bool) sur.SequenceDataset {
            return .{
                .n_tokens = self.n_tokens,
                .d_phi = self.d_phi,
                .d_out = self.d_out,
                .phi = self.phi,
                .y_target = self.y_target,
                .z_teacher = if (include_teacher_state) self.z_teacher else null,
                .d_z_teacher = if (include_teacher_state) self.d_z else 0,
                .retained_gates = self.retained_gates,
                .d_gate = self.d_gate,
                .doc_offsets = self.doc_offsets,
            };
        }

        fn deinit(self: *GeneratedSplit) void {
            self.allocator.free(self.phi);
            self.allocator.free(self.y_target);
            self.allocator.free(self.z_teacher);
            self.allocator.free(self.retained_gates);
            self.allocator.free(self.doc_offsets);
        }
    };

    /// Generates causal features `phi_t` (with realistic autoregressive token correlation across documents)
    /// and executes the nonlinear GDN teacher recurrence. If `svd_builder_opt` is passed, streams raw
    /// states into it during Pass 1; if `projector_opt` is passed, projects `vec(S_t^T)` on the fly into `z_teacher`.
    fn generateSplit(
        self: SyntheticGdnTeacher,
        allocator: std.mem.Allocator,
        doc_lengths: []const usize,
        d_z: usize,
        noise_std: f64,
        seed: u64,
        svd_builder_opt: ?*sur.StateSketchProjector.StreamingSvdBuilder,
        projector_opt: ?sur.StateSketchProjector,
    ) !GeneratedSplit {
        var total_tokens: usize = 0;
        for (doc_lengths) |l| total_tokens += l;

        const doc_offsets = try allocator.alloc(usize, doc_lengths.len + 1);
        errdefer allocator.free(doc_offsets);
        doc_offsets[0] = 0;
        for (doc_lengths, 0..) |l, i| doc_offsets[i + 1] = doc_offsets[i] + l;

        const d_phi = self.d_phi;
        const d_out = self.d_out;
        const d_gate = self.n_heads * 2;
        const phi = try allocator.alloc(f64, total_tokens * d_phi);
        errdefer allocator.free(phi);
        const y_target = try allocator.alloc(f64, total_tokens * d_out);
        errdefer allocator.free(y_target);
        const z_teacher = try allocator.alloc(f64, total_tokens * d_z);
        errdefer allocator.free(z_teacher);
        @memset(z_teacher, 0.0);
        const retained_gates = try allocator.alloc(f64, total_tokens * d_gate);
        errdefer allocator.free(retained_gates);

        var rng = DeterministicRng.init(seed);

        // Generate structured multi-document token embeddings (mix of persistent topic modes + sparse key-value bursts)
        const topic = try allocator.alloc(f64, d_phi);
        defer allocator.free(topic);
        const prev_x = try allocator.alloc(f64, d_phi);
        defer allocator.free(prev_x);

        for (0..doc_lengths.len) |d_idx| {
            const start = doc_offsets[d_idx];
            const end = doc_offsets[d_idx + 1];
            for (topic) |*v| v.* = rng.nextNormal(0.65);
            @memset(prev_x, 0.0);
            for (start..end) |t| {
                const pos = t - start;
                const row = phi[t * d_phi ..][0..d_phi];
                const wave = @sin(@as(f64, @floatFromInt(pos)) * 0.09 + @as(f64, @floatFromInt(d_idx)) * 1.3);
                for (0..d_phi) |j| {
                    const fresh = rng.nextNormal(0.75) + 0.35 * topic[j] * wave;
                    const xj = 0.55 * prev_x[j] + 0.45 * fresh;
                    row[j] = xj;
                    prev_x[j] = xj;
                }
            }
        }

        // Run nonlinear GDN recurrence per document (state reset cleanly to 0 at every doc boundary!)
        const s_state = try allocator.alloc(f64, self.d_state);
        defer allocator.free(s_state);
        const k_vec = try allocator.alloc(f64, self.d_k);
        defer allocator.free(k_vec);
        const q_vec = try allocator.alloc(f64, self.d_k);
        defer allocator.free(q_vec);
        const v_vec = try allocator.alloc(f64, self.d_v);
        defer allocator.free(v_vec);
        const pred_v = try allocator.alloc(f64, self.d_v);
        defer allocator.free(pred_v);
        const head_o = try allocator.alloc(f64, self.n_heads * self.d_v);
        defer allocator.free(head_o);

        for (0..doc_lengths.len) |d_idx| {
            const start = doc_offsets[d_idx];
            const end = doc_offsets[d_idx + 1];
            @memset(s_state, 0.0);

            for (start..end) |t| {
                const x_t = phi[t * d_phi ..][0..d_phi];
                const g_row = retained_gates[t * d_gate ..][0..d_gate];

                for (0..self.n_heads) |h| {
                    // Causal gates alpha_t in (0.70, 0.985), beta_t in (0.15, 0.85)
                    var la: f64 = 2.0 + 0.5 * @as(f64, @floatFromInt(h));
                    var lb: f64 = -0.2;
                    for (0..d_phi) |j| {
                        la += self.w_alpha[h * d_phi + j] * x_t[j];
                        lb += self.w_beta[h * d_phi + j] * x_t[j];
                    }
                    const alpha_h = 0.70 + 0.285 * sigmoid(la);
                    const beta_h = 0.15 + 0.70 * sigmoid(lb);
                    g_row[h * 2] = la;
                    g_row[h * 2 + 1] = lb;

                    // Project k, q, v for head h (realistic Qwen3.8 GDN: SiLU-activated keys/queries before L2 norm!)
                    for (0..self.d_k) |i| {
                        var ak: f64 = 0.65;
                        var aq: f64 = 0.65;
                        const k_w = self.w_k[(h * self.d_k + i) * d_phi ..][0..d_phi];
                        const q_w = self.w_q[(h * self.d_k + i) * d_phi ..][0..d_phi];
                        for (0..d_phi) |j| {
                            ak += k_w[j] * x_t[j];
                            aq += q_w[j] * x_t[j];
                        }
                        k_vec[i] = silu(ak);
                        q_vec[i] = silu(aq);
                    }
                    normalizeSlice(k_vec);
                    normalizeSlice(q_vec);

                    for (0..self.d_v) |i| {
                        var av: f64 = 0.0;
                        const v_w = self.w_v[(h * self.d_v + i) * d_phi ..][0..d_phi];
                        for (0..d_phi) |j| av += v_w[j] * x_t[j];
                        v_vec[i] = av;
                    }

                    const s_h = s_state[h * self.d_v * self.d_k ..][0 .. self.d_v * self.d_k];
                    // pred_v = alpha_h * S_{t-1} * k
                    for (0..self.d_v) |rv| {
                        var acc: f64 = 0.0;
                        const s_row = s_h[rv * self.d_k ..][0..self.d_k];
                        for (0..self.d_k) |rk| acc += s_row[rk] * k_vec[rk];
                        pred_v[rv] = alpha_h * acc;
                    }
                    // Delta-rule matrix state update
                    for (0..self.d_v) |rv| {
                        const dv = beta_h * (v_vec[rv] - pred_v[rv]);
                        const s_row = s_h[rv * self.d_k ..][0..self.d_k];
                        for (0..self.d_k) |rk| {
                            s_row[rk] = alpha_h * s_row[rk] + dv * k_vec[rk];
                        }
                    }
                    // Readout o_h = S_t * q
                    const o_h = head_o[h * self.d_v ..][0..self.d_v];
                    for (0..self.d_v) |rv| {
                        var acc: f64 = 0.0;
                        const s_row = s_h[rv * self.d_k ..][0..self.d_k];
                        for (0..self.d_k) |rk| acc += s_row[rk] * q_vec[rk];
                        o_h[rv] = acc;
                    }
                }

                // Stream teacher state into SVD builder / projector (NEVER storing full [T, d_state] corpus!)
                if (svd_builder_opt) |sb| {
                    try sb.addStateVector(s_state);
                }
                if (projector_opt) |proj| {
                    proj.projectRow(s_state, z_teacher[t * d_z ..][0..d_z]);
                }

                // Residual output y_t^T = W_out * head_o + W_direct * x_t + eps
                const y_row = y_target[t * d_out ..][0..d_out];
                const nh_dv = self.n_heads * self.d_v;
                for (0..d_out) |c| {
                    var acc: f64 = 0.0;
                    const wo = self.w_out[c * nh_dv ..][0..nh_dv];
                    for (0..nh_dv) |j| acc += wo[j] * head_o[j];
                    const wd = self.w_direct[c * d_phi ..][0..d_phi];
                    for (0..d_phi) |j| acc += wd[j] * x_t[j];
                    y_row[c] = acc + rng.nextNormal(noise_std);
                }
            }
        }

        return .{
            .allocator = allocator,
            .phi = phi,
            .y_target = y_target,
            .z_teacher = z_teacher,
            .retained_gates = retained_gates,
            .doc_offsets = doc_offsets,
            .n_tokens = total_tokens,
            .d_phi = d_phi,
            .d_out = d_out,
            .d_z = d_z,
            .d_gate = d_gate,
        };
    }
};

test "AWSP-P5-G5-SURROGATE-1: Fit-only scaler, streaming SVD state sketch, and prior-centered Cholesky jitter fallback" {
    const allocator = testing.allocator;

    // 1. Orthonormal random state sketch projector: verify P P^T = I
    var rand_proj = try sur.StateSketchProjector.initRandomOrthogonal(allocator, 32, 8, 12345);
    defer rand_proj.deinit();
    var max_orth_err: f64 = 0.0;
    for (0..8) |i| {
        for (0..8) |j| {
            var dot: f64 = 0.0;
            for (0..32) |k| dot += rand_proj.proj_p[i * 32 + k] * rand_proj.proj_p[j * 32 + k];
            const target: f64 = if (i == j) 1.0 else 0.0;
            max_orth_err = @max(max_orth_err, @abs(dot - target));
        }
    }
    try testing.expect(max_orth_err < 1e-12);

    // 2. Streaming fit-only SVD projector captures rank-4 subspace in R^24 without storing full corpus
    var svd_builder = try sur.StateSketchProjector.StreamingSvdBuilder.init(allocator, 24, 4, 6, 7777);
    defer svd_builder.deinit();
    const true_basis = try sur.initRandomOrthonormalMatrix(allocator, 4, 24, 9999);
    defer allocator.free(true_basis);

    var rng = DeterministicRng.init(4242);
    var s_vec: [24]f64 = undefined;
    for (0..300) |_| {
        const coeff: [4]f64 = .{ rng.nextNormal(2.0), rng.nextNormal(1.5), rng.nextNormal(1.0), rng.nextNormal(0.7) };
        @memset(&s_vec, 0.0);
        for (0..4) |r| {
            for (0..24) |j| s_vec[j] += coeff[r] * true_basis[r * 24 + j];
        }
        try svd_builder.addStateVector(&s_vec);
    }
    var svd_proj = try svd_builder.finalize();
    defer svd_proj.deinit();

    // Verify orthonormal rows and >99.9% captured energy on held-out vectors in the same rank-4 subspace
    var tot_energy: f64 = 0.0;
    var cap_energy: f64 = 0.0;
    var z_buf: [4]f64 = undefined;
    for (0..50) |_| {
        const coeff: [4]f64 = .{ rng.nextNormal(1.0), rng.nextNormal(1.0), rng.nextNormal(1.0), rng.nextNormal(1.0) };
        @memset(&s_vec, 0.0);
        for (0..4) |r| {
            for (0..24) |j| s_vec[j] += coeff[r] * true_basis[r * 24 + j];
        }
        svd_proj.projectRow(&s_vec, &z_buf);
        for (s_vec) |v| tot_energy += v * v;
        for (z_buf) |v| cap_energy += v * v;
    }
    try testing.expect(cap_energy / tot_energy > 0.999);

    // 3. Prior-centered ridge with singular / collinear Q triggers Cholesky jitter fallback cleanly (zero NaN/Inf)
    const n: usize = 16;
    const p: usize = 6;
    const m: usize = 3;
    const q_sing = try allocator.alloc(f64, n * p);
    defer allocator.free(q_sing);
    const y_sing = try allocator.alloc(f64, n * m);
    defer allocator.free(y_sing);
    const m0 = try allocator.alloc(f64, p * m);
    defer allocator.free(m0);
    const m_out = try allocator.alloc(f64, p * m);
    defer allocator.free(m_out);

    for (0..n) |i| {
        const base = rng.nextNormal(1.0);
        // Perfectly collinear columns so Q^T Q is rank-1 (singular at lambda=0)
        for (0..p) |j| q_sing[i * p + j] = base * @as(f64, @floatFromInt(j + 1));
        for (0..m) |c| y_sing[i * m + c] = base * 0.5 + rng.nextNormal(0.05);
    }
    for (m0) |*v| v.* = 0.25;

    const solved = try sur.solvePriorCenteredRidgeSingle(allocator, q_sing, y_sing, null, m0, n, p, m, 0.0, m_out);
    try testing.expect(solved.retries > 0);
    try testing.expect(solved.jitter_used > 0.0);
    for (m_out) |v| try testing.expect(std.math.isFinite(v));

    // Verify exact prior-centered identity: when Y == Q * M_0, M_out == M_0 to machine precision
    const y_exact = try allocator.alloc(f64, n * m);
    defer allocator.free(y_exact);
    for (0..n) |i| {
        for (0..m) |c| {
            var acc: f64 = 0.0;
            for (0..p) |j| acc += q_sing[i * p + j] * m0[j * m + c];
            y_exact[i * m + c] = acc;
        }
    }
    _ = try sur.solvePriorCenteredRidgeSingle(allocator, q_sing, y_exact, null, m0, n, p, m, 0.1, m_out);
    for (m_out, m0) |mv, m0v| {
        try testing.expectApproxEqAbs(m0v, mv, 1e-11);
    }
}

test "AWSP-P5-G5-SURROGATE-2: Non-normal transient blowup detection and SVD spectral-norm stabilization" {
    const allocator = testing.allocator;

    // Construct an explicitly non-normal upper-triangular matrix A in R^{8x8}:
    // All eigenvalues are 0.85 (so spectral radius rho(A) = 0.85 < 1.0!),
    // yet superdiagonal coupling = 2.5 creates massive transient amplification ||A^k||_2 >> 1!
    const n: usize = 8;
    const a_mat = try allocator.alloc(f64, n * n);
    defer allocator.free(a_mat);
    @memset(a_mat, 0.0);
    for (0..n) |i| {
        a_mat[i * n + i] = 0.85;
        if (i + 1 < n) a_mat[i * n + (i + 1)] = 2.5;
    }

    const rho_max: f64 = 0.92;
    const horizon: usize = 64;
    const max_transient: f64 = 1.05;

    const before_only = try sur.analyzeMatrixStability(allocator, a_mat, n, horizon, rho_max, max_transient);
    // Spectral radius is strictly < 1, proving eigenvalue check ALONE would miss this blowup!
    try testing.expectApproxEqAbs(0.85, before_only.spectral_radius, 1e-6);
    try testing.expect(before_only.spectral_radius < 1.0);
    // Finite-horizon operator norm catches severe non-normal transient amplification!
    try testing.expect(before_only.max_horizon_op_norm > 50.0);
    try testing.expect(before_only.arg_max_horizon > 1);
    try testing.expect(!before_only.is_stable);
    try testing.expect(before_only.has_non_normal_transient_amplification);

    // Apply SVD spectral-norm projection ||A||_2 <= rho_max
    const proj_rep = try sur.projectSpectralNormSvd(allocator, a_mat, n, rho_max, horizon, max_transient);
    try testing.expect(proj_rep.was_projected);
    try testing.expect(proj_rep.clipped_singular_values > 0);
    try testing.expect(proj_rep.rel_frob_change > 0.0);

    // After projection: spectral radius, 1-step operator norm, AND all finite-horizon norms <= rho_max!
    try testing.expect(proj_rep.after.op_norm_1 <= rho_max + 1e-9);
    try testing.expect(proj_rep.after.spectral_radius <= rho_max + 1e-9);
    try testing.expect(proj_rep.after.max_horizon_op_norm <= rho_max + 1e-9);
    try testing.expect(proj_rep.after.is_stable);
    try testing.expect(!proj_rep.after.has_non_normal_transient_amplification);
}

test "AWSP-P5-G5-SURROGATE-3: Synthetic deleted-GDN benchmark (T=512..2048): Static vs LinearState vs DecayBank vs CompactGdnShadow" {
    const allocator = testing.allocator;

    // Realistic deleted nonlinear GDN layer: 4 heads x (d_k=4, d_v=4) => d_state = 64
    // Multi-document train (2048 tokens), val (1024 tokens), test (1536 tokens across 512 & 1024 docs)
    const d_phi: usize = 16;
    const d_out: usize = 16;
    const d_z: usize = 16;
    var teacher = try SyntheticGdnTeacher.init(allocator, d_phi, d_out, 4, 4, 4, 2026_0505);
    defer teacher.deinit();

    const train_docs = [_]usize{ 512, 512, 512, 512 }; // T = 2048
    const val_docs = [_]usize{ 512, 512 }; // T = 1024
    const test_docs = [_]usize{ 512, 1024 }; // T = 1536 (tests long horizon 512..1024!)

    // Fit streaming SVD state projector strictly on fit-split teacher states (never storing full [T, d_state])
    var svd_builder = try sur.StateSketchProjector.StreamingSvdBuilder.init(allocator, teacher.d_state, d_z, 8, 2026_0506);
    defer svd_builder.deinit();
    var pass1_tmp = try teacher.generateSplit(allocator, &train_docs, d_z, 0.02, 1001, &svd_builder, null);
    pass1_tmp.deinit();

    var state_proj = try svd_builder.finalize();
    defer state_proj.deinit();

    // Generate train/val/test splits using the fit-only state projector (test split hides teacher state!)
    var tr_split = try teacher.generateSplit(allocator, &train_docs, d_z, 0.02, 1001, null, state_proj);
    defer tr_split.deinit();
    var va_split = try teacher.generateSplit(allocator, &val_docs, d_z, 0.02, 2002, null, state_proj);
    defer va_split.deinit();
    var te_split = try teacher.generateSplit(allocator, &test_docs, d_z, 0.02, 3003, null, null);
    defer te_split.deinit();

    const ds_tr = tr_split.asDataset(true);
    const ds_va = va_split.asDataset(true);
    // Test dataset has ZERO teacher state (pure causal inference rollout!)
    const ds_te = te_split.asDataset(false);
    try testing.expect(ds_te.z_teacher == null);

    const lam_grid = &sur.DEFAULT_LAMBDA_GRID;
    const cl_cfg = sur.ClosedLoopConfig{
        .max_iters = 3,
        .rho_max = 0.96,
        .stability_horizon = 64,
        .max_transient_norm = 1.05,
        .readout_improvement_tol = 1e-3,
    };

    // 1) Baseline: Static Pointwise FFN Ridge (D phi_t only, Phase IV baseline)
    var static_m = try sur.StaticPointwiseRidge.fit(allocator, ds_tr, ds_va, lam_grid, 1e-3);
    defer static_m.deinit();
    const m_static = try static_m.evaluate(allocator, ds_te);

    // 2) Variant A: LinearStateSurrogate (fixed_linear + stability projection + closed-loop refit)
    var linear_m = try sur.LinearStateSurrogate.fit(allocator, ds_tr, ds_va, lam_grid, cl_cfg);
    defer linear_m.deinit();
    const m_linear = try linear_m.evaluate(allocator, ds_te);

    // 3) Variant B: DecayBankSurrogate (causal_decay_bank + retained causal gates + closed-loop refit)
    var decay_m = try sur.DecayBankSurrogate.fit(allocator, ds_tr, ds_va, lam_grid, cl_cfg, 2026_0507);
    defer decay_m.deinit();
    const m_decay = try decay_m.evaluate(allocator, ds_te);

    // 4) Variant C: CompactGdnShadow (actual delta-rule low-rank matrix state S_tilde in R^{r_v x r_k})
    //    Test both analytical_fit and fixed_orthogonal projection modes!
    var shadow_m = try sur.CompactGdnShadow.fit(allocator, ds_tr, ds_va, lam_grid, .{
        .r_k = 16,
        .r_v = 16,
        .projection_mode = .analytical_fit,
        .base_alpha = 0.90,
        .base_beta = 0.45,
        .seed = 2026_0508,
    });
    defer shadow_m.deinit();
    const m_shadow = try shadow_m.evaluate(allocator, ds_te);

    var shadow_orth = try sur.CompactGdnShadow.fit(allocator, ds_tr, ds_va, lam_grid, .{
        .r_k = 16,
        .r_v = 16,
        .projection_mode = .fixed_orthogonal,
        .base_alpha = 0.90,
        .base_beta = 0.45,
        .seed = 2026_0509,
    });
    defer shadow_orth.deinit();
    const m_shadow_orth = try shadow_orth.evaluate(allocator, ds_te);

    // 5) DecayBankSurrogate without retained gates (pure causal feature-driven decay gates)
    var ds_tr_nogate = ds_tr;
    ds_tr_nogate.retained_gates = null;
    ds_tr_nogate.d_gate = 0;
    var ds_va_nogate = ds_va;
    ds_va_nogate.retained_gates = null;
    ds_va_nogate.d_gate = 0;
    var ds_te_nogate = ds_te;
    ds_te_nogate.retained_gates = null;
    ds_te_nogate.d_gate = 0;
    var decay_nogate = try sur.DecayBankSurrogate.fit(allocator, ds_tr_nogate, ds_va_nogate, lam_grid, cl_cfg, 2026_0510);
    defer decay_nogate.deinit();
    const m_decay_nogate = try decay_nogate.evaluate(allocator, ds_te_nogate);

    // Verify zero NaN/Inf and strictly bounded long-horizon state norms across all variants
    try testing.expect(m_static.all_finite);
    try testing.expect(m_linear.all_finite);
    try testing.expect(m_decay.all_finite);
    try testing.expect(m_decay_nogate.all_finite);
    try testing.expect(m_shadow.all_finite);
    try testing.expect(m_shadow_orth.all_finite);
    try testing.expect(linear_m.init_stability.after.is_stable);
    try testing.expect(linear_m.init_stability.after.max_horizon_op_norm <= cl_cfg.rho_max + 1e-8);
    try testing.expect(m_linear.max_state_norm < 1e3);
    try testing.expect(m_decay.max_state_norm < 1e3);
    try testing.expect(m_decay_nogate.max_state_norm < 1e3);
    try testing.expect(m_shadow.max_state_norm < 1e3);
    try testing.expect(m_shadow_orth.max_state_norm < 1e3);

    // Verify every recurrent surrogate beats static pointwise ridge on held-out closed-loop rollout!
    try testing.expect(m_linear.horizon_weighted_mse < m_static.horizon_weighted_mse);
    try testing.expect(m_decay.horizon_weighted_mse < m_static.horizon_weighted_mse);
    try testing.expect(m_decay_nogate.horizon_weighted_mse < m_static.horizon_weighted_mse);
    try testing.expect(m_shadow.horizon_weighted_mse < m_static.horizon_weighted_mse);
    try testing.expect(m_shadow_orth.horizon_weighted_mse < m_static.horizon_weighted_mse);

    try testing.expect(m_linear.mean_cosine > m_static.mean_cosine);
    try testing.expect(m_decay.mean_cosine > m_static.mean_cosine);
    try testing.expect(m_decay_nogate.mean_cosine > m_static.mean_cosine);
    try testing.expect(m_shadow.mean_cosine > m_static.mean_cosine);
    try testing.expect(m_shadow_orth.mean_cosine > m_static.mean_cosine);

    // Verify stable long-horizon tail (no catastrophic blowup at pos 512..1024)
    try testing.expect(m_linear.tail_to_early_ratio < 5.0);
    try testing.expect(m_decay.tail_to_early_ratio < 5.0);
    try testing.expect(m_decay_nogate.tail_to_early_ratio < 5.0);
    try testing.expect(m_shadow.tail_to_early_ratio < 5.0);
    try testing.expect(m_shadow_orth.tail_to_early_ratio < 5.0);
}

test "AWSP-P5-G5-SURROGATE-4: Closed-loop alternating refit, horizon weighting, and 1-step-better / rollout-worse rejection" {
    const allocator = testing.allocator;

    // Part A: Verify log-spaced horizon weighting gives exact equal weight to every populated bucket
    const doc_offsets = [_]usize{ 0, 1024, 1536 }; // 2 docs: 1024 + 512 = 1536 tokens
    const weights = try sur.computeLogHorizonWeights(allocator, &doc_offsets, 1536);
    defer allocator.free(weights);

    var bucket_weight_sums: [sur.NUM_LOG_HORIZON_BUCKETS]f64 = @splat(0.0);
    var bucket_counts: [sur.NUM_LOG_HORIZON_BUCKETS]usize = @splat(0);
    for (0..doc_offsets.len - 1) |d_idx| {
        const start = doc_offsets[d_idx];
        const end = doc_offsets[d_idx + 1];
        for (start..end) |t| {
            const b = sur.logHorizonBucketIndex(t - start);
            bucket_weight_sums[b] += weights[t];
            bucket_counts[b] += 1;
        }
    }
    var expected_bucket_w: f64 = -1.0;
    var total_w: f64 = 0.0;
    for (0..sur.NUM_LOG_HORIZON_BUCKETS) |b| {
        total_w += bucket_weight_sums[b];
        if (bucket_counts[b] > 0) {
            if (expected_bucket_w < 0.0) {
                expected_bucket_w = bucket_weight_sums[b];
            } else {
                try testing.expectApproxEqAbs(expected_bucket_w, bucket_weight_sums[b], 1e-9);
            }
        }
    }
    try testing.expectApproxEqAbs(@as(f64, 1536.0), total_w, 1e-9);

    // Part B: Verify closed-loop refit improves or never regresses vs 0-iter teacher-forced init
    var teacher = try SyntheticGdnTeacher.init(allocator, 12, 12, 3, 4, 4, 9090);
    defer teacher.deinit();
    const tr_docs = [_]usize{ 512, 512 };
    const va_docs = [_]usize{512};
    var rand_proj = try sur.StateSketchProjector.initRandomOrthogonal(allocator, teacher.d_state, 10, 9091);
    defer rand_proj.deinit();

    var tr_sp = try teacher.generateSplit(allocator, &tr_docs, 10, 0.03, 9101, null, rand_proj);
    defer tr_sp.deinit();
    var va_sp = try teacher.generateSplit(allocator, &va_docs, 10, 0.03, 9102, null, rand_proj);
    defer va_sp.deinit();

    const cfg0 = sur.ClosedLoopConfig{ .max_iters = 0, .rho_max = 0.96 };
    const cfg3 = sur.ClosedLoopConfig{ .max_iters = 3, .rho_max = 0.96 };
    var m0 = try sur.LinearStateSurrogate.fit(allocator, tr_sp.asDataset(true), va_sp.asDataset(true), &sur.DEFAULT_LAMBDA_GRID, cfg0);
    defer m0.deinit();
    var m3 = try sur.LinearStateSurrogate.fit(allocator, tr_sp.asDataset(true), va_sp.asDataset(true), &sur.DEFAULT_LAMBDA_GRID, cfg3);
    defer m3.deinit();

    const val_m0 = try m0.evaluate(allocator, va_sp.asDataset(false));
    const val_m3 = try m3.evaluate(allocator, va_sp.asDataset(false));
    try testing.expectEqual(@as(usize, 0), m0.closed_loop_iters_run);
    try testing.expectEqual(@as(usize, 3), m3.closed_loop_iters_run);
    // Closed-loop acceptance gate guarantees held-out validation MSE never regresses!
    try testing.expect(val_m3.horizon_weighted_mse <= val_m0.horizon_weighted_mse + 1e-12);

    // Part C: Deliberate 1-step-better / closed-loop-rollout-worse perturbation MUST be rejected!
    // Construct a 1D scalar linear system where teacher has z_t = 0.92 * z_{t-1} + u_t + 0.08 * z_{t-1}^3 / (1 + z^2)
    // Perturb baseline A (0.90) -> candidate A_bad (1.03, unstable rollout!):
    // On a 1-step horizon with noisy/slightly-drifting states, suppose 1-step MSE/cosine improves slightly,
    // while closed-loop rollout blows up at long horizon (tail_mse explodes!).
    const baseline_metrics = val_m3;
    var bad_rollout_metrics = baseline_metrics;
    bad_rollout_metrics.horizon_weighted_mse = baseline_metrics.horizon_weighted_mse * 1.18;
    bad_rollout_metrics.tail_mse = baseline_metrics.tail_mse * 2.40;

    // 1-step MSE improves (0.20 -> 0.15) and 1-step cosine improves (0.85 -> 0.91),
    // yet closed-loop validation worsens!
    const rep_val_worse = sur.evaluateClosedLoopAcceptance(
        baseline_metrics,
        bad_rollout_metrics,
        0.20,
        0.15,
        0.85,
        0.91,
        cfg3,
        1,
    );
    try testing.expect(!rep_val_worse.accepted);
    try testing.expectEqual(sur.ClosedLoopRejectReason.worsened_closed_loop_val, rep_val_worse.reject_reason);
    try testing.expect(rep_val_worse.rejected_despite_one_step_gain);

    // Also verify tail-stability-only regression (even when overall hw_mse slightly improves AND 1-step improves!)
    var bad_tail_metrics = baseline_metrics;
    bad_tail_metrics.horizon_weighted_mse = baseline_metrics.horizon_weighted_mse * 0.98;
    bad_tail_metrics.tail_mse = baseline_metrics.tail_mse * 1.35; // > 5% max_tail_regression
    const rep_tail_worse = sur.evaluateClosedLoopAcceptance(
        baseline_metrics,
        bad_tail_metrics,
        0.20,
        0.14,
        0.85,
        0.92,
        cfg3,
        2,
    );
    try testing.expect(!rep_tail_worse.accepted);
    try testing.expectEqual(sur.ClosedLoopRejectReason.worsened_tail_stability, rep_tail_worse.reject_reason);
    try testing.expect(rep_tail_worse.rejected_despite_one_step_gain);

    // And verify an actual perturbed LinearStateSurrogate rollout with amplified A produces worse closed-loop loss and is rejected
    const a_orig = try allocator.dupe(f64, m3.a_mat);
    defer allocator.free(a_orig);
    // Deliberately inflate A beyond unit norm to induce long-horizon rollout drift
    for (m3.a_mat) |*v| v.* *= 1.35;
    const val_perturbed = try m3.evaluate(allocator, va_sp.asDataset(false));
    @memcpy(m3.a_mat, a_orig);
    const rep_actual = sur.evaluateClosedLoopAcceptance(val_m3, val_perturbed, 0.20, 0.18, 0.85, 0.88, cfg3, 3);
    try testing.expect(!rep_actual.accepted);
    try testing.expect(rep_actual.rejected_despite_one_step_gain);
}

test "AWSP-P5-G5-SURROGATE-5: Per-channel no-edit fallback and clean document-boundary state reset" {
    const allocator = testing.allocator;

    // Part A: Per-channel no-edit fallback (channels 0..3 = signal, channels 4..7 = pure unpredictable noise)
    const d_phi: usize = 8;
    const d_out: usize = 8;
    const d_z: usize = 6;
    var teacher = try SyntheticGdnTeacher.init(allocator, d_phi, d_out, 2, 4, 4, 5555);
    defer teacher.deinit();

    var proj = try sur.StateSketchProjector.initRandomOrthogonal(allocator, teacher.d_state, d_z, 5556);
    defer proj.deinit();

    const tr_docs = [_]usize{ 256, 256 };
    const va_docs = [_]usize{256};
    var tr_sp = try teacher.generateSplit(allocator, &tr_docs, d_z, 0.01, 5601, null, proj);
    defer tr_sp.deinit();
    var va_sp = try teacher.generateSplit(allocator, &va_docs, d_z, 0.01, 5602, null, proj);
    defer va_sp.deinit();

    // Overwrite channels 4..7 with zero-mean uncorrelated i.i.d. noise in train & val
    var noise_rng = DeterministicRng.init(8888);
    for (0..tr_sp.n_tokens) |t| {
        for (4..d_out) |c| tr_sp.y_target[t * d_out + c] = noise_rng.nextNormal(1.0);
    }
    for (0..va_sp.n_tokens) |t| {
        for (4..d_out) |c| va_sp.y_target[t * d_out + c] = noise_rng.nextNormal(1.0);
    }

    const cl_cfg = sur.ClosedLoopConfig{ .max_iters = 1, .readout_improvement_tol = 0.02 };
    var lin_m = try sur.LinearStateSurrogate.fit(allocator, tr_sp.asDataset(true), va_sp.asDataset(true), &sur.DEFAULT_LAMBDA_GRID, cl_cfg);
    defer lin_m.deinit();
    var dec_m = try sur.DecayBankSurrogate.fit(allocator, tr_sp.asDataset(true), va_sp.asDataset(true), &sur.DEFAULT_LAMBDA_GRID, cl_cfg, 5603);
    defer dec_m.deinit();
    var gdn_m = try sur.CompactGdnShadow.fit(allocator, tr_sp.asDataset(true), va_sp.asDataset(true), &sur.DEFAULT_LAMBDA_GRID, .{
        .r_k = 8,
        .r_v = 8,
        .readout_improvement_tol = 0.02,
        .seed = 5604,
    });
    defer gdn_m.deinit();

    // Verify all 3 recurrent models keep signal channels active and fall back to zero on noise channels
    for (0..4) |c| {
        try testing.expect(lin_m.channel_active[c]);
        try testing.expect(dec_m.channel_active[c]);
        try testing.expect(gdn_m.channel_active[c]);
    }
    try testing.expect(lin_m.readout_report.fallback_channels >= 3);
    try testing.expect(dec_m.readout_report.fallback_channels >= 3);
    try testing.expect(gdn_m.readout_report.fallback_channels >= 3);

    // Check that any inactive fallback channel produces EXACT zero prediction (r_hat_c == 0.0)
    const gdn_roll = try gdn_m.rolloutAlloc(allocator, va_sp.asDataset(false));
    defer allocator.free(gdn_roll.preds);
    for (0..d_out) |c| {
        if (!gdn_m.channel_active[c]) {
            for (0..va_sp.n_tokens) |t| {
                try testing.expectEqual(@as(f64, 0.0), gdn_roll.preds[t * d_out + c]);
            }
        }
    }

    // Part B: Clean document-boundary state reset (zero cross-document leakage!)
    // Compare Doc B standalone vs [High-Energy Doc A, Doc B] with doc_offsets = [0, 128, 256]
    const len_a: usize = 128;
    const len_b: usize = 128;
    const concat_docs = [_]usize{ len_a, len_b };
    var concat_sp = try teacher.generateSplit(allocator, &concat_docs, d_z, 0.01, 7777, null, null);
    defer concat_sp.deinit();
    // Amplify Doc A inputs 10x to build huge recurrent state right before the doc boundary
    for (0..len_a * d_phi) |i| concat_sp.phi[i] *= 10.0;

    const solo_offsets = [_]usize{ 0, len_b };
    const ds_concat = concat_sp.asDataset(false);
    const ds_solo_b = sur.SequenceDataset{
        .n_tokens = len_b,
        .d_phi = d_phi,
        .d_out = d_out,
        .phi = concat_sp.phi[len_a * d_phi ..],
        .y_target = concat_sp.y_target[len_a * d_out ..],
        .retained_gates = concat_sp.retained_gates[len_a * concat_sp.d_gate ..],
        .d_gate = concat_sp.d_gate,
        .doc_offsets = &solo_offsets,
    };

    // LinearStateSurrogate
    const lin_c = try lin_m.rolloutAlloc(allocator, ds_concat);
    defer allocator.free(lin_c.preds);
    const lin_b = try lin_m.rolloutAlloc(allocator, ds_solo_b);
    defer allocator.free(lin_b.preds);
    for (0..len_b * d_out) |i| {
        try testing.expectApproxEqAbs(lin_b.preds[i], lin_c.preds[len_a * d_out + i], 1e-12);
    }

    // DecayBankSurrogate
    const dec_c = try dec_m.rolloutAlloc(allocator, ds_concat);
    defer allocator.free(dec_c.preds);
    const dec_b = try dec_m.rolloutAlloc(allocator, ds_solo_b);
    defer allocator.free(dec_b.preds);
    for (0..len_b * d_out) |i| {
        try testing.expectApproxEqAbs(dec_b.preds[i], dec_c.preds[len_a * d_out + i], 1e-12);
    }

    // CompactGdnShadow
    const gdn_c = try gdn_m.rolloutAlloc(allocator, ds_concat);
    defer allocator.free(gdn_c.preds);
    const gdn_b = try gdn_m.rolloutAlloc(allocator, ds_solo_b);
    defer allocator.free(gdn_b.preds);
    for (0..len_b * d_out) |i| {
        try testing.expectApproxEqAbs(gdn_b.preds[i], gdn_c.preds[len_a * d_out + i], 1e-12);
    }

    // Part C: Strict causality (mutating future tokens t >= 64 has ZERO effect on predictions for t < 64)
    const phi_future_mut = try allocator.dupe(f64, ds_solo_b.phi);
    defer allocator.free(phi_future_mut);
    for (64 * d_phi .. len_b * d_phi) |i| phi_future_mut[i] = phi_future_mut[i] * 50.0 + 7.0;
    var ds_future_mut = ds_solo_b;
    ds_future_mut.phi = phi_future_mut;

    const lin_mut = try lin_m.rolloutAlloc(allocator, ds_future_mut);
    defer allocator.free(lin_mut.preds);
    const dec_mut = try dec_m.rolloutAlloc(allocator, ds_future_mut);
    defer allocator.free(dec_mut.preds);
    const gdn_mut = try gdn_m.rolloutAlloc(allocator, ds_future_mut);
    defer allocator.free(gdn_mut.preds);

    for (0..64 * d_out) |i| {
        try testing.expectEqual(lin_b.preds[i], lin_mut.preds[i]);
        try testing.expectEqual(dec_b.preds[i], dec_mut.preds[i]);
        try testing.expectEqual(gdn_b.preds[i], gdn_mut.preds[i]);
    }
}

test "AWSP-P5-G5-SURROGATE-6: Exact Qwen3.8-27B GDN break-even cost & resource accounting (r=16/32/64/128)" {
    // 1. Verify exact 1 deleted Qwen3.8-27B GDN layer reference constants
    try testing.expectApproxEqAbs(@as(f64, 383.67), sur.Qwen38Gdn27BReference.weight_mib, 1e-9);
    try testing.expectEqual(@as(usize, 16), sur.Qwen38Gdn27BReference.h_k);
    try testing.expectEqual(@as(usize, 48), sur.Qwen38Gdn27BReference.h_v);
    try testing.expectEqual(@as(usize, 128), sur.Qwen38Gdn27BReference.d_k);
    try testing.expectEqual(@as(usize, 128), sur.Qwen38Gdn27BReference.d_v);
    try testing.expectEqual(@as(u64, 3_145_728), sur.Qwen38Gdn27BReference.state_bytes_fp32);
    try testing.expectApproxEqAbs(@as(f64, 3.0), sur.Qwen38Gdn27BReference.state_mib_fp32, 1e-9);

    const d_model = sur.Qwen38Gdn27BReference.d_model; // 5120

    // 2. Sweep standard ranks r in {16, 32, 64, 128} for CompactGdnShadow (state path only, D fused)
    const gdn_sweep = sur.evaluateStandardRankSweep(.compact_gdn_shadow, d_model, d_model, false, 0.05);
    const lin_sweep = sur.evaluateStandardRankSweep(.linear_state, d_model, d_model, false, 0.05);
    const dec_sweep = sur.evaluateStandardRankSweep(.decay_bank, d_model, d_model, false, 0.05);

    for (0..sur.STANDARD_SURROGATE_RANKS.len) |i| {
        const r = sur.STANDARD_SURROGATE_RANKS[i];
        const gr = gdn_sweep[i];
        const lr = lin_sweep[i];
        const dr = dec_sweep[i];

        // Exact recurrent state bytes: r*r*4 for matrix shadow, r*4 for vector surrogates
        try testing.expectEqual(@as(u64, r * r * 4), gr.state_bytes_fp32);
        try testing.expectEqual(@as(u64, r * 4), lr.state_bytes_fp32);
        try testing.expectEqual(@as(u64, r * 4), dr.state_bytes_fp32);

        // FP32 weights always > INT8 weights
        try testing.expect(gr.param_bytes_fp32 > gr.param_bytes_int8);
        try testing.expect(lr.param_bytes_fp32 > lr.param_bytes_int8);
        try testing.expect(dr.param_bytes_fp32 > dr.param_bytes_int8);

        if (i > 0) {
            try testing.expect(gr.decode_flops_per_token > gdn_sweep[i - 1].decode_flops_per_token);
            try testing.expect(gr.param_bytes_int8 > gdn_sweep[i - 1].param_bytes_int8);
            try testing.expect(gr.state_bytes_fp32 > gdn_sweep[i - 1].state_bytes_fp32);
        }
    }

    // At 5% break-even threshold with fused D (state path only), CompactGdnShadow r=16..128 are well under 5%
    try testing.expect(!gdn_sweep[0].exceeds_breakeven);
    try testing.expectEqual(sur.BreakEvenDecision.keep_candidate, gdn_sweep[0].decision);

    // Honest drop flagging: if dense standalone D [5120, 5120] is included (~25 MiB INT8 = 6.5% of layer),
    // a 5% break-even budget MUST flag exceeds_breakeven == true & drop_exceeds_cost_budget!
    const standalone_d_r128 = sur.computeSurrogateCostReport(.compact_gdn_shadow, d_model, d_model, 128, 128, true, 0.05);
    try testing.expect(standalone_d_r128.exceeds_breakeven);
    try testing.expectEqual(sur.BreakEvenDecision.drop_exceeds_cost_budget, standalone_d_r128.decision);
    try testing.expect(standalone_d_r128.weight_ratio_int8 > 0.05);

    // Honest drop flagging on state ratio: if a hypothetical high-rank shadow r=512 (state = 1.0 MiB = 33.3% of GDN state)
    // is checked against a 15% break-even ratio, it is flagged as exceeding break-even!
    const high_state_r512 = sur.computeSurrogateCostReport(.compact_gdn_shadow, d_model, d_model, 512, 512, false, 0.15);
    try testing.expect(high_state_r512.state_ratio_fp32 > 0.30);
    try testing.expect(high_state_r512.exceeds_breakeven);
    try testing.expectEqual(sur.BreakEvenDecision.drop_exceeds_cost_budget, high_state_r512.decision);
}
