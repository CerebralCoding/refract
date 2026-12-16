const std = @import("std");

// ============================================================================
// Phase V (P5-G5): State-Aware Analytical Recurrent Surrogate & Closed-Loop
// Trajectory Fitter (Strictly Gradient-Free, FP64 Accelerate BLAS/LAPACK)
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

extern "c" fn dgeev_(
    jobvl: *const u8,
    jobvr: *const u8,
    n: *const c_int,
    a: [*]f64,
    lda: *const c_int,
    wr: [*]f64,
    wi: [*]f64,
    vl: [*]f64,
    ldvl: *const c_int,
    vr: [*]f64,
    ldvr: *const c_int,
    work: [*]f64,
    lwork: *const c_int,
    info: *c_int,
) void;

pub const SurrogateError = error{
    InvalidDimensions,
    InvalidDocumentOffsets,
    InvalidConfig,
    NonFiniteInput,
    CholeskyFailed,
    SvdFailed,
    QrFailed,
    EigenFailed,
    InsufficientData,
};

pub const DEFAULT_LAMBDA_GRID = [_]f64{ 1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 5e-1, 1.0, 5.0 };
pub const DEFAULT_JITTER_LADDER = [_]f64{ 0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2 };
pub const MAX_CLOSED_LOOP_ITERS: usize = 3;

const SplitMix64 = struct {
    state: u64,

    fn init(seed: u64) SplitMix64 {
        return .{ .state = seed };
    }

    fn nextU64(self: *SplitMix64) u64 {
        self.state +%= 0x9e3779b97f4a7c15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        return z ^ (z >> 31);
    }

    fn nextUniform01(self: *SplitMix64) f64 {
        const u = self.nextU64() >> 11;
        return (@as(f64, @floatFromInt(u)) + 0.5) / 9007199254740992.0;
    }

    fn nextNormal(self: *SplitMix64) f64 {
        const ua = self.nextUniform01();
        const ub = self.nextUniform01();
        return @sqrt(-2.0 * @log(ua)) * @cos(2.0 * std.math.pi * ub);
    }
};

fn sigmoidF64(x: f64) f64 {
    if (x >= 0.0) {
        const e = @exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        const e = @exp(x);
        return e / (1.0 + e);
    }
}

fn clampF64(x: f64, lo: f64, hi: f64) f64 {
    return @min(@max(x, lo), hi);
}

fn symmetrizeFromLower(mat: []f64, n: usize) void {
    for (0..n) |i| {
        for (i + 1..n) |j| {
            mat[i * n + j] = mat[j * n + i];
        }
    }
}

fn validateDocOffsets(doc_offsets: []const usize, n_tokens: usize) SurrogateError!void {
    if (doc_offsets.len < 2) return error.InvalidDocumentOffsets;
    if (doc_offsets[0] != 0 or doc_offsets[doc_offsets.len - 1] != n_tokens) {
        return error.InvalidDocumentOffsets;
    }
    for (1..doc_offsets.len) |i| {
        if (doc_offsets[i] <= doc_offsets[i - 1]) return error.InvalidDocumentOffsets;
    }
}

fn buildDocStartMask(allocator: std.mem.Allocator, doc_offsets: []const usize, n_tokens: usize) ![]bool {
    try validateDocOffsets(doc_offsets, n_tokens);
    const mask = try allocator.alloc(bool, n_tokens);
    @memset(mask, false);
    for (doc_offsets[0 .. doc_offsets.len - 1]) |start| {
        mask[start] = true;
    }
    return mask;
}

// ============================================================================
// 1. Multi-Document Trajectory Dataset & Horizon-Weighted Validation (§7.3)
// ============================================================================

/// Causal multi-document sequence split.
/// `doc_offsets` partitions `0..n_tokens` into disjoint documents `[doc_offsets[i], doc_offsets[i+1])`.
/// Recurrent state is strictly reset to zero at every `doc_offsets[i]`.
pub const SequenceDataset = struct {
    n_tokens: usize,
    d_phi: usize,
    d_out: usize,
    /// Candidate causal features [n_tokens, d_phi] row-major (zero teacher state, zero future tokens).
    phi: []const f64,
    /// Teacher residual targets y_t^T [n_tokens, d_out] row-major.
    y_target: []const f64,
    /// Optional fit-only causal teacher state sketch z_t^T = P vec(S_t^T) [n_tokens, d_z].
    /// Must NEVER be used at inference/rollout time!
    z_teacher: ?[]const f64 = null,
    d_z_teacher: usize = 0,
    /// Optional retained causal gate signals (e.g. from retained GDN layers) [n_tokens, d_gate].
    retained_gates: ?[]const f64 = null,
    d_gate: usize = 0,
    /// Monotonic document boundary offsets: doc_offsets[0] == 0, doc_offsets[last] == n_tokens.
    doc_offsets: []const usize,

    pub fn validate(self: SequenceDataset) SurrogateError!void {
        if (self.n_tokens == 0 or self.d_phi == 0 or self.d_out == 0) return error.InvalidDimensions;
        if (self.phi.len != self.n_tokens * self.d_phi) return error.InvalidDimensions;
        if (self.y_target.len != self.n_tokens * self.d_out) return error.InvalidDimensions;
        if (self.z_teacher) |zt| {
            if (self.d_z_teacher == 0 or zt.len != self.n_tokens * self.d_z_teacher) {
                return error.InvalidDimensions;
            }
        }
        if (self.retained_gates) |rg| {
            if (self.d_gate == 0 or rg.len != self.n_tokens * self.d_gate) {
                return error.InvalidDimensions;
            }
        }
        try validateDocOffsets(self.doc_offsets, self.n_tokens);
    }
};

pub const NUM_LOG_HORIZON_BUCKETS: usize = 10;

/// Maps a 0-based within-document token position to a log-spaced horizon bucket:
///   0: [0, 8), 1: [8, 16), 2: [16, 32), 3: [32, 64), 4: [64, 128),
///   5: [128, 256), 6: [256, 512), 7: [512, 1024), 8: [1024, 2048), 9: [2048, +inf)
pub fn logHorizonBucketIndex(pos_in_doc: usize) usize {
    if (pos_in_doc < 8) return 0;
    if (pos_in_doc < 16) return 1;
    if (pos_in_doc < 32) return 2;
    if (pos_in_doc < 64) return 3;
    if (pos_in_doc < 128) return 4;
    if (pos_in_doc < 256) return 5;
    if (pos_in_doc < 512) return 6;
    if (pos_in_doc < 1024) return 7;
    if (pos_in_doc < 2048) return 8;
    return 9;
}

/// Computes predeclared horizon-weighted validation weights giving EQUAL total weight
/// to each non-empty log-spaced position bucket across the multi-document split.
/// Normalized so `sum_t w[t] == n_tokens`.
pub fn computeLogHorizonWeights(
    allocator: std.mem.Allocator,
    doc_offsets: []const usize,
    n_tokens: usize,
) ![]f64 {
    try validateDocOffsets(doc_offsets, n_tokens);
    const weights = try allocator.alloc(f64, n_tokens);
    errdefer allocator.free(weights);

    var bucket_counts: [NUM_LOG_HORIZON_BUCKETS]usize = @splat(0);
    for (0..doc_offsets.len - 1) |d_idx| {
        const start = doc_offsets[d_idx];
        const end = doc_offsets[d_idx + 1];
        for (start..end) |t| {
            const b = logHorizonBucketIndex(t - start);
            bucket_counts[b] += 1;
        }
    }

    var active_buckets: usize = 0;
    for (bucket_counts) |c| {
        if (c > 0) active_buckets += 1;
    }
    const target_per_bucket = @as(f64, @floatFromInt(n_tokens)) / @as(f64, @floatFromInt(@max(active_buckets, 1)));

    for (0..doc_offsets.len - 1) |d_idx| {
        const start = doc_offsets[d_idx];
        const end = doc_offsets[d_idx + 1];
        for (start..end) |t| {
            const b = logHorizonBucketIndex(t - start);
            weights[t] = target_per_bucket / @as(f64, @floatFromInt(bucket_counts[b]));
        }
    }
    return weights;
}

pub const TrajectoryMetrics = struct {
    /// Uniform-weight mean squared error across all tokens and channels.
    mse: f64,
    /// Log-spaced horizon-weighted MSE (equal weight per populated horizon bucket).
    horizon_weighted_mse: f64,
    /// Relative L2 error (sqrt(sum ||r_hat - y||^2 / sum ||y||^2)).
    rel_l2_error: f64,
    /// Mean per-token cosine similarity between predicted residual and teacher target.
    mean_cosine: f64,
    /// Horizon-weighted mean cosine similarity.
    horizon_weighted_cosine: f64,
    /// Per-bucket mean MSE across log-spaced horizon buckets.
    bucket_mse: [NUM_LOG_HORIZON_BUCKETS]f64,
    /// Per-bucket token counts.
    bucket_counts: [NUM_LOG_HORIZON_BUCKETS]usize,
    /// MSE on the earliest populated horizon bucket.
    early_mse: f64,
    /// MSE on the deepest populated horizon bucket (tail stability diagnostic).
    tail_mse: f64,
    /// `tail_mse / max(early_mse, 1e-12)` — flags late-horizon blowup.
    tail_to_early_ratio: f64,
    /// Maximum L2 norm of the recurrent state across the entire rollout.
    max_state_norm: f64,
    /// True if every predicted value and state norm was finite.
    all_finite: bool,
};

pub fn evaluateTrajectoryMetrics(
    allocator: std.mem.Allocator,
    preds: []const f64, // [n_tokens, d_out]
    targets: []const f64, // [n_tokens, d_out]
    doc_offsets: []const usize,
    n_tokens: usize,
    d_out: usize,
    max_state_norm: f64,
) !TrajectoryMetrics {
    if (preds.len != n_tokens * d_out or targets.len != n_tokens * d_out) {
        return error.InvalidDimensions;
    }
    try validateDocOffsets(doc_offsets, n_tokens);
    const h_weights = try computeLogHorizonWeights(allocator, doc_offsets, n_tokens);
    defer allocator.free(h_weights);

    var bucket_err_sum: [NUM_LOG_HORIZON_BUCKETS]f64 = @splat(0.0);
    var bucket_counts: [NUM_LOG_HORIZON_BUCKETS]usize = @splat(0);
    var total_sq_err: f64 = 0.0;
    var total_target_sq: f64 = 0.0;
    var hw_sq_err: f64 = 0.0;
    var hw_weight_sum: f64 = 0.0;
    var cos_sum: f64 = 0.0;
    var hw_cos_sum: f64 = 0.0;
    var all_finite = std.math.isFinite(max_state_norm);

    for (0..doc_offsets.len - 1) |d_idx| {
        const start = doc_offsets[d_idx];
        const end = doc_offsets[d_idx + 1];
        for (start..end) |t| {
            const p_row = preds[t * d_out ..][0..d_out];
            const y_row = targets[t * d_out ..][0..d_out];
            var sq_err: f64 = 0.0;
            var p_sq: f64 = 0.0;
            var y_sq: f64 = 0.0;
            var dot: f64 = 0.0;
            for (0..d_out) |c| {
                const pv = p_row[c];
                const yv = y_row[c];
                if (!std.math.isFinite(pv) or !std.math.isFinite(yv)) {
                    all_finite = false;
                }
                const diff = pv - yv;
                sq_err += diff * diff;
                p_sq += pv * pv;
                y_sq += yv * yv;
                dot += pv * yv;
            }
            const token_mse = sq_err / @as(f64, @floatFromInt(d_out));
            const denom = @sqrt(p_sq * y_sq);
            const cos_t = if (denom > 1e-12) dot / denom else 0.0;

            const w_t = h_weights[t];
            total_sq_err += sq_err;
            total_target_sq += y_sq;
            hw_sq_err += w_t * token_mse;
            hw_weight_sum += w_t;
            cos_sum += cos_t;
            hw_cos_sum += w_t * cos_t;

            const b = logHorizonBucketIndex(t - start);
            bucket_err_sum[b] += token_mse;
            bucket_counts[b] += 1;
        }
    }

    var bucket_mse: [NUM_LOG_HORIZON_BUCKETS]f64 = @splat(0.0);
    var early_mse: f64 = 0.0;
    var tail_mse: f64 = 0.0;
    var found_early = false;
    for (0..NUM_LOG_HORIZON_BUCKETS) |b| {
        if (bucket_counts[b] > 0) {
            bucket_mse[b] = bucket_err_sum[b] / @as(f64, @floatFromInt(bucket_counts[b]));
            if (!found_early) {
                early_mse = bucket_mse[b];
                found_early = true;
            }
            tail_mse = bucket_mse[b];
        }
    }

    const n_f64 = @as(f64, @floatFromInt(n_tokens));
    const d_f64 = @as(f64, @floatFromInt(d_out));
    const mse = total_sq_err / (n_f64 * d_f64);
    const hw_mse = hw_sq_err / @max(hw_weight_sum, 1e-12);
    const rel_l2 = @sqrt(total_sq_err / @max(total_target_sq, 1e-12));

    return .{
        .mse = mse,
        .horizon_weighted_mse = hw_mse,
        .rel_l2_error = rel_l2,
        .mean_cosine = cos_sum / n_f64,
        .horizon_weighted_cosine = hw_cos_sum / @max(hw_weight_sum, 1e-12),
        .bucket_mse = bucket_mse,
        .bucket_counts = bucket_counts,
        .early_mse = early_mse,
        .tail_mse = tail_mse,
        .tail_to_early_ratio = tail_mse / @max(early_mse, 1e-12),
        .max_state_norm = max_state_norm,
        .all_finite = all_finite and std.math.isFinite(mse) and std.math.isFinite(hw_mse),
    };
}

// ============================================================================
// 2. Fit-Only Feature Scaling & Causal State Sketch Projection (§7.2)
// ============================================================================

/// Causal feature standardization fitted strictly on the fit split ONLY.
/// Zero validation/test leakage and zero future-token access.
pub const FeatureScaler = struct {
    allocator: std.mem.Allocator,
    d_phi: usize,
    mean: []f64,
    inv_std: []f64,

    pub fn fit(allocator: std.mem.Allocator, phi_fit: []const f64, n_rows: usize, d_phi: usize) !FeatureScaler {
        if (n_rows == 0 or d_phi == 0 or phi_fit.len != n_rows * d_phi) {
            return error.InvalidDimensions;
        }
        const mean = try allocator.alloc(f64, d_phi);
        errdefer allocator.free(mean);
        const inv_std = try allocator.alloc(f64, d_phi);
        errdefer allocator.free(inv_std);
        @memset(mean, 0.0);
        @memset(inv_std, 0.0);

        for (0..n_rows) |i| {
            const row = phi_fit[i * d_phi ..][0..d_phi];
            for (0..d_phi) |j| {
                if (!std.math.isFinite(row[j])) return error.NonFiniteInput;
                mean[j] += row[j];
            }
        }
        const inv_n = 1.0 / @as(f64, @floatFromInt(n_rows));
        for (0..d_phi) |j| mean[j] *= inv_n;

        for (0..n_rows) |i| {
            const row = phi_fit[i * d_phi ..][0..d_phi];
            for (0..d_phi) |j| {
                const diff = row[j] - mean[j];
                inv_std[j] += diff * diff;
            }
        }
        for (0..d_phi) |j| {
            const variance = inv_std[j] * inv_n;
            const sd = @sqrt(variance);
            inv_std[j] = if (sd > 1e-6) 1.0 / sd else 1.0;
        }

        return .{
            .allocator = allocator,
            .d_phi = d_phi,
            .mean = mean,
            .inv_std = inv_std,
        };
    }

    pub fn deinit(self: *FeatureScaler) void {
        self.allocator.free(self.mean);
        self.allocator.free(self.inv_std);
    }

    pub fn transformRow(self: FeatureScaler, src: []const f64, dst: []f64) void {
        std.debug.assert(src.len == self.d_phi and dst.len == self.d_phi);
        for (0..self.d_phi) |j| {
            dst[j] = (src[j] - self.mean[j]) * self.inv_std[j];
        }
    }

    pub fn transformAlloc(self: FeatureScaler, allocator: std.mem.Allocator, phi: []const f64, n_rows: usize) ![]f64 {
        if (phi.len != n_rows * self.d_phi) return error.InvalidDimensions;
        const out = try allocator.alloc(f64, n_rows * self.d_phi);
        for (0..n_rows) |i| {
            self.transformRow(phi[i * self.d_phi ..][0..self.d_phi], out[i * self.d_phi ..][0..self.d_phi]);
        }
        return out;
    }
};

/// Generates an orthonormal projection matrix `P` of shape `[n_rows, n_cols]` (row-major):
/// - If `n_rows <= n_cols`: rows are orthonormal (`P P^T = I_{n_rows}`).
/// - If `n_rows > n_cols`: columns are orthonormal (`P^T P = I_{n_cols}`).
pub fn initRandomOrthonormalMatrix(
    allocator: std.mem.Allocator,
    n_rows: usize,
    n_cols: usize,
    seed: u64,
) ![]f64 {
    if (n_rows == 0 or n_cols == 0) return error.InvalidDimensions;
    const m = @max(n_rows, n_cols);
    const k = @min(n_rows, n_cols);

    // Build [m, k] column-major matrix for LAPACK QR so Q has orthonormal columns.
    const a_col = try allocator.alloc(f64, m * k);
    defer allocator.free(a_col);
    var rng = SplitMix64.init(seed);
    for (a_col) |*v| v.* = rng.nextNormal();

    const tau = try allocator.alloc(f64, k);
    defer allocator.free(tau);

    const m_i: c_int = @intCast(m);
    const k_i: c_int = @intCast(k);
    var info: c_int = 0;
    var lwork_q: c_int = -1;
    var opt_qr: f64 = 0.0;
    dgeqrf_(&m_i, &k_i, a_col.ptr, &m_i, tau.ptr, @ptrCast(&opt_qr), &lwork_q, &info);
    if (info != 0) return error.QrFailed;
    var opt_org: f64 = 0.0;
    dorgqr_(&m_i, &k_i, &k_i, a_col.ptr, &m_i, tau.ptr, @ptrCast(&opt_org), &lwork_q, &info);
    if (info != 0) return error.QrFailed;

    const lwork: usize = @max(k * 8, @as(usize, @intFromFloat(@ceil(@max(opt_qr, opt_org)))));
    const lwork_i: c_int = @intCast(lwork);
    const work = try allocator.alloc(f64, lwork);
    defer allocator.free(work);

    dgeqrf_(&m_i, &k_i, a_col.ptr, &m_i, tau.ptr, work.ptr, &lwork_i, &info);
    if (info != 0) return error.QrFailed;
    dorgqr_(&m_i, &k_i, &k_i, a_col.ptr, &m_i, tau.ptr, work.ptr, &lwork_i, &info);
    if (info != 0) return error.QrFailed;

    const out = try allocator.alloc(f64, n_rows * n_cols);
    if (n_rows <= n_cols) {
        // a_col is [n_cols, n_rows] ColMajor => row r, col c is a_col[r * n_cols + c]
        for (0..n_rows) |r| {
            for (0..n_cols) |c| {
                out[r * n_cols + c] = a_col[r * n_cols + c];
            }
        }
    } else {
        // a_col is [n_rows, n_cols] ColMajor => row r, col c is a_col[c * n_rows + r]
        for (0..n_rows) |r| {
            for (0..n_cols) |c| {
                out[r * n_cols + c] = a_col[c * n_rows + r];
            }
        }
    }
    return out;
}

/// Fit-only causal state sketch projector `z_t^T = P vec(S_t^T)`.
/// Streams teacher states without ever storing the full `[T, d_state]` state corpus.
pub const StateSketchProjector = struct {
    allocator: std.mem.Allocator,
    d_state: usize,
    d_z: usize,
    /// Orthonormal row-projection matrix P [d_z, d_state] row-major (`P P^T = I_{d_z}`).
    proj_p: []f64,

    pub fn initRandomOrthogonal(
        allocator: std.mem.Allocator,
        d_state: usize,
        d_z: usize,
        seed: u64,
    ) !StateSketchProjector {
        if (d_state == 0 or d_z == 0 or d_z > d_state) return error.InvalidDimensions;
        const p = try initRandomOrthonormalMatrix(allocator, d_z, d_state, seed);
        return .{
            .allocator = allocator,
            .d_state = d_state,
            .d_z = d_z,
            .proj_p = p,
        };
    }

    /// Streaming fit-only randomized SVD projector: accumulates `Y = sum_t s_t (s_t^T Omega)`
    /// in a single streaming pass over fit-split teacher states (`O(d_state * (d_z + p))` memory,
    /// NEVER storing the full `[T, d_state]` corpus!), then extracts top `d_z` orthonormal rows.
    pub const StreamingSvdBuilder = struct {
        allocator: std.mem.Allocator,
        d_state: usize,
        d_z: usize,
        sketch_width: usize,
        omega: []f64, // [d_state, sketch_width] row-major
        y_col: []f64, // [d_state, sketch_width] col-major
        n_samples: usize = 0,

        pub fn init(
            allocator: std.mem.Allocator,
            d_state: usize,
            d_z: usize,
            oversampling: usize,
            seed: u64,
        ) !StreamingSvdBuilder {
            if (d_state == 0 or d_z == 0 or d_z > d_state) return error.InvalidDimensions;
            const l = @min(d_state, d_z + oversampling);
            const omega = try allocator.alloc(f64, d_state * l);
            errdefer allocator.free(omega);
            const y_col = try allocator.alloc(f64, d_state * l);
            errdefer allocator.free(y_col);
            @memset(y_col, 0.0);

            var rng = SplitMix64.init(seed);
            const inv_scale = 1.0 / @sqrt(@as(f64, @floatFromInt(l)));
            for (omega) |*v| v.* = rng.nextNormal() * inv_scale;

            return .{
                .allocator = allocator,
                .d_state = d_state,
                .d_z = d_z,
                .sketch_width = l,
                .omega = omega,
                .y_col = y_col,
            };
        }

        pub fn deinit(self: *StreamingSvdBuilder) void {
            self.allocator.free(self.omega);
            self.allocator.free(self.y_col);
        }

        /// Ingests a single teacher state vector `s_t [d_state]` on the fly without retaining it.
        pub fn addStateVector(self: *StreamingSvdBuilder, s_t: []const f64) SurrogateError!void {
            if (s_t.len != self.d_state) return error.InvalidDimensions;
            const d_s = self.d_state;
            const l = self.sketch_width;
            for (0..l) |col| {
                var dot: f64 = 0.0;
                for (0..d_s) |j| {
                    dot += s_t[j] * self.omega[j * l + col];
                }
                if (!std.math.isFinite(dot)) return error.NonFiniteInput;
                const col_dst = self.y_col[col * d_s ..][0..d_s];
                for (0..d_s) |j| {
                    col_dst[j] += s_t[j] * dot;
                }
            }
            self.n_samples += 1;
        }

        pub fn finalize(self: *StreamingSvdBuilder) !StateSketchProjector {
            if (self.n_samples == 0) return error.InsufficientData;
            const m = self.d_state;
            const l = self.sketch_width;
            const d_z = self.d_z;

            // Thin SVD of y_col [m, l] (ColMajor): Y = U S V^T; take first d_z left singular vectors.
            const y_copy = try self.allocator.dupe(f64, self.y_col);
            defer self.allocator.free(y_copy);
            const s_vals = try self.allocator.alloc(f64, l);
            defer self.allocator.free(s_vals);
            const u_col = try self.allocator.alloc(f64, m * l);
            defer self.allocator.free(u_col);

            const m_i: c_int = @intCast(m);
            const l_i: c_int = @intCast(l);
            const jobu: u8 = 'S';
            const jobvt: u8 = 'N';
            var vt_dummy: [1]f64 = .{0.0};
            const one_i: c_int = 1;
            var lwork_q: c_int = -1;
            var opt_work: f64 = 0.0;
            var info: c_int = 0;
            dgesvd_(&jobu, &jobvt, &m_i, &l_i, y_copy.ptr, &m_i, s_vals.ptr, u_col.ptr, &m_i, &vt_dummy, &one_i, @ptrCast(&opt_work), &lwork_q, &info);
            if (info != 0) return error.SvdFailed;

            const lwork: usize = @max(5 * l, @as(usize, @intFromFloat(@ceil(opt_work))));
            const lwork_i: c_int = @intCast(lwork);
            const work = try self.allocator.alloc(f64, lwork);
            defer self.allocator.free(work);

            dgesvd_(&jobu, &jobvt, &m_i, &l_i, y_copy.ptr, &m_i, s_vals.ptr, u_col.ptr, &m_i, &vt_dummy, &one_i, work.ptr, &lwork_i, &info);
            if (info != 0) return error.SvdFailed;

            const p = try self.allocator.alloc(f64, d_z * m);
            for (0..d_z) |r| {
                const u_r = u_col[r * m ..][0..m];
                @memcpy(p[r * m ..][0..m], u_r);
            }
            return .{
                .allocator = self.allocator,
                .d_state = m,
                .d_z = d_z,
                .proj_p = p,
            };
        }
    };

    pub fn deinit(self: *StateSketchProjector) void {
        self.allocator.free(self.proj_p);
    }

    /// Projects a single flattened teacher state vector `s_t [d_state]` -> `z_t [d_z]`.
    pub fn projectRow(self: StateSketchProjector, s_t: []const f64, z_out: []f64) void {
        std.debug.assert(s_t.len == self.d_state and z_out.len == self.d_z);
        for (0..self.d_z) |r| {
            const p_row = self.proj_p[r * self.d_state ..][0..self.d_state];
            var acc: f64 = 0.0;
            for (0..self.d_state) |j| acc += p_row[j] * s_t[j];
            z_out[r] = acc;
        }
    }
};

// ============================================================================
// 3. Prior-Centered Regularized Least Squares via FP64 Cholesky (§7.2)
// ============================================================================

pub const RidgeSolveReport = struct {
    lambda_rel_chosen: f64,
    lambda_abs_chosen: f64,
    jitter_used: f64,
    cholesky_retries: usize,
    trace_g: f64,
    val_mse_before: f64,
    val_mse_after: f64,
    fallback_channels: usize,
    total_channels: usize,
};

/// Solves a single prior-centered weighted regularized least squares problem:
///   `M = M_0 + (Q^T D_w Q + lambda_abs * I)^{-1} Q^T D_w (Y - Q M_0)`
/// where `Q` is `[n, p]`, `Y` is `[n, m]`, optional `M_0` is `[p, m]`, and `M_out` is `[p, m]` row-major.
/// Uses FP64 Cholesky (`dpotrf_` / `dpotrs_`) with documented geometric jitter fallback.
pub fn solvePriorCenteredRidgeSingle(
    allocator: std.mem.Allocator,
    q_mat: []const f64, // [n, p] row-major
    y_mat: []const f64, // [n, m] row-major
    w_opt: ?[]const f64, // [n]
    m0_opt: ?[]const f64, // [p, m] row-major
    n: usize,
    p: usize,
    m: usize,
    lambda_rel: f64,
    m_out: []f64, // [p, m] row-major
) !struct { lambda_abs: f64, jitter_used: f64, retries: usize, trace_g: f64 } {
    if (n == 0 or p == 0 or m == 0) return error.InvalidDimensions;
    if (q_mat.len != n * p or y_mat.len != n * m or m_out.len != p * m) return error.InvalidDimensions;
    if (m0_opt) |m0| {
        if (m0.len != p * m) return error.InvalidDimensions;
    }

    const q_w = try allocator.alloc(f64, n * p);
    defer allocator.free(q_w);
    const r_w = try allocator.alloc(f64, n * m);
    defer allocator.free(r_w);

    // Compute residual R = Y - Q M_0 (or Y if M_0 == null)
    if (m0_opt) |m0| {
        @memcpy(r_w, y_mat);
        cblas_dgemm(
            .RowMajor,
            .NoTrans,
            .NoTrans,
            @intCast(n),
            @intCast(m),
            @intCast(p),
            -1.0,
            q_mat.ptr,
            @intCast(p),
            m0.ptr,
            @intCast(m),
            1.0,
            r_w.ptr,
            @intCast(m),
        );
    } else {
        @memcpy(r_w, y_mat);
    }

    for (0..n) |i| {
        const wi = if (w_opt) |w| w[i] else 1.0;
        if (!std.math.isFinite(wi) or wi < 0.0) return error.NonFiniteInput;
        const sw = @sqrt(wi);
        const q_src = q_mat[i * p ..][0..p];
        const q_dst = q_w[i * p ..][0..p];
        for (0..p) |j| q_dst[j] = q_src[j] * sw;
        const r_dst = r_w[i * m ..][0..m];
        for (0..m) |c| r_dst[c] *= sw;
    }

    const gram = try allocator.alloc(f64, p * p);
    defer allocator.free(gram);
    @memset(gram, 0.0);
    const rhs_row = try allocator.alloc(f64, p * m);
    defer allocator.free(rhs_row);
    @memset(rhs_row, 0.0);

    const p_i: c_int = @intCast(p);
    const m_i: c_int = @intCast(m);
    const n_i: c_int = @intCast(n);
    cblas_dsyrk(.RowMajor, .Lower, .Trans, p_i, n_i, 1.0, q_w.ptr, p_i, 0.0, gram.ptr, p_i);
    symmetrizeFromLower(gram, p);
    cblas_dgemm(.RowMajor, .Trans, .NoTrans, p_i, m_i, n_i, 1.0, q_w.ptr, p_i, r_w.ptr, m_i, 0.0, rhs_row.ptr, m_i);

    var trace_g: f64 = 0.0;
    var max_diag: f64 = 0.0;
    for (0..p) |i| {
        const dg = gram[i * p + i];
        trace_g += dg;
        if (dg > max_diag) max_diag = dg;
    }
    const avg_diag = trace_g / @as(f64, @floatFromInt(p));
    const lambda_abs = lambda_rel * @max(avg_diag, 1e-12);
    const jitter_scale = @max(avg_diag, @max(max_diag, 1.0));

    // Factor (G + (lambda_abs + jitter) I) via LAPACK dpotrf_ with documented jitter ladder.
    // Note: symmetric row-major == col-major, so uplo='L' works identically.
    const g_work = try allocator.alloc(f64, p * p);
    defer allocator.free(g_work);
    const uplo_l: u8 = 'L';
    var info: c_int = -1;
    var jitter_used: f64 = 0.0;
    var retries: usize = 0;

    for (DEFAULT_JITTER_LADDER, 0..) |jr, idx| {
        @memcpy(g_work, gram);
        const add_diag = lambda_abs + jr * jitter_scale;
        for (0..p) |i| g_work[i * p + i] += add_diag;
        dpotrf_(&uplo_l, &p_i, g_work.ptr, &p_i, &info);
        if (info == 0) {
            jitter_used = jr * jitter_scale;
            retries = idx;
            break;
        }
    }
    if (info != 0) return error.CholeskyFailed;

    // Transpose RHS [p, m] RowMajor -> [m, p] RowMajor (== [p, m] ColMajor for dpotrs_)
    const b_col = try allocator.alloc(f64, m * p);
    defer allocator.free(b_col);
    for (0..p) |r| {
        for (0..m) |c| b_col[c * p + r] = rhs_row[r * m + c];
    }

    dpotrs_(&uplo_l, &p_i, &m_i, g_work.ptr, &p_i, b_col.ptr, &p_i, &info);
    if (info != 0) return error.CholeskyFailed;

    for (0..p) |r| {
        for (0..m) |c| {
            const delta = b_col[c * p + r];
            if (!std.math.isFinite(delta)) return error.CholeskyFailed;
            const base = if (m0_opt) |m0| m0[r * m + c] else 0.0;
            m_out[r * m + c] = base + delta;
        }
    }

    return .{
        .lambda_abs = lambda_abs,
        .jitter_used = jitter_used,
        .retries = retries,
        .trace_g = trace_g,
    };
}

/// Validates and selects regularized least squares over a lambda grid with optional
/// per-output-channel no-edit fallback (`M[:, c] = M_0[:, c]` if channel `c` validation MSE
/// does not improve by at least `improvement_tol`).
pub fn fitPriorCenteredRidgeValidated(
    allocator: std.mem.Allocator,
    q_tr: []const f64, // [n_tr, p]
    y_tr: []const f64, // [n_tr, m]
    w_tr: ?[]const f64,
    q_va: []const f64, // [n_va, p]
    y_va: []const f64, // [n_va, m]
    w_va: ?[]const f64,
    m0_opt: ?[]const f64, // [p, m]
    n_tr: usize,
    n_va: usize,
    p: usize,
    m: usize,
    lambda_grid: []const f64,
    per_channel_fallback: bool,
    improvement_tol: f64,
    m_out: []f64, // [p, m]
    channel_active_out: ?[]bool, // [m]
) !RidgeSolveReport {
    if (n_tr == 0 or n_va == 0 or p == 0 or m == 0 or lambda_grid.len == 0) {
        return error.InvalidDimensions;
    }

    // Precompute validation residuals for prior M_0
    const pred_va = try allocator.alloc(f64, n_va * m);
    defer allocator.free(pred_va);
    if (m0_opt) |m0| {
        cblas_dgemm(.RowMajor, .NoTrans, .NoTrans, @intCast(n_va), @intCast(m), @intCast(p), 1.0, q_va.ptr, @intCast(p), m0.ptr, @intCast(m), 0.0, pred_va.ptr, @intCast(m));
    } else {
        @memset(pred_va, 0.0);
    }

    const prior_ch_err = try allocator.alloc(f64, m);
    defer allocator.free(prior_ch_err);
    @memset(prior_ch_err, 0.0);
    var w_va_sum: f64 = 0.0;
    for (0..n_va) |i| {
        const wi = if (w_va) |w| w[i] else 1.0;
        w_va_sum += wi;
        for (0..m) |c| {
            const diff = pred_va[i * m + c] - y_va[i * m + c];
            prior_ch_err[c] += wi * diff * diff;
        }
    }
    var prior_total_err: f64 = 0.0;
    for (prior_ch_err) |e| prior_total_err += e;

    const cand_m = try allocator.alloc(f64, p * m);
    defer allocator.free(cand_m);
    const best_m = try allocator.alloc(f64, p * m);
    defer allocator.free(best_m);
    if (m0_opt) |m0| {
        @memcpy(best_m, m0);
    } else {
        @memset(best_m, 0.0);
    }

    const best_ch_err = try allocator.alloc(f64, m);
    defer allocator.free(best_ch_err);
    @memcpy(best_ch_err, prior_ch_err);
    const best_ch_lam = try allocator.alloc(f64, m);
    defer allocator.free(best_ch_lam);
    @memset(best_ch_lam, 0.0);
    const ch_edited = try allocator.alloc(bool, m);
    defer allocator.free(ch_edited);
    @memset(ch_edited, false);

    var best_total_err = prior_total_err;
    var chosen_lrel: f64 = 0.0;
    var chosen_labs: f64 = 0.0;
    var chosen_jitter: f64 = 0.0;
    var chosen_retries: usize = 0;
    var trace_g: f64 = 0.0;

    const tol_factor = 1.0 - clampF64(improvement_tol, 0.0, 0.5);

    for (lambda_grid) |lrel| {
        const solved = solvePriorCenteredRidgeSingle(
            allocator,
            q_tr,
            y_tr,
            w_tr,
            m0_opt,
            n_tr,
            p,
            m,
            lrel,
            cand_m,
        ) catch continue;
        trace_g = solved.trace_g;

        cblas_dgemm(.RowMajor, .NoTrans, .NoTrans, @intCast(n_va), @intCast(m), @intCast(p), 1.0, q_va.ptr, @intCast(p), cand_m.ptr, @intCast(m), 0.0, pred_va.ptr, @intCast(m));

        if (per_channel_fallback) {
            for (0..m) |c| {
                var ch_err: f64 = 0.0;
                var finite = true;
                for (0..n_va) |i| {
                    const pv = pred_va[i * m + c];
                    if (!std.math.isFinite(pv)) {
                        finite = false;
                        break;
                    }
                    const wi = if (w_va) |w| w[i] else 1.0;
                    const diff = pv - y_va[i * m + c];
                    ch_err += wi * diff * diff;
                }
                if (!finite or !std.math.isFinite(ch_err)) continue;
                const thresh = if (ch_edited[c]) best_ch_err[c] else prior_ch_err[c] * tol_factor;
                if (ch_err < thresh) {
                    best_ch_err[c] = ch_err;
                    best_ch_lam[c] = lrel;
                    ch_edited[c] = true;
                    chosen_jitter = @max(chosen_jitter, solved.jitter_used);
                    chosen_retries = @max(chosen_retries, solved.retries);
                    chosen_labs = solved.lambda_abs;
                    for (0..p) |r| best_m[r * m + c] = cand_m[r * m + c];
                }
            }
        } else {
            var tot_err: f64 = 0.0;
            var finite = true;
            for (0..n_va) |i| {
                const wi = if (w_va) |w| w[i] else 1.0;
                for (0..m) |c| {
                    const pv = pred_va[i * m + c];
                    if (!std.math.isFinite(pv)) {
                        finite = false;
                        break;
                    }
                    const diff = pv - y_va[i * m + c];
                    tot_err += wi * diff * diff;
                }
                if (!finite) break;
            }
            if (!finite or !std.math.isFinite(tot_err)) continue;
            const thresh = if (chosen_lrel > 0.0) best_total_err else prior_total_err * tol_factor;
            if (tot_err < thresh) {
                best_total_err = tot_err;
                chosen_lrel = lrel;
                chosen_labs = solved.lambda_abs;
                chosen_jitter = solved.jitter_used;
                chosen_retries = solved.retries;
                @memcpy(best_m, cand_m);
                @memset(ch_edited, true);
            }
        }
    }

    @memcpy(m_out, best_m);
    var fallback_channels: usize = 0;
    var final_total_err: f64 = 0.0;
    var lam_sum: f64 = 0.0;
    var lam_cnt: usize = 0;
    if (per_channel_fallback) {
        for (0..m) |c| {
            final_total_err += best_ch_err[c];
            if (ch_edited[c]) {
                lam_sum += best_ch_lam[c];
                lam_cnt += 1;
            } else {
                fallback_channels += 1;
            }
        }
        chosen_lrel = if (lam_cnt > 0) lam_sum / @as(f64, @floatFromInt(lam_cnt)) else 0.0;
    } else {
        final_total_err = best_total_err;
        if (chosen_lrel == 0.0) fallback_channels = m;
    }

    if (channel_active_out) |cao| {
        std.debug.assert(cao.len == m);
        @memcpy(cao, ch_edited);
    }

    const denom = @max(w_va_sum * @as(f64, @floatFromInt(m)), 1e-12);
    return .{
        .lambda_rel_chosen = chosen_lrel,
        .lambda_abs_chosen = chosen_labs,
        .jitter_used = chosen_jitter,
        .cholesky_retries = chosen_retries,
        .trace_g = trace_g,
        .val_mse_before = prior_total_err / denom,
        .val_mse_after = final_total_err / denom,
        .fallback_channels = fallback_channels,
        .total_channels = m,
    };
}

// ============================================================================
// 4. Stability Analysis & Non-Normal SVD Spectral-Norm Projection (§7.2)
// ============================================================================

pub const StabilityReport = struct {
    /// Exact spectral radius rho(A) = max_i |lambda_i(A)| via LAPACK dgeev_.
    spectral_radius: f64,
    /// Exact operator 2-norm ||A||_2 = sigma_max(A) via LAPACK dgesvd_.
    op_norm_1: f64,
    /// Exact finite-horizon peak amplification max_{1 <= k <= H} ||A^k||_2.
    max_horizon_op_norm: f64,
    /// Step k in 1..H achieving max_horizon_op_norm.
    arg_max_horizon: usize,
    /// Operator 2-norm at the end of horizon ||A^H||_2.
    end_horizon_op_norm: f64,
    /// Horizon H evaluated.
    horizon_evaluated: usize,
    /// True if rho(A) <= rho_max AND max_{k <= H} ||A^k||_2 <= max_transient_norm.
    is_stable: bool,
    /// True if spectral_radius < 1.0 yet max_horizon_op_norm > max_transient_norm (non-normal blowup!).
    has_non_normal_transient_amplification: bool,
};

pub const StabilityProjectionReport = struct {
    before: StabilityReport,
    after: StabilityReport,
    was_projected: bool,
    rho_max: f64,
    clipped_singular_values: usize,
    rel_frob_change: f64,
    /// Optional before/after 1-step transition MSE (populated when fitted on data).
    transition_mse_before: f64 = 0.0,
    transition_mse_after: f64 = 0.0,
};

/// Computes exact operator 2-norm `||M||_2 = sigma_max(M)` for square `[n, n]` matrix `M` via LAPACK `dgesvd_`.
pub fn computeOperatorNorm2(allocator: std.mem.Allocator, mat: []const f64, n: usize) !f64 {
    if (n == 0 or mat.len != n * n) return error.InvalidDimensions;
    // Singular values of M^T == singular values of M, so RowMajor buffer can be passed directly to ColMajor dgesvd_.
    const a_work = try allocator.dupe(f64, mat);
    defer allocator.free(a_work);
    const s_vals = try allocator.alloc(f64, n);
    defer allocator.free(s_vals);

    const n_i: c_int = @intCast(n);
    const jobn: u8 = 'N';
    var dummy: [1]f64 = .{0.0};
    const one_i: c_int = 1;
    var lwork_q: c_int = -1;
    var opt_work: f64 = 0.0;
    var info: c_int = 0;

    dgesvd_(&jobn, &jobn, &n_i, &n_i, a_work.ptr, &n_i, s_vals.ptr, &dummy, &one_i, &dummy, &one_i, @ptrCast(&opt_work), &lwork_q, &info);
    if (info != 0) return error.SvdFailed;

    const lwork: usize = @max(5 * n, @as(usize, @intFromFloat(@ceil(opt_work))));
    const lwork_i: c_int = @intCast(lwork);
    const work = try allocator.alloc(f64, lwork);
    defer allocator.free(work);

    dgesvd_(&jobn, &jobn, &n_i, &n_i, a_work.ptr, &n_i, s_vals.ptr, &dummy, &one_i, &dummy, &one_i, work.ptr, &lwork_i, &info);
    if (info != 0) return error.SvdFailed;
    return s_vals[0];
}

/// Computes exact spectral radius `rho(A) = max_i |lambda_i(A)|` via LAPACK `dgeev_`.
pub fn computeSpectralRadius(allocator: std.mem.Allocator, mat: []const f64, n: usize) !f64 {
    if (n == 0 or mat.len != n * n) return error.InvalidDimensions;
    // Eigenvalues of A^T == eigenvalues of A, so RowMajor buffer can be passed directly to ColMajor dgeev_.
    const a_work = try allocator.dupe(f64, mat);
    defer allocator.free(a_work);
    const wr = try allocator.alloc(f64, n);
    defer allocator.free(wr);
    const wi = try allocator.alloc(f64, n);
    defer allocator.free(wi);

    const n_i: c_int = @intCast(n);
    const jobn: u8 = 'N';
    var dummy: [1]f64 = .{0.0};
    const one_i: c_int = 1;
    var lwork_q: c_int = -1;
    var opt_work: f64 = 0.0;
    var info: c_int = 0;

    dgeev_(&jobn, &jobn, &n_i, a_work.ptr, &n_i, wr.ptr, wi.ptr, &dummy, &one_i, &dummy, &one_i, @ptrCast(&opt_work), &lwork_q, &info);
    if (info != 0) return error.EigenFailed;

    const lwork: usize = @max(4 * n, @as(usize, @intFromFloat(@ceil(opt_work))));
    const lwork_i: c_int = @intCast(lwork);
    const work = try allocator.alloc(f64, lwork);
    defer allocator.free(work);

    dgeev_(&jobn, &jobn, &n_i, a_work.ptr, &n_i, wr.ptr, wi.ptr, &dummy, &one_i, &dummy, &one_i, work.ptr, &lwork_i, &info);
    if (info != 0) return error.EigenFailed;

    var rho: f64 = 0.0;
    for (0..n) |i| {
        const mag = std.math.hypot(wr[i], wi[i]);
        if (mag > rho) rho = mag;
    }
    return rho;
}

/// Evaluates BOTH spectral radius `rho(A)` AND exact finite-horizon operator norms
/// `max_{1 <= k <= H} ||A^k||_2`, explicitly detecting non-normal transient blowup
/// where `rho(A) < 1` yet `||A^k||_2 >> 1`.
pub fn analyzeMatrixStability(
    allocator: std.mem.Allocator,
    a_mat: []const f64, // [n, n] row-major
    n: usize,
    horizon: usize,
    rho_max: f64,
    max_transient_norm: f64,
) !StabilityReport {
    if (n == 0 or a_mat.len != n * n or horizon == 0) return error.InvalidDimensions;
    const rho = try computeSpectralRadius(allocator, a_mat, n);
    const op1 = try computeOperatorNorm2(allocator, a_mat, n);

    var max_norm = op1;
    var arg_max: usize = 1;
    var end_norm = op1;

    if (horizon > 1) {
        const cur = try allocator.dupe(f64, a_mat);
        defer allocator.free(cur);
        const next = try allocator.alloc(f64, n * n);
        defer allocator.free(next);
        const n_i: c_int = @intCast(n);

        for (2..horizon + 1) |k| {
            cblas_dgemm(.RowMajor, .NoTrans, .NoTrans, n_i, n_i, n_i, 1.0, cur.ptr, n_i, a_mat.ptr, n_i, 0.0, next.ptr, n_i);
            @memcpy(cur, next);

            // Guard against catastrophic FP64 overflow before SVD.
            var max_elem: f64 = 0.0;
            var all_fin = true;
            for (cur) |v| {
                if (!std.math.isFinite(v)) {
                    all_fin = false;
                    break;
                }
                const av = @abs(v);
                if (av > max_elem) max_elem = av;
            }
            if (!all_fin or max_elem > 1e100) {
                const cap = if (!all_fin) std.math.inf(f64) else max_elem;
                if (cap > max_norm) {
                    max_norm = cap;
                    arg_max = k;
                }
                end_norm = cap;
                break;
            }
            const nk = try computeOperatorNorm2(allocator, cur, n);
            if (nk > max_norm) {
                max_norm = nk;
                arg_max = k;
            }
            end_norm = nk;
        }
    }

    const stable = std.math.isFinite(rho) and std.math.isFinite(max_norm) and
        rho <= rho_max and max_norm <= max_transient_norm;
    const non_normal_blowup = rho < 1.0 and max_norm > max_transient_norm;

    return .{
        .spectral_radius = rho,
        .op_norm_1 = op1,
        .max_horizon_op_norm = max_norm,
        .arg_max_horizon = arg_max,
        .end_horizon_op_norm = end_norm,
        .horizon_evaluated = horizon,
        .is_stable = stable,
        .has_non_normal_transient_amplification = non_normal_blowup,
    };
}

/// Constrained SVD spectral-norm projection: enforces `||A||_2 <= rho_max < 1` by clamping
/// singular values `s_i <- min(s_i, rho_max)`. Since `||A^k||_2 <= ||A||_2^k <= rho_max^k < 1`
/// and `rho(A) <= ||A||_2 <= rho_max < 1`, this eliminates both eigenvalue instability AND
/// non-normal transient amplification simultaneously!
pub fn projectSpectralNormSvd(
    allocator: std.mem.Allocator,
    a_mat: []f64, // [n, n] row-major, modified in-place if needed
    n: usize,
    rho_max: f64,
    horizon: usize,
    max_transient_norm: f64,
) !StabilityProjectionReport {
    if (n == 0 or a_mat.len != n * n) return error.InvalidDimensions;
    if (!(rho_max > 0.0 and rho_max < 1.0)) return error.InvalidConfig;

    const before = try analyzeMatrixStability(allocator, a_mat, n, horizon, rho_max, max_transient_norm);
    // Project whenever ||A||_2 > rho_max OR finite-horizon instability is detected.
    if (before.op_norm_1 <= rho_max and before.is_stable) {
        return .{
            .before = before,
            .after = before,
            .was_projected = false,
            .rho_max = rho_max,
            .clipped_singular_values = 0,
            .rel_frob_change = 0.0,
        };
    }

    // Copy A into ColMajor for LAPACK dgesvd_: a_col[col*n + row] = a_mat[row*n + col]
    const a_orig = try allocator.dupe(f64, a_mat);
    defer allocator.free(a_orig);
    const a_col = try allocator.alloc(f64, n * n);
    defer allocator.free(a_col);
    for (0..n) |r| {
        for (0..n) |c| a_col[c * n + r] = a_mat[r * n + c];
    }

    const s_vals = try allocator.alloc(f64, n);
    defer allocator.free(s_vals);
    const u_col = try allocator.alloc(f64, n * n);
    defer allocator.free(u_col);
    const vt_col = try allocator.alloc(f64, n * n);
    defer allocator.free(vt_col);

    const n_i: c_int = @intCast(n);
    const joba: u8 = 'A';
    var lwork_q: c_int = -1;
    var opt_work: f64 = 0.0;
    var info: c_int = 0;

    dgesvd_(&joba, &joba, &n_i, &n_i, a_col.ptr, &n_i, s_vals.ptr, u_col.ptr, &n_i, vt_col.ptr, &n_i, @ptrCast(&opt_work), &lwork_q, &info);
    if (info != 0) return error.SvdFailed;

    const lwork: usize = @max(5 * n, @as(usize, @intFromFloat(@ceil(opt_work))));
    const lwork_i: c_int = @intCast(lwork);
    const work = try allocator.alloc(f64, lwork);
    defer allocator.free(work);

    dgesvd_(&joba, &joba, &n_i, &n_i, a_col.ptr, &n_i, s_vals.ptr, u_col.ptr, &n_i, vt_col.ptr, &n_i, work.ptr, &lwork_i, &info);
    if (info != 0) return error.SvdFailed;

    var clipped: usize = 0;
    for (s_vals) |*sv| {
        if (sv.* > rho_max) {
            sv.* = rho_max;
            clipped += 1;
        }
    }

    // Scale columns of U by clamped s_vals: U_s[:, k] = U[:, k] * s_vals[k]
    for (0..n) |k| {
        const sv = s_vals[k];
        const col_u = u_col[k * n ..][0..n];
        for (col_u) |*v| v.* *= sv;
    }

    // Reconstruct A_proj (ColMajor) = U_s * VT via cblas_dgemm(.ColMajor)
    const a_proj_col = try allocator.alloc(f64, n * n);
    defer allocator.free(a_proj_col);
    cblas_dgemm(.ColMajor, .NoTrans, .NoTrans, n_i, n_i, n_i, 1.0, u_col.ptr, n_i, vt_col.ptr, n_i, 0.0, a_proj_col.ptr, n_i);

    var diff_sq: f64 = 0.0;
    var orig_sq: f64 = 0.0;
    for (0..n) |r| {
        for (0..n) |c| {
            const v_new = a_proj_col[c * n + r];
            const v_old = a_orig[r * n + c];
            a_mat[r * n + c] = v_new;
            const d = v_new - v_old;
            diff_sq += d * d;
            orig_sq += v_old * v_old;
        }
    }

    const after = try analyzeMatrixStability(allocator, a_mat, n, horizon, rho_max, max_transient_norm);
    return .{
        .before = before,
        .after = after,
        .was_projected = true,
        .rho_max = rho_max,
        .clipped_singular_values = clipped,
        .rel_frob_change = @sqrt(diff_sq / @max(orig_sq, 1e-12)),
    };
}

// ============================================================================
// 5. Baseline: Static Pointwise FFN Ridge (`r_hat_t = D phi_t` only, Phase IV)
// ============================================================================

pub const StaticPointwiseRidge = struct {
    allocator: std.mem.Allocator,
    d_phi: usize,
    d_out: usize,
    scaler: FeatureScaler,
    /// Weight matrix D [d_out, d_phi] row-major.
    d_mat: []f64,
    channel_active: []bool,
    fit_report: RidgeSolveReport,

    pub fn fit(
        allocator: std.mem.Allocator,
        train: SequenceDataset,
        val: SequenceDataset,
        lambda_grid: []const f64,
        improvement_tol: f64,
    ) !StaticPointwiseRidge {
        try train.validate();
        try val.validate();
        if (train.d_phi != val.d_phi or train.d_out != val.d_out) return error.InvalidDimensions;

        var scaler = try FeatureScaler.fit(allocator, train.phi, train.n_tokens, train.d_phi);
        errdefer scaler.deinit();

        const phi_tr = try scaler.transformAlloc(allocator, train.phi, train.n_tokens);
        defer allocator.free(phi_tr);
        const phi_va = try scaler.transformAlloc(allocator, val.phi, val.n_tokens);
        defer allocator.free(phi_va);

        const w_tr = try computeLogHorizonWeights(allocator, train.doc_offsets, train.n_tokens);
        defer allocator.free(w_tr);
        const w_va = try computeLogHorizonWeights(allocator, val.doc_offsets, val.n_tokens);
        defer allocator.free(w_va);

        const m_sol = try allocator.alloc(f64, train.d_phi * train.d_out);
        defer allocator.free(m_sol);
        const ch_active = try allocator.alloc(bool, train.d_out);
        errdefer allocator.free(ch_active);

        const report = try fitPriorCenteredRidgeValidated(
            allocator,
            phi_tr,
            train.y_target,
            w_tr,
            phi_va,
            val.y_target,
            w_va,
            null,
            train.n_tokens,
            val.n_tokens,
            train.d_phi,
            train.d_out,
            lambda_grid,
            true,
            improvement_tol,
            m_sol,
            ch_active,
        );

        const d_mat = try allocator.alloc(f64, train.d_out * train.d_phi);
        errdefer allocator.free(d_mat);
        for (0..train.d_out) |c| {
            for (0..train.d_phi) |k| d_mat[c * train.d_phi + k] = m_sol[k * train.d_out + c];
        }

        return .{
            .allocator = allocator,
            .d_phi = train.d_phi,
            .d_out = train.d_out,
            .scaler = scaler,
            .d_mat = d_mat,
            .channel_active = ch_active,
            .fit_report = report,
        };
    }

    pub fn deinit(self: *StaticPointwiseRidge) void {
        self.scaler.deinit();
        self.allocator.free(self.d_mat);
        self.allocator.free(self.channel_active);
    }

    pub fn rolloutAlloc(
        self: StaticPointwiseRidge,
        allocator: std.mem.Allocator,
        ds: SequenceDataset,
    ) ![]f64 {
        try ds.validate();
        if (ds.d_phi != self.d_phi or ds.d_out != self.d_out) return error.InvalidDimensions;
        const phi_s = try self.scaler.transformAlloc(allocator, ds.phi, ds.n_tokens);
        defer allocator.free(phi_s);

        const preds = try allocator.alloc(f64, ds.n_tokens * self.d_out);
        cblas_dgemm(
            .RowMajor,
            .NoTrans,
            .Trans,
            @intCast(ds.n_tokens),
            @intCast(self.d_out),
            @intCast(self.d_phi),
            1.0,
            phi_s.ptr,
            @intCast(self.d_phi),
            self.d_mat.ptr,
            @intCast(self.d_phi),
            0.0,
            preds.ptr,
            @intCast(self.d_out),
        );
        return preds;
    }

    pub fn evaluate(
        self: StaticPointwiseRidge,
        allocator: std.mem.Allocator,
        ds: SequenceDataset,
    ) !TrajectoryMetrics {
        const preds = try self.rolloutAlloc(allocator, ds);
        defer allocator.free(preds);
        return evaluateTrajectoryMetrics(allocator, preds, ds.y_target, ds.doc_offsets, ds.n_tokens, self.d_out, 0.0);
    }
};

// ============================================================================
// 6. Closed-Loop Acceptance Gate (§7.3)
// ============================================================================

pub const ClosedLoopConfig = struct {
    /// Bounded forward-only rollout iterations (1..3, strictly NO BPTT!).
    max_iters: usize = 3,
    /// Relative spectral-norm cap rho_max < 1 for linear transition matrix A.
    rho_max: f64 = 0.96,
    /// Horizon H for finite-horizon operator-norm stability check max_{k<=H} ||A^k||_2.
    stability_horizon: usize = 64,
    /// Maximum allowed finite-horizon operator norm before SVD projection is triggered.
    max_transient_norm: f64 = 1.05,
    /// Minimum relative improvement in held-out horizon-weighted validation MSE to accept an iterate.
    accept_improvement_tol: f64 = 1e-4,
    /// Maximum allowed relative regression in tail-bucket MSE (e.g. 0.05 = 5% tolerance).
    max_tail_regression: f64 = 0.05,
    /// Maximum allowed recurrent state L2 norm during held-out rollout.
    max_allowed_state_norm: f64 = 1e4,
    /// Per-channel readout no-edit fallback improvement tolerance.
    readout_improvement_tol: f64 = 1e-3,
    /// Prior regularization weight when centering closed-loop refit on previous iterate.
    prior_lambda_scale: f64 = 1.0,
};

pub const ClosedLoopRejectReason = enum {
    accepted,
    non_finite,
    worsened_closed_loop_val,
    worsened_tail_stability,
    state_norm_exceeded,
    insufficient_improvement,
};

pub const ClosedLoopIterReport = struct {
    iteration: usize,
    accepted: bool,
    reject_reason: ClosedLoopRejectReason,
    /// Diagnostic 1-step teacher-forced transition/readout metrics (NEVER used as sole acceptance criterion!).
    one_step_mse_before: f64,
    one_step_mse_after: f64,
    one_step_cosine_before: f64,
    one_step_cosine_after: f64,
    /// True if 1-step fit/cosine improved while closed-loop validation or tail stability failed.
    rejected_despite_one_step_gain: bool,
    /// Held-out closed-loop horizon-weighted validation MSE before/after this iterate.
    closed_loop_hw_mse_before: f64,
    closed_loop_hw_mse_after: f64,
    closed_loop_tail_mse_before: f64,
    closed_loop_tail_mse_after: f64,
    stability_report: ?StabilityProjectionReport = null,
};

/// Canonical closed-loop acceptance gate (§7.3).
/// Automatically rejects any candidate iterate that worsens closed-loop horizon-weighted
/// validation MSE or tail stability — even if 1-step fit/cosine improved!
pub fn evaluateClosedLoopAcceptance(
    baseline: TrajectoryMetrics,
    candidate: TrajectoryMetrics,
    one_step_mse_before: f64,
    one_step_mse_after: f64,
    one_step_cos_before: f64,
    one_step_cos_after: f64,
    cfg: ClosedLoopConfig,
    iteration: usize,
) ClosedLoopIterReport {
    const one_step_improved = (one_step_mse_after < one_step_mse_before) or (one_step_cos_after > one_step_cos_before);

    var reason: ClosedLoopRejectReason = .accepted;
    if (!candidate.all_finite) {
        reason = .non_finite;
    } else if (candidate.max_state_norm > cfg.max_allowed_state_norm) {
        reason = .state_norm_exceeded;
    } else if (candidate.horizon_weighted_mse > baseline.horizon_weighted_mse) {
        reason = .worsened_closed_loop_val;
    } else if (candidate.tail_mse > baseline.tail_mse * (1.0 + cfg.max_tail_regression) + 1e-12) {
        reason = .worsened_tail_stability;
    } else if (candidate.horizon_weighted_mse >= baseline.horizon_weighted_mse * (1.0 - cfg.accept_improvement_tol)) {
        reason = .insufficient_improvement;
    }

    const accepted = (reason == .accepted);
    return .{
        .iteration = iteration,
        .accepted = accepted,
        .reject_reason = reason,
        .one_step_mse_before = one_step_mse_before,
        .one_step_mse_after = one_step_mse_after,
        .one_step_cosine_before = one_step_cos_before,
        .one_step_cosine_after = one_step_cos_after,
        .rejected_despite_one_step_gain = (!accepted) and one_step_improved,
        .closed_loop_hw_mse_before = baseline.horizon_weighted_mse,
        .closed_loop_hw_mse_after = candidate.horizon_weighted_mse,
        .closed_loop_tail_mse_before = baseline.tail_mse,
        .closed_loop_tail_mse_after = candidate.tail_mse,
    };
}

// ============================================================================
// 7. Variant A: LinearStateSurrogate (`fixed_linear`, §7.2–7.3)
// ============================================================================

/// Fixed linear state-space surrogate:
///   `z_t = A z_{t-1} + B phi_t` (with clean state reset at document boundaries)
///   `r_hat_t = C z_t + D phi_t`
/// Enforces spectral radius AND finite-horizon operator-norm stability via SVD projection,
/// fits readout strictly on candidate rollout state, and supports bounded closed-loop
/// forward-only trajectory refitting (1..3 passes, zero backpropagation).
pub const LinearStateSurrogate = struct {
    allocator: std.mem.Allocator,
    d_phi: usize,
    d_z: usize,
    d_out: usize,
    scaler: FeatureScaler,
    /// Transition matrix A [d_z, d_z] row-major.
    a_mat: []f64,
    /// Input matrix B [d_z, d_phi] row-major.
    b_mat: []f64,
    /// State readout C [d_out, d_z] row-major.
    c_mat: []f64,
    /// Direct feedthrough D [d_out, d_phi] row-major.
    d_mat: []f64,
    channel_active: []bool,
    init_stability: StabilityProjectionReport,
    readout_report: RidgeSolveReport,
    closed_loop_history: [MAX_CLOSED_LOOP_ITERS]ClosedLoopIterReport = undefined,
    closed_loop_iters_run: usize = 0,
    closed_loop_iters_accepted: usize = 0,

    pub fn deinit(self: *LinearStateSurrogate) void {
        self.scaler.deinit();
        self.allocator.free(self.a_mat);
        self.allocator.free(self.b_mat);
        self.allocator.free(self.c_mat);
        self.allocator.free(self.d_mat);
        self.allocator.free(self.channel_active);
    }

    fn buildTransitionDesign(
        allocator: std.mem.Allocator,
        z_seq: []const f64, // [n, d_z]
        phi_s: []const f64, // [n, d_phi]
        doc_starts: []const bool,
        n: usize,
        d_z: usize,
        d_phi: usize,
    ) ![]f64 {
        const p = d_z + d_phi;
        const q = try allocator.alloc(f64, n * p);
        for (0..n) |t| {
            const dst = q[t * p ..][0..p];
            if (doc_starts[t]) {
                @memset(dst[0..d_z], 0.0);
            } else {
                @memcpy(dst[0..d_z], z_seq[(t - 1) * d_z ..][0..d_z]);
            }
            @memcpy(dst[d_z..p], phi_s[t * d_phi ..][0..d_phi]);
        }
        return q;
    }

    fn buildReadoutDesign(
        allocator: std.mem.Allocator,
        z_seq: []const f64, // [n, d_z]
        phi_s: []const f64, // [n, d_phi]
        n: usize,
        d_z: usize,
        d_phi: usize,
    ) ![]f64 {
        const p = d_z + d_phi;
        const q = try allocator.alloc(f64, n * p);
        for (0..n) |t| {
            const dst = q[t * p ..][0..p];
            @memcpy(dst[0..d_z], z_seq[t * d_z ..][0..d_z]);
            @memcpy(dst[d_z..p], phi_s[t * d_phi ..][0..d_phi]);
        }
        return q;
    }

    fn evalTransitionOneStepMse(
        a_mat: []const f64,
        b_mat: []const f64,
        z_prev_src: []const f64,
        phi_s: []const f64,
        z_target: []const f64,
        doc_starts: []const bool,
        n: usize,
        d_z: usize,
        d_phi: usize,
    ) struct { mse: f64, cosine: f64 } {
        var sq_err: f64 = 0.0;
        var cos_sum: f64 = 0.0;
        for (0..n) |t| {
            var p_sq: f64 = 0.0;
            var y_sq: f64 = 0.0;
            var dot: f64 = 0.0;
            const phi_t = phi_s[t * d_phi ..][0..d_phi];
            const zt_row = z_target[t * d_z ..][0..d_z];
            const z_prev: ?[]const f64 = if (doc_starts[t]) null else z_prev_src[(t - 1) * d_z ..][0..d_z];
            for (0..d_z) |r| {
                var pred: f64 = 0.0;
                if (z_prev) |zp| {
                    const a_row = a_mat[r * d_z ..][0..d_z];
                    for (0..d_z) |j| pred += a_row[j] * zp[j];
                }
                const b_row = b_mat[r * d_phi ..][0..d_phi];
                for (0..d_phi) |k| pred += b_row[k] * phi_t[k];
                const diff = pred - zt_row[r];
                sq_err += diff * diff;
                p_sq += pred * pred;
                y_sq += zt_row[r] * zt_row[r];
                dot += pred * zt_row[r];
            }
            const denom = @sqrt(p_sq * y_sq);
            if (denom > 1e-12) cos_sum += dot / denom;
        }
        return .{
            .mse = sq_err / @as(f64, @floatFromInt(n * d_z)),
            .cosine = cos_sum / @as(f64, @floatFromInt(n)),
        };
    }

    fn rolloutStates(
        allocator: std.mem.Allocator,
        a_mat: []const f64,
        b_mat: []const f64,
        phi_s: []const f64,
        doc_offsets: []const usize,
        n: usize,
        d_z: usize,
        d_phi: usize,
    ) !struct { z_roll: []f64, max_state_norm: f64 } {
        const z_roll = try allocator.alloc(f64, n * d_z);
        errdefer allocator.free(z_roll);
        var max_norm: f64 = 0.0;

        for (0..doc_offsets.len - 1) |d_idx| {
            const start = doc_offsets[d_idx];
            const end = doc_offsets[d_idx + 1];
            for (start..end) |t| {
                const z_dst = z_roll[t * d_z ..][0..d_z];
                const phi_t = phi_s[t * d_phi ..][0..d_phi];
                const z_prev: ?[]const f64 = if (t == start) null else z_roll[(t - 1) * d_z ..][0..d_z];
                var norm_sq: f64 = 0.0;
                for (0..d_z) |r| {
                    var acc: f64 = 0.0;
                    if (z_prev) |zp| {
                        const a_row = a_mat[r * d_z ..][0..d_z];
                        for (0..d_z) |j| acc += a_row[j] * zp[j];
                    }
                    const b_row = b_mat[r * d_phi ..][0..d_phi];
                    for (0..d_phi) |k| acc += b_row[k] * phi_t[k];
                    z_dst[r] = acc;
                    norm_sq += acc * acc;
                }
                const norm = @sqrt(norm_sq);
                if (!std.math.isFinite(norm) or norm > max_norm) max_norm = norm;
            }
        }
        return .{ .z_roll = z_roll, .max_state_norm = max_norm };
    }

    fn predictReadoutFromStates(
        allocator: std.mem.Allocator,
        c_mat: []const f64,
        d_mat: []const f64,
        z_roll: []const f64,
        phi_s: []const f64,
        n: usize,
        d_z: usize,
        d_phi: usize,
        d_out: usize,
    ) ![]f64 {
        const preds = try allocator.alloc(f64, n * d_out);
        cblas_dgemm(.RowMajor, .NoTrans, .Trans, @intCast(n), @intCast(d_out), @intCast(d_z), 1.0, z_roll.ptr, @intCast(d_z), c_mat.ptr, @intCast(d_z), 0.0, preds.ptr, @intCast(d_out));
        cblas_dgemm(.RowMajor, .NoTrans, .Trans, @intCast(n), @intCast(d_out), @intCast(d_phi), 1.0, phi_s.ptr, @intCast(d_phi), d_mat.ptr, @intCast(d_phi), 1.0, preds.ptr, @intCast(d_out));
        return preds;
    }

    fn unpackTransition(m_ab: []const f64, a_mat: []f64, b_mat: []f64, d_z: usize, d_phi: usize) void {
        // m_ab is [d_z + d_phi, d_z] row-major; A [d_z, d_z] = m_ab[0..d_z, :]^T; B [d_z, d_phi] = m_ab[d_z.., :]^T
        for (0..d_z) |r| {
            for (0..d_z) |c| a_mat[r * d_z + c] = m_ab[c * d_z + r];
            for (0..d_phi) |k| b_mat[r * d_phi + k] = m_ab[(d_z + k) * d_z + r];
        }
    }

    fn packTransition(a_mat: []const f64, b_mat: []const f64, m_ab: []f64, d_z: usize, d_phi: usize) void {
        for (0..d_z) |r| {
            for (0..d_z) |c| m_ab[c * d_z + r] = a_mat[r * d_z + c];
            for (0..d_phi) |k| m_ab[(d_z + k) * d_z + r] = b_mat[r * d_phi + k];
        }
    }

    fn unpackReadout(m_cd: []const f64, c_mat: []f64, d_mat: []f64, d_z: usize, d_phi: usize, d_out: usize) void {
        for (0..d_out) |o| {
            for (0..d_z) |j| c_mat[o * d_z + j] = m_cd[j * d_out + o];
            for (0..d_phi) |k| d_mat[o * d_phi + k] = m_cd[(d_z + k) * d_out + o];
        }
    }

    fn packReadout(c_mat: []const f64, d_mat: []const f64, m_cd: []f64, d_z: usize, d_phi: usize, d_out: usize) void {
        for (0..d_out) |o| {
            for (0..d_z) |j| m_cd[j * d_out + o] = c_mat[o * d_z + j];
            for (0..d_phi) |k| m_cd[(d_z + k) * d_out + o] = d_mat[o * d_phi + k];
        }
    }

    /// Fits `LinearStateSurrogate` via teacher-forced state regression + stability projection +
    /// candidate-rollout readout fit, followed by `cfg.max_iters` bounded closed-loop
    /// alternating forward-only trajectory refits (1..3 passes, strictly NO BPTT).
    pub fn fit(
        allocator: std.mem.Allocator,
        train: SequenceDataset,
        val: SequenceDataset,
        lambda_grid: []const f64,
        cfg: ClosedLoopConfig,
    ) !LinearStateSurrogate {
        try train.validate();
        try val.validate();
        if (train.d_phi != val.d_phi or train.d_out != val.d_out) return error.InvalidDimensions;
        const z_tr_teacher = train.z_teacher orelse return error.InvalidDimensions;
        const z_va_teacher = val.z_teacher orelse return error.InvalidDimensions;
        if (train.d_z_teacher == 0 or train.d_z_teacher != val.d_z_teacher) return error.InvalidDimensions;
        if (cfg.max_iters > MAX_CLOSED_LOOP_ITERS) return error.InvalidConfig;

        const d_phi = train.d_phi;
        const d_z = train.d_z_teacher;
        const d_out = train.d_out;
        const p = d_z + d_phi;

        var scaler = try FeatureScaler.fit(allocator, train.phi, train.n_tokens, d_phi);
        errdefer scaler.deinit();

        const phi_tr = try scaler.transformAlloc(allocator, train.phi, train.n_tokens);
        defer allocator.free(phi_tr);
        const phi_va = try scaler.transformAlloc(allocator, val.phi, val.n_tokens);
        defer allocator.free(phi_va);

        const doc_starts_tr = try buildDocStartMask(allocator, train.doc_offsets, train.n_tokens);
        defer allocator.free(doc_starts_tr);
        const doc_starts_va = try buildDocStartMask(allocator, val.doc_offsets, val.n_tokens);
        defer allocator.free(doc_starts_va);

        const w_tr = try computeLogHorizonWeights(allocator, train.doc_offsets, train.n_tokens);
        defer allocator.free(w_tr);
        const w_va = try computeLogHorizonWeights(allocator, val.doc_offsets, val.n_tokens);
        defer allocator.free(w_va);

        const a_mat = try allocator.alloc(f64, d_z * d_z);
        errdefer allocator.free(a_mat);
        const b_mat = try allocator.alloc(f64, d_z * d_phi);
        errdefer allocator.free(b_mat);
        const c_mat = try allocator.alloc(f64, d_out * d_z);
        errdefer allocator.free(c_mat);
        const d_mat = try allocator.alloc(f64, d_out * d_phi);
        errdefer allocator.free(d_mat);
        const ch_active = try allocator.alloc(bool, d_out);
        errdefer allocator.free(ch_active);

        // Step 1: Teacher-forced initial transition regression (z_{t-1}^T, phi_t) -> z_t^T
        const q_tr_tf = try buildTransitionDesign(allocator, z_tr_teacher, phi_tr, doc_starts_tr, train.n_tokens, d_z, d_phi);
        defer allocator.free(q_tr_tf);
        const q_va_tf = try buildTransitionDesign(allocator, z_va_teacher, phi_va, doc_starts_va, val.n_tokens, d_z, d_phi);
        defer allocator.free(q_va_tf);

        const m_ab = try allocator.alloc(f64, p * d_z);
        defer allocator.free(m_ab);
        _ = try fitPriorCenteredRidgeValidated(
            allocator,
            q_tr_tf,
            z_tr_teacher,
            w_tr,
            q_va_tf,
            z_va_teacher,
            w_va,
            null,
            train.n_tokens,
            val.n_tokens,
            p,
            d_z,
            lambda_grid,
            false,
            0.0,
            m_ab,
            null,
        );
        unpackTransition(m_ab, a_mat, b_mat, d_z, d_phi);

        // Step 2: Explicit spectral-radius AND finite-horizon operator-norm check + SVD projection
        const mse_before_proj = evalTransitionOneStepMse(a_mat, b_mat, z_va_teacher, phi_va, z_va_teacher, doc_starts_va, val.n_tokens, d_z, d_phi).mse;
        var init_stab = try projectSpectralNormSvd(allocator, a_mat, d_z, cfg.rho_max, cfg.stability_horizon, cfg.max_transient_norm);
        init_stab.transition_mse_before = mse_before_proj;
        init_stab.transition_mse_after = evalTransitionOneStepMse(a_mat, b_mat, z_va_teacher, phi_va, z_va_teacher, doc_starts_va, val.n_tokens, d_z, d_phi).mse;

        // Step 3: Fit readout strictly on CANDIDATE ROLLOUT states (zero teacher state!)
        const roll_tr_init = try rolloutStates(allocator, a_mat, b_mat, phi_tr, train.doc_offsets, train.n_tokens, d_z, d_phi);
        defer allocator.free(roll_tr_init.z_roll);
        const roll_va_init = try rolloutStates(allocator, a_mat, b_mat, phi_va, val.doc_offsets, val.n_tokens, d_z, d_phi);
        defer allocator.free(roll_va_init.z_roll);

        const qr_tr = try buildReadoutDesign(allocator, roll_tr_init.z_roll, phi_tr, train.n_tokens, d_z, d_phi);
        defer allocator.free(qr_tr);
        const qr_va = try buildReadoutDesign(allocator, roll_va_init.z_roll, phi_va, val.n_tokens, d_z, d_phi);
        defer allocator.free(qr_va);

        const m_cd = try allocator.alloc(f64, p * d_out);
        defer allocator.free(m_cd);
        var best_readout_report = try fitPriorCenteredRidgeValidated(
            allocator,
            qr_tr,
            train.y_target,
            w_tr,
            qr_va,
            val.y_target,
            w_va,
            null,
            train.n_tokens,
            val.n_tokens,
            p,
            d_out,
            lambda_grid,
            true,
            cfg.readout_improvement_tol,
            m_cd,
            ch_active,
        );
        unpackReadout(m_cd, c_mat, d_mat, d_z, d_phi, d_out);

        // Baseline held-out closed-loop evaluation
        const preds_va_init = try predictReadoutFromStates(allocator, c_mat, d_mat, roll_va_init.z_roll, phi_va, val.n_tokens, d_z, d_phi, d_out);
        defer allocator.free(preds_va_init);
        var best_val_metrics = try evaluateTrajectoryMetrics(allocator, preds_va_init, val.y_target, val.doc_offsets, val.n_tokens, d_out, roll_va_init.max_state_norm);
        var best_one_step = evalTransitionOneStepMse(a_mat, b_mat, z_va_teacher, phi_va, z_va_teacher, doc_starts_va, val.n_tokens, d_z, d_phi);

        var result = LinearStateSurrogate{
            .allocator = allocator,
            .d_phi = d_phi,
            .d_z = d_z,
            .d_out = d_out,
            .scaler = scaler,
            .a_mat = a_mat,
            .b_mat = b_mat,
            .c_mat = c_mat,
            .d_mat = d_mat,
            .channel_active = ch_active,
            .init_stability = init_stab,
            .readout_report = best_readout_report,
        };

        // Step 4: Bounded Closed-Loop Alternating Forward-Only Trajectory Refitting (1..3 passes)
        if (cfg.max_iters > 0) {
            const m_ab_prior = try allocator.alloc(f64, p * d_z);
            defer allocator.free(m_ab_prior);
            const m_ab_cand = try allocator.alloc(f64, p * d_z);
            defer allocator.free(m_ab_cand);
            const a_cand = try allocator.alloc(f64, d_z * d_z);
            defer allocator.free(a_cand);
            const b_cand = try allocator.alloc(f64, d_z * d_phi);
            defer allocator.free(b_cand);
            const c_cand = try allocator.alloc(f64, d_out * d_z);
            defer allocator.free(c_cand);
            const d_cand = try allocator.alloc(f64, d_out * d_phi);
            defer allocator.free(d_cand);
            const m_cd_prior = try allocator.alloc(f64, p * d_out);
            defer allocator.free(m_cd_prior);
            const m_cd_cand = try allocator.alloc(f64, p * d_out);
            defer allocator.free(m_cd_cand);
            const ch_cand = try allocator.alloc(bool, d_out);
            defer allocator.free(ch_cand);

            var scaled_grid = try allocator.alloc(f64, lambda_grid.len);
            defer allocator.free(scaled_grid);
            var cur_prior_scale = cfg.prior_lambda_scale;

            for (0..cfg.max_iters) |iter_idx| {
                for (lambda_grid, 0..) |l, i| scaled_grid[i] = l * cur_prior_scale;

                // Forward-only rollout of current accepted (A, B) on train & val (doc boundaries reset cleanly!)
                const roll_tr_cur = try rolloutStates(allocator, result.a_mat, result.b_mat, phi_tr, train.doc_offsets, train.n_tokens, d_z, d_phi);
                defer allocator.free(roll_tr_cur.z_roll);
                const roll_va_cur = try rolloutStates(allocator, result.a_mat, result.b_mat, phi_va, val.doc_offsets, val.n_tokens, d_z, d_phi);
                defer allocator.free(roll_va_cur.z_roll);

                // Refit transition using ACTUAL rollout predecessors z_roll_{t-1} with prior centered on previous (A, B)
                const q_tr_roll = try buildTransitionDesign(allocator, roll_tr_cur.z_roll, phi_tr, doc_starts_tr, train.n_tokens, d_z, d_phi);
                defer allocator.free(q_tr_roll);
                const q_va_roll = try buildTransitionDesign(allocator, roll_va_cur.z_roll, phi_va, doc_starts_va, val.n_tokens, d_z, d_phi);
                defer allocator.free(q_va_roll);

                packTransition(result.a_mat, result.b_mat, m_ab_prior, d_z, d_phi);
                _ = try fitPriorCenteredRidgeValidated(
                    allocator,
                    q_tr_roll,
                    z_tr_teacher,
                    w_tr,
                    q_va_roll,
                    z_va_teacher,
                    w_va,
                    m_ab_prior,
                    train.n_tokens,
                    val.n_tokens,
                    p,
                    d_z,
                    scaled_grid,
                    false,
                    0.0,
                    m_ab_cand,
                    null,
                );
                unpackTransition(m_ab_cand, a_cand, b_cand, d_z, d_phi);

                const cand_mse_b = evalTransitionOneStepMse(a_cand, b_cand, z_va_teacher, phi_va, z_va_teacher, doc_starts_va, val.n_tokens, d_z, d_phi).mse;
                var cand_stab = try projectSpectralNormSvd(allocator, a_cand, d_z, cfg.rho_max, cfg.stability_horizon, cfg.max_transient_norm);
                cand_stab.transition_mse_before = cand_mse_b;
                const cand_one_step = evalTransitionOneStepMse(a_cand, b_cand, z_va_teacher, phi_va, z_va_teacher, doc_starts_va, val.n_tokens, d_z, d_phi);
                cand_stab.transition_mse_after = cand_one_step.mse;

                // Roll out candidate (A_cand, B_cand) and refit readout on candidate rollout states
                // with prior centered on previous readout [C_prev, D_prev] + zero-edit safety fallback.
                const roll_tr_next = try rolloutStates(allocator, a_cand, b_cand, phi_tr, train.doc_offsets, train.n_tokens, d_z, d_phi);
                defer allocator.free(roll_tr_next.z_roll);
                const roll_va_next = try rolloutStates(allocator, a_cand, b_cand, phi_va, val.doc_offsets, val.n_tokens, d_z, d_phi);
                defer allocator.free(roll_va_next.z_roll);

                const qr_tr_n = try buildReadoutDesign(allocator, roll_tr_next.z_roll, phi_tr, train.n_tokens, d_z, d_phi);
                defer allocator.free(qr_tr_n);
                const qr_va_n = try buildReadoutDesign(allocator, roll_va_next.z_roll, phi_va, val.n_tokens, d_z, d_phi);
                defer allocator.free(qr_va_n);

                packReadout(result.c_mat, result.d_mat, m_cd_prior, d_z, d_phi, d_out);
                var cand_readout_rep = try fitPriorCenteredRidgeValidated(
                    allocator,
                    qr_tr_n,
                    train.y_target,
                    w_tr,
                    qr_va_n,
                    val.y_target,
                    w_va,
                    m_cd_prior,
                    train.n_tokens,
                    val.n_tokens,
                    p,
                    d_out,
                    scaled_grid,
                    true,
                    0.0,
                    m_cd_cand,
                    ch_cand,
                );
                unpackReadout(m_cd_cand, c_cand, d_cand, d_z, d_phi, d_out);

                const preds_va_cand = try predictReadoutFromStates(allocator, c_cand, d_cand, roll_va_next.z_roll, phi_va, val.n_tokens, d_z, d_phi, d_out);
                defer allocator.free(preds_va_cand);

                // Enforce strict per-channel no-edit fallback (r_hat_c = 0 when validation fails to beat zero by tol)
                const tol_factor = 1.0 - clampF64(cfg.readout_improvement_tol, 0.0, 0.5);
                var fb_cnt: usize = 0;
                for (0..d_out) |c| {
                    var zero_err: f64 = 0.0;
                    var cand_err: f64 = 0.0;
                    for (0..val.n_tokens) |t| {
                        const wt = w_va[t];
                        const yt = val.y_target[t * d_out + c];
                        const pt = preds_va_cand[t * d_out + c];
                        zero_err += wt * yt * yt;
                        const diff = pt - yt;
                        cand_err += wt * diff * diff;
                    }
                    if (!std.math.isFinite(cand_err) or cand_err >= zero_err * tol_factor) {
                        @memset(c_cand[c * d_z ..][0..d_z], 0.0);
                        @memset(d_cand[c * d_phi ..][0..d_phi], 0.0);
                        for (0..val.n_tokens) |t| preds_va_cand[t * d_out + c] = 0.0;
                        ch_cand[c] = false;
                        fb_cnt += 1;
                    } else {
                        ch_cand[c] = true;
                    }
                }
                cand_readout_rep.fallback_channels = fb_cnt;

                const cand_val_metrics = try evaluateTrajectoryMetrics(allocator, preds_va_cand, val.y_target, val.doc_offsets, val.n_tokens, d_out, roll_va_next.max_state_norm);

                var iter_rep = evaluateClosedLoopAcceptance(
                    best_val_metrics,
                    cand_val_metrics,
                    best_one_step.mse,
                    cand_one_step.mse,
                    best_one_step.cosine,
                    cand_one_step.cosine,
                    cfg,
                    iter_idx + 1,
                );
                iter_rep.stability_report = cand_stab;
                result.closed_loop_history[iter_idx] = iter_rep;
                result.closed_loop_iters_run = iter_idx + 1;

                if (iter_rep.accepted) {
                    @memcpy(result.a_mat, a_cand);
                    @memcpy(result.b_mat, b_cand);
                    @memcpy(result.c_mat, c_cand);
                    @memcpy(result.d_mat, d_cand);
                    @memcpy(result.channel_active, ch_cand);
                    best_readout_report = cand_readout_rep;
                    result.readout_report = best_readout_report;
                    best_val_metrics = cand_val_metrics;
                    best_one_step = cand_one_step;
                    result.closed_loop_iters_accepted += 1;
                } else {
                    // Tighten prior damping around previous iterate for next pass (gradient-free trust region)
                    cur_prior_scale *= 4.0;
                }
            }
        }

        return result;
    }

    /// Pure causal inference rollout (ZERO teacher state, ZERO future tokens, clean doc-boundary resets).
    pub fn rolloutAlloc(
        self: LinearStateSurrogate,
        allocator: std.mem.Allocator,
        ds: SequenceDataset,
    ) !struct { preds: []f64, max_state_norm: f64 } {
        try ds.validate();
        if (ds.d_phi != self.d_phi or ds.d_out != self.d_out) return error.InvalidDimensions;
        const phi_s = try self.scaler.transformAlloc(allocator, ds.phi, ds.n_tokens);
        defer allocator.free(phi_s);

        const roll = try rolloutStates(allocator, self.a_mat, self.b_mat, phi_s, ds.doc_offsets, ds.n_tokens, self.d_z, self.d_phi);
        defer allocator.free(roll.z_roll);

        const preds = try predictReadoutFromStates(allocator, self.c_mat, self.d_mat, roll.z_roll, phi_s, ds.n_tokens, self.d_z, self.d_phi, self.d_out);
        return .{ .preds = preds, .max_state_norm = roll.max_state_norm };
    }

    pub fn evaluate(
        self: LinearStateSurrogate,
        allocator: std.mem.Allocator,
        ds: SequenceDataset,
    ) !TrajectoryMetrics {
        const roll = try self.rolloutAlloc(allocator, ds);
        defer allocator.free(roll.preds);
        return evaluateTrajectoryMetrics(allocator, roll.preds, ds.y_target, ds.doc_offsets, ds.n_tokens, self.d_out, roll.max_state_norm);
    }
};

// ============================================================================
// 8. Variant B: DecayBankSurrogate (`causal_decay_bank`, §7.2–7.3)
// ============================================================================

/// Input-dependent causal decay-bank surrogate:
///   `alpha_t = clamp(sigmoid(b_bank + W_g * u_t), alpha_min, alpha_max) in (0, 1)^{d_z}`
///   `z_t = diag(alpha_t) z_{t-1} + B phi_t`
///   `r_hat_t = C z_t + D phi_t`
/// Unconditionally contractive (`||diag(alpha_t)||_2 <= alpha_max < 1`, zero non-normal blowup).
pub const DecayBankSurrogate = struct {
    allocator: std.mem.Allocator,
    d_phi: usize,
    d_z: usize,
    d_out: usize,
    d_gate_in: usize,
    uses_retained_gates: bool,
    alpha_min: f64,
    alpha_max: f64,
    scaler: FeatureScaler,
    /// Fixed/analytically derived gate projection W_g [d_z, d_gate_in] row-major.
    w_gate: []f64,
    /// Log-spaced decay bank biases b_bank [d_z].
    b_gate: []f64,
    /// Input projection B [d_z, d_phi] row-major.
    b_mat: []f64,
    /// Readout C [d_out, d_z] row-major.
    c_mat: []f64,
    /// Direct feedthrough D [d_out, d_phi] row-major.
    d_mat: []f64,
    channel_active: []bool,
    readout_report: RidgeSolveReport,
    closed_loop_history: [MAX_CLOSED_LOOP_ITERS]ClosedLoopIterReport = undefined,
    closed_loop_iters_run: usize = 0,
    closed_loop_iters_accepted: usize = 0,

    pub fn deinit(self: *DecayBankSurrogate) void {
        self.scaler.deinit();
        self.allocator.free(self.w_gate);
        self.allocator.free(self.b_gate);
        self.allocator.free(self.b_mat);
        self.allocator.free(self.c_mat);
        self.allocator.free(self.d_mat);
        self.allocator.free(self.channel_active);
    }

    fn computeStepAlpha(
        w_gate: []const f64,
        b_gate: []const f64,
        gate_in: []const f64,
        d_z: usize,
        d_gate_in: usize,
        alpha_min: f64,
        alpha_max: f64,
        alpha_out: []f64,
    ) void {
        for (0..d_z) |r| {
            const w_row = w_gate[r * d_gate_in ..][0..d_gate_in];
            var logit = b_gate[r];
            for (0..d_gate_in) |k| logit += w_row[k] * gate_in[k];
            alpha_out[r] = clampF64(sigmoidF64(logit), alpha_min, alpha_max);
        }
    }

    fn rolloutStates(
        allocator: std.mem.Allocator,
        w_gate: []const f64,
        b_gate: []const f64,
        b_mat: []const f64,
        phi_s: []const f64,
        gate_src: []const f64,
        doc_offsets: []const usize,
        n: usize,
        d_z: usize,
        d_phi: usize,
        d_gate_in: usize,
        alpha_min: f64,
        alpha_max: f64,
    ) !struct { z_roll: []f64, max_state_norm: f64 } {
        const z_roll = try allocator.alloc(f64, n * d_z);
        errdefer allocator.free(z_roll);
        const alpha_buf = try allocator.alloc(f64, d_z);
        defer allocator.free(alpha_buf);

        var max_norm: f64 = 0.0;
        for (0..doc_offsets.len - 1) |d_idx| {
            const start = doc_offsets[d_idx];
            const end = doc_offsets[d_idx + 1];
            for (start..end) |t| {
                const g_in = gate_src[t * d_gate_in ..][0..d_gate_in];
                computeStepAlpha(w_gate, b_gate, g_in, d_z, d_gate_in, alpha_min, alpha_max, alpha_buf);

                const z_dst = z_roll[t * d_z ..][0..d_z];
                const phi_t = phi_s[t * d_phi ..][0..d_phi];
                const z_prev: ?[]const f64 = if (t == start) null else z_roll[(t - 1) * d_z ..][0..d_z];
                var norm_sq: f64 = 0.0;
                for (0..d_z) |r| {
                    var acc: f64 = if (z_prev) |zp| alpha_buf[r] * zp[r] else 0.0;
                    const b_row = b_mat[r * d_phi ..][0..d_phi];
                    for (0..d_phi) |k| acc += b_row[k] * phi_t[k];
                    z_dst[r] = acc;
                    norm_sq += acc * acc;
                }
                const norm = @sqrt(norm_sq);
                if (!std.math.isFinite(norm) or norm > max_norm) max_norm = norm;
            }
        }
        return .{ .z_roll = z_roll, .max_state_norm = max_norm };
    }

    fn buildInputTargets(
        allocator: std.mem.Allocator,
        w_gate: []const f64,
        b_gate: []const f64,
        z_prev_src: []const f64,
        z_target: []const f64,
        gate_src: []const f64,
        doc_starts: []const bool,
        n: usize,
        d_z: usize,
        d_gate_in: usize,
        alpha_min: f64,
        alpha_max: f64,
    ) ![]f64 {
        const y_b = try allocator.alloc(f64, n * d_z);
        const alpha_buf = try allocator.alloc(f64, d_z);
        defer allocator.free(alpha_buf);
        for (0..n) |t| {
            const g_in = gate_src[t * d_gate_in ..][0..d_gate_in];
            computeStepAlpha(w_gate, b_gate, g_in, d_z, d_gate_in, alpha_min, alpha_max, alpha_buf);
            const dst = y_b[t * d_z ..][0..d_z];
            const zt = z_target[t * d_z ..][0..d_z];
            if (doc_starts[t]) {
                @memcpy(dst, zt);
            } else {
                const zp = z_prev_src[(t - 1) * d_z ..][0..d_z];
                for (0..d_z) |r| dst[r] = zt[r] - alpha_buf[r] * zp[r];
            }
        }
        return y_b;
    }

    pub fn fit(
        allocator: std.mem.Allocator,
        train: SequenceDataset,
        val: SequenceDataset,
        lambda_grid: []const f64,
        cfg: ClosedLoopConfig,
        seed: u64,
    ) !DecayBankSurrogate {
        try train.validate();
        try val.validate();
        if (train.d_phi != val.d_phi or train.d_out != val.d_out) return error.InvalidDimensions;
        const z_tr_teacher = train.z_teacher orelse return error.InvalidDimensions;
        const z_va_teacher = val.z_teacher orelse return error.InvalidDimensions;
        if (train.d_z_teacher == 0 or train.d_z_teacher != val.d_z_teacher) return error.InvalidDimensions;
        if (cfg.max_iters > MAX_CLOSED_LOOP_ITERS) return error.InvalidConfig;

        const d_phi = train.d_phi;
        const d_z = train.d_z_teacher;
        const d_out = train.d_out;
        const p_ro = d_z + d_phi;
        const alpha_min: f64 = 0.05;
        const alpha_max: f64 = @min(cfg.rho_max, 0.995);

        var scaler = try FeatureScaler.fit(allocator, train.phi, train.n_tokens, d_phi);
        errdefer scaler.deinit();

        const phi_tr = try scaler.transformAlloc(allocator, train.phi, train.n_tokens);
        defer allocator.free(phi_tr);
        const phi_va = try scaler.transformAlloc(allocator, val.phi, val.n_tokens);
        defer allocator.free(phi_va);

        const uses_retained = (train.retained_gates != null and val.retained_gates != null and train.d_gate == val.d_gate and train.d_gate > 0);
        const d_gate_in = if (uses_retained) train.d_gate else d_phi;
        const gate_tr = if (uses_retained) train.retained_gates.? else phi_tr;
        const gate_va = if (uses_retained) val.retained_gates.? else phi_va;

        const doc_starts_tr = try buildDocStartMask(allocator, train.doc_offsets, train.n_tokens);
        defer allocator.free(doc_starts_tr);
        const doc_starts_va = try buildDocStartMask(allocator, val.doc_offsets, val.n_tokens);
        defer allocator.free(doc_starts_va);

        const w_tr = try computeLogHorizonWeights(allocator, train.doc_offsets, train.n_tokens);
        defer allocator.free(w_tr);
        const w_va = try computeLogHorizonWeights(allocator, val.doc_offsets, val.n_tokens);
        defer allocator.free(w_va);

        // Analytical multi-timescale decay bank biases (fast -> slow memory horizons) + causal gate map
        const b_gate = try allocator.alloc(f64, d_z);
        errdefer allocator.free(b_gate);
        const w_gate = try allocator.alloc(f64, d_z * d_gate_in);
        errdefer allocator.free(w_gate);
        @memset(w_gate, 0.0);

        for (0..d_z) |r| {
            const frac = if (d_z > 1) @as(f64, @floatFromInt(r)) / @as(f64, @floatFromInt(d_z - 1)) else 0.5;
            // Log-spaced decay timescales from ~0.55 to ~alpha_max
            const target_alpha = 1.0 - @exp(@log(0.45) * (1.0 - frac) + @log(@max(1.0 - alpha_max, 0.01)) * frac);
            const clamped = clampF64(target_alpha, alpha_min + 0.02, alpha_max - 0.005);
            b_gate[r] = @log(clamped / (1.0 - clamped));
        }

        if (uses_retained) {
            // Map retained causal gates directly onto the decay-bank channels analytically
            for (0..d_z) |r| {
                const g_idx = r % d_gate_in;
                w_gate[r * d_gate_in + g_idx] = 0.85;
            }
        } else {
            // Small orthogonal causal feature modulation (strictly causal, zero backprop)
            const ortho = try initRandomOrthonormalMatrix(allocator, d_z, d_gate_in, seed ^ 0xDECA0001);
            defer allocator.free(ortho);
            const scale = 0.35 / @sqrt(@as(f64, @floatFromInt(d_gate_in)));
            for (w_gate, ortho) |*dst, src| dst.* = src * scale;
        }

        const b_mat = try allocator.alloc(f64, d_z * d_phi);
        errdefer allocator.free(b_mat);
        const c_mat = try allocator.alloc(f64, d_out * d_z);
        errdefer allocator.free(c_mat);
        const d_mat = try allocator.alloc(f64, d_out * d_phi);
        errdefer allocator.free(d_mat);
        const ch_active = try allocator.alloc(bool, d_out);
        errdefer allocator.free(ch_active);

        // Initial teacher-forced input matrix B: phi_t -> (z_t^T - diag(alpha_t) z_{t-1}^T)
        const yb_tr = try buildInputTargets(allocator, w_gate, b_gate, z_tr_teacher, z_tr_teacher, gate_tr, doc_starts_tr, train.n_tokens, d_z, d_gate_in, alpha_min, alpha_max);
        defer allocator.free(yb_tr);
        const yb_va = try buildInputTargets(allocator, w_gate, b_gate, z_va_teacher, z_va_teacher, gate_va, doc_starts_va, val.n_tokens, d_z, d_gate_in, alpha_min, alpha_max);
        defer allocator.free(yb_va);

        const m_b = try allocator.alloc(f64, d_phi * d_z);
        defer allocator.free(m_b);
        _ = try fitPriorCenteredRidgeValidated(
            allocator,
            phi_tr,
            yb_tr,
            w_tr,
            phi_va,
            yb_va,
            w_va,
            null,
            train.n_tokens,
            val.n_tokens,
            d_phi,
            d_z,
            lambda_grid,
            false,
            0.0,
            m_b,
            null,
        );
        for (0..d_z) |r| {
            for (0..d_phi) |k| b_mat[r * d_phi + k] = m_b[k * d_z + r];
        }

        // Fit readout strictly on CANDIDATE rollout states
        const roll_tr = try rolloutStates(allocator, w_gate, b_gate, b_mat, phi_tr, gate_tr, train.doc_offsets, train.n_tokens, d_z, d_phi, d_gate_in, alpha_min, alpha_max);
        defer allocator.free(roll_tr.z_roll);
        const roll_va = try rolloutStates(allocator, w_gate, b_gate, b_mat, phi_va, gate_va, val.doc_offsets, val.n_tokens, d_z, d_phi, d_gate_in, alpha_min, alpha_max);
        defer allocator.free(roll_va.z_roll);

        const qr_tr = try LinearStateSurrogate.buildReadoutDesign(allocator, roll_tr.z_roll, phi_tr, train.n_tokens, d_z, d_phi);
        defer allocator.free(qr_tr);
        const qr_va = try LinearStateSurrogate.buildReadoutDesign(allocator, roll_va.z_roll, phi_va, val.n_tokens, d_z, d_phi);
        defer allocator.free(qr_va);

        const m_cd = try allocator.alloc(f64, p_ro * d_out);
        defer allocator.free(m_cd);
        var best_ro_rep = try fitPriorCenteredRidgeValidated(
            allocator,
            qr_tr,
            train.y_target,
            w_tr,
            qr_va,
            val.y_target,
            w_va,
            null,
            train.n_tokens,
            val.n_tokens,
            p_ro,
            d_out,
            lambda_grid,
            true,
            cfg.readout_improvement_tol,
            m_cd,
            ch_active,
        );
        LinearStateSurrogate.unpackReadout(m_cd, c_mat, d_mat, d_z, d_phi, d_out);

        const preds_va_init = try LinearStateSurrogate.predictReadoutFromStates(allocator, c_mat, d_mat, roll_va.z_roll, phi_va, val.n_tokens, d_z, d_phi, d_out);
        defer allocator.free(preds_va_init);
        var best_val_metrics = try evaluateTrajectoryMetrics(allocator, preds_va_init, val.y_target, val.doc_offsets, val.n_tokens, d_out, roll_va.max_state_norm);

        var result = DecayBankSurrogate{
            .allocator = allocator,
            .d_phi = d_phi,
            .d_z = d_z,
            .d_out = d_out,
            .d_gate_in = d_gate_in,
            .uses_retained_gates = uses_retained,
            .alpha_min = alpha_min,
            .alpha_max = alpha_max,
            .scaler = scaler,
            .w_gate = w_gate,
            .b_gate = b_gate,
            .b_mat = b_mat,
            .c_mat = c_mat,
            .d_mat = d_mat,
            .channel_active = ch_active,
            .readout_report = best_ro_rep,
        };

        // Bounded closed-loop forward-only alternating refit for B & readout [C, D]
        if (cfg.max_iters > 0) {
            const m_b_prior = try allocator.alloc(f64, d_phi * d_z);
            defer allocator.free(m_b_prior);
            const m_b_cand = try allocator.alloc(f64, d_phi * d_z);
            defer allocator.free(m_b_cand);
            const b_cand = try allocator.alloc(f64, d_z * d_phi);
            defer allocator.free(b_cand);
            const c_cand = try allocator.alloc(f64, d_out * d_z);
            defer allocator.free(c_cand);
            const d_cand = try allocator.alloc(f64, d_out * d_phi);
            defer allocator.free(d_cand);
            const m_cd_prior = try allocator.alloc(f64, p_ro * d_out);
            defer allocator.free(m_cd_prior);
            const m_cd_cand = try allocator.alloc(f64, p_ro * d_out);
            defer allocator.free(m_cd_cand);
            const ch_cand = try allocator.alloc(bool, d_out);
            defer allocator.free(ch_cand);
            const scaled_grid = try allocator.alloc(f64, lambda_grid.len);
            defer allocator.free(scaled_grid);
            var cur_prior_scale = cfg.prior_lambda_scale;

            for (0..cfg.max_iters) |iter_idx| {
                for (lambda_grid, 0..) |l, i| scaled_grid[i] = l * cur_prior_scale;

                const r_tr_cur = try rolloutStates(allocator, result.w_gate, result.b_gate, result.b_mat, phi_tr, gate_tr, train.doc_offsets, train.n_tokens, d_z, d_phi, d_gate_in, alpha_min, alpha_max);
                defer allocator.free(r_tr_cur.z_roll);
                const r_va_cur = try rolloutStates(allocator, result.w_gate, result.b_gate, result.b_mat, phi_va, gate_va, val.doc_offsets, val.n_tokens, d_z, d_phi, d_gate_in, alpha_min, alpha_max);
                defer allocator.free(r_va_cur.z_roll);

                const yb_tr_cl = try buildInputTargets(allocator, result.w_gate, result.b_gate, r_tr_cur.z_roll, z_tr_teacher, gate_tr, doc_starts_tr, train.n_tokens, d_z, d_gate_in, alpha_min, alpha_max);
                defer allocator.free(yb_tr_cl);
                const yb_va_cl = try buildInputTargets(allocator, result.w_gate, result.b_gate, r_va_cur.z_roll, z_va_teacher, gate_va, doc_starts_va, val.n_tokens, d_z, d_gate_in, alpha_min, alpha_max);
                defer allocator.free(yb_va_cl);

                for (0..d_z) |r| {
                    for (0..d_phi) |k| m_b_prior[k * d_z + r] = result.b_mat[r * d_phi + k];
                }
                const b_rep = try fitPriorCenteredRidgeValidated(
                    allocator,
                    phi_tr,
                    yb_tr_cl,
                    w_tr,
                    phi_va,
                    yb_va_cl,
                    w_va,
                    m_b_prior,
                    train.n_tokens,
                    val.n_tokens,
                    d_phi,
                    d_z,
                    scaled_grid,
                    false,
                    0.0,
                    m_b_cand,
                    null,
                );
                for (0..d_z) |r| {
                    for (0..d_phi) |k| b_cand[r * d_phi + k] = m_b_cand[k * d_z + r];
                }

                const r_tr_next = try rolloutStates(allocator, result.w_gate, result.b_gate, b_cand, phi_tr, gate_tr, train.doc_offsets, train.n_tokens, d_z, d_phi, d_gate_in, alpha_min, alpha_max);
                defer allocator.free(r_tr_next.z_roll);
                const r_va_next = try rolloutStates(allocator, result.w_gate, result.b_gate, b_cand, phi_va, gate_va, val.doc_offsets, val.n_tokens, d_z, d_phi, d_gate_in, alpha_min, alpha_max);
                defer allocator.free(r_va_next.z_roll);

                const qr_tr_n = try LinearStateSurrogate.buildReadoutDesign(allocator, r_tr_next.z_roll, phi_tr, train.n_tokens, d_z, d_phi);
                defer allocator.free(qr_tr_n);
                const qr_va_n = try LinearStateSurrogate.buildReadoutDesign(allocator, r_va_next.z_roll, phi_va, val.n_tokens, d_z, d_phi);
                defer allocator.free(qr_va_n);

                LinearStateSurrogate.packReadout(result.c_mat, result.d_mat, m_cd_prior, d_z, d_phi, d_out);
                var cand_ro_rep = try fitPriorCenteredRidgeValidated(
                    allocator,
                    qr_tr_n,
                    train.y_target,
                    w_tr,
                    qr_va_n,
                    val.y_target,
                    w_va,
                    m_cd_prior,
                    train.n_tokens,
                    val.n_tokens,
                    p_ro,
                    d_out,
                    scaled_grid,
                    true,
                    0.0,
                    m_cd_cand,
                    ch_cand,
                );
                LinearStateSurrogate.unpackReadout(m_cd_cand, c_cand, d_cand, d_z, d_phi, d_out);

                const preds_va_cand = try LinearStateSurrogate.predictReadoutFromStates(allocator, c_cand, d_cand, r_va_next.z_roll, phi_va, val.n_tokens, d_z, d_phi, d_out);
                defer allocator.free(preds_va_cand);

                const tol_factor = 1.0 - clampF64(cfg.readout_improvement_tol, 0.0, 0.5);
                var fb_cnt: usize = 0;
                for (0..d_out) |c| {
                    var zero_err: f64 = 0.0;
                    var cand_err: f64 = 0.0;
                    for (0..val.n_tokens) |t| {
                        const wt = w_va[t];
                        const yt = val.y_target[t * d_out + c];
                        const pt = preds_va_cand[t * d_out + c];
                        zero_err += wt * yt * yt;
                        const diff = pt - yt;
                        cand_err += wt * diff * diff;
                    }
                    if (!std.math.isFinite(cand_err) or cand_err >= zero_err * tol_factor) {
                        @memset(c_cand[c * d_z ..][0..d_z], 0.0);
                        @memset(d_cand[c * d_phi ..][0..d_phi], 0.0);
                        for (0..val.n_tokens) |t| preds_va_cand[t * d_out + c] = 0.0;
                        ch_cand[c] = false;
                        fb_cnt += 1;
                    } else {
                        ch_cand[c] = true;
                    }
                }
                cand_ro_rep.fallback_channels = fb_cnt;

                const cand_val_metrics = try evaluateTrajectoryMetrics(allocator, preds_va_cand, val.y_target, val.doc_offsets, val.n_tokens, d_out, r_va_next.max_state_norm);

                const iter_rep = evaluateClosedLoopAcceptance(
                    best_val_metrics,
                    cand_val_metrics,
                    b_rep.val_mse_before,
                    b_rep.val_mse_after,
                    best_val_metrics.mean_cosine,
                    cand_val_metrics.mean_cosine,
                    cfg,
                    iter_idx + 1,
                );
                result.closed_loop_history[iter_idx] = iter_rep;
                result.closed_loop_iters_run = iter_idx + 1;

                if (iter_rep.accepted) {
                    @memcpy(result.b_mat, b_cand);
                    @memcpy(result.c_mat, c_cand);
                    @memcpy(result.d_mat, d_cand);
                    @memcpy(result.channel_active, ch_cand);
                    best_ro_rep = cand_ro_rep;
                    result.readout_report = best_ro_rep;
                    best_val_metrics = cand_val_metrics;
                    result.closed_loop_iters_accepted += 1;
                } else {
                    cur_prior_scale *= 4.0;
                }
            }
        }

        return result;
    }

    pub fn rolloutAlloc(
        self: DecayBankSurrogate,
        allocator: std.mem.Allocator,
        ds: SequenceDataset,
    ) !struct { preds: []f64, max_state_norm: f64 } {
        try ds.validate();
        if (ds.d_phi != self.d_phi or ds.d_out != self.d_out) return error.InvalidDimensions;
        const phi_s = try self.scaler.transformAlloc(allocator, ds.phi, ds.n_tokens);
        defer allocator.free(phi_s);

        const gate_src = if (self.uses_retained_gates)
            (ds.retained_gates orelse return error.InvalidDimensions)
        else
            phi_s;
        if (self.uses_retained_gates and ds.d_gate != self.d_gate_in) return error.InvalidDimensions;

        const roll = try rolloutStates(allocator, self.w_gate, self.b_gate, self.b_mat, phi_s, gate_src, ds.doc_offsets, ds.n_tokens, self.d_z, self.d_phi, self.d_gate_in, self.alpha_min, self.alpha_max);
        defer allocator.free(roll.z_roll);

        const preds = try LinearStateSurrogate.predictReadoutFromStates(allocator, self.c_mat, self.d_mat, roll.z_roll, phi_s, ds.n_tokens, self.d_z, self.d_phi, self.d_out);
        return .{ .preds = preds, .max_state_norm = roll.max_state_norm };
    }

    pub fn evaluate(
        self: DecayBankSurrogate,
        allocator: std.mem.Allocator,
        ds: SequenceDataset,
    ) !TrajectoryMetrics {
        const roll = try self.rolloutAlloc(allocator, ds);
        defer allocator.free(roll.preds);
        return evaluateTrajectoryMetrics(allocator, roll.preds, ds.y_target, ds.doc_offsets, ds.n_tokens, self.d_out, roll.max_state_norm);
    }
};

// ============================================================================
// 9. GDN-Inspired Compact Shadow Surrogate (`CompactGdnShadow`, §7.2)
// ============================================================================

pub const ShadowProjectionMode = enum {
    /// Fixed deterministic orthonormal projections P_k, P_v, P_q.
    fixed_orthogonal,
    /// Analytically fit P_v via supervised SVD of X^T Y on fit split (strictly gradient-free);
    /// P_k, P_q orthonormalized from fit-split covariance / random orthogonal basis.
    analytical_fit,
};

pub const CompactGdnConfig = struct {
    r_k: usize = 32,
    r_v: usize = 32,
    projection_mode: ShadowProjectionMode = .fixed_orthogonal,
    alpha_min: f64 = 0.25,
    alpha_max: f64 = 0.98,
    beta_min: f64 = 0.05,
    beta_max: f64 = 0.95,
    /// Default base scalar decay alpha_tilde when no retained gates are provided.
    base_alpha: f64 = 0.92,
    /// Default base scalar delta-rule learning rate beta_tilde.
    base_beta: f64 = 0.45,
    readout_improvement_tol: f64 = 1e-3,
    seed: u64 = 2026_0505_0001,
};

/// GDN-Inspired Compact Shadow Surrogate (§7.2):
///   Low-rank matrix state `S_tilde_t in R^{r_v x r_k}` (`r_k, r_v in {16, 32, 64, 128}`)
///   `k_tilde_t = norm(P_k phi_t)`, `q_tilde_t = norm(P_q phi_t)`, `v_tilde_t = P_v phi_t`
///   `S_tilde_t = alpha_tilde_t * S_tilde_{t-1} + beta_tilde_t * (v_tilde_t - alpha_tilde_t * S_tilde_{t-1} * k_tilde_t) * k_tilde_t^T`
///   `r_hat_t = C (S_tilde_t * q_tilde_t) + D phi_t`
/// Readout `C, D` is fit strictly on candidate rollout states with separate train/validation
/// splits and per-output-channel no-edit fallback (`r_hat_c = 0` when validation fails to improve).
pub const CompactGdnShadow = struct {
    allocator: std.mem.Allocator,
    d_phi: usize,
    d_out: usize,
    r_k: usize,
    r_v: usize,
    d_gate_in: usize,
    uses_retained_gates: bool,
    cfg: CompactGdnConfig,
    scaler: FeatureScaler,
    /// Key projection P_k [r_k, d_phi] row-major.
    p_k: []f64,
    /// Value projection P_v [r_v, d_phi] row-major.
    p_v: []f64,
    /// Query projection P_q [r_k, d_phi] row-major.
    p_q: []f64,
    /// Causal scalar gate weights w_alpha [d_gate_in], w_beta [d_gate_in] and biases.
    w_alpha: []f64,
    b_alpha: f64,
    w_beta: []f64,
    b_beta: f64,
    /// Readout C [d_out, r_v] row-major.
    c_mat: []f64,
    /// Direct feedthrough D [d_out, d_phi] row-major.
    d_mat: []f64,
    channel_active: []bool,
    readout_report: RidgeSolveReport,

    pub fn deinit(self: *CompactGdnShadow) void {
        self.scaler.deinit();
        self.allocator.free(self.p_k);
        self.allocator.free(self.p_v);
        self.allocator.free(self.p_q);
        self.allocator.free(self.w_alpha);
        self.allocator.free(self.w_beta);
        self.allocator.free(self.c_mat);
        self.allocator.free(self.d_mat);
        self.allocator.free(self.channel_active);
    }

    fn normalizeVec(v: []f64) void {
        var sq: f64 = 0.0;
        for (v) |x| sq += x * x;
        const norm = @sqrt(sq);
        if (norm > 1e-6) {
            const inv = 1.0 / norm;
            for (v) |*x| x.* *= inv;
        }
    }

    fn matVecRow(mat: []const f64, x: []const f64, out: []f64, rows: usize, cols: usize) void {
        for (0..rows) |r| {
            const row = mat[r * cols ..][0..cols];
            var acc: f64 = 0.0;
            for (0..cols) |c| acc += row[c] * x[c];
            out[r] = acc;
        }
    }

    fn computeGates(
        w_alpha: []const f64,
        b_alpha: f64,
        w_beta: []const f64,
        b_beta: f64,
        gate_in: []const f64,
        cfg: CompactGdnConfig,
    ) struct { alpha: f64, beta: f64 } {
        var la = b_alpha;
        var lb = b_beta;
        for (gate_in, 0..) |g, i| {
            la += w_alpha[i] * g;
            lb += w_beta[i] * g;
        }
        return .{
            .alpha = clampF64(sigmoidF64(la), cfg.alpha_min, cfg.alpha_max),
            .beta = clampF64(sigmoidF64(lb), cfg.beta_min, cfg.beta_max),
        };
    }

    /// Executes the exact causal delta-rule recurrence across multi-document sequences,
    /// resetting `S_tilde = 0` cleanly at every document boundary.
    /// Returns rollout outputs `o_roll [n, r_v]` where `o_tilde_t = S_tilde_t * q_tilde_t`.
    fn rolloutDeltaRule(
        allocator: std.mem.Allocator,
        p_k: []const f64,
        p_v: []const f64,
        p_q: []const f64,
        w_alpha: []const f64,
        b_alpha: f64,
        w_beta: []const f64,
        b_beta: f64,
        phi_s: []const f64,
        gate_src: []const f64,
        doc_offsets: []const usize,
        n: usize,
        d_phi: usize,
        r_k: usize,
        r_v: usize,
        d_gate_in: usize,
        cfg: CompactGdnConfig,
    ) !struct { o_roll: []f64, max_state_norm: f64 } {
        const o_roll = try allocator.alloc(f64, n * r_v);
        errdefer allocator.free(o_roll);
        const s_mat = try allocator.alloc(f64, r_v * r_k);
        defer allocator.free(s_mat);
        const k_vec = try allocator.alloc(f64, r_k);
        defer allocator.free(k_vec);
        const q_vec = try allocator.alloc(f64, r_k);
        defer allocator.free(q_vec);
        const v_vec = try allocator.alloc(f64, r_v);
        defer allocator.free(v_vec);
        const pred_v = try allocator.alloc(f64, r_v);
        defer allocator.free(pred_v);

        var max_state_norm: f64 = 0.0;

        for (0..doc_offsets.len - 1) |d_idx| {
            const start = doc_offsets[d_idx];
            const end = doc_offsets[d_idx + 1];
            // Clean zero state reset at every document boundary!
            @memset(s_mat, 0.0);

            for (start..end) |t| {
                const phi_t = phi_s[t * d_phi ..][0..d_phi];
                const g_in = gate_src[t * d_gate_in ..][0..d_gate_in];
                const gates = computeGates(w_alpha, b_alpha, w_beta, b_beta, g_in, cfg);

                matVecRow(p_k, phi_t, k_vec, r_k, d_phi);
                normalizeVec(k_vec);
                matVecRow(p_q, phi_t, q_vec, r_k, d_phi);
                normalizeVec(q_vec);
                matVecRow(p_v, phi_t, v_vec, r_v, d_phi);
                // Normalize v_tilde to bounded RMS scale while preserving linear feature amplitude
                var v_sq: f64 = 0.0;
                for (v_vec) |vv| v_sq += vv * vv;
                const v_rms = @sqrt(v_sq / @as(f64, @floatFromInt(r_v)));
                const v_scale = if (v_rms > 3.0) (3.0 / v_rms) else 1.0;
                for (v_vec) |*vv| vv.* *= v_scale;

                // 1) pred_v = alpha_tilde * S_{t-1} * k_tilde
                for (0..r_v) |rv| {
                    const s_row = s_mat[rv * r_k ..][0..r_k];
                    var acc: f64 = 0.0;
                    for (0..r_k) |rk| acc += s_row[rk] * k_vec[rk];
                    pred_v[rv] = gates.alpha * acc;
                }

                // 2) S_t = alpha_tilde * S_{t-1} + beta_tilde * (v_tilde - pred_v) * k_tilde^T
                var s_frob_sq: f64 = 0.0;
                for (0..r_v) |rv| {
                    const delta_v = gates.beta * (v_vec[rv] - pred_v[rv]);
                    const s_row = s_mat[rv * r_k ..][0..r_k];
                    for (0..r_k) |rk| {
                        const updated = gates.alpha * s_row[rk] + delta_v * k_vec[rk];
                        s_row[rk] = updated;
                        s_frob_sq += updated * updated;
                    }
                }
                const s_norm = @sqrt(s_frob_sq);
                if (!std.math.isFinite(s_norm) or s_norm > max_state_norm) max_state_norm = s_norm;

                // 3) o_tilde_t = S_t * q_tilde_t
                const o_dst = o_roll[t * r_v ..][0..r_v];
                matVecRow(s_mat, q_vec, o_dst, r_v, r_k);
            }
        }
        return .{ .o_roll = o_roll, .max_state_norm = max_state_norm };
    }

    /// Analytically computes top supervised value projection `P_v [r_v, d_phi]` from fit-split
    /// cross-covariance `X_fit^T Y_fit` via thin SVD (strictly gradient-free!).
    fn fitAnalyticalValueProj(
        allocator: std.mem.Allocator,
        phi_tr: []const f64, // [n_tr, d_phi]
        y_tr: []const f64, // [n_tr, d_out]
        n_tr: usize,
        d_phi: usize,
        d_out: usize,
        r_v: usize,
        seed: u64,
    ) ![]f64 {
        const c_mat = try allocator.alloc(f64, d_phi * d_out);
        defer allocator.free(c_mat);
        cblas_dgemm(.RowMajor, .Trans, .NoTrans, @intCast(d_phi), @intCast(d_out), @intCast(n_tr), 1.0, phi_tr.ptr, @intCast(d_phi), y_tr.ptr, @intCast(d_out), 0.0, c_mat.ptr, @intCast(d_out));

        // ColMajor copy of C [d_phi, d_out] for SVD: C = U S V^T
        const c_col = try allocator.alloc(f64, d_phi * d_out);
        defer allocator.free(c_col);
        for (0..d_phi) |i| {
            for (0..d_out) |j| c_col[j * d_phi + i] = c_mat[i * d_out + j];
        }

        const k_min = @min(d_phi, d_out);
        const s_vals = try allocator.alloc(f64, k_min);
        defer allocator.free(s_vals);
        const u_col = try allocator.alloc(f64, d_phi * k_min);
        defer allocator.free(u_col);

        const m_i: c_int = @intCast(d_phi);
        const n_i: c_int = @intCast(d_out);
        const jobu: u8 = 'S';
        const jobvt: u8 = 'N';
        var vt_dummy: [1]f64 = .{0.0};
        const one_i: c_int = 1;
        var lwork_q: c_int = -1;
        var opt_work: f64 = 0.0;
        var info: c_int = 0;

        dgesvd_(&jobu, &jobvt, &m_i, &n_i, c_col.ptr, &m_i, s_vals.ptr, u_col.ptr, &m_i, &vt_dummy, &one_i, @ptrCast(&opt_work), &lwork_q, &info);
        if (info != 0) return error.SvdFailed;
        const lwork: usize = @max(5 * k_min, @as(usize, @intFromFloat(@ceil(opt_work))));
        const lwork_i: c_int = @intCast(lwork);
        const work = try allocator.alloc(f64, lwork);
        defer allocator.free(work);
        dgesvd_(&jobu, &jobvt, &m_i, &n_i, c_col.ptr, &m_i, s_vals.ptr, u_col.ptr, &m_i, &vt_dummy, &one_i, work.ptr, &lwork_i, &info);
        if (info != 0) return error.SvdFailed;

        // Fill first min(r_v, k_min) rows from supervised left singular vectors; pad any remainder orthogonally.
        const p_v = try initRandomOrthonormalMatrix(allocator, r_v, d_phi, seed);
        const copy_rows = @min(r_v, k_min);
        for (0..copy_rows) |r| {
            const u_r = u_col[r * d_phi ..][0..d_phi];
            @memcpy(p_v[r * d_phi ..][0..d_phi], u_r);
        }
        return p_v;
    }

    pub fn fit(
        allocator: std.mem.Allocator,
        train: SequenceDataset,
        val: SequenceDataset,
        lambda_grid: []const f64,
        cfg: CompactGdnConfig,
    ) !CompactGdnShadow {
        try train.validate();
        try val.validate();
        if (train.d_phi != val.d_phi or train.d_out != val.d_out) return error.InvalidDimensions;
        if (cfg.r_k == 0 or cfg.r_v == 0) return error.InvalidDimensions;
        if (!(cfg.alpha_min > 0.0 and cfg.alpha_min < cfg.alpha_max and cfg.alpha_max < 1.0)) return error.InvalidConfig;
        if (!(cfg.beta_min > 0.0 and cfg.beta_min <= cfg.beta_max and cfg.beta_max <= 1.0)) return error.InvalidConfig;

        const d_phi = train.d_phi;
        const d_out = train.d_out;
        const r_k = cfg.r_k;
        const r_v = cfg.r_v;
        const p_ro = r_v + d_phi;

        var scaler = try FeatureScaler.fit(allocator, train.phi, train.n_tokens, d_phi);
        errdefer scaler.deinit();

        const phi_tr = try scaler.transformAlloc(allocator, train.phi, train.n_tokens);
        defer allocator.free(phi_tr);
        const phi_va = try scaler.transformAlloc(allocator, val.phi, val.n_tokens);
        defer allocator.free(phi_va);

        const uses_retained = (train.retained_gates != null and val.retained_gates != null and train.d_gate == val.d_gate and train.d_gate > 0);
        const d_gate_in = if (uses_retained) train.d_gate else d_phi;
        const gate_tr = if (uses_retained) train.retained_gates.? else phi_tr;
        const gate_va = if (uses_retained) val.retained_gates.? else phi_va;

        const p_k = try initRandomOrthonormalMatrix(allocator, r_k, d_phi, cfg.seed ^ 0x1111_AAAA);
        errdefer allocator.free(p_k);
        // Align P_q with P_k so content-addressable retrieval k_s^T q_t activates on matching causal features.
        const p_q = try allocator.dupe(f64, p_k);
        errdefer allocator.free(p_q);
        const p_v = switch (cfg.projection_mode) {
            .fixed_orthogonal => try initRandomOrthonormalMatrix(allocator, r_v, d_phi, cfg.seed ^ 0x3333_CCCC),
            .analytical_fit => try fitAnalyticalValueProj(allocator, phi_tr, train.y_target, train.n_tokens, d_phi, d_out, r_v, cfg.seed ^ 0x3333_CCCC),
        };
        errdefer allocator.free(p_v);

        const w_alpha = try allocator.alloc(f64, d_gate_in);
        errdefer allocator.free(w_alpha);
        const w_beta = try allocator.alloc(f64, d_gate_in);
        errdefer allocator.free(w_beta);
        @memset(w_alpha, 0.0);
        @memset(w_beta, 0.0);

        const b_alpha = @log(clampF64(cfg.base_alpha, 0.05, 0.99) / (1.0 - clampF64(cfg.base_alpha, 0.05, 0.99)));
        const b_beta = @log(clampF64(cfg.base_beta, 0.05, 0.95) / (1.0 - clampF64(cfg.base_beta, 0.05, 0.95)));

        if (uses_retained) {
            w_alpha[0] = 0.8;
            w_beta[if (d_gate_in > 1) 1 else 0] = 0.8;
        } else {
            var rng = SplitMix64.init(cfg.seed ^ 0x4444_DDDD);
            const s = 0.2 / @sqrt(@as(f64, @floatFromInt(d_gate_in)));
            for (w_alpha) |*v| v.* = rng.nextNormal() * s;
            for (w_beta) |*v| v.* = rng.nextNormal() * s;
        }

        // Roll out delta-rule shadow state strictly from CANDIDATE causal inputs (zero teacher state!)
        const roll_tr = try rolloutDeltaRule(allocator, p_k, p_v, p_q, w_alpha, b_alpha, w_beta, b_beta, phi_tr, gate_tr, train.doc_offsets, train.n_tokens, d_phi, r_k, r_v, d_gate_in, cfg);
        defer allocator.free(roll_tr.o_roll);
        const roll_va = try rolloutDeltaRule(allocator, p_k, p_v, p_q, w_alpha, b_alpha, w_beta, b_beta, phi_va, gate_va, val.doc_offsets, val.n_tokens, d_phi, r_k, r_v, d_gate_in, cfg);
        defer allocator.free(roll_va.o_roll);

        const w_tr = try computeLogHorizonWeights(allocator, train.doc_offsets, train.n_tokens);
        defer allocator.free(w_tr);
        const w_va = try computeLogHorizonWeights(allocator, val.doc_offsets, val.n_tokens);
        defer allocator.free(w_va);

        const qr_tr = try LinearStateSurrogate.buildReadoutDesign(allocator, roll_tr.o_roll, phi_tr, train.n_tokens, r_v, d_phi);
        defer allocator.free(qr_tr);
        const qr_va = try LinearStateSurrogate.buildReadoutDesign(allocator, roll_va.o_roll, phi_va, val.n_tokens, r_v, d_phi);
        defer allocator.free(qr_va);

        const m_cd = try allocator.alloc(f64, p_ro * d_out);
        defer allocator.free(m_cd);
        const ch_active = try allocator.alloc(bool, d_out);
        errdefer allocator.free(ch_active);

        const ro_rep = try fitPriorCenteredRidgeValidated(
            allocator,
            qr_tr,
            train.y_target,
            w_tr,
            qr_va,
            val.y_target,
            w_va,
            null,
            train.n_tokens,
            val.n_tokens,
            p_ro,
            d_out,
            lambda_grid,
            true,
            cfg.readout_improvement_tol,
            m_cd,
            ch_active,
        );

        const c_mat = try allocator.alloc(f64, d_out * r_v);
        errdefer allocator.free(c_mat);
        const d_mat = try allocator.alloc(f64, d_out * d_phi);
        errdefer allocator.free(d_mat);
        LinearStateSurrogate.unpackReadout(m_cd, c_mat, d_mat, r_v, d_phi, d_out);

        return .{
            .allocator = allocator,
            .d_phi = d_phi,
            .d_out = d_out,
            .r_k = r_k,
            .r_v = r_v,
            .d_gate_in = d_gate_in,
            .uses_retained_gates = uses_retained,
            .cfg = cfg,
            .scaler = scaler,
            .p_k = p_k,
            .p_v = p_v,
            .p_q = p_q,
            .w_alpha = w_alpha,
            .b_alpha = b_alpha,
            .w_beta = w_beta,
            .b_beta = b_beta,
            .c_mat = c_mat,
            .d_mat = d_mat,
            .channel_active = ch_active,
            .readout_report = ro_rep,
        };
    }

    pub fn rolloutAlloc(
        self: CompactGdnShadow,
        allocator: std.mem.Allocator,
        ds: SequenceDataset,
    ) !struct { preds: []f64, max_state_norm: f64 } {
        try ds.validate();
        if (ds.d_phi != self.d_phi or ds.d_out != self.d_out) return error.InvalidDimensions;
        const phi_s = try self.scaler.transformAlloc(allocator, ds.phi, ds.n_tokens);
        defer allocator.free(phi_s);

        const gate_src = if (self.uses_retained_gates)
            (ds.retained_gates orelse return error.InvalidDimensions)
        else
            phi_s;
        if (self.uses_retained_gates and ds.d_gate != self.d_gate_in) return error.InvalidDimensions;

        const roll = try rolloutDeltaRule(
            allocator,
            self.p_k,
            self.p_v,
            self.p_q,
            self.w_alpha,
            self.b_alpha,
            self.w_beta,
            self.b_beta,
            phi_s,
            gate_src,
            ds.doc_offsets,
            ds.n_tokens,
            self.d_phi,
            self.r_k,
            self.r_v,
            self.d_gate_in,
            self.cfg,
        );
        defer allocator.free(roll.o_roll);

        const preds = try LinearStateSurrogate.predictReadoutFromStates(allocator, self.c_mat, self.d_mat, roll.o_roll, phi_s, ds.n_tokens, self.r_v, self.d_phi, self.d_out);
        return .{ .preds = preds, .max_state_norm = roll.max_state_norm };
    }

    pub fn evaluate(
        self: CompactGdnShadow,
        allocator: std.mem.Allocator,
        ds: SequenceDataset,
    ) !TrajectoryMetrics {
        const roll = try self.rolloutAlloc(allocator, ds);
        defer allocator.free(roll.preds);
        return evaluateTrajectoryMetrics(allocator, roll.preds, ds.y_target, ds.doc_offsets, ds.n_tokens, self.d_out, roll.max_state_norm);
    }
};

// ============================================================================
// 10. Honest Cost-Benefit & Break-Even Resource Accounting (§7.2 & §7.4)
// ============================================================================

/// Reference resource footprint of 1 deleted Qwen3.8-27B GDN layer:
///   - Weights: 383.67 MiB (INT8/packed checkpoint layer footprint)
///   - Recurrent State: H_k=16, H_v=48, d_k=128, d_v=128 => H_v * d_v * d_k * 4 = 3,145,728 B = 3.0 MiB FP32
pub const Qwen38Gdn27BReference = struct {
    pub const d_model: usize = 5120;
    pub const h_k: usize = 16;
    pub const h_v: usize = 48;
    pub const d_k: usize = 128;
    pub const d_v: usize = 128;
    pub const weight_mib: f64 = 383.67;
    pub const weight_bytes: u64 = @intFromFloat(@round(weight_mib * 1024.0 * 1024.0));
    pub const state_elems: u64 = @as(u64, h_v) * @as(u64, d_v) * @as(u64, d_k); // 786,432
    pub const state_bytes_fp32: u64 = state_elems * 4; // 3,145,728 = exact 3.0 MiB
    pub const state_mib_fp32: f64 = @as(f64, @floatFromInt(state_bytes_fp32)) / (1024.0 * 1024.0);
    /// Decode memory-bandwidth traffic per token: read weights + read/write FP32 recurrent state.
    pub const decode_bandwidth_bytes: u64 = weight_bytes + 2 * state_bytes_fp32;
};

pub const SurrogateKind = enum {
    static_pointwise,
    linear_state,
    decay_bank,
    compact_gdn_shadow,
};

pub const BreakEvenDecision = enum {
    keep_candidate,
    drop_exceeds_cost_budget,
};

pub const SurrogateCostReport = struct {
    kind: SurrogateKind,
    d_phi: usize,
    d_out: usize,
    rank_k: usize,
    rank_v: usize,
    include_direct_d: bool,
    /// Exact parameter count of the surrogate.
    param_count: u64,
    /// Exact parameter storage in FP32 bytes.
    param_bytes_fp32: u64,
    /// Exact parameter storage in per-row INT8 bytes (+ FP32 row scales).
    param_bytes_int8: u64,
    /// Exact recurrent state size in FP32 bytes.
    state_bytes_fp32: u64,
    /// Exact per-token decode FLOPs (1 MAC = 2 FLOPs).
    decode_flops_per_token: u64,
    /// Estimated per-token decode memory-bandwidth bytes (INT8 weights + 2x state R/W + activations).
    decode_bw_bytes_int8: u64,
    /// Estimated per-token decode memory-bandwidth bytes (FP32 weights + 2x state R/W + activations).
    decode_bw_bytes_fp32: u64,
    /// Ratios relative to 1 deleted Qwen3.8-27B GDN layer (383.67 MiB weights, 3.0 MiB FP32 state).
    weight_ratio_int8: f64,
    weight_ratio_fp32: f64,
    state_ratio_fp32: f64,
    bw_ratio_int8: f64,
    bw_ratio_fp32: f64,
    /// Worst-case (max) INT8 resource ratio across weights, state, and decode bandwidth.
    max_int8_cost_ratio: f64,
    /// Break-even threshold applied.
    max_allowed_cost_ratio: f64,
    /// True if max_int8_cost_ratio > max_allowed_cost_ratio.
    exceeds_breakeven: bool,
    decision: BreakEvenDecision,
};

/// Computes exact FLOPs, parameter bytes (INT8 & FP32), recurrent state bytes,
/// decode memory-bandwidth cost, and honest break-even decision vs 1 deleted Qwen3.8-27B GDN layer.
pub fn computeSurrogateCostReport(
    kind: SurrogateKind,
    d_phi: usize,
    d_out: usize,
    rank_k: usize,
    rank_v: usize,
    include_direct_d: bool,
    max_allowed_cost_ratio: f64,
) SurrogateCostReport {
    const dp: u64 = @intCast(d_phi);
    const do: u64 = @intCast(d_out);
    const rk: u64 = @intCast(rank_k);
    const rv: u64 = @intCast(rank_v);
    const direct_params: u64 = if (include_direct_d) do * dp else 0;
    const direct_rows: u64 = if (include_direct_d) do else 0;
    const direct_flops: u64 = if (include_direct_d) 2 * do * dp else 0;

    var param_count: u64 = 0;
    var scale_rows: u64 = 0;
    var state_elems: u64 = 0;
    var flops: u64 = 0;

    switch (kind) {
        .static_pointwise => {
            param_count = direct_params;
            scale_rows = direct_rows;
            state_elems = 0;
            flops = direct_flops;
        },
        .linear_state => {
            // A [rv, rv] + B [rv, dp] + C [do, rv] (+ optional D [do, dp])
            param_count = rv * rv + rv * dp + do * rv + direct_params;
            scale_rows = rv + rv + do + direct_rows;
            state_elems = rv;
            flops = 2 * (rv * rv + rv * dp + do * rv) + direct_flops;
        },
        .decay_bank => {
            // W_g [rv, dp] + b_g [rv] + B [rv, dp] + C [do, rv] (+ optional D [do, dp])
            param_count = rv * dp + rv + rv * dp + do * rv + direct_params;
            scale_rows = rv + rv + do + direct_rows;
            state_elems = rv;
            flops = 2 * (rv * dp + rv * dp + do * rv) + 5 * rv + direct_flops;
        },
        .compact_gdn_shadow => {
            // P_k [rk, dp] + P_v [rv, dp] + P_q [rk, dp] + gate_w [2*(dp+1)] + C [do, rv] (+ optional D [do, dp])
            param_count = rk * dp + rv * dp + rk * dp + 2 * (dp + 1) + do * rv + direct_params;
            scale_rows = rk + rv + rk + 2 + do + direct_rows;
            state_elems = rv * rk;
            // Projections + 2 scalar gates + delta-rule (S*k: 2*rv*rk, scale+rank1: 4*rv*rk, S*q: 2*rv*rk) + readout
            flops = 2 * ((2 * rk + rv) * dp + 2 * dp + do * rv) + 8 * rv * rk + 4 * (rk + rv) + direct_flops;
        },
    }

    const param_bytes_fp32 = param_count * 4;
    const param_bytes_int8 = param_count + scale_rows * 4;
    const state_bytes_fp32 = state_elems * 4;
    const act_io_bytes = (dp + do) * 4;
    const bw_int8 = param_bytes_int8 + 2 * state_bytes_fp32 + act_io_bytes;
    const bw_fp32 = param_bytes_fp32 + 2 * state_bytes_fp32 + act_io_bytes;

    const ref_w = @as(f64, @floatFromInt(Qwen38Gdn27BReference.weight_bytes));
    const ref_s = @as(f64, @floatFromInt(Qwen38Gdn27BReference.state_bytes_fp32));
    const ref_bw = @as(f64, @floatFromInt(Qwen38Gdn27BReference.decode_bandwidth_bytes));

    const w_ratio_i8 = @as(f64, @floatFromInt(param_bytes_int8)) / ref_w;
    const w_ratio_f32 = @as(f64, @floatFromInt(param_bytes_fp32)) / ref_w;
    const s_ratio_f32 = @as(f64, @floatFromInt(state_bytes_fp32)) / ref_s;
    const bw_ratio_i8 = @as(f64, @floatFromInt(bw_int8)) / ref_bw;
    const bw_ratio_f32 = @as(f64, @floatFromInt(bw_fp32)) / ref_bw;

    const max_i8_ratio = @max(w_ratio_i8, @max(s_ratio_f32, bw_ratio_i8));
    const exceeds = max_i8_ratio > max_allowed_cost_ratio;

    return .{
        .kind = kind,
        .d_phi = d_phi,
        .d_out = d_out,
        .rank_k = rank_k,
        .rank_v = rank_v,
        .include_direct_d = include_direct_d,
        .param_count = param_count,
        .param_bytes_fp32 = param_bytes_fp32,
        .param_bytes_int8 = param_bytes_int8,
        .state_bytes_fp32 = state_bytes_fp32,
        .decode_flops_per_token = flops,
        .decode_bw_bytes_int8 = bw_int8,
        .decode_bw_bytes_fp32 = bw_fp32,
        .weight_ratio_int8 = w_ratio_i8,
        .weight_ratio_fp32 = w_ratio_f32,
        .state_ratio_fp32 = s_ratio_f32,
        .bw_ratio_int8 = bw_ratio_i8,
        .bw_ratio_fp32 = bw_ratio_f32,
        .max_int8_cost_ratio = max_i8_ratio,
        .max_allowed_cost_ratio = max_allowed_cost_ratio,
        .exceeds_breakeven = exceeds,
        .decision = if (exceeds) .drop_exceeds_cost_budget else .keep_candidate,
    };
}

pub const STANDARD_SURROGATE_RANKS = [_]usize{ 16, 32, 64, 128 };

/// Evaluates the standard rank sweep `{16, 32, 64, 128}` against 1 deleted Qwen3.8-27B GDN layer.
pub fn evaluateStandardRankSweep(
    kind: SurrogateKind,
    d_phi: usize,
    d_out: usize,
    include_direct_d: bool,
    max_allowed_cost_ratio: f64,
) [STANDARD_SURROGATE_RANKS.len]SurrogateCostReport {
    var reports: [STANDARD_SURROGATE_RANKS.len]SurrogateCostReport = undefined;
    for (STANDARD_SURROGATE_RANKS, 0..) |r, idx| {
        reports[idx] = computeSurrogateCostReport(kind, d_phi, d_out, r, r, include_direct_d, max_allowed_cost_ratio);
    }
    return reports;
}
