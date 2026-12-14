const std = @import("std");
const photon = @import("../photon/mod.zig");

pub const MAX_HEAD_DIM: usize = 256;

pub const Error = std.mem.Allocator.Error || error{
    InvalidHeadDim,
    InvalidChunkSize,
    InvalidRange,
    EmptyHistory,
    CoverageMismatch,
};

/// Numerically stable online log-sum-exp accumulator for one attention head:
/// Represents partition sum `Z = exp(m) * s` and numerator `N = exp(m) * n`.
pub const ChunkLseAccum = struct {
    m: f64 = -std.math.inf(f64),
    s: f64 = 0.0,
    n: [MAX_HEAD_DIM]f64 = @splat(0.0),

    pub fn empty() ChunkLseAccum {
        return .{};
    }

    /// Associative, numerically stable merge of two disjoint chunk accumulators under ONE softmax.
    pub fn merge(a: ChunkLseAccum, b: ChunkLseAccum, head_dim: usize) ChunkLseAccum {
        if (a.s == 0.0) return b;
        if (b.s == 0.0) return a;
        const m_new = @max(a.m, b.m);
        const ea = @exp(a.m - m_new);
        const eb = @exp(b.m - m_new);
        var out = ChunkLseAccum{
            .m = m_new,
            .s = ea * a.s + eb * b.s,
        };
        for (0..head_dim) |d| {
            out.n[d] = ea * a.n[d] + eb * b.n[d];
        }
        return out;
    }

    pub fn finalize(self: *const ChunkLseAccum, head_dim: usize, out: []f64) void {
        std.debug.assert(out.len == head_dim);
        if (self.s == 0.0) {
            @memset(out, 0.0);
            return;
        }
        const inv_s = 1.0 / self.s;
        for (0..head_dim) |d| out[d] = self.n[d] * inv_s;
    }
};

/// Evaluates exact token-level attention contribution `(m_c, s_c, n_c)` over contiguous positions
/// `[start_pos, end_pos)` for one query `q` against post-RoPE keys `k_seq` and values `v_seq`
/// (`[kv_len, head_dim]`).
pub fn evalExactSpanLse(
    q: []const f32,
    k_seq: []const f32,
    v_seq: []const f32,
    head_dim: usize,
    start_pos: usize,
    end_pos: usize,
) ChunkLseAccum {
    std.debug.assert(head_dim <= MAX_HEAD_DIM and start_pos <= end_pos);
    if (start_pos == end_pos) return ChunkLseAccum.empty();

    const inv_sqrt_d: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    var acc = ChunkLseAccum.empty();
    for (start_pos..end_pos) |t| {
        const k_t = k_seq[t * head_dim ..][0..head_dim];
        const v_t = v_seq[t * head_dim ..][0..head_dim];
        var dot: f64 = 0.0;
        for (0..head_dim) |d| dot += @as(f64, q[d]) * @as(f64, k_t[d]);
        const score = dot * inv_sqrt_d;
        if (acc.s == 0.0) {
            acc.m = score;
            acc.s = 1.0;
            for (0..head_dim) |d| acc.n[d] = @floatCast(v_t[d]);
        } else if (score > acc.m) {
            const corr = @exp(acc.m - score);
            acc.s = acc.s * corr + 1.0;
            for (0..head_dim) |d| acc.n[d] = acc.n[d] * corr + @as(f64, v_t[d]);
            acc.m = score;
        } else {
            const w = @exp(score - acc.m);
            acc.s += w;
            for (0..head_dim) |d| acc.n[d] += w * @as(f64, v_t[d]);
        }
    }
    return acc;
}

/// Exact single-head causal attention reference over `[0 .. q_pos]` (FP64 accumulation).
pub fn evalNativeAttentionHead(
    q: []const f32,
    k_seq: []const f32,
    v_seq: []const f32,
    head_dim: usize,
    q_pos: usize,
    out: []f64,
) void {
    const acc = evalExactSpanLse(q, k_seq, v_seq, head_dim, 0, q_pos + 1);
    acc.finalize(head_dim, out);
}

/// Compact hierarchical chunk summary for one KV head over contiguous span `[start_pos, end_pos)`:
/// Stores uniform means `(mu_k, mu_v)`, Euclidean key radius `r_c = max_{i in c} ||k_i - mu_k||_2`,
/// and low-rank centred factors `(factor_k, factor_v)` of shape `[eff_rank, head_dim]` satisfying
///   `Sigma_k  ≈ factor_k^T * factor_k`
///   `Sigma_vk ≈ factor_v^T * factor_k`
/// For a chunk of size `|c| <= max_rank + 1` (e.g. `|c| = 4, max_rank = 3`), the Helmert
/// orthogonal basis makes `factor_k^T * factor_k` and `factor_v^T * factor_k` **EXACT** with zero
/// error while storing only `3` vectors instead of a `head_dim x head_dim` dense matrix!
pub const AttnChunkSummary = struct {
    allocator: std.mem.Allocator,
    start_pos: usize,
    end_pos: usize,
    count: usize,
    head_dim: usize,
    eff_rank: usize,
    max_rank: usize,
    radius: f64,
    mu_k: []f64, // [head_dim]
    mu_v: []f64, // [head_dim]
    factor_k: []f64, // [eff_rank * head_dim]
    factor_v: []f64, // [eff_rank * head_dim]

    pub fn deinit(self: *AttnChunkSummary) void {
        self.allocator.free(self.mu_k);
        self.allocator.free(self.mu_v);
        if (self.factor_k.len > 0) self.allocator.free(self.factor_k);
        if (self.factor_v.len > 0) self.allocator.free(self.factor_v);
    }

    pub fn floatCount(self: *const AttnChunkSummary) usize {
        // count/radius metadata + mu_k + mu_v + factor_k + factor_v
        return 1 + 2 * self.head_dim + 2 * self.eff_rank * self.head_dim;
    }

    /// Builds an exact (when `count - 1 <= max_rank`) or rank-`max_rank` truncated chunk summary
    /// from post-RoPE keys `k_seq` and values `v_seq` on `[start_pos, end_pos)`.
    pub fn buildFromSpan(
        allocator: std.mem.Allocator,
        k_seq: []const f32,
        v_seq: []const f32,
        head_dim: usize,
        start_pos: usize,
        end_pos: usize,
        max_rank: usize,
    ) Error!AttnChunkSummary {
        if (head_dim == 0 or head_dim > MAX_HEAD_DIM) return error.InvalidHeadDim;
        if (start_pos >= end_pos) return error.InvalidRange;
        const n = end_pos - start_pos;
        const inv_n = 1.0 / @as(f64, @floatFromInt(n));

        const mu_k = try allocator.alloc(f64, head_dim);
        errdefer allocator.free(mu_k);
        @memset(mu_k, 0.0);
        const mu_v = try allocator.alloc(f64, head_dim);
        errdefer allocator.free(mu_v);
        @memset(mu_v, 0.0);

        for (start_pos..end_pos) |t| {
            const k_t = k_seq[t * head_dim ..][0..head_dim];
            const v_t = v_seq[t * head_dim ..][0..head_dim];
            for (0..head_dim) |d| {
                mu_k[d] += @floatCast(k_t[d]);
                mu_v[d] += @floatCast(v_t[d]);
            }
        }
        for (0..head_dim) |d| {
            mu_k[d] *= inv_n;
            mu_v[d] *= inv_n;
        }

        // Exact Euclidean radius r_c = max_{i in c} ||k_i - mu_k||_2
        var radius: f64 = 0.0;
        for (start_pos..end_pos) |t| {
            const k_t = k_seq[t * head_dim ..][0..head_dim];
            var sq: f64 = 0.0;
            for (0..head_dim) |d| {
                const diff = @as(f64, k_t[d]) - mu_k[d];
                sq += diff * diff;
            }
            const dist = @sqrt(sq);
            if (dist > radius) radius = dist;
        }

        if (n <= 1 or max_rank == 0) {
            return .{
                .allocator = allocator,
                .start_pos = start_pos,
                .end_pos = end_pos,
                .count = n,
                .head_dim = head_dim,
                .eff_rank = 0,
                .max_rank = max_rank,
                .radius = radius,
                .mu_k = mu_k,
                .mu_v = mu_v,
                .factor_k = &.{},
                .factor_v = &.{},
            };
        }

        // Exact Helmert orthogonal transform on centered (k_i - mu_k)/sqrt(n) and (v_i - mu_v)/sqrt(n):
        // Produces exactly `m = n - 1` rows with `H_k^T H_k = Sigma_k` and `H_v^T H_k = Sigma_vk` identically!
        const m = n - 1;
        const raw_k = try allocator.alloc(f64, m * head_dim);
        defer allocator.free(raw_k);
        const raw_v = try allocator.alloc(f64, m * head_dim);
        defer allocator.free(raw_v);

        const inv_sqrt_n = 1.0 / @sqrt(@as(f64, @floatFromInt(n)));
        const prefix_k = try allocator.alloc(f64, head_dim);
        defer allocator.free(prefix_k);
        const prefix_v = try allocator.alloc(f64, head_dim);
        defer allocator.free(prefix_v);
        for (0..head_dim) |d| {
            prefix_k[d] = @as(f64, k_seq[start_pos * head_dim + d]) - mu_k[d];
            prefix_v[d] = @as(f64, v_seq[start_pos * head_dim + d]) - mu_v[d];
        }

        for (0..m) |r| {
            const rf: f64 = @floatFromInt(r + 1);
            const scale_h = inv_sqrt_n / @sqrt(rf * (rf + 1.0));
            const t_next = start_pos + r + 1;
            const k_next = k_seq[t_next * head_dim ..][0..head_dim];
            const v_next = v_seq[t_next * head_dim ..][0..head_dim];
            const dst_k = raw_k[r * head_dim ..][0..head_dim];
            const dst_v = raw_v[r * head_dim ..][0..head_dim];
            for (0..head_dim) |d| {
                const ck = @as(f64, k_next[d]) - mu_k[d];
                const cv = @as(f64, v_next[d]) - mu_v[d];
                dst_k[d] = (prefix_k[d] - rf * ck) * scale_h;
                dst_v[d] = (prefix_v[d] - rf * cv) * scale_h;
                prefix_k[d] += ck;
                prefix_v[d] += cv;
            }
        }

        if (m <= max_rank) {
            const fk = try allocator.dupe(f64, raw_k);
            errdefer allocator.free(fk);
            const fv = try allocator.dupe(f64, raw_v);
            return .{
                .allocator = allocator,
                .start_pos = start_pos,
                .end_pos = end_pos,
                .count = n,
                .head_dim = head_dim,
                .eff_rank = m,
                .max_rank = max_rank,
                .radius = radius,
                .mu_k = mu_k,
                .mu_v = mu_v,
                .factor_k = fk,
                .factor_v = fv,
            };
        }

        const compressed = try compressPairedFactors(allocator, raw_k, raw_v, m, head_dim, max_rank);
        return .{
            .allocator = allocator,
            .start_pos = start_pos,
            .end_pos = end_pos,
            .count = n,
            .head_dim = head_dim,
            .eff_rank = compressed.eff_rank,
            .max_rank = max_rank,
            .radius = radius,
            .mu_k = mu_k,
            .mu_v = mu_v,
            .factor_k = compressed.fk,
            .factor_v = compressed.fv,
        };
    }

    /// Exact weighted merge of two disjoint unequal-size child summaries `a` and `b`:
    ///   `mu = w_a mu_a + w_b mu_b`
    ///   `Sigma_k  = w_a Sigma_{k,a}  + w_b Sigma_{k,b}  + w_a w_b (mu_{k,a} - mu_{k,b})(mu_{k,a} - mu_{k,b})^T`
    ///   `Sigma_vk = w_a Sigma_{vk,a} + w_b Sigma_{vk,b} + w_a w_b (mu_{v,a} - mu_{v,b})(mu_{k,a} - mu_{k,b})^T`
    ///   `radius   = max(r_a + ||mu_{k,a} - mu_k||_2, r_b + ||mu_{k,b} - mu_k||_2)`
    /// If `max_rank >= a.eff_rank + b.eff_rank + 1`, the merged covariance is exact to machine precision!
    pub fn mergeChildren(
        allocator: std.mem.Allocator,
        a: *const AttnChunkSummary,
        b: *const AttnChunkSummary,
        max_rank: usize,
    ) Error!AttnChunkSummary {
        if (a.head_dim != b.head_dim) return error.InvalidHeadDim;
        const hd = a.head_dim;
        const n_tot = a.count + b.count;
        const w_a: f64 = @as(f64, @floatFromInt(a.count)) / @as(f64, @floatFromInt(n_tot));
        const w_b: f64 = @as(f64, @floatFromInt(b.count)) / @as(f64, @floatFromInt(n_tot));

        const mu_k = try allocator.alloc(f64, hd);
        errdefer allocator.free(mu_k);
        const mu_v = try allocator.alloc(f64, hd);
        errdefer allocator.free(mu_v);

        var shift_a_sq: f64 = 0.0;
        var shift_b_sq: f64 = 0.0;
        for (0..hd) |d| {
            mu_k[d] = w_a * a.mu_k[d] + w_b * b.mu_k[d];
            mu_v[d] = w_a * a.mu_v[d] + w_b * b.mu_v[d];
            const da = a.mu_k[d] - mu_k[d];
            const db = b.mu_k[d] - mu_k[d];
            shift_a_sq += da * da;
            shift_b_sq += db * db;
        }
        const radius = @max(a.radius + @sqrt(shift_a_sq), b.radius + @sqrt(shift_b_sq));

        if (max_rank == 0) {
            return .{
                .allocator = allocator,
                .start_pos = @min(a.start_pos, b.start_pos),
                .end_pos = @max(a.end_pos, b.end_pos),
                .count = n_tot,
                .head_dim = hd,
                .eff_rank = 0,
                .max_rank = 0,
                .radius = radius,
                .mu_k = mu_k,
                .mu_v = mu_v,
                .factor_k = &.{},
                .factor_v = &.{},
            };
        }

        const total_rows = a.eff_rank + b.eff_rank + 1;
        const raw_k = try allocator.alloc(f64, total_rows * hd);
        defer allocator.free(raw_k);
        const raw_v = try allocator.alloc(f64, total_rows * hd);
        defer allocator.free(raw_v);

        const sw_a = @sqrt(w_a);
        const sw_b = @sqrt(w_b);
        const sw_ab = @sqrt(w_a * w_b);

        var row_i: usize = 0;
        for (0..a.eff_rank) |r| {
            for (0..hd) |d| {
                raw_k[row_i * hd + d] = sw_a * a.factor_k[r * hd + d];
                raw_v[row_i * hd + d] = sw_a * a.factor_v[r * hd + d];
            }
            row_i += 1;
        }
        for (0..b.eff_rank) |r| {
            for (0..hd) |d| {
                raw_k[row_i * hd + d] = sw_b * b.factor_k[r * hd + d];
                raw_v[row_i * hd + d] = sw_b * b.factor_v[r * hd + d];
            }
            row_i += 1;
        }
        // Between-child covariance rank-1 term: sqrt(w_a * w_b) * (mu_a - mu_b)
        for (0..hd) |d| {
            raw_k[row_i * hd + d] = sw_ab * (a.mu_k[d] - b.mu_k[d]);
            raw_v[row_i * hd + d] = sw_ab * (a.mu_v[d] - b.mu_v[d]);
        }

        if (total_rows <= max_rank) {
            const fk = try allocator.dupe(f64, raw_k);
            errdefer allocator.free(fk);
            const fv = try allocator.dupe(f64, raw_v);
            return .{
                .allocator = allocator,
                .start_pos = @min(a.start_pos, b.start_pos),
                .end_pos = @max(a.end_pos, b.end_pos),
                .count = n_tot,
                .head_dim = hd,
                .eff_rank = total_rows,
                .max_rank = max_rank,
                .radius = radius,
                .mu_k = mu_k,
                .mu_v = mu_v,
                .factor_k = fk,
                .factor_v = fv,
            };
        }

        const compressed = try compressPairedFactors(allocator, raw_k, raw_v, total_rows, hd, max_rank);
        return .{
            .allocator = allocator,
            .start_pos = @min(a.start_pos, b.start_pos),
            .end_pos = @max(a.end_pos, b.end_pos),
            .count = n_tot,
            .head_dim = hd,
            .eff_rank = compressed.eff_rank,
            .max_rank = max_rank,
            .radius = radius,
            .mu_k = mu_k,
            .mu_v = mu_v,
            .factor_k = compressed.fk,
            .factor_v = compressed.fv,
        };
    }

    /// Valid Cauchy-Schwarz score interval for any key `k_i` in this chunk:
    ///   `lower <= q^T k_i / sqrt(d) <= upper`
    /// and valid partition bounds `|c| * exp(lower) <= Z_c(q) <= |c| * exp(upper)`.
    pub fn scoreBounds(self: *const AttnChunkSummary, q: []const f32) struct {
        mean_score: f64,
        lower_score: f64,
        upper_score: f64,
        log_z_lower: f64,
        log_z_upper: f64,
        var_term: f64,
    } {
        const hd = self.head_dim;
        const inv_sqrt_d = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
        var dot: f64 = 0.0;
        var q_sq: f64 = 0.0;
        for (0..hd) |d| {
            const qv: f64 = @floatCast(q[d]);
            dot += qv * self.mu_k[d];
            q_sq += qv * qv;
        }
        const mean_s = dot * inv_sqrt_d;
        const half_width = @sqrt(q_sq) * self.radius * inv_sqrt_d;
        const log_c = @log(@as(f64, @floatFromInt(self.count)));

        // Compute `q^T Sigma_k q / (2 d) = 0.5 * ||factor_k * q||_2^2 / d`
        var fk_q_sq: f64 = 0.0;
        for (0..self.eff_rank) |r| {
            const row = self.factor_k[r * hd ..][0..hd];
            var p: f64 = 0.0;
            for (0..hd) |d| p += row[d] * @as(f64, q[d]);
            fk_q_sq += p * p;
        }
        const var_t = 0.5 * fk_q_sq / @as(f64, @floatFromInt(hd));

        return .{
            .mean_score = mean_s,
            .lower_score = mean_s - half_width,
            .upper_score = mean_s + half_width,
            .log_z_lower = log_c + mean_s - half_width,
            .log_z_upper = log_c + mean_s + half_width,
            .var_term = var_t,
        };
    }

    /// Evaluates approximate chunk LSE contribution `(m_c, s_c, n_c)`:
    /// - `use_moments == false` (mean-only): `log Z = log|c| + q^T mu_k / sqrt(d)`, `v_bar = mu_v`
    /// - `use_moments == true` (2nd-order cumulant + 1st-order tilted value):
    ///     `log Z = log|c| + q^T mu_k / sqrt(d) + min(q^T Sigma_k q / (2 d), max_var_term)`
    ///     `v_bar = mu_v + (Sigma_vk * q) / sqrt(d)` (with optional tilt norm damping for stability)
    pub fn evalApproxLse(
        self: *const AttnChunkSummary,
        q: []const f32,
        use_moments: bool,
        max_var_term: f64,
    ) ChunkLseAccum {
        const hd = self.head_dim;
        const inv_sqrt_d = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
        var dot: f64 = 0.0;
        for (0..hd) |d| dot += @as(f64, q[d]) * self.mu_k[d];
        const mean_s = dot * inv_sqrt_d;
        const log_c = @log(@as(f64, @floatFromInt(self.count)));

        var acc = ChunkLseAccum{
            .m = log_c + mean_s,
            .s = 1.0,
        };
        for (0..hd) |d| acc.n[d] = self.mu_v[d];

        if (!use_moments or self.eff_rank == 0) return acc;

        var proj: [64]f64 = undefined;
        std.debug.assert(self.eff_rank <= 64);
        var fk_q_sq: f64 = 0.0;
        for (0..self.eff_rank) |r| {
            const row = self.factor_k[r * hd ..][0..hd];
            var p: f64 = 0.0;
            for (0..hd) |d| p += row[d] * @as(f64, q[d]);
            proj[r] = p;
            fk_q_sq += p * p;
        }
        const var_t_raw = 0.5 * fk_q_sq / @as(f64, @floatFromInt(hd));
        const var_t = @min(var_t_raw, max_var_term);
        acc.m += var_t;

        // First-order tilted value: `v_bar = mu_v + factor_v^T (factor_k q) / sqrt(d)`.
        // If `var_t_raw > max_var_term`, scale the linear tilt proportionally so extreme scores stay bounded.
        const tilt_scale = if (var_t_raw > max_var_term and var_t_raw > 0.0)
            @sqrt(max_var_term / var_t_raw) * inv_sqrt_d
        else
            inv_sqrt_d;
        for (0..self.eff_rank) |r| {
            const coeff = proj[r] * tilt_scale;
            const v_row = self.factor_v[r * hd ..][0..hd];
            for (0..hd) |d| acc.n[d] += coeff * v_row[d];
        }
        return acc;
    }

    /// Computes exact dense covariance matrices `Sigma_k` and `Sigma_vk` for verification tests.
    pub fn materializeDenseCov(self: *const AttnChunkSummary, sigma_k: []f64, sigma_vk: []f64) void {
        const hd = self.head_dim;
        std.debug.assert(sigma_k.len == hd * hd and sigma_vk.len == hd * hd);
        @memset(sigma_k, 0.0);
        @memset(sigma_vk, 0.0);
        for (0..self.eff_rank) |r| {
            const fk = self.factor_k[r * hd ..][0..hd];
            const fv = self.factor_v[r * hd ..][0..hd];
            for (0..hd) |i| {
                for (0..hd) |j| {
                    sigma_k[i * hd + j] += fk[i] * fk[j];
                    sigma_vk[i * hd + j] += fv[i] * fk[j];
                }
            }
        }
    }
};

/// Compresses paired factor rows `(raw_k, raw_v)` of shape `[m, hd]` down to `k_keep <= max_rank`
/// by exact Jacobi eigendecomposition of the small `m x m` Gram matrix `G = raw_k * raw_k^T`:
///   If `G = U Lambda U^T` (with top `k_keep` eigenvectors `U_k`), then `new_k = U_k^T raw_k`
///   and `new_v = U_k^T raw_v` preserve the top-`k_keep` key-variance directions of `Sigma_k` AND
///   the matching cross-covariance `Sigma_vk = raw_v^T U_k U_k^T raw_k`!
fn compressPairedFactors(
    allocator: std.mem.Allocator,
    raw_k: []const f64,
    raw_v: []const f64,
    m: usize,
    hd: usize,
    max_rank: usize,
) std.mem.Allocator.Error!struct { fk: []f64, fv: []f64, eff_rank: usize } {
    const k_keep = @min(m, max_rank);
    const gram = try allocator.alloc(f64, m * m);
    defer allocator.free(gram);
    for (0..m) |i| {
        for (i..m) |j| {
            var dot: f64 = 0.0;
            for (0..hd) |d| dot += raw_k[i * hd + d] * raw_k[j * hd + d];
            gram[i * m + j] = dot;
            gram[j * m + i] = dot;
        }
    }

    // Cyclic Jacobi eigendecomposition of symmetric `m x m` matrix `gram`
    const eigvecs = try allocator.alloc(f64, m * m);
    defer allocator.free(eigvecs);
    @memset(eigvecs, 0.0);
    for (0..m) |i| eigvecs[i * m + i] = 1.0;

    for (0..24) |_| {
        var max_off: f64 = 0.0;
        for (0..m) |p| {
            for (p + 1..m) |q| {
                const apq = gram[p * m + q];
                if (@abs(apq) > max_off) max_off = @abs(apq);
                if (@abs(apq) < 1e-14) continue;
                const app = gram[p * m + p];
                const aqq = gram[q * m + q];
                const tau = (aqq - app) / (2.0 * apq);
                const t = if (tau >= 0.0)
                    1.0 / (tau + @sqrt(1.0 + tau * tau))
                else
                    -1.0 / (-tau + @sqrt(1.0 + tau * tau));
                const c = 1.0 / @sqrt(1.0 + t * t);
                const s = t * c;

                for (0..m) |i| {
                    if (i != p and i != q) {
                        const aip = gram[i * m + p];
                        const aiq = gram[i * m + q];
                        const np = c * aip - s * aiq;
                        const nq = s * aip + c * aiq;
                        gram[i * m + p] = np;
                        gram[p * m + i] = np;
                        gram[i * m + q] = nq;
                        gram[q * m + i] = nq;
                    }
                    const vip = eigvecs[i * m + p];
                    const viq = eigvecs[i * m + q];
                    eigvecs[i * m + p] = c * vip - s * viq;
                    eigvecs[i * m + q] = s * vip + c * viq;
                }
                gram[p * m + p] = app - t * apq;
                gram[q * m + q] = aqq + t * apq;
                gram[p * m + q] = 0.0;
                gram[q * m + p] = 0.0;
            }
        }
        if (max_off < 1e-13) break;
    }

    // Sort eigenvalues descending
    const order = try allocator.alloc(usize, m);
    defer allocator.free(order);
    for (0..m) |i| order[i] = i;
    for (1..m) |i| {
        const key = order[i];
        var j = i;
        while (j > 0 and gram[order[j - 1] * m + order[j - 1]] < gram[key * m + key]) : (j -= 1) {
            order[j] = order[j - 1];
        }
        order[j] = key;
    }

    const fk = try allocator.alloc(f64, k_keep * hd);
    errdefer allocator.free(fk);
    const fv = try allocator.alloc(f64, k_keep * hd);
    @memset(fk, 0.0);
    @memset(fv, 0.0);

    for (0..k_keep) |r| {
        const col = order[r];
        for (0..m) |i| {
            const u_ic = eigvecs[i * m + col];
            for (0..hd) |d| {
                fk[r * hd + d] += u_ic * raw_k[i * hd + d];
                fv[r * hd + d] += u_ic * raw_v[i * hd + d];
            }
        }
    }

    return .{ .fk = fk, .fv = fv, .eff_rank = k_keep };
}

pub const HierAttnMode = enum {
    /// Evaluate every chunk at exact fine-grained leaves (proves exact one-softmax parity).
    exact_all,
    /// Local window + BOS exact; all distant chunks approximated via mean-only in shared softmax.
    mean_only,
    /// Local window + BOS exact; all distant chunks approximated via 2nd-order cumulant + tilted value in shared softmax.
    moment_approx,
    /// Local window + BOS exact + top-K distant chunks refined to exact leaves ("Particle · read exactly"),
    /// remaining distant chunks approximated via moment_approx, ALL merged in ONE shared softmax!
    selective_refine_moment,
    /// Local window + BOS exact + top-K distant chunks refined to exact leaves,
    /// remaining distant chunks approximated via mean_only, ALL merged in ONE shared softmax!
    selective_refine_mean,
    /// Baseline ablation: local window + BOS + top-K refined leaves ONLY (drops unrefined mass).
    sparse_only,
};

pub const HierAttnConfig = struct {
    mode: HierAttnMode = .selective_refine_moment,
    chunk_size: usize = 4,
    local_window: usize = 16,
    refine_top_k: usize = 4,
    max_cov_rank: usize = 3,
    always_exact_bos: bool = true,
    /// Clamp on 2nd-order variance term `q^T Sigma_k q / (2 d)` to prevent outlier explosion.
    max_var_term: f64 = 4.0,
    /// Optional uncertainty-triggered refinement threshold on `var_term`.
    refine_var_threshold: f64 = std.math.inf(f64),
};

pub const HierAttnStepStats = struct {
    exact_tokens_read: usize = 0,
    approx_chunks_read: usize = 0,
    dropped_tokens: usize = 0,
    covered_tokens: usize = 0,
};

/// Explicit memory accounting (in bytes) — never hides retained fine KV backing store!
pub const HierAttnMemoryBudget = struct {
    vanilla_kv_bytes: u64,
    retained_fine_kv_bytes: u64,
    summary_means_bytes: u64,
    summary_factors_bytes: u64,
    summary_meta_bytes: u64,
    total_hier_bytes: u64,

    pub fn compute(
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        chunk_size: usize,
        cov_rank: usize,
        retains_exact_kv: bool,
        kv_elem_bytes: usize,
        summary_elem_bytes: usize,
    ) HierAttnMemoryBudget {
        const vanilla: u64 = @as(u64, seq_len) * n_kv_heads * head_dim * 2 * kv_elem_bytes;
        const retained: u64 = if (retains_exact_kv) vanilla else 0;
        const n_chunks = seq_len / @max(chunk_size, 1);
        const means: u64 = @as(u64, n_chunks) * n_kv_heads * head_dim * 2 * summary_elem_bytes;
        const factors: u64 = @as(u64, n_chunks) * n_kv_heads * cov_rank * head_dim * 2 * summary_elem_bytes;
        const meta: u64 = @as(u64, n_chunks) * n_kv_heads * 8; // count + radius
        return .{
            .vanilla_kv_bytes = vanilla,
            .retained_fine_kv_bytes = retained,
            .summary_means_bytes = means,
            .summary_factors_bytes = factors,
            .summary_meta_bytes = meta,
            .total_hier_bytes = retained + means + factors + meta,
        };
    }
};

/// Evaluates hierarchical one-softmax attention for query `q` at causal position `q_pos`
/// over eligible history `[0 .. q_pos]`, guaranteeing:
///   1. Zero future leakage (`k_pos <= q_pos`).
///   2. Strictly disjoint cover of `[0 .. q_pos]` (no double counting; asserted when `!sparse_only`).
///   3. One shared numerically-stable log-sum-exp normalization across exact & approximate nodes.
pub fn evalHierAttentionHead(
    allocator: std.mem.Allocator,
    q: []const f32,
    k_seq: []const f32, // [kv_len, head_dim] (post-RoPE!)
    v_seq: []const f32, // [kv_len, head_dim]
    summaries: []const AttnChunkSummary, // disjoint complete chunks of size `cfg.chunk_size` covering `0 .. n_chunks * chunk_size`
    head_dim: usize,
    q_pos: usize,
    cfg: HierAttnConfig,
    out: []f64,
) Error!HierAttnStepStats {
    if (head_dim == 0 or head_dim > MAX_HEAD_DIM) return error.InvalidHeadDim;
    const total_elig = q_pos + 1;

    if (cfg.mode == .exact_all) {
        // Partition `[0 .. q_pos]` into exact chunks + trailing partial chunk and merge via `ChunkLseAccum.merge`!
        var acc = ChunkLseAccum.empty();
        var cursor: usize = 0;
        const c = @max(cfg.chunk_size, 1);
        while (cursor < total_elig) {
            const end = @min(cursor + c, total_elig);
            const part = evalExactSpanLse(q, k_seq, v_seq, head_dim, cursor, end);
            acc = ChunkLseAccum.merge(acc, part, head_dim);
            cursor = end;
        }
        acc.finalize(head_dim, out);
        return .{
            .exact_tokens_read = total_elig,
            .approx_chunks_read = 0,
            .dropped_tokens = 0,
            .covered_tokens = total_elig,
        };
    }

    const c_sz = @max(cfg.chunk_size, 1);
    const local_start_raw: usize = if (q_pos >= cfg.local_window) q_pos - cfg.local_window else 0;
    // Align historical region to complete chunks strictly before `local_start_raw`, so the
    // exact local span covers `[hist_chunks * c_sz .. q_pos]` with ZERO overlap!
    const hist_chunks: usize = @min(local_start_raw / c_sz, summaries.len);
    const exact_tail_start: usize = hist_chunks * c_sz;

    var acc = evalExactSpanLse(q, k_seq, v_seq, head_dim, exact_tail_start, total_elig);
    var stats = HierAttnStepStats{
        .exact_tokens_read = total_elig - exact_tail_start,
        .covered_tokens = total_elig - exact_tail_start,
    };

    if (hist_chunks == 0) {
        acc.finalize(head_dim, out);
        return stats;
    }

    // Decide which historical chunks in `0 .. hist_chunks - 1` get refined to exact leaves!
    const is_refined = try allocator.alloc(bool, hist_chunks);
    defer allocator.free(is_refined);
    @memset(is_refined, false);

    var start_cand: usize = 0;
    if (cfg.always_exact_bos and hist_chunks > 0) {
        is_refined[0] = true;
        start_cand = 1;
    }

    const wants_selective = (cfg.mode == .selective_refine_moment or
        cfg.mode == .selective_refine_mean or
        cfg.mode == .sparse_only);
    if (wants_selective and cfg.refine_top_k > 0 and hist_chunks > start_cand) {
        const Cand = struct { idx: usize, score: f64 };
        const cands = try allocator.alloc(Cand, hist_chunks - start_cand);
        defer allocator.free(cands);
        for (start_cand..hist_chunks) |ci| {
            const b = summaries[ci].scoreBounds(q);
            // Rank candidates by Cauchy-Schwarz upper bound `log_z_upper` (or boost if high variance)
            const priority = if (b.var_term > cfg.refine_var_threshold) b.log_z_upper + 100.0 else b.log_z_upper;
            cands[ci - start_cand] = .{ .idx = ci, .score = priority };
        }
        // Select top `cfg.refine_top_k` candidates (deterministic tie-break by lower chunk index)
        const take = @min(cfg.refine_top_k, cands.len);
        for (0..take) |k| {
            var best = k;
            for (k + 1..cands.len) |j| {
                if (cands[j].score > cands[best].score or
                    (cands[j].score == cands[best].score and cands[j].idx < cands[best].idx))
                {
                    best = j;
                }
            }
            const tmp = cands[k];
            cands[k] = cands[best];
            cands[best] = tmp;
            is_refined[cands[k].idx] = true;
        }
    }

    // Merge all historical chunks strictly once in chronological order under ONE softmax!
    for (0..hist_chunks) |ci| {
        const s = &summaries[ci];
        if (is_refined[ci]) {
            const exact_part = evalExactSpanLse(q, k_seq, v_seq, head_dim, s.start_pos, s.end_pos);
            acc = ChunkLseAccum.merge(acc, exact_part, head_dim);
            stats.exact_tokens_read += s.count;
            stats.covered_tokens += s.count;
        } else {
            switch (cfg.mode) {
                .sparse_only => {
                    stats.dropped_tokens += s.count;
                },
                .mean_only, .selective_refine_mean => {
                    const approx_part = s.evalApproxLse(q, false, cfg.max_var_term);
                    acc = ChunkLseAccum.merge(acc, approx_part, head_dim);
                    stats.approx_chunks_read += 1;
                    stats.covered_tokens += s.count;
                },
                .moment_approx, .selective_refine_moment => {
                    const approx_part = s.evalApproxLse(q, true, cfg.max_var_term);
                    acc = ChunkLseAccum.merge(acc, approx_part, head_dim);
                    stats.approx_chunks_read += 1;
                    stats.covered_tokens += s.count;
                },
                .exact_all => unreachable,
            }
        }
    }

    if (cfg.mode != .sparse_only and stats.covered_tokens != total_elig) {
        return error.CoverageMismatch;
    }

    acc.finalize(head_dim, out);
    return stats;
}

/// Full multi-head GQA layer attention using hierarchical one-softmax (`evalHierAttentionHead`),
/// preserving exact Qwen3.8 QK-RMSNorm, partial RoPE, GQA grouping, output sigmoid gate, and `w_o`!
/// When `hier_cfg.mode == .exact_all`, reproduces `photon.ops.causalAttentionEx` to `<= 1e-5`!
pub fn hierarchicalAttentionLayerForward(
    allocator: std.mem.Allocator,
    x: []const f32, // [seq_len, d_model]
    w_q: []const f32,
    w_k: []const f32,
    w_v: []const f32,
    w_o: []const f32,
    extras: photon.ops.AttentionExtras,
    seq_len: usize,
    d_model: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    hier_cfg: HierAttnConfig,
    out: []f32, // [seq_len, d_model]
) (Error || photon.Error)!HierAttnStepStats {
    if (seq_len == 0) return .{};
    const q_dim = n_heads * head_dim;
    const kv_dim = n_kv_heads * head_dim;
    const gqa = n_heads / n_kv_heads;

    const q_buf = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(q_buf);
    const gate_buf: []f32 = if (extras.has_attn_output_gate)
        try allocator.alloc(f32, seq_len * q_dim)
    else
        &.{};
    defer if (extras.has_attn_output_gate) allocator.free(gate_buf);
    const k_buf = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(k_buf);
    const v_buf = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(v_buf);
    const ctx_buf = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(ctx_buf);

    try photon.ops.projectQWithOptionalGate(
        allocator,
        x,
        w_q,
        extras.q_bias,
        seq_len,
        d_model,
        n_heads,
        head_dim,
        extras.has_attn_output_gate,
        q_buf,
        if (extras.has_attn_output_gate) gate_buf else null,
    );
    photon.ops.linear(x, w_k, extras.k_bias, seq_len, d_model, kv_dim, k_buf);
    photon.ops.linear(x, w_v, extras.v_bias, seq_len, d_model, kv_dim, v_buf);

    if (extras.q_norm) |qn| photon.ops.applyPerHeadRmsNormInPlace(q_buf, qn, extras.norm_eps, seq_len, n_heads, head_dim);
    if (extras.k_norm) |kn| photon.ops.applyPerHeadRmsNormInPlace(k_buf, kn, extras.norm_eps, seq_len, n_kv_heads, head_dim);

    if (extras.use_rope) {
        photon.ops.applyPartialRopeScaledInPlace(q_buf, seq_len, n_heads, head_dim, extras.rotary_dim, 0, rope_theta, extras.rope_scaling);
        photon.ops.applyPartialRopeScaledInPlace(k_buf, seq_len, n_kv_heads, head_dim, extras.rotary_dim, 0, rope_theta, extras.rope_scaling);
    }

    // Reorder K/V per KV head into contiguous `[seq_len, head_dim]` and build post-RoPE chunk summaries
    const c_sz = @max(hier_cfg.chunk_size, 1);
    const n_chunks = seq_len / c_sz;

    const k_head_buf = try allocator.alloc(f32, seq_len * head_dim);
    defer allocator.free(k_head_buf);
    const v_head_buf = try allocator.alloc(f32, seq_len * head_dim);
    defer allocator.free(v_head_buf);
    var out_f64: [MAX_HEAD_DIM]f64 = undefined;

    var total_stats = HierAttnStepStats{};

    for (0..n_kv_heads) |kvh| {
        for (0..seq_len) |t| {
            @memcpy(k_head_buf[t * head_dim ..][0..head_dim], k_buf[(t * n_kv_heads + kvh) * head_dim ..][0..head_dim]);
            @memcpy(v_head_buf[t * head_dim ..][0..head_dim], v_buf[(t * n_kv_heads + kvh) * head_dim ..][0..head_dim]);
        }

        const sums = try allocator.alloc(AttnChunkSummary, n_chunks);
        var built: usize = 0;
        defer {
            for (sums[0..built]) |*s| s.deinit();
            allocator.free(sums);
        }
        for (0..n_chunks) |ci| {
            sums[ci] = try AttnChunkSummary.buildFromSpan(
                allocator,
                k_head_buf,
                v_head_buf,
                head_dim,
                ci * c_sz,
                (ci + 1) * c_sz,
                hier_cfg.max_cov_rank,
            );
            built += 1;
        }

        for (0..gqa) |gi| {
            const h = kvh * gqa + gi;
            for (0..seq_len) |q_pos| {
                const q_vec = q_buf[(q_pos * n_heads + h) * head_dim ..][0..head_dim];
                const st = try evalHierAttentionHead(
                    allocator,
                    q_vec,
                    k_head_buf,
                    v_head_buf,
                    sums,
                    head_dim,
                    q_pos,
                    hier_cfg,
                    out_f64[0..head_dim],
                );
                total_stats.exact_tokens_read += st.exact_tokens_read;
                total_stats.approx_chunks_read += st.approx_chunks_read;
                total_stats.dropped_tokens += st.dropped_tokens;
                total_stats.covered_tokens += st.covered_tokens;

                const dst = ctx_buf[(q_pos * n_heads + h) * head_dim ..][0..head_dim];
                for (0..head_dim) |d| dst[d] = @floatCast(out_f64[d]);
            }
        }
    }

    if (extras.has_attn_output_gate) {
        photon.ops.applyOutputSigmoidGateInPlace(ctx_buf, gate_buf);
    }
    photon.ops.linear(ctx_buf, w_o, null, seq_len, q_dim, d_model, out);
    return total_stats;
}
