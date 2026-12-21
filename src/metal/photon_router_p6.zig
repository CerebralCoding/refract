const std = @import("std");

pub const INVALID_CKV_SLOT: u32 = 0xFFFF_FFFF;
pub const MAX_STAGE1_SHORTLIST: usize = 256;
pub const MAX_ROUTER_HEADS: usize = 64;
pub const MAX_SUBBLOCKS: usize = 2;

pub const RouterP6Error = error{
    InvalidConfig,
    DimensionMismatch,
    InvalidSubblockCount,
    InvalidShortlistLimit,
    InvalidBudgetConfig,
    BufferTooSmall,
    Overflow,
} || std.mem.Allocator.Error;

/// Configuration for Phase VI (P6-G2) Option G2-B two-stage GPU-native router.
pub const RouterP6Config = struct {
    /// Block size `B` (default 16).
    block_size: usize = 16,
    /// Extrema sub-blocks per block: `1` (`B_sub=16`) or `2` (`B_sub=8`).
    subblock_count: usize = 1,
    /// Stage-1 shortlist multiplier `alpha` (`L = min(elig, alpha * k_max, max_shortlist)`).
    shortlist_alpha: usize = 4,
    /// Hard cap on Stage-1 shortlist size (`{64, 128, 256}`, default `128`).
    max_shortlist: usize = 128,
    /// Fixed exact block budget `K` (or upper cap `K_max` when adaptive-K is enabled).
    k_max: usize = 32,
    /// Minimum exact blocks before adaptive-K early stopping may trigger.
    k_min: usize = 32,
    /// Sink blocks `[0 .. pin_sink_blocks)` pinned unconditionally in BOTH prefill and decode.
    pin_sink_blocks: usize = 1,
    /// Inverse temperature applied to Stage-2 per-head conditional softmax (`1.0` = exact attention temp).
    stage2_inv_temp: f32 = 1.0,
    /// Capped-submodular per-head coverage cap `tau in (0, 1]` in `F_tau(S) = sum_h w_h min(tau, sum_{b in S} p_{h,b})`.
    submodular_tau: f32 = 0.75,
    /// Normalized coverage threshold in `(0, 1]` for budgeted adaptive-K (`<= 0` disables early stop -> fixed `k_max`).
    adaptive_coverage_threshold: f32 = 0.0,
    /// Non-negative slack subtracted from Stage-1 upper bound when scoring evicted blocks (0 hidden replay).
    evicted_slack_bias: f32 = 0.0,
    /// When true, blocks with `slot == INVALID_CKV_SLOT` are excluded from exact selection (demoted to bg summary).
    require_resident_for_exact: bool = true,
    /// Per-step exponential decay factor `gamma in [0, 1]` for strictly causal sticky score persistence.
    sticky_gamma: f32 = 0.85,
    /// Non-negative modular sticky bonus weight `beta >= 0` in `F_tau^sticky(S)` (`0.0` = disabled).
    sticky_beta: f32 = 0.0,
    /// Strictly causal forward cross-layer sticky propagation gain `alpha in [0, 1]` (`0.0` = isolated per-layer).
    xlayer_alpha: f32 = 0.0,
    /// Phase VII (G3 §5.1 Axis A — R10/R11): retain original evicted shortlist entries and backfill exact
    /// resident candidates up to `L` from next highest-scoring eligible residents (deduplicated).
    shortlist_resident_backfill: bool = false,
    /// Phase VII (G3 §5.1 Axis B — R01/R11): mask invalid/evicted shortlist entries before Stage-2 softmax max & sum.
    norm_resident_only: bool = false,
    /// Phase VII (G3 §5.1): separate opt-in to restrict post-selection sticky/xlayer updates to resident entries.
    sticky_resident_only: bool = false,

    pub fn validate(self: RouterP6Config) RouterP6Error!void {
        if (self.block_size == 0) return error.InvalidConfig;
        if (self.subblock_count != 1 and self.subblock_count != 2) return error.InvalidSubblockCount;
        if ((self.block_size % self.subblock_count) != 0) return error.InvalidSubblockCount;
        if (self.max_shortlist == 0 or self.max_shortlist > MAX_STAGE1_SHORTLIST) return error.InvalidShortlistLimit;
        if (self.shortlist_alpha == 0) return error.InvalidShortlistLimit;
        if (self.k_min > self.k_max) return error.InvalidBudgetConfig;
        if (!(self.stage2_inv_temp > 0.0) or !std.math.isFinite(self.stage2_inv_temp)) return error.InvalidConfig;
        if (!(self.submodular_tau > 0.0) or self.submodular_tau > 1.0 or !std.math.isFinite(self.submodular_tau)) return error.InvalidConfig;
        if (!std.math.isFinite(self.adaptive_coverage_threshold) or self.adaptive_coverage_threshold > 1.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.evicted_slack_bias) or self.evicted_slack_bias < 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.sticky_gamma) or self.sticky_gamma < 0.0 or self.sticky_gamma > 1.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.sticky_beta) or self.sticky_beta < 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.xlayer_alpha) or self.xlayer_alpha < 0.0 or self.xlayer_alpha > 1.0) return error.InvalidConfig;
    }

    pub fn effectiveShortlistCap(self: RouterP6Config, elig_blocks: usize) usize {
        const want = @max(self.k_max * self.shortlist_alpha, self.k_max);
        return @min(elig_blocks, @min(want, self.max_shortlist));
    }
};

/// Certified outward-rounded INT8 block / sub-block key extrema store.
/// Layout: `entry_idx = blk * subblock_count + sb`,
///   `k_min_i8[entry_idx * n_kv_heads * head_dim + kh * head_dim + d]`,
///   `k_max_i8[entry_idx * n_kv_heads * head_dim + kh * head_dim + d]`,
///   `scales[entry_idx * n_kv_heads + kh]`.
pub const CertifiedExtremaI8Store = struct {
    allocator: std.mem.Allocator,
    block_size: usize,
    subblock_count: usize,
    n_kv_heads: usize,
    head_dim: usize,
    num_blocks: usize,
    k_min_i8: []i8,
    k_max_i8: []i8,
    scales: []f32,

    pub fn deinit(self: *CertifiedExtremaI8Store) void {
        if (self.k_min_i8.len > 0) self.allocator.free(self.k_min_i8);
        if (self.k_max_i8.len > 0) self.allocator.free(self.k_max_i8);
        if (self.scales.len > 0) self.allocator.free(self.scales);
        self.k_min_i8 = &.{};
        self.k_max_i8 = &.{};
        self.scales = &.{};
        self.num_blocks = 0;
    }

    pub fn byteFootprint(self: *const CertifiedExtremaI8Store) u64 {
        return @as(u64, @intCast(self.k_min_i8.len + self.k_max_i8.len)) +
            @as(u64, @intCast(self.scales.len)) * @sizeOf(f32);
    }
};

/// Certified outward scale slack `(1 + 1e-6)` guarantees `|mn| / scale <= 127` and `|mx| / scale <= 127`
/// under IEEE-754 FP32 division, so `floor(mn/scale)` and `ceil(mx/scale)` NEVER clip inward.
pub const OUTWARD_SCALE_SLACK: f32 = 1.000001;

/// Builds certified outward-rounded INT8 block or sub-block extrema from post-RoPE keys
/// `k_tokens` (`[num_blocks * block_size, n_kv_heads, head_dim]`).
/// Guarantees for every token `j` in sub-block `(b, sb)` and every coordinate `d`:
///   `float(k_min_i8[d]) * scale <= k[j, d] <= float(k_max_i8[d]) * scale`.
pub fn buildCertifiedExtremaI8(
    allocator: std.mem.Allocator,
    k_tokens: []const f32,
    num_blocks: usize,
    block_size: usize,
    subblock_count: usize,
    n_kv_heads: usize,
    head_dim: usize,
) RouterP6Error!CertifiedExtremaI8Store {
    if (block_size == 0 or n_kv_heads == 0 or head_dim == 0) return error.InvalidConfig;
    if (subblock_count != 1 and subblock_count != 2) return error.InvalidSubblockCount;
    if ((block_size % subblock_count) != 0) return error.InvalidSubblockCount;

    const kv_stride = std.math.mul(usize, n_kv_heads, head_dim) catch return error.Overflow;
    const total_toks = std.math.mul(usize, num_blocks, block_size) catch return error.Overflow;
    const expected_k_len = std.math.mul(usize, total_toks, kv_stride) catch return error.Overflow;
    if (k_tokens.len < expected_k_len) return error.DimensionMismatch;

    const total_entries = std.math.mul(usize, num_blocks, subblock_count) catch return error.Overflow;
    const extrema_elems = std.math.mul(usize, total_entries, kv_stride) catch return error.Overflow;
    const scale_elems = std.math.mul(usize, total_entries, n_kv_heads) catch return error.Overflow;

    const k_min_i8 = try allocator.alloc(i8, extrema_elems);
    errdefer allocator.free(k_min_i8);
    const k_max_i8 = try allocator.alloc(i8, extrema_elems);
    errdefer allocator.free(k_max_i8);
    const scales = try allocator.alloc(f32, scale_elems);
    errdefer allocator.free(scales);

    const b_sub = block_size / subblock_count;
    const mn_tmp = try allocator.alloc(f32, head_dim);
    defer allocator.free(mn_tmp);
    const mx_tmp = try allocator.alloc(f32, head_dim);
    defer allocator.free(mx_tmp);

    for (0..num_blocks) |blk| {
        for (0..subblock_count) |sb| {
            const entry = blk * subblock_count + sb;
            const tok_base = blk * block_size + sb * b_sub;
            for (0..n_kv_heads) |kh| {
                const kh_off = kh * head_dim;
                var abs_max: f32 = 0.0;
                for (0..head_dim) |d| {
                    var mn: f32 = std.math.inf(f32);
                    var mx: f32 = -std.math.inf(f32);
                    for (0..b_sub) |s| {
                        const v = k_tokens[(tok_base + s) * kv_stride + kh_off + d];
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    mn_tmp[d] = mn;
                    mx_tmp[d] = mx;
                    abs_max = @max(abs_max, @max(@abs(mn), @abs(mx)));
                }
                const scale: f32 = @max(abs_max / 127.0, 1.0e-8) * OUTWARD_SCALE_SLACK;
                scales[entry * n_kv_heads + kh] = scale;
                const dst_base = entry * kv_stride + kh_off;
                for (0..head_dim) |d| {
                    const qmn_f = @floor(mn_tmp[d] / scale);
                    const qmx_f = @ceil(mx_tmp[d] / scale);
                    const qmn_i: i32 = std.math.clamp(@as(i32, @intFromFloat(qmn_f)), -127, 127);
                    const qmx_i: i32 = std.math.clamp(@as(i32, @intFromFloat(qmx_f)), -127, 127);
                    k_min_i8[dst_base + d] = @intCast(qmn_i);
                    k_max_i8[dst_base + d] = @intCast(qmx_i);
                }
            }
        }
    }

    return .{
        .allocator = allocator,
        .block_size = block_size,
        .subblock_count = subblock_count,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .num_blocks = num_blocks,
        .k_min_i8 = k_min_i8,
        .k_max_i8 = k_max_i8,
        .scales = scales,
    };
}

/// Quantizes post-RoPE keys `k_tokens` (`[num_blocks * block_size, n_kv_heads, head_dim]`)
/// into exact `compressed_kv_i8` layout matching `quantize_kv_blocks_i8_f32` in `kernels/photon_ops.metal`.
pub const CompressedKeyI8Store = struct {
    allocator: std.mem.Allocator,
    block_size: usize,
    n_kv_heads: usize,
    head_dim: usize,
    slot_cap: usize,
    k_i8: []i8,
    k_scales: []f32,

    pub fn deinit(self: *CompressedKeyI8Store) void {
        if (self.k_i8.len > 0) self.allocator.free(self.k_i8);
        if (self.k_scales.len > 0) self.allocator.free(self.k_scales);
        self.k_i8 = &.{};
        self.k_scales = &.{};
        self.slot_cap = 0;
    }
};

pub fn quantizeKeysToCompressedI8(
    allocator: std.mem.Allocator,
    k_tokens: []const f32,
    block_to_slot: []const u32,
    slot_cap: usize,
    block_size: usize,
    n_kv_heads: usize,
    head_dim: usize,
) RouterP6Error!CompressedKeyI8Store {
    const kv_stride = std.math.mul(usize, n_kv_heads, head_dim) catch return error.Overflow;
    const total_rows = std.math.mul(usize, slot_cap, block_size) catch return error.Overflow;
    const k_i8 = try allocator.alloc(i8, total_rows * kv_stride);
    errdefer allocator.free(k_i8);
    const k_scales = try allocator.alloc(f32, total_rows * n_kv_heads);
    errdefer allocator.free(k_scales);
    @memset(k_i8, 0);
    @memset(k_scales, 1.0e-8);

    for (block_to_slot, 0..) |slot, blk| {
        if (slot == INVALID_CKV_SLOT or slot >= slot_cap) continue;
        for (0..block_size) |s| {
            const src_row = blk * block_size + s;
            const dst_row = @as(usize, slot) * block_size + s;
            for (0..n_kv_heads) |kh| {
                const src_base = src_row * kv_stride + kh * head_dim;
                const dst_base = dst_row * kv_stride + kh * head_dim;
                var max_k: f32 = 0.0;
                for (0..head_dim) |d| {
                    max_k = @max(max_k, @abs(k_tokens[src_base + d]));
                }
                const sk: f32 = @max(max_k / 127.0, 1.0e-8);
                const inv_sk: f32 = 1.0 / sk;
                k_scales[dst_row * n_kv_heads + kh] = sk;
                for (0..head_dim) |d| {
                    const qk_i: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(k_tokens[src_base + d] * inv_sk))), -127, 127);
                    k_i8[dst_base + d] = @intCast(qk_i);
                }
            }
        }
    }

    return .{
        .allocator = allocator,
        .block_size = block_size,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .slot_cap = slot_cap,
        .k_i8 = k_i8,
        .k_scales = k_scales,
    };
}

inline fn logAddExpF32(a: f32, b: f32) f32 {
    if (a == -std.math.inf(f32)) return b;
    if (b == -std.math.inf(f32)) return a;
    const m = @max(a, b);
    return m + @log(@exp(a - m) + @exp(b - m));
}

pub const Stage1BoundResult = struct {
    /// Certified max-logit upper bound `u_b >= max_{j in J_b} s_j`.
    max_logit_ub: f32,
    /// Certified log-mass upper bound `a_b <= log_mass_ub <= log(B) + u_b`.
    log_mass_ub: f32,
};

/// Scores a single block `blk` for query head `q_head` against certified outward-rounded INT8 extrema.
/// Returns both `max_logit_ub` (`u_b`) and `log_mass_ub` (`log(B)+u_b` for `sb=1`, or
/// `logsumexp_{sb}(log(B_sub)+u_{b,sb})` for `sb=2`).
pub fn scoreBlockExtremaI8Head(
    q_head: []const f32,
    k_min_i8: []const i8,
    k_max_i8: []const i8,
    extrema_scales: []const f32,
    blk: usize,
    kv_head: usize,
    block_size: usize,
    subblock_count: usize,
    n_kv_heads: usize,
    head_dim: usize,
) Stage1BoundResult {
    const kv_stride = n_kv_heads * head_dim;
    const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const b_sub = block_size / subblock_count;
    const log_b_sub: f32 = @log(@as(f32, @floatFromInt(b_sub)));

    var best_u: f32 = -std.math.inf(f32);
    var lse_mass: f32 = -std.math.inf(f32);
    for (0..subblock_count) |sb| {
        const entry = blk * subblock_count + sb;
        const sc = extrema_scales[entry * n_kv_heads + kv_head];
        const base = entry * kv_stride + kv_head * head_dim;
        var sum_ub: f32 = 0.0;
        for (0..head_dim) |d| {
            const qv = q_head[d];
            const lo = @as(f32, @floatFromInt(k_min_i8[base + d]));
            const hi = @as(f32, @floatFromInt(k_max_i8[base + d]));
            sum_ub += @max(qv * lo, qv * hi);
        }
        const u_sb = sum_ub * sc * inv_sqrt_d;
        if (u_sb > best_u) best_u = u_sb;
        lse_mass = logAddExpF32(lse_mass, log_b_sub + u_sb);
    }
    return .{
        .max_logit_ub = best_u,
        .log_mass_ub = lse_mass,
    };
}

/// Computes Stage-1 per-head certified block log-mass upper bounds `[n_heads, elig_blocks]`.
pub fn cpuStage1ScoreExtremaI8(
    q: []const f32,
    k_min_i8: []const i8,
    k_max_i8: []const i8,
    extrema_scales: []const f32,
    elig_blocks: usize,
    block_size: usize,
    subblock_count: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    out_stage1_head_scores: []f32,
) RouterP6Error!void {
    if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) return error.InvalidConfig;
    if (out_stage1_head_scores.len < n_heads * elig_blocks) return error.BufferTooSmall;
    const group_size = n_heads / n_kv_heads;
    for (0..n_heads) |h| {
        const kh = h / group_size;
        const q_h = q[h * head_dim .. (h + 1) * head_dim];
        for (0..elig_blocks) |m| {
            const b = scoreBlockExtremaI8Head(
                q_h,
                k_min_i8,
                k_max_i8,
                extrema_scales,
                m,
                kh,
                block_size,
                subblock_count,
                n_kv_heads,
                head_dim,
            );
            out_stage1_head_scores[h * elig_blocks + m] = b.log_mass_ub;
        }
    }
}

/// Stage-1 head-normalized shortlist selection (`L = min(elig, alpha * k_max, max_shortlist)`).
/// Ranks blocks by `max_h softmax_m(stage1[h, m])` (tie-broken by smaller `blk_id`),
/// pins sink blocks `[0 .. pin_sink_blocks)` unconditionally, and respects optional `block_mask`.
pub fn cpuStage1SelectShortlist(
    allocator: std.mem.Allocator,
    stage1_head_scores: []const f32,
    block_to_ckv_slot: []const u32,
    block_mask_opt: ?[]const u32,
    elig_blocks: usize,
    n_heads: usize,
    shortlist_cap: usize,
    pin_sink_blocks: usize,
    out_shortlist_blocks: []u32,
    out_shortlist_slots: []u32,
) RouterP6Error!usize {
    return cpuStage1SelectShortlistSticky(
        allocator,
        stage1_head_scores,
        block_to_ckv_slot,
        block_mask_opt,
        null,
        0.0,
        elig_blocks,
        n_heads,
        shortlist_cap,
        pin_sink_blocks,
        out_shortlist_blocks,
        out_shortlist_slots,
    );
}

/// Stage-1 head-normalized shortlist selection with optional strictly causal sticky score boost
/// `rank[m] = max(prio[m], sticky_gamma * u_{t-1}[m])` for unmasked eligible blocks.
pub fn cpuStage1SelectShortlistSticky(
    allocator: std.mem.Allocator,
    stage1_head_scores: []const f32,
    block_to_ckv_slot: []const u32,
    block_mask_opt: ?[]const u32,
    sticky_scores_opt: ?[]const f32,
    sticky_gamma: f32,
    elig_blocks: usize,
    n_heads: usize,
    shortlist_cap: usize,
    pin_sink_blocks: usize,
    out_shortlist_blocks: []u32,
    out_shortlist_slots: []u32,
) RouterP6Error!usize {
    return cpuStage1SelectShortlistStickyXlayer(
        allocator,
        stage1_head_scores,
        block_to_ckv_slot,
        block_mask_opt,
        sticky_scores_opt,
        sticky_gamma,
        null,
        0.0,
        false,
        elig_blocks,
        n_heads,
        shortlist_cap,
        pin_sink_blocks,
        out_shortlist_blocks,
        out_shortlist_slots,
    );
}

/// Stage-1 shortlist selection with optional per-layer sticky boost AND strictly causal forward
/// cross-layer sticky boost (`xlayer_pre_decayed == false` on `layer_ord == 0`, `true` on `layer_ord > 0`).
pub fn cpuStage1SelectShortlistStickyXlayer(
    allocator: std.mem.Allocator,
    stage1_head_scores: []const f32,
    block_to_ckv_slot: []const u32,
    block_mask_opt: ?[]const u32,
    sticky_scores_opt: ?[]const f32,
    sticky_gamma: f32,
    xlayer_sticky_opt: ?[]const f32,
    xlayer_alpha: f32,
    xlayer_pre_decayed: bool,
    elig_blocks: usize,
    n_heads: usize,
    shortlist_cap: usize,
    pin_sink_blocks: usize,
    out_shortlist_blocks: []u32,
    out_shortlist_slots: []u32,
) RouterP6Error!usize {
    return cpuStage1SelectShortlistStickyXlayerOpts(
        allocator,
        stage1_head_scores,
        block_to_ckv_slot,
        block_mask_opt,
        sticky_scores_opt,
        sticky_gamma,
        xlayer_sticky_opt,
        xlayer_alpha,
        xlayer_pre_decayed,
        elig_blocks,
        n_heads,
        shortlist_cap,
        pin_sink_blocks,
        false,
        shortlist_cap,
        out_shortlist_blocks,
        out_shortlist_slots,
    );
}

/// Phase VII (G3 §5.1 Axis A): Stage-1 shortlist selection with optional resident backfill
/// up to `shortlist_cap` residents while retaining original evicted shortlist entries in `0..max_out_cap`.
pub fn cpuStage1SelectShortlistStickyXlayerOpts(
    allocator: std.mem.Allocator,
    stage1_head_scores: []const f32,
    block_to_ckv_slot: []const u32,
    block_mask_opt: ?[]const u32,
    sticky_scores_opt: ?[]const f32,
    sticky_gamma: f32,
    xlayer_sticky_opt: ?[]const f32,
    xlayer_alpha: f32,
    xlayer_pre_decayed: bool,
    elig_blocks: usize,
    n_heads: usize,
    shortlist_cap: usize,
    pin_sink_blocks: usize,
    shortlist_resident_backfill: bool,
    max_out_cap: usize,
    out_shortlist_blocks: []u32,
    out_shortlist_slots: []u32,
) RouterP6Error!usize {
    if (elig_blocks == 0 or shortlist_cap == 0) return 0;
    const buf_cap = @min(out_shortlist_blocks.len, out_shortlist_slots.len);
    const eff_cap = @min(elig_blocks, @min(shortlist_cap, buf_cap));
    if (eff_cap == 0) return 0;
    const out_cap = if (shortlist_resident_backfill)
        @min(elig_blocks, @min(@max(max_out_cap, eff_cap), @min(buf_cap, MAX_STAGE1_SHORTLIST)))
    else
        eff_cap;

    var head_max: [MAX_ROUTER_HEADS]f32 = @splat(-std.math.inf(f32));
    var head_inv_sum: [MAX_ROUTER_HEADS]f32 = @splat(0.0);
    if (n_heads > MAX_ROUTER_HEADS) return error.InvalidConfig;

    for (0..n_heads) |h| {
        var mx: f32 = -std.math.inf(f32);
        for (0..elig_blocks) |m| {
            if (block_mask_opt) |bm| if (bm[m] == 0) continue;
            const s = stage1_head_scores[h * elig_blocks + m];
            if (!std.math.isFinite(s) or s < -1.0e19) continue;
            if (s > mx) mx = s;
        }
        head_max[h] = mx;
        if (std.math.isFinite(mx)) {
            var sm: f32 = 0.0;
            for (0..elig_blocks) |m| {
                if (block_mask_opt) |bm| if (bm[m] == 0) continue;
                const s = stage1_head_scores[h * elig_blocks + m];
                if (!std.math.isFinite(s) or s < -1.0e19) continue;
                sm += @exp(s - mx);
            }
            head_inv_sum[h] = if (sm > 0.0) 1.0 / sm else 0.0;
        }
    }

    const prio = try allocator.alloc(f32, elig_blocks);
    defer allocator.free(prio);
    const picked = try allocator.alloc(bool, elig_blocks);
    defer allocator.free(picked);
    @memset(picked, false);

    for (0..elig_blocks) |m| {
        if (block_mask_opt) |bm| {
            if (bm[m] == 0) {
                prio[m] = -std.math.inf(f32);
                continue;
            }
        }
        var max_p: f32 = -1.0;
        for (0..n_heads) |h| {
            const inv_s = head_inv_sum[h];
            if (inv_s <= 0.0) continue;
            const s = stage1_head_scores[h * elig_blocks + m];
            if (!std.math.isFinite(s) or s < -1.0e19) continue;
            const p = @exp(s - head_max[h]) * inv_s;
            if (p > max_p) max_p = p;
        }
        var rank = if (max_p >= 0.0) max_p else -std.math.inf(f32);
        if (sticky_scores_opt) |sticky| {
            if (sticky_gamma > 0.0 and m < sticky.len) {
                const su = sticky[m];
                if (std.math.isFinite(su) and su > 0.0) {
                    const boost = std.math.clamp(sticky_gamma * su, 0.0, 1.0);
                    if (!std.math.isFinite(rank) or boost > rank) rank = boost;
                }
            }
        }
        if (xlayer_sticky_opt) |xl| {
            if (xlayer_alpha > 0.0 and m < xl.len) {
                const xu = xl[m];
                if (std.math.isFinite(xu) and xu > 0.0) {
                    const x_scale: f32 = if (xlayer_pre_decayed) xlayer_alpha else (sticky_gamma * xlayer_alpha);
                    if (x_scale > 0.0) {
                        const xboost = std.math.clamp(x_scale * xu, 0.0, 1.0);
                        if (!std.math.isFinite(rank) or xboost > rank) rank = xboost;
                    }
                }
            }
        }
        prio[m] = rank;
    }

    var count: usize = 0;
    // Pin sink blocks [0 .. pin_sink_blocks) unconditionally (unless explicitly masked out).
    const pin_lim = @min(pin_sink_blocks, @min(elig_blocks, eff_cap));
    for (0..pin_lim) |b| {
        if (block_mask_opt) |bm| if (bm[b] == 0) continue;
        picked[b] = true;
        out_shortlist_blocks[count] = @intCast(b);
        out_shortlist_slots[count] = if (b < block_to_ckv_slot.len) block_to_ckv_slot[b] else INVALID_CKV_SLOT;
        count += 1;
    }

    while (count < eff_cap) {
        var best_m: ?usize = null;
        var best_v: f32 = -std.math.inf(f32);
        for (0..elig_blocks) |m| {
            if (picked[m]) continue;
            const v = prio[m];
            if (!std.math.isFinite(v)) continue;
            if (best_m == null or v > best_v) {
                best_m = m;
                best_v = v;
            }
        }
        const pick = best_m orelse break;
        picked[pick] = true;
        out_shortlist_blocks[count] = @intCast(pick);
        out_shortlist_slots[count] = if (pick < block_to_ckv_slot.len) block_to_ckv_slot[pick] else INVALID_CKV_SLOT;
        count += 1;
    }

    if (shortlist_resident_backfill) {
        var orig_res: usize = 0;
        for (0..count) |j| {
            if (out_shortlist_slots[j] != INVALID_CKV_SLOT) orig_res += 1;
        }
        var bf_need: usize = @min(eff_cap -| orig_res, out_cap -| count);
        while (bf_need > 0) : (bf_need -= 1) {
            var best_m: ?usize = null;
            var best_v: f32 = -std.math.inf(f32);
            for (0..elig_blocks) |m| {
                if (picked[m]) continue;
                const slot = if (m < block_to_ckv_slot.len) block_to_ckv_slot[m] else INVALID_CKV_SLOT;
                if (slot == INVALID_CKV_SLOT) continue;
                const v = prio[m];
                if (!std.math.isFinite(v)) continue;
                if (best_m == null or v > best_v) {
                    best_m = m;
                    best_v = v;
                }
            }
            const pick = best_m orelse break;
            picked[pick] = true;
            out_shortlist_blocks[count] = @intCast(pick);
            out_shortlist_slots[count] = if (pick < block_to_ckv_slot.len) block_to_ckv_slot[pick] else INVALID_CKV_SLOT;
            count += 1;
        }
    }

    return count;
}

/// Stage-2 exact token-by-token post-RoPE `logsumexp` directly over already-resident `compressed_kv_i8` keys.
/// Evicted blocks (`slot == INVALID_CKV_SLOT`) use calibrated Stage-1 bound `stage1 - evicted_slack_bias`
/// with ZERO hidden replay.
pub fn cpuStage2ScoreShortlistCkvI8(
    q: []const f32,
    k_i8: []const i8,
    k_scales: []const f32,
    stage1_head_scores: []const f32,
    shortlist_blocks: []const u32,
    shortlist_slots: []const u32,
    shortlist_count: usize,
    max_shortlist_stride: usize,
    elig_blocks: usize,
    block_size: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    evicted_slack_bias: f32,
    out_stage2_head_scores: []f32,
) RouterP6Error!void {
    if (shortlist_count == 0) return;
    if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) return error.InvalidConfig;
    if (out_stage2_head_scores.len < n_heads * max_shortlist_stride) return error.BufferTooSmall;
    const group_size = n_heads / n_kv_heads;
    const kv_stride = n_kv_heads * head_dim;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    for (0..n_heads) |h| {
        const kh = h / group_size;
        const q_h = q[h * head_dim .. (h + 1) * head_dim];
        for (0..shortlist_count) |j| {
            const blk: usize = shortlist_blocks[j];
            const slot = shortlist_slots[j];
            var out_val: f32 = -std.math.inf(f32);
            if (slot != INVALID_CKV_SLOT) {
                var lse_max: f32 = -std.math.inf(f32);
                var lse_sum: f32 = 0.0;
                for (0..block_size) |s| {
                    const row = @as(usize, slot) * block_size + s;
                    const k_base = row * kv_stride + kh * head_dim;
                    const sk = k_scales[row * n_kv_heads + kh];
                    var dot: f32 = 0.0;
                    for (0..head_dim) |d| {
                        dot += q_h[d] * @as(f32, @floatFromInt(k_i8[k_base + d]));
                    }
                    const sc = dot * sk * scale;
                    if (s == 0) {
                        lse_max = sc;
                        lse_sum = 1.0;
                    } else {
                        const nm = @max(lse_max, sc);
                        lse_sum = lse_sum * @exp(lse_max - nm) + @exp(sc - nm);
                        lse_max = nm;
                    }
                }
                out_val = lse_max + @log(@max(lse_sum, 1.0e-30));
            } else if (blk < elig_blocks) {
                const s1 = stage1_head_scores[h * elig_blocks + blk];
                out_val = if (std.math.isFinite(s1) and s1 > -1.0e19) s1 - evicted_slack_bias else -std.math.inf(f32);
            }
            out_stage2_head_scores[h * max_shortlist_stride + j] = out_val;
        }
    }
}

pub const SubmodularSelectionResult = struct {
    chosen_k: usize = 0,
    resident_k: usize = 0,
    adaptive_stopped: bool = false,
    budget_saturated: bool = false,
    coverage_value: f64 = 0.0,
    normalized_coverage: f64 = 0.0,
};

/// Evaluates exact capped-submodular multi-head coverage objective
/// `F_tau(S) = sum_h w_h * min(tau, sum_{j in S} p[h, j])` in FP64 (for verification & brute-force checks).
pub fn evaluateSubmodularObjectiveF64(
    probs: []const f32,
    stride: usize,
    n_heads: usize,
    head_weights_opt: ?[]const f32,
    tau: f32,
    selected_indices: []const usize,
) f64 {
    const tau64: f64 = tau;
    var total: f64 = 0.0;
    for (0..n_heads) |h| {
        const w: f64 = if (head_weights_opt) |hw| hw[h] else 1.0;
        var cov: f64 = 0.0;
        for (selected_indices) |j| {
            cov += probs[h * stride + j];
        }
        total += w * @min(tau64, cov);
    }
    return total;
}

/// Head-normalized conditional block mass `p_{h,j}` + greedy capped-submodular coverage `F_tau(S)`
/// with strict sink-block-0 pinning, optional budgeted adaptive-K, deterministic tie-breaking by
/// smallest `blk_id`, and ascending output sorting.
pub fn cpuSelectSubmodularTopK(
    allocator: std.mem.Allocator,
    stage2_head_scores: []const f32,
    shortlist_blocks: []const u32,
    shortlist_slots: []const u32,
    shortlist_count: usize,
    max_shortlist_stride: usize,
    n_heads: usize,
    head_weights_opt: ?[]const f32,
    cfg: RouterP6Config,
    out_selected_blocks: []u32,
    out_selected_slots: []u32,
    out_selected_bitset_opt: ?[]u32,
) RouterP6Error!SubmodularSelectionResult {
    return cpuSelectSubmodularTopKSticky(
        allocator,
        stage2_head_scores,
        shortlist_blocks,
        shortlist_slots,
        shortlist_count,
        max_shortlist_stride,
        0,
        n_heads,
        head_weights_opt,
        null,
        cfg,
        out_selected_blocks,
        out_selected_slots,
        out_selected_bitset_opt,
    );
}

/// Sticky monotone-submodular selection maximizing
/// `F_tau^sticky(S) = sum_h w_h min(tau, sum_{j in S} p[h,j]) + beta * sum_{j in S} u_{t-1}[blk_j]`,
/// keeping adaptive-K stopping strictly on instantaneous coverage `sum_h w_h cov[h] / (sum_h w_h tau)`,
/// and performing post-selection in-place decay + shortlisted max-update on `sticky_scores_opt`.
pub fn cpuSelectSubmodularTopKSticky(
    allocator: std.mem.Allocator,
    stage2_head_scores: []const f32,
    shortlist_blocks: []const u32,
    shortlist_slots: []const u32,
    shortlist_count: usize,
    max_shortlist_stride: usize,
    elig_blocks: usize,
    n_heads: usize,
    head_weights_opt: ?[]const f32,
    sticky_scores_opt: ?[]f32,
    cfg: RouterP6Config,
    out_selected_blocks: []u32,
    out_selected_slots: []u32,
    out_selected_bitset_opt: ?[]u32,
) RouterP6Error!SubmodularSelectionResult {
    return cpuSelectSubmodularTopKStickyXlayer(
        allocator,
        stage2_head_scores,
        shortlist_blocks,
        shortlist_slots,
        shortlist_count,
        max_shortlist_stride,
        elig_blocks,
        n_heads,
        head_weights_opt,
        sticky_scores_opt,
        null,
        false,
        cfg,
        out_selected_blocks,
        out_selected_slots,
        out_selected_bitset_opt,
    );
}

/// Strictly causal sticky + forward cross-layer monotone-submodular selection:
/// `u_eff[b] = max(u_layer[b], xlayer_alpha * u_xlayer[b])`,
/// keeping adaptive-K stopping strictly on instantaneous coverage, and performing post-selection
/// updates on `sticky_scores_opt` and `xlayer_sticky_opt` (decaying `u_xlayer` ONLY when `decay_xlayer == true`).
pub fn cpuSelectSubmodularTopKStickyXlayer(
    allocator: std.mem.Allocator,
    stage2_head_scores: []const f32,
    shortlist_blocks: []const u32,
    shortlist_slots: []const u32,
    shortlist_count: usize,
    max_shortlist_stride: usize,
    elig_blocks: usize,
    n_heads: usize,
    head_weights_opt: ?[]const f32,
    sticky_scores_opt: ?[]f32,
    xlayer_sticky_opt: ?[]f32,
    decay_xlayer: bool,
    cfg: RouterP6Config,
    out_selected_blocks: []u32,
    out_selected_slots: []u32,
    out_selected_bitset_opt: ?[]u32,
) RouterP6Error!SubmodularSelectionResult {
    try cfg.validate();
    if (n_heads == 0 or n_heads > MAX_ROUTER_HEADS) return error.InvalidConfig;
    if (out_selected_bitset_opt) |bs| @memset(bs, 0);
    if (shortlist_count == 0 or cfg.k_max == 0) return .{};

    const k_cap = @min(cfg.k_max, @min(shortlist_count, @min(out_selected_blocks.len, out_selected_slots.len)));
    if (k_cap == 0) return .{};

    // 1. Head-normalized conditional probabilities `p[h, j] = softmax_j(stage2[h, j] * inv_temp)`.
    const probs = try allocator.alloc(f32, n_heads * shortlist_count);
    defer allocator.free(probs);
    @memset(probs, 0.0);

    var valid_cand: [MAX_STAGE1_SHORTLIST]bool = @splat(false);
    var cand_sticky: [MAX_STAGE1_SHORTLIST]f32 = @splat(0.0);
    for (0..shortlist_count) |j| {
        const resident_ok = (!cfg.require_resident_for_exact) or (shortlist_slots[j] != INVALID_CKV_SLOT);
        valid_cand[j] = resident_ok;
        const b = shortlist_blocks[j];
        var su_c: f32 = 0.0;
        if (sticky_scores_opt) |sticky| {
            if (cfg.sticky_beta > 0.0 and b < elig_blocks and b < sticky.len) {
                const su = sticky[b];
                if (std.math.isFinite(su) and su > 0.0) {
                    su_c = std.math.clamp(su, 0.0, 1.0);
                }
            }
        }
        var xl_c: f32 = 0.0;
        if (xlayer_sticky_opt) |xl| {
            if (cfg.xlayer_alpha > 0.0 and b < elig_blocks and b < xl.len) {
                const xu = xl[b];
                if (std.math.isFinite(xu) and xu > 0.0) {
                    xl_c = std.math.clamp(cfg.xlayer_alpha * std.math.clamp(xu, 0.0, 1.0), 0.0, 1.0);
                }
            }
        }
        cand_sticky[j] = @max(su_c, xl_c);
    }

    const do_layer_sticky = (sticky_scores_opt != null and cfg.sticky_beta > 0.0);
    const do_xlayer_sticky = (xlayer_sticky_opt != null and cfg.xlayer_alpha > 0.0);
    const need_orig_sticky_dist = cfg.norm_resident_only and !cfg.sticky_resident_only and (do_layer_sticky or do_xlayer_sticky);
    var sticky_max_p: [MAX_STAGE1_SHORTLIST]f32 = @splat(0.0);

    var total_w: f32 = 0.0;
    var w_arr: [MAX_ROUTER_HEADS]f32 = @splat(1.0);
    for (0..n_heads) |h| {
        w_arr[h] = if (head_weights_opt) |hw| hw[h] else 1.0;
        total_w += w_arr[h];

        if (need_orig_sticky_dist) {
            var mx_all: f32 = -std.math.inf(f32);
            for (0..shortlist_count) |j| {
                const s = stage2_head_scores[h * max_shortlist_stride + j];
                if (!std.math.isFinite(s) or s < -1.0e19) continue;
                if (s > mx_all) mx_all = s;
            }
            if (std.math.isFinite(mx_all)) {
                var sm_all: f32 = 0.0;
                for (0..shortlist_count) |j| {
                    const s = stage2_head_scores[h * max_shortlist_stride + j];
                    if (!std.math.isFinite(s) or s < -1.0e19) continue;
                    sm_all += @exp((s - mx_all) * cfg.stage2_inv_temp);
                }
                if (sm_all > 0.0) {
                    const inv_all = 1.0 / sm_all;
                    for (0..shortlist_count) |j| {
                        const s = stage2_head_scores[h * max_shortlist_stride + j];
                        if (!std.math.isFinite(s) or s < -1.0e19) continue;
                        const p_all = @exp((s - mx_all) * cfg.stage2_inv_temp) * inv_all;
                        if (p_all > sticky_max_p[j]) sticky_max_p[j] = p_all;
                    }
                }
            }
        }

        var mx: f32 = -std.math.inf(f32);
        for (0..shortlist_count) |j| {
            if (cfg.norm_resident_only and !valid_cand[j]) continue;
            const s = stage2_head_scores[h * max_shortlist_stride + j];
            if (!std.math.isFinite(s) or s < -1.0e19) continue;
            if (s > mx) mx = s;
        }
        if (!std.math.isFinite(mx)) continue;
        var sm: f32 = 0.0;
        for (0..shortlist_count) |j| {
            if (cfg.norm_resident_only and !valid_cand[j]) continue;
            const s = stage2_head_scores[h * max_shortlist_stride + j];
            if (!std.math.isFinite(s) or s < -1.0e19) continue;
            const e = @exp((s - mx) * cfg.stage2_inv_temp);
            probs[h * shortlist_count + j] = e;
            sm += e;
        }
        if (sm > 0.0) {
            const inv_s = 1.0 / sm;
            for (0..shortlist_count) |j| {
                probs[h * shortlist_count + j] *= inv_s;
            }
        }
    }

    var cov: [MAX_ROUTER_HEADS]f32 = @splat(0.0);
    var picked: [MAX_STAGE1_SHORTLIST]bool = @splat(false);
    var chosen_k: usize = 0;

    // 2. Pin sink blocks `[0 .. pin_sink_blocks)` in ascending block_id order.
    var pin_target: u32 = 0;
    while (pin_target < cfg.pin_sink_blocks and chosen_k < k_cap) : (pin_target += 1) {
        for (0..shortlist_count) |j| {
            if (!picked[j] and valid_cand[j] and shortlist_blocks[j] == pin_target) {
                picked[j] = true;
                out_selected_blocks[chosen_k] = shortlist_blocks[j];
                out_selected_slots[chosen_k] = shortlist_slots[j];
                for (0..n_heads) |h| {
                    cov[h] = @min(cfg.submodular_tau, cov[h] + probs[h * shortlist_count + j]);
                }
                chosen_k += 1;
                break;
            }
        }
    }

    // 3. Greedy capped-submodular selection `F_tau(S)` with deterministic tie-break by smallest `blk_id`.
    var adaptive_stopped = false;
    const denom = @max(total_w * cfg.submodular_tau, 1.0e-12);
    while (chosen_k < k_cap) {
        if (cfg.adaptive_coverage_threshold > 0.0 and chosen_k >= cfg.k_min) {
            var cov_sum: f32 = 0.0;
            for (0..n_heads) |h| cov_sum += w_arr[h] * cov[h];
            if ((cov_sum / denom) >= cfg.adaptive_coverage_threshold) {
                adaptive_stopped = true;
                break;
            }
        }

        var best_j: ?usize = null;
        var best_gain: f32 = -1.0;
        var best_blk: u32 = std.math.maxInt(u32);
        for (0..shortlist_count) |j| {
            if (picked[j] or !valid_cand[j]) continue;
            var gain: f32 = cfg.sticky_beta * cand_sticky[j];
            for (0..n_heads) |h| {
                const next_c = @min(cfg.submodular_tau, cov[h] + probs[h * shortlist_count + j]);
                gain += w_arr[h] * (next_c - cov[h]);
            }
            const blk = shortlist_blocks[j];
            if (best_j == null or gain > best_gain or (gain == best_gain and blk < best_blk)) {
                best_j = j;
                best_gain = gain;
                best_blk = blk;
            }
        }
        const pick = best_j orelse break;
        picked[pick] = true;
        out_selected_blocks[chosen_k] = shortlist_blocks[pick];
        out_selected_slots[chosen_k] = shortlist_slots[pick];
        for (0..n_heads) |h| {
            cov[h] = @min(cfg.submodular_tau, cov[h] + probs[h * shortlist_count + pick]);
        }
        chosen_k += 1;
    }

    // 4. Post-selection strictly causal sticky score decay + shortlisted max-update (`u_t = max(gamma * u_{t-1}, max_h p_t)`).
    if (sticky_scores_opt) |sticky| {
        if (cfg.sticky_beta > 0.0) {
            const lim = @min(elig_blocks, sticky.len);
            for (0..lim) |m| {
                const u_prev = if (std.math.isFinite(sticky[m]) and sticky[m] > 0.0) sticky[m] else 0.0;
                sticky[m] = std.math.clamp(cfg.sticky_gamma * u_prev, 0.0, 1.0);
            }
            for (0..shortlist_count) |j| {
                if (cfg.sticky_resident_only and !valid_cand[j]) continue;
                const b = shortlist_blocks[j];
                if (b < lim) {
                    var max_p: f32 = 0.0;
                    if (need_orig_sticky_dist) {
                        max_p = sticky_max_p[j];
                    } else {
                        for (0..n_heads) |h| {
                            const p = probs[h * shortlist_count + j];
                            if (p > max_p) max_p = p;
                        }
                    }
                    if (max_p > sticky[b]) sticky[b] = std.math.clamp(max_p, 0.0, 1.0);
                }
            }
        }
    }
    // 4b. Post-selection forward cross-layer sticky update (decayed ONCE on `layer_ord == 0`, then monotonic max across layers).
    if (xlayer_sticky_opt) |xl| {
        if (cfg.xlayer_alpha > 0.0) {
            const lim = @min(elig_blocks, xl.len);
            if (decay_xlayer) {
                for (0..lim) |m| {
                    const x_prev = if (std.math.isFinite(xl[m]) and xl[m] > 0.0) xl[m] else 0.0;
                    xl[m] = std.math.clamp(cfg.sticky_gamma * x_prev, 0.0, 1.0);
                }
            }
            for (0..shortlist_count) |j| {
                if (cfg.sticky_resident_only and !valid_cand[j]) continue;
                const b = shortlist_blocks[j];
                if (b < lim) {
                    var max_p: f32 = 0.0;
                    if (need_orig_sticky_dist) {
                        max_p = sticky_max_p[j];
                    } else {
                        for (0..n_heads) |h| {
                            const p = probs[h * shortlist_count + j];
                            if (p > max_p) max_p = p;
                        }
                    }
                    const cur = if (std.math.isFinite(xl[b]) and xl[b] > 0.0) std.math.clamp(xl[b], 0.0, 1.0) else 0.0;
                    const cl_p = std.math.clamp(max_p, 0.0, 1.0);
                    xl[b] = @max(cur, cl_p);
                }
            }
        }
    }

    // 5. Sort `(out_selected_blocks, out_selected_slots)` ascending by `blk_id` (insertion sort; K <= 64).
    var i: usize = 1;
    while (i < chosen_k) : (i += 1) {
        const kb = out_selected_blocks[i];
        const ks = out_selected_slots[i];
        var j = i;
        while (j > 0 and out_selected_blocks[j - 1] > kb) : (j -= 1) {
            out_selected_blocks[j] = out_selected_blocks[j - 1];
            out_selected_slots[j] = out_selected_slots[j - 1];
        }
        out_selected_blocks[j] = kb;
        out_selected_slots[j] = ks;
    }

    var resident_k: usize = 0;
    for (0..chosen_k) |ci| {
        if (out_selected_slots[ci] != INVALID_CKV_SLOT) {
            resident_k += 1;
            if (out_selected_bitset_opt) |bs| {
                const b = out_selected_blocks[ci];
                const word = b >> 5;
                if (word < bs.len) {
                    bs[word] |= (@as(u32, 1) << @as(u5, @truncate(b & 31)));
                }
            }
        }
    }

    var final_cov: f64 = 0.0;
    for (0..n_heads) |h| final_cov += @as(f64, w_arr[h]) * @as(f64, cov[h]);

    return .{
        .chosen_k = chosen_k,
        .resident_k = resident_k,
        .adaptive_stopped = adaptive_stopped,
        .budget_saturated = (chosen_k >= k_cap and !adaptive_stopped),
        .coverage_value = final_cov,
        .normalized_coverage = final_cov / @as(f64, denom),
    };
}

/// Complete CPU reference for Option G2-B two-stage routing (Stage 1 -> Shortlist -> Stage 2 -> Submodular Top-K).
pub fn cpuRouteOptionG2B(
    allocator: std.mem.Allocator,
    q: []const f32,
    extrema: *const CertifiedExtremaI8Store,
    ckv_keys: *const CompressedKeyI8Store,
    block_to_ckv_slot: []const u32,
    block_mask_opt: ?[]const u32,
    elig_blocks: usize,
    n_heads: usize,
    head_weights_opt: ?[]const f32,
    cfg: RouterP6Config,
    out_selected_blocks: []u32,
    out_selected_slots: []u32,
    out_selected_bitset_opt: ?[]u32,
) RouterP6Error!SubmodularSelectionResult {
    return cpuRouteOptionG2BSticky(
        allocator,
        q,
        extrema,
        ckv_keys,
        block_to_ckv_slot,
        block_mask_opt,
        null,
        elig_blocks,
        n_heads,
        head_weights_opt,
        cfg,
        out_selected_blocks,
        out_selected_slots,
        out_selected_bitset_opt,
    );
}

/// Complete CPU reference for Option G2-B with optional strictly causal per-layer sticky persistence.
pub fn cpuRouteOptionG2BSticky(
    allocator: std.mem.Allocator,
    q: []const f32,
    extrema: *const CertifiedExtremaI8Store,
    ckv_keys: *const CompressedKeyI8Store,
    block_to_ckv_slot: []const u32,
    block_mask_opt: ?[]const u32,
    sticky_scores_opt: ?[]f32,
    elig_blocks: usize,
    n_heads: usize,
    head_weights_opt: ?[]const f32,
    cfg: RouterP6Config,
    out_selected_blocks: []u32,
    out_selected_slots: []u32,
    out_selected_bitset_opt: ?[]u32,
) RouterP6Error!SubmodularSelectionResult {
    return cpuRouteOptionG2BStickyXlayer(
        allocator,
        q,
        extrema,
        ckv_keys,
        block_to_ckv_slot,
        block_mask_opt,
        sticky_scores_opt,
        null,
        false,
        elig_blocks,
        n_heads,
        head_weights_opt,
        cfg,
        out_selected_blocks,
        out_selected_slots,
        out_selected_bitset_opt,
    );
}

/// Complete CPU reference for Option G2-B with optional per-layer sticky AND forward cross-layer sticky.
/// Pass `is_first_layer = true` on `layer_ord == 0` (decays `xlayer_sticky_opt` once per step) and
/// `false` on `layer_ord > 0` (inherits lag-0 forward hits from earlier layers at full `xlayer_alpha`).
pub fn cpuRouteOptionG2BStickyXlayer(
    allocator: std.mem.Allocator,
    q: []const f32,
    extrema: *const CertifiedExtremaI8Store,
    ckv_keys: *const CompressedKeyI8Store,
    block_to_ckv_slot: []const u32,
    block_mask_opt: ?[]const u32,
    sticky_scores_opt: ?[]f32,
    xlayer_sticky_opt: ?[]f32,
    is_first_layer: bool,
    elig_blocks: usize,
    n_heads: usize,
    head_weights_opt: ?[]const f32,
    cfg: RouterP6Config,
    out_selected_blocks: []u32,
    out_selected_slots: []u32,
    out_selected_bitset_opt: ?[]u32,
) RouterP6Error!SubmodularSelectionResult {
    try cfg.validate();
    if (elig_blocks == 0) {
        if (out_selected_bitset_opt) |bs| @memset(bs, 0);
        return .{};
    }
    if (elig_blocks > extrema.num_blocks) return error.DimensionMismatch;

    const s1_scores = try allocator.alloc(f32, n_heads * elig_blocks);
    defer allocator.free(s1_scores);
    try cpuStage1ScoreExtremaI8(
        q,
        extrema.k_min_i8,
        extrema.k_max_i8,
        extrema.scales,
        elig_blocks,
        extrema.block_size,
        extrema.subblock_count,
        n_heads,
        extrema.n_kv_heads,
        extrema.head_dim,
        s1_scores,
    );

    const l_cap = cfg.effectiveShortlistCap(elig_blocks);
    const sl_out_cap = if (cfg.shortlist_resident_backfill)
        @min(elig_blocks, @min(l_cap * 2, MAX_STAGE1_SHORTLIST))
    else
        l_cap;
    var sl_blocks: [MAX_STAGE1_SHORTLIST]u32 = @splat(0);
    var sl_slots: [MAX_STAGE1_SHORTLIST]u32 = @splat(INVALID_CKV_SLOT);
    const sl_cnt = try cpuStage1SelectShortlistStickyXlayerOpts(
        allocator,
        s1_scores,
        block_to_ckv_slot,
        block_mask_opt,
        if (sticky_scores_opt) |s| s else null,
        if (cfg.sticky_beta > 0.0 or cfg.xlayer_alpha > 0.0) cfg.sticky_gamma else 0.0,
        if (xlayer_sticky_opt) |x| x else null,
        cfg.xlayer_alpha,
        !is_first_layer,
        elig_blocks,
        n_heads,
        l_cap,
        cfg.pin_sink_blocks,
        cfg.shortlist_resident_backfill,
        sl_out_cap,
        sl_blocks[0..sl_out_cap],
        sl_slots[0..sl_out_cap],
    );

    const s2_scores = try allocator.alloc(f32, n_heads * sl_out_cap);
    defer allocator.free(s2_scores);
    @memset(s2_scores, -std.math.inf(f32));
    try cpuStage2ScoreShortlistCkvI8(
        q,
        ckv_keys.k_i8,
        ckv_keys.k_scales,
        s1_scores,
        sl_blocks[0..sl_cnt],
        sl_slots[0..sl_cnt],
        sl_cnt,
        sl_out_cap,
        elig_blocks,
        extrema.block_size,
        n_heads,
        extrema.n_kv_heads,
        extrema.head_dim,
        cfg.evicted_slack_bias,
        s2_scores,
    );

    return cpuSelectSubmodularTopKStickyXlayer(
        allocator,
        s2_scores,
        sl_blocks[0..sl_cnt],
        sl_slots[0..sl_cnt],
        sl_cnt,
        sl_out_cap,
        elig_blocks,
        n_heads,
        head_weights_opt,
        sticky_scores_opt,
        xlayer_sticky_opt,
        is_first_layer,
        cfg,
        out_selected_blocks,
        out_selected_slots,
        out_selected_bitset_opt,
    );
}

/// Exact FP64 CPU reference for GPU-side slot-indirect INT8 recall + bitset-disjoint L0/indexed background SDPA
/// (`causal_sdpa_swa_ckv_i8_bg_indirect_f32` in `kernels/photon_ops.metal`).
pub fn cpuCausalSdpaSwaCkvI8BgIndirect(
    allocator: std.mem.Allocator,
    q: []const f32,
    k_pref: []const f32,
    v_pref: []const f32,
    k_ckv_i8: []const i8,
    v_ckv_i8: []const i8,
    k_ckv_scales: []const f32,
    v_ckv_scales: []const f32,
    selected_slots: []const u32,
    chosen_k: usize,
    k_ring: []const f32,
    v_ring: []const f32,
    k_bg: []const f32,
    v_bg: []const f32,
    bg_log_w: []const f32,
    bg_node_ids: []const u32,
    selected_bitset: []const u32,
    prefix_len: usize,
    elig_blocks: usize,
    bg_count: usize,
    bg_use_l0_bitset: bool,
    bg_l0_log_w: f32,
    block_size: usize,
    swa_window: usize,
    start_tok_pos: usize,
    ring_cap: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) ![]f32 {
    const out = try allocator.alloc(f32, n_heads * head_dim);
    errdefer allocator.free(out);
    const kv_stride = n_kv_heads * head_dim;
    const gsize = n_heads / n_kv_heads;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const q_start: usize = if (start_tok_pos > swa_window) start_tok_pos - swa_window else 0;
    const tok_keys = start_tok_pos - q_start + 1;

    const acc = try allocator.alloc(f64, head_dim);
    defer allocator.free(acc);

    for (0..n_heads) |h| {
        const kh = h / gsize;
        const qv = q[h * head_dim .. (h + 1) * head_dim];
        var m_max: f64 = -std.math.inf(f64);
        var sum_w: f64 = 0.0;
        @memset(acc, 0.0);

        const updateOnline = struct {
            fn apply(
                score: f64,
                v_row_f32: ?[]const f32,
                v_row_i8: ?[]const i8,
                v_scale: f64,
                hd: usize,
                m_ptr: *f64,
                s_ptr: *f64,
                a_buf: []f64,
            ) void {
                if (s_ptr.* == 0.0) {
                    m_ptr.* = score;
                    s_ptr.* = 1.0;
                    if (v_row_f32) |vf| {
                        for (0..hd) |d| a_buf[d] = vf[d];
                    } else if (v_row_i8) |vi| {
                        for (0..hd) |d| a_buf[d] = @as(f64, @floatFromInt(vi[d])) * v_scale;
                    }
                } else {
                    const nm = @max(m_ptr.*, score);
                    const r = @exp(m_ptr.* - nm);
                    const w = @exp(score - nm);
                    s_ptr.* = s_ptr.* * r + w;
                    if (v_row_f32) |vf| {
                        for (0..hd) |d| a_buf[d] = a_buf[d] * r + w * @as(f64, vf[d]);
                    } else if (v_row_i8) |vi| {
                        for (0..hd) |d| a_buf[d] = a_buf[d] * r + w * (@as(f64, @floatFromInt(vi[d])) * v_scale);
                    }
                    m_ptr.* = nm;
                }
            }
        }.apply;

        // 1. Prefix
        for (0..prefix_len) |pi| {
            const base = pi * kv_stride + kh * head_dim;
            var dot: f64 = 0.0;
            for (0..head_dim) |d| dot += @as(f64, qv[d]) * @as(f64, k_pref[base + d]);
            updateOnline(dot * scale, v_pref[base .. base + head_dim], null, 1.0, head_dim, &m_max, &sum_w, acc);
        }
        // 2. Indirect resident INT8 exact recalls
        for (0..chosen_k) |bi| {
            const slot = selected_slots[bi];
            if (slot == INVALID_CKV_SLOT) continue;
            for (0..block_size) |s| {
                const row = @as(usize, slot) * block_size + s;
                const base = row * kv_stride + kh * head_dim;
                const sk: f64 = k_ckv_scales[row * n_kv_heads + kh];
                const sv: f64 = v_ckv_scales[row * n_kv_heads + kh];
                var dot: f64 = 0.0;
                for (0..head_dim) |d| dot += @as(f64, qv[d]) * (@as(f64, @floatFromInt(k_ckv_i8[base + d])) * sk);
                updateOnline(dot * scale, null, v_ckv_i8[base .. base + head_dim], sv, head_dim, &m_max, &sum_w, acc);
            }
        }
        // 3. Exact local SWA ring
        for (0..tok_keys) |ti| {
            const pos = q_start + ti;
            const slot = if (ring_cap == 0) pos else (pos % ring_cap);
            const base = slot * kv_stride + kh * head_dim;
            var dot: f64 = 0.0;
            for (0..head_dim) |d| dot += @as(f64, qv[d]) * @as(f64, k_ring[base + d]);
            updateOnline(dot * scale, v_ring[base .. base + head_dim], null, 1.0, head_dim, &m_max, &sum_w, acc);
        }
        // 4. Disjoint background summary (either L0 bitset-masked or explicit indexed frontier)
        if (bg_use_l0_bitset) {
            for (0..elig_blocks) |m| {
                const word = m >> 5;
                if (word < selected_bitset.len and (selected_bitset[word] & (@as(u32, 1) << @as(u5, @truncate(m & 31)))) != 0) {
                    continue;
                }
                const base = m * kv_stride + kh * head_dim;
                var dot: f64 = 0.0;
                for (0..head_dim) |d| dot += @as(f64, qv[d]) * @as(f64, k_bg[base + d]);
                updateOnline(dot * scale + @as(f64, bg_l0_log_w), v_bg[base .. base + head_dim], null, 1.0, head_dim, &m_max, &sum_w, acc);
            }
        } else {
            for (0..bg_count) |fi| {
                const lw = bg_log_w[fi];
                if (lw < -1.0e19) continue;
                const nid: usize = bg_node_ids[fi];
                const base = nid * kv_stride + kh * head_dim;
                var dot: f64 = 0.0;
                for (0..head_dim) |d| dot += @as(f64, qv[d]) * @as(f64, k_bg[base + d]);
                updateOnline(dot * scale + @as(f64, lw), v_bg[base .. base + head_dim], null, 1.0, head_dim, &m_max, &sum_w, acc);
            }
        }

        const inv_s = if (sum_w > 0.0) 1.0 / sum_w else 0.0;
        for (0..head_dim) |d| {
            out[h * head_dim + d] = @floatCast(acc[d] * inv_s);
        }
    }
    return out;
}


/// CPU reference for Phase VII (G4 §6.1) variance-ranked selective 16-child background frontier
/// expansion (`p6_expand_bg_frontier_f32` in `kernels/photon_ops.metal`).
/// Strictly preserves disjoint cover and total token weight (`bg_cnt + 15 <= bg_out_cap`).
pub fn cpuExpandBgFrontier(
    block_scores: []const f32,
    bg_node_ids: []u32,
    bg_log_w: []f32,
    bg_base_cnt: usize,
    elig_blocks: usize,
    l1_base: usize,
    l2_base: usize,
    l3_base: usize,
    bg_out_cap: usize,
    expand_budget: usize,
) usize {
    const cap = @min(bg_out_cap, @min(bg_node_ids.len, bg_log_w.len));
    var cur_cnt = @min(bg_base_cnt, cap);
    if (l1_base == 0 or expand_budget < 15 or elig_blocks == 0 or cur_cnt == 0 or cur_cnt + 15 > cap) {
        return cur_cnt;
    }
    const max_exp = @min(expand_budget / 15, (cap - cur_cnt) / 15);
    const log16: f32 = 2.7725887222;

    for (0..max_exp) |_| {
        if (cur_cnt + 15 > cap) break;
        var best_v: f32 = -1.0;
        var best_n: u32 = std.math.maxInt(u32);
        var best_i: ?usize = null;

        for (0..cur_cnt) |idx| {
            const nid = bg_node_ids[idx];
            if (nid < l1_base) continue;
            var l0_base: usize = 0;
            var child_span: usize = 1;
            if (l3_base > 0 and nid >= l3_base) {
                l0_base = (@as(usize, nid) - l3_base) << 12;
                child_span = 256;
            } else if (l2_base > 0 and nid >= l2_base) {
                l0_base = (@as(usize, nid) - l2_base) << 8;
                child_span = 16;
            } else {
                l0_base = (@as(usize, nid) - l1_base) << 4;
                child_span = 1;
            }

            var sum_x: f32 = 0.0;
            var sum_x2: f32 = 0.0;
            for (0..16) |c| {
                const b_lo = l0_base + c * child_span;
                const b_hi = @min(b_lo + child_span, @min(elig_blocks, block_scores.len));
                var xc: f32 = 0.0;
                if (b_lo < b_hi) {
                    for (b_lo..b_hi) |b| {
                        const s = block_scores[b];
                        if (std.math.isFinite(s) and s > xc) xc = s;
                    }
                }
                sum_x += xc;
                sum_x2 += xc * xc;
            }
            const mean_x = sum_x * 0.0625;
            const var_x = @max(@as(f32, 0.0), sum_x2 * 0.0625 - mean_x * mean_x);
            if (var_x > 0.0) {
                const better = (best_i == null) or
                    (var_x > best_v) or
                    (var_x == best_v and (nid < best_n or (nid == best_n and idx < best_i.?)));
                if (better) {
                    best_v = var_x;
                    best_n = nid;
                    best_i = idx;
                }
            }
        }

        const bi = best_i orelse break;
        if (best_v <= 0.0) break;

        const child_base: u32 = if (l3_base > 0 and best_n >= l3_base)
            @intCast(l2_base + ((@as(usize, best_n) - l3_base) << 4))
        else if (l2_base > 0 and best_n >= l2_base)
            @intCast(l1_base + ((@as(usize, best_n) - l2_base) << 4))
        else
            @intCast((@as(usize, best_n) - l1_base) << 4);

        const child_lw = bg_log_w[bi] - log16;
        bg_node_ids[bi] = child_base;
        bg_log_w[bi] = child_lw;
        for (1..16) |c| {
            bg_node_ids[cur_cnt + c - 1] = child_base + @as(u32, @intCast(c));
            bg_log_w[cur_cnt + c - 1] = child_lw;
        }
        cur_cnt += 15;
    }

    return cur_cnt;
}
