const std = @import("std");

pub const RouterError = error{
    InvalidConfig,
    InvalidBlockLength,
    DimensionMismatch,
    NonCausalStep,
    InvalidEligibleRange,
    InvalidBudgetConfig,
    EmptyQueryPool,
    IncompatibleHeadGeometry,
    OutputBufferTooSmall,
    Overflow,
} || std.mem.Allocator.Error;

/// How quantization error margins are handled in the upper-bound logit scorer.
pub const QuantBoundMode = enum(u8) {
    /// Unquantized FP32 extrema (`eps_q = 0`), mathematically strict upper bound.
    exact_f32 = 0,
    /// Strict per-coordinate quantization error margin: adds `scale * eps_q * ||q||_1`.
    /// Valid whenever `|k_hat_j - k_j| <= eps_q` for all coordinates `j`.
    strict_coord_margin = 1,
    /// Strict additive logit margin: adds `eps_q` directly to the scaled logit upper bound.
    strict_logit_margin = 2,
    /// Quantized extrema without error padding; explicitly flagged as non-strict heuristic.
    heuristic_quantized = 3,

    pub fn isStrictUpperBound(self: QuantBoundMode) bool {
        return self != .heuristic_quantized;
    }
};

pub const QuantBoundConfig = struct {
    mode: QuantBoundMode = .exact_f32,
    eps_q: f64 = 0.0,
};

/// Multi-head GQA aggregation policy across `n_heads` query heads mapped to `n_kv_heads`.
pub const HeadAggregation = enum(u8) {
    /// Maximum across query heads (preserves upper-bound property for needle detection).
    max_head = 0,
    /// Arithmetic mean across query heads.
    mean_head = 1,
    /// Temperature-scaled log-mean-exp across query heads.
    lse_head = 2,
};

/// Controlled ablation scoring/fusion policies for Phase V G3 routing.
pub const ScoringPolicy = enum(u8) {
    /// Current query extrema upper bound `U_u(q_t)`.
    single_query_extrema = 0,
    /// Phase IV baseline: current query dot mean key centroid `L_u(q_t)`.
    mean_key_centroid = 1,
    /// Causal query pool max extrema `max_{q in Q_t} U_u(q)`.
    pool_max_extrema = 2,
    /// Causal query pool smooth log-mean-exp `tau * log((1/|Q_t|) sum exp(U_u(q)/tau))`.
    pool_lse_extrema = 3,
    /// Mass upper bound `log(n_u) + U_u(q_t)`.
    mass_upper_bound = 4,
    /// Peak needle upper bound `U_u(q_t)` (explicit comparison against `mass_upper_bound`).
    peak_needle_bound = 5,
    /// Coarse extrema expansion to candidate leaves, then finer extrema/centroid rerank.
    two_stage_rerank = 6,
};

/// Priority-queue driver for best-first hierarchical refinement.
pub const PriorityMetric = enum(u8) {
    /// Drive expansion by the active `ScoringPolicy` score directly.
    score = 0,
    /// Drive expansion by log upper mass `log(n_u) + U_u(q)`.
    mass_upper_bound = 1,
    /// Drive expansion by log upper-minus-lower mass gap `log(n_u * (exp(U_u) - exp(L_u)))`.
    upper_lower_mass_gap = 2,
    /// Drive expansion by logit uncertainty width `U_u(q) - L_u(q)`.
    logit_uncertainty = 3,
};

pub const BudgetHitReason = enum(u8) {
    none = 0,
    adaptive_threshold = 1,
    k_max = 2,
    v_max = 3,
    m_max = 4,
    exhausted_tree = 5,
};

pub const NodeRef = struct {
    level: u8,
    index: u32,
};

pub const NodeBounds = struct {
    upper_logit: f64,
    lower_logit: f64,
    log_mass_upper: f64,
    log_mass_lower: f64,
    log_mass_gap: f64,
    is_strict_upper_bound: bool,
};

pub const BgFrontierNode = struct {
    level: u8,
    node_index: u32,
    blk_start: u32,
    blk_end: u32,
    tok_start: u32,
    tok_end: u32,
    token_count: u32,
    log_weight: f32,
    upper_logit: f32,
    lower_logit: f32,
    score: f32,
    scored: bool,
};

pub const RefinementConfig = struct {
    policy: ScoringPolicy = .single_query_extrema,
    priority_metric: PriorityMetric = .score,
    head_agg: HeadAggregation = .max_head,
    head_lse_tau: f64 = 1.0,
    quant_bound: QuantBoundConfig = .{},
    pool_lse_tau: f64 = 1.0,
    /// Blend weight in `[0, 1]` for `.two_stage_rerank`: `alpha * U + (1 - alpha) * L`.
    rerank_alpha: f64 = 0.5,
    /// Candidate leaf pool size for `.two_stage_rerank` (0 = auto `max(2 * k_max, k_max + 4)`).
    rerank_candidate_k: usize = 0,
    /// Hard budget on ALL visited/scored tree nodes.
    v_max: usize = 1024,
    /// Minimum exact recalled blocks before adaptive-K early stopping may trigger.
    k_min: usize = 0,
    /// Hard budget on selected exact recalled blocks.
    k_max: usize = 16,
    /// Hard budget on emitted background summary nodes (enforced whenever `m_max >= min_disjoint_cover`).
    m_max: usize = 64,
    /// Conservative upper-mass-fraction stopping threshold in `(0, 1)`; `<= 0` disables early stopping.
    adaptive_mass_threshold: f64 = 0.0,
    /// Optional known exact log-partition mass (e.g. local SWA window + pinned sink).
    initial_exact_log_z: f64 = -std.math.inf(f64),
    /// Optional exact per-block `logsumexp` masses (length >= `elig_blocks`).
    /// When null, `Z_E` conservatively accumulates the Jensen lower bound `log(n_b) + L_b(q)`.
    exact_block_log_z: ?[]const f64 = null,
    /// Optional causal step ceiling for queries in `CausalQueryPool` (null = all queries in pool).
    max_query_step: ?u64 = null,
    /// Optional additive bias applied to emitted `BgFrontierNode.log_weight`.
    bg_log_w_bias: f32 = 0.0,
    /// When true, continue refining background summary nodes after `k_max` exact blocks are chosen.
    refine_bg_after_k_max: bool = false,
};

pub const RefinementResult = struct {
    visited_nodes: usize = 0,
    emitted_bg_nodes: usize = 0,
    selected_exact_blocks: usize = 0,
    covered_eligible_tokens: usize = 0,
    upper_mass_fraction: f64 = 0.0,
    exact_log_z: f64 = -std.math.inf(f64),
    frontier_upper_log_z: f64 = -std.math.inf(f64),
    budget_hit_reason: BudgetHitReason = .none,
    is_strict_upper_bound: bool = true,
};

/// Actual Qwen3.8 attention logit scale `1 / sqrt(d_h)`.
pub fn attentionScale(head_dim: usize) f64 {
    std.debug.assert(head_dim > 0);
    return 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
}

pub fn logAddExp(a: f64, b: f64) f64 {
    if (std.math.isNegativeInf(a)) return b;
    if (std.math.isNegativeInf(b)) return a;
    if (std.math.isPositiveInf(a) or std.math.isPositiveInf(b)) return std.math.inf(f64);
    const m = @max(a, b);
    const d = -@abs(a - b);
    return m + std.math.log1p(@exp(d));
}

pub fn computeUpperMassFraction(exact_log_z: f64, frontier_upper_log_z: f64) f64 {
    if (std.math.isNegativeInf(frontier_upper_log_z)) return 0.0;
    if (std.math.isPositiveInf(frontier_upper_log_z)) return 1.0;
    if (std.math.isNegativeInf(exact_log_z)) return 1.0;
    if (std.math.isPositiveInf(exact_log_z)) return 0.0;
    const diff = frontier_upper_log_z - exact_log_z;
    if (diff >= 0.0) {
        return 1.0 / (1.0 + @exp(-diff));
    } else {
        const e = @exp(diff);
        return e / (1.0 + e);
    }
}

pub fn computeLogMassGap(token_count: usize, upper_logit: f64, lower_logit: f64) f64 {
    if (token_count == 0) return -std.math.inf(f64);
    const log_n = @log(@as(f64, @floatFromInt(token_count)));
    if (!(upper_logit > lower_logit + 1.0e-15)) return -std.math.inf(f64);
    const neg_delta = lower_logit - upper_logit; // < 0
    const one_minus = -std.math.expm1(neg_delta); // 1 - exp(L - U) > 0
    if (!(one_minus > 0.0)) return -std.math.inf(f64);
    return log_n + upper_logit + @log(one_minus);
}

/// Exact weighted merge of two node summaries (`n = n_a + n_b`, `mu = (n_a*mu_a + n_b*mu_b)/n`).
pub fn exactWeightedMerge(
    n_a: u32,
    k_min_a: []const f32,
    k_max_a: []const f32,
    mu_k_a: []const f32,
    mu_v_a: []const f32,
    n_b: u32,
    k_min_b: []const f32,
    k_max_b: []const f32,
    mu_k_b: []const f32,
    mu_v_b: []const f32,
    out_k_min: []f32,
    out_k_max: []f32,
    out_mu_k: []f32,
    out_mu_v: []f32,
) RouterError!u32 {
    const dim = k_min_a.len;
    if (k_max_a.len != dim or mu_k_a.len != dim or mu_v_a.len != dim or
        k_min_b.len != dim or k_max_b.len != dim or mu_k_b.len != dim or mu_v_b.len != dim or
        out_k_min.len != dim or out_k_max.len != dim or out_mu_k.len != dim or out_mu_v.len != dim)
    {
        return error.DimensionMismatch;
    }
    const n_tot: u32 = std.math.add(u32, n_a, n_b) catch return error.Overflow;
    if (n_tot == 0) {
        @memset(out_k_min, 0.0);
        @memset(out_k_max, 0.0);
        @memset(out_mu_k, 0.0);
        @memset(out_mu_v, 0.0);
        return 0;
    }
    if (n_a == 0) {
        @memcpy(out_k_min, k_min_b);
        @memcpy(out_k_max, k_max_b);
        @memcpy(out_mu_k, mu_k_b);
        @memcpy(out_mu_v, mu_v_b);
        return n_b;
    }
    if (n_b == 0) {
        @memcpy(out_k_min, k_min_a);
        @memcpy(out_k_max, k_max_a);
        @memcpy(out_mu_k, mu_k_a);
        @memcpy(out_mu_v, mu_v_a);
        return n_a;
    }
    const wa: f64 = @floatFromInt(n_a);
    const wb: f64 = @floatFromInt(n_b);
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(n_tot));
    for (0..dim) |j| {
        out_k_min[j] = @min(k_min_a[j], k_min_b[j]);
        out_k_max[j] = @max(k_max_a[j], k_max_b[j]);
        out_mu_k[j] = @floatCast((wa * @as(f64, mu_k_a[j]) + wb * @as(f64, mu_k_b[j])) * inv_n);
        out_mu_v[j] = @floatCast((wa * @as(f64, mu_v_a[j]) + wb * @as(f64, mu_v_b[j])) * inv_n);
    }
    return n_tot;
}

/// Variable-height post-RoPE key extrema & mean K/V summary tree over blocks of size `B`.
pub const ExtremaSummaryTree = struct {
    pub const NodeView = struct {
        level: u8,
        index: u32,
        blk_start: u32,
        blk_end: u32,
        tok_start: u32,
        tok_end: u32,
        token_count: u32,
        k_min: []const f32,
        k_max: []const f32,
        mu_k: []const f32,
        mu_v: []const f32,
    };

    const TreeLevel = struct {
        count: usize = 0,
        k_min: std.ArrayList(f32) = .empty,
        k_max: std.ArrayList(f32) = .empty,
        mu_k: std.ArrayList(f32) = .empty,
        mu_v: std.ArrayList(f32) = .empty,
        token_counts: std.ArrayList(u32) = .empty,
        blk_starts: std.ArrayList(u32) = .empty,
        blk_ends: std.ArrayList(u32) = .empty,
        tok_starts: std.ArrayList(u32) = .empty,
        tok_ends: std.ArrayList(u32) = .empty,

        fn deinit(self: *TreeLevel, allocator: std.mem.Allocator) void {
            self.k_min.deinit(allocator);
            self.k_max.deinit(allocator);
            self.mu_k.deinit(allocator);
            self.mu_v.deinit(allocator);
            self.token_counts.deinit(allocator);
            self.blk_starts.deinit(allocator);
            self.blk_ends.deinit(allocator);
            self.tok_starts.deinit(allocator);
            self.tok_ends.deinit(allocator);
            self.count = 0;
        }

        fn ensureSlot(self: *TreeLevel, allocator: std.mem.Allocator, idx: usize, kv_dim: usize) !void {
            while (self.count <= idx) {
                try self.k_min.appendNTimes(allocator, 0.0, kv_dim);
                try self.k_max.appendNTimes(allocator, 0.0, kv_dim);
                try self.mu_k.appendNTimes(allocator, 0.0, kv_dim);
                try self.mu_v.appendNTimes(allocator, 0.0, kv_dim);
                try self.token_counts.append(allocator, 0);
                try self.blk_starts.append(allocator, 0);
                try self.blk_ends.append(allocator, 0);
                try self.tok_starts.append(allocator, 0);
                try self.tok_ends.append(allocator, 0);
                self.count += 1;
            }
        }
    };

    allocator: std.mem.Allocator,
    fanout: usize,
    block_size: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    levels: std.ArrayList(TreeLevel) = .empty,
    total_tokens: usize = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        fanout: usize,
        block_size: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) RouterError!ExtremaSummaryTree {
        if (fanout < 2 or block_size == 0 or n_kv_heads == 0 or head_dim == 0) {
            return error.InvalidConfig;
        }
        const kv_dim = std.math.mul(usize, n_kv_heads, head_dim) catch return error.Overflow;
        return .{
            .allocator = allocator,
            .fanout = fanout,
            .block_size = block_size,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .kv_dim = kv_dim,
        };
    }

    pub fn deinit(self: *ExtremaSummaryTree) void {
        for (self.levels.items) |*lvl| lvl.deinit(self.allocator);
        self.levels.deinit(self.allocator);
        self.total_tokens = 0;
    }

    pub fn reset(self: *ExtremaSummaryTree) void {
        for (self.levels.items) |*lvl| lvl.deinit(self.allocator);
        self.levels.clearRetainingCapacity();
        self.total_tokens = 0;
    }

    pub fn height(self: *const ExtremaSummaryTree) usize {
        return self.levels.items.len;
    }

    pub fn leafCount(self: *const ExtremaSummaryTree) usize {
        if (self.levels.items.len == 0) return 0;
        return self.levels.items[0].count;
    }

    pub fn levelCount(self: *const ExtremaSummaryTree, level: usize) usize {
        if (level >= self.levels.items.len) return 0;
        return self.levels.items[level].count;
    }

    pub fn spanBlocksAtLevel(self: *const ExtremaSummaryTree, level: usize) RouterError!usize {
        var span: usize = 1;
        for (0..level) |_| {
            span = std.math.mul(usize, span, self.fanout) catch return error.Overflow;
        }
        return span;
    }

    pub fn nodeView(self: *const ExtremaSummaryTree, ref: NodeRef) NodeView {
        const lvl = &self.levels.items[ref.level];
        const idx: usize = ref.index;
        std.debug.assert(idx < lvl.count);
        const off = idx * self.kv_dim;
        return .{
            .level = ref.level,
            .index = ref.index,
            .blk_start = lvl.blk_starts.items[idx],
            .blk_end = lvl.blk_ends.items[idx],
            .tok_start = lvl.tok_starts.items[idx],
            .tok_end = lvl.tok_ends.items[idx],
            .token_count = lvl.token_counts.items[idx],
            .k_min = lvl.k_min.items[off .. off + self.kv_dim],
            .k_max = lvl.k_max.items[off .. off + self.kv_dim],
            .mu_k = lvl.mu_k.items[off .. off + self.kv_dim],
            .mu_v = lvl.mu_v.items[off .. off + self.kv_dim],
        };
    }

    /// Appends one leaf block (full `n_tokens == block_size` or partial tail `1 <= n_tokens < block_size`)
    /// with post-RoPE keys `[n_tokens, n_kv_heads * head_dim]` and values `[n_tokens, n_kv_heads * head_dim]`.
    pub fn appendBlock(
        self: *ExtremaSummaryTree,
        keys: []const f32,
        values: []const f32,
        n_tokens: usize,
    ) RouterError!u32 {
        if (n_tokens == 0 or n_tokens > self.block_size) return error.InvalidBlockLength;
        const expected = std.math.mul(usize, n_tokens, self.kv_dim) catch return error.Overflow;
        if (keys.len != expected or values.len != expected) return error.DimensionMismatch;

        if (self.levels.items.len == 0) {
            try self.levels.append(self.allocator, .{});
        }

        const blk_idx = self.levels.items[0].count;
        try self.levels.items[0].ensureSlot(self.allocator, blk_idx, self.kv_dim);

        const off = blk_idx * self.kv_dim;
        const dst_kmin = self.levels.items[0].k_min.items[off .. off + self.kv_dim];
        const dst_kmax = self.levels.items[0].k_max.items[off .. off + self.kv_dim];
        const dst_muk = self.levels.items[0].mu_k.items[off .. off + self.kv_dim];
        const dst_muv = self.levels.items[0].mu_v.items[off .. off + self.kv_dim];

        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(n_tokens));
        for (0..self.kv_dim) |d| {
            var mn: f32 = keys[d];
            var mx: f32 = keys[d];
            var sk: f64 = @as(f64, keys[d]);
            var sv: f64 = @as(f64, values[d]);
            for (1..n_tokens) |t| {
                const kv_off = t * self.kv_dim + d;
                const kv = keys[kv_off];
                if (kv < mn) mn = kv;
                if (kv > mx) mx = kv;
                sk += @as(f64, kv);
                sv += @as(f64, values[kv_off]);
            }
            dst_kmin[d] = mn;
            dst_kmax[d] = mx;
            dst_muk[d] = @floatCast(sk * inv_n);
            dst_muv[d] = @floatCast(sv * inv_n);
        }

        const tok_start: u32 = @intCast(self.total_tokens);
        const tok_end: u32 = @intCast(self.total_tokens + n_tokens);
        self.levels.items[0].token_counts.items[blk_idx] = @intCast(n_tokens);
        self.levels.items[0].blk_starts.items[blk_idx] = @intCast(blk_idx);
        self.levels.items[0].blk_ends.items[blk_idx] = @intCast(blk_idx + 1);
        self.levels.items[0].tok_starts.items[blk_idx] = tok_start;
        self.levels.items[0].tok_ends.items[blk_idx] = tok_end;
        self.total_tokens += n_tokens;

        // Propagate upward across variable-height ancestor chain, growing height when top level > 1.
        var cur_idx = blk_idx;
        var lvl: usize = 1;
        while (true) : (lvl += 1) {
            const child_count = self.levels.items[lvl - 1].count;
            if (child_count <= 1) break;
            if (self.levels.items.len <= lvl) {
                try self.levels.append(self.allocator, .{});
                // Populate all existing parent groups for this newly created level.
                const n_parents = (child_count + self.fanout - 1) / self.fanout;
                try self.levels.items[lvl].ensureSlot(self.allocator, n_parents - 1, self.kv_dim);
                for (0..n_parents) |p| {
                    self.recomputeParentFromChildren(lvl, p);
                }
            } else {
                const p_idx = cur_idx / self.fanout;
                try self.levels.items[lvl].ensureSlot(self.allocator, p_idx, self.kv_dim);
                self.recomputeParentFromChildren(lvl, p_idx);
            }
            cur_idx /= self.fanout;
        }

        return @intCast(blk_idx);
    }

    /// Appends an arbitrary-length sequence of post-RoPE keys/values, partitioning into
    /// full blocks of size `block_size` and at most one partial tail block (`n_u < block_size`).
    pub fn appendTokens(
        self: *ExtremaSummaryTree,
        keys: []const f32,
        values: []const f32,
        n_tokens: usize,
    ) RouterError!usize {
        const expected = std.math.mul(usize, n_tokens, self.kv_dim) catch return error.Overflow;
        if (keys.len != expected or values.len != expected) return error.DimensionMismatch;
        var pos: usize = 0;
        var added: usize = 0;
        while (pos < n_tokens) {
            const chunk = @min(self.block_size, n_tokens - pos);
            const s = pos * self.kv_dim;
            const e = (pos + chunk) * self.kv_dim;
            _ = try self.appendBlock(keys[s..e], values[s..e], chunk);
            pos += chunk;
            added += 1;
        }
        return added;
    }

    fn recomputeParentFromChildren(self: *ExtremaSummaryTree, lvl: usize, parent_idx: usize) void {
        const child_lvl = &self.levels.items[lvl - 1];
        const parent_lvl = &self.levels.items[lvl];
        const c_start = parent_idx * self.fanout;
        const c_end = @min(c_start + self.fanout, child_lvl.count);
        std.debug.assert(c_start < c_end);

        const p_off = parent_idx * self.kv_dim;
        const dst_kmin = parent_lvl.k_min.items[p_off .. p_off + self.kv_dim];
        const dst_kmax = parent_lvl.k_max.items[p_off .. p_off + self.kv_dim];
        const dst_muk = parent_lvl.mu_k.items[p_off .. p_off + self.kv_dim];
        const dst_muv = parent_lvl.mu_v.items[p_off .. p_off + self.kv_dim];

        var total_n: u64 = 0;
        for (c_start..c_end) |c| {
            total_n += child_lvl.token_counts.items[c];
        }
        const inv_n: f64 = if (total_n > 0) 1.0 / @as(f64, @floatFromInt(total_n)) else 0.0;

        for (0..self.kv_dim) |d| {
            const c0_off = c_start * self.kv_dim + d;
            var mn: f32 = child_lvl.k_min.items[c0_off];
            var mx: f32 = child_lvl.k_max.items[c0_off];
            var sk: f64 = 0.0;
            var sv: f64 = 0.0;
            for (c_start..c_end) |c| {
                const w: f64 = @floatFromInt(child_lvl.token_counts.items[c]);
                const c_off = c * self.kv_dim + d;
                const cmn = child_lvl.k_min.items[c_off];
                const cmx = child_lvl.k_max.items[c_off];
                if (cmn < mn) mn = cmn;
                if (cmx > mx) mx = cmx;
                sk += w * @as(f64, child_lvl.mu_k.items[c_off]);
                sv += w * @as(f64, child_lvl.mu_v.items[c_off]);
            }
            dst_kmin[d] = mn;
            dst_kmax[d] = mx;
            dst_muk[d] = @floatCast(sk * inv_n);
            dst_muv[d] = @floatCast(sv * inv_n);
        }

        parent_lvl.token_counts.items[parent_idx] = @intCast(total_n);
        parent_lvl.blk_starts.items[parent_idx] = child_lvl.blk_starts.items[c_start];
        parent_lvl.blk_ends.items[parent_idx] = child_lvl.blk_ends.items[c_end - 1];
        parent_lvl.tok_starts.items[parent_idx] = child_lvl.tok_starts.items[c_start];
        parent_lvl.tok_ends.items[parent_idx] = child_lvl.tok_ends.items[c_end - 1];
    }

    /// Simulates uniform per-coordinate quantization of stored `k_min`/`k_max` with step `2 * eps_q`,
    /// rounding to nearest multiple of `2 * eps_q` so `|k_hat_j - k_j| <= eps_q`.
    /// Useful for testing quantized summary bounds with `.strict_coord_margin` vs `.heuristic_quantized`.
    pub fn quantizeExtremaInPlace(self: *ExtremaSummaryTree, eps_q: f64) void {
        if (!(eps_q > 0.0)) return;
        const step = 2.0 * eps_q;
        for (self.levels.items) |*lvl| {
            for (lvl.k_min.items) |*v| {
                v.* = @floatCast(@round(@as(f64, v.*) / step) * step);
            }
            for (lvl.k_max.items) |*v| {
                v.* = @floatCast(@round(@as(f64, v.*) / step) * step);
            }
        }
    }

    /// Returns the total eligible token count across blocks `[0, elig_blocks)` excluding `excluded_exact_blocks`.
    pub fn eligibleTokenCount(
        self: *const ExtremaSummaryTree,
        elig_blocks: usize,
        excluded_exact_blocks: []const u32,
    ) usize {
        if (elig_blocks == 0 or self.levels.items.len == 0) return 0;
        const n_chk = @min(elig_blocks, self.levels.items[0].count);
        var tot: usize = 0;
        for (0..n_chk) |b| {
            if (sliceContainsU32(excluded_exact_blocks, @intCast(b))) continue;
            tot += self.levels.items[0].token_counts.items[b];
        }
        return tot;
    }
};

/// Scores a single summary node against a single query head `q_head` (`head_dim` floats)
/// at KV head `kv_head`, using exact Qwen3.8 scale `1 / sqrt(head_dim)`.
pub fn scoreNodeHead(
    node: ExtremaSummaryTree.NodeView,
    q_head: []const f32,
    kv_head: usize,
    head_dim: usize,
    quant_cfg: QuantBoundConfig,
) NodeBounds {
    std.debug.assert(q_head.len == head_dim);
    const scale = attentionScale(head_dim);
    const kv_off = kv_head * head_dim;
    const kmn = node.k_min[kv_off .. kv_off + head_dim];
    const kmx = node.k_max[kv_off .. kv_off + head_dim];
    const muk = node.mu_k[kv_off .. kv_off + head_dim];

    var sum_ub: f64 = 0.0;
    var sum_lb: f64 = 0.0;
    var q_l1: f64 = 0.0;
    for (0..head_dim) |j| {
        const qv: f64 = q_head[j];
        const p0 = qv * @as(f64, kmn[j]);
        const p1 = qv * @as(f64, kmx[j]);
        sum_ub += @max(p0, p1);
        sum_lb += qv * @as(f64, muk[j]);
        q_l1 += @abs(qv);
    }

    const eps = @max(quant_cfg.eps_q, 0.0);
    const margin: f64 = switch (quant_cfg.mode) {
        .exact_f32 => 0.0,
        .strict_coord_margin => scale * eps * q_l1,
        .strict_logit_margin => eps,
        .heuristic_quantized => 0.0,
    };

    const ub = scale * sum_ub + margin;
    const lb = scale * sum_lb;
    const log_n: f64 = if (node.token_count > 0) @log(@as(f64, @floatFromInt(node.token_count))) else -std.math.inf(f64);
    return .{
        .upper_logit = ub,
        .lower_logit = lb,
        .log_mass_upper = log_n + ub,
        .log_mass_lower = log_n + lb,
        .log_mass_gap = computeLogMassGap(node.token_count, ub, lb),
        .is_strict_upper_bound = quant_cfg.mode.isStrictUpperBound(),
    };
}

/// Scores a summary node across all `n_heads` query heads (GQA mapped to `n_kv_heads`)
/// using the specified head aggregation policy.
pub fn scoreNodeGqa(
    node: ExtremaSummaryTree.NodeView,
    q_all: []const f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    head_agg: HeadAggregation,
    head_lse_tau: f64,
    quant_cfg: QuantBoundConfig,
) NodeBounds {
    std.debug.assert(n_heads > 0 and n_kv_heads > 0 and (n_heads % n_kv_heads) == 0);
    std.debug.assert(q_all.len == n_heads * head_dim);
    const group_size = n_heads / n_kv_heads;

    if (n_heads == 1) {
        return scoreNodeHead(node, q_all[0..head_dim], 0, head_dim, quant_cfg);
    }

    switch (head_agg) {
        .max_head => {
            var best_ub: f64 = -std.math.inf(f64);
            var best_lb: f64 = -std.math.inf(f64);
            for (0..n_heads) |h| {
                const kh = h / group_size;
                const b = scoreNodeHead(node, q_all[h * head_dim .. (h + 1) * head_dim], kh, head_dim, quant_cfg);
                if (b.upper_logit > best_ub) best_ub = b.upper_logit;
                if (b.lower_logit > best_lb) best_lb = b.lower_logit;
            }
            const log_n: f64 = if (node.token_count > 0) @log(@as(f64, @floatFromInt(node.token_count))) else -std.math.inf(f64);
            return .{
                .upper_logit = best_ub,
                .lower_logit = best_lb,
                .log_mass_upper = log_n + best_ub,
                .log_mass_lower = log_n + best_lb,
                .log_mass_gap = computeLogMassGap(node.token_count, best_ub, best_lb),
                .is_strict_upper_bound = quant_cfg.mode.isStrictUpperBound(),
            };
        },
        .mean_head => {
            var sum_ub: f64 = 0.0;
            var sum_lb: f64 = 0.0;
            for (0..n_heads) |h| {
                const kh = h / group_size;
                const b = scoreNodeHead(node, q_all[h * head_dim .. (h + 1) * head_dim], kh, head_dim, quant_cfg);
                sum_ub += b.upper_logit;
                sum_lb += b.lower_logit;
            }
            const inv_h = 1.0 / @as(f64, @floatFromInt(n_heads));
            const ub = sum_ub * inv_h;
            const lb = sum_lb * inv_h;
            const log_n: f64 = if (node.token_count > 0) @log(@as(f64, @floatFromInt(node.token_count))) else -std.math.inf(f64);
            return .{
                .upper_logit = ub,
                .lower_logit = lb,
                .log_mass_upper = log_n + ub,
                .log_mass_lower = log_n + lb,
                .log_mass_gap = computeLogMassGap(node.token_count, ub, lb),
                .is_strict_upper_bound = quant_cfg.mode.isStrictUpperBound(),
            };
        },
        .lse_head => {
            const tau = if (head_lse_tau > 1.0e-9) head_lse_tau else 1.0;
            var max_ub_t: f64 = -std.math.inf(f64);
            var max_lb_t: f64 = -std.math.inf(f64);
            for (0..n_heads) |h| {
                const kh = h / group_size;
                const b = scoreNodeHead(node, q_all[h * head_dim .. (h + 1) * head_dim], kh, head_dim, quant_cfg);
                if (b.upper_logit / tau > max_ub_t) max_ub_t = b.upper_logit / tau;
                if (b.lower_logit / tau > max_lb_t) max_lb_t = b.lower_logit / tau;
            }
            var exp_ub: f64 = 0.0;
            var exp_lb: f64 = 0.0;
            for (0..n_heads) |h| {
                const kh = h / group_size;
                const b = scoreNodeHead(node, q_all[h * head_dim .. (h + 1) * head_dim], kh, head_dim, quant_cfg);
                exp_ub += @exp(b.upper_logit / tau - max_ub_t);
                exp_lb += @exp(b.lower_logit / tau - max_lb_t);
            }
            const inv_h = 1.0 / @as(f64, @floatFromInt(n_heads));
            const ub = tau * (max_ub_t + @log(@max(exp_ub * inv_h, 1.0e-300)));
            const lb = tau * (max_lb_t + @log(@max(exp_lb * inv_h, 1.0e-300)));
            const log_n: f64 = if (node.token_count > 0) @log(@as(f64, @floatFromInt(node.token_count))) else -std.math.inf(f64);
            return .{
                .upper_logit = ub,
                .lower_logit = lb,
                .log_mass_upper = log_n + ub,
                .log_mass_lower = log_n + lb,
                .log_mass_gap = computeLogMassGap(node.token_count, ub, lb),
                .is_strict_upper_bound = quant_cfg.mode.isStrictUpperBound(),
            };
        },
    }
}

/// Bounded strictly-causal ring pool of current and recent query vectors `Q_t`.
pub const CausalQueryPool = struct {
    allocator: std.mem.Allocator,
    pool_cap: usize,
    n_heads: usize,
    head_dim: usize,
    q_dim: usize,
    data: []f32,
    step_ids: []u64,
    write_pos: usize = 0,
    count: usize = 0,
    last_step_id: u64 = 0,
    has_last_step: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        pool_cap: usize,
        n_heads: usize,
        head_dim: usize,
    ) RouterError!CausalQueryPool {
        if (pool_cap == 0 or n_heads == 0 or head_dim == 0) return error.InvalidConfig;
        const q_dim = std.math.mul(usize, n_heads, head_dim) catch return error.Overflow;
        const total = std.math.mul(usize, pool_cap, q_dim) catch return error.Overflow;
        const data = try allocator.alloc(f32, total);
        errdefer allocator.free(data);
        const step_ids = try allocator.alloc(u64, pool_cap);
        @memset(data, 0.0);
        @memset(step_ids, 0);
        return .{
            .allocator = allocator,
            .pool_cap = pool_cap,
            .n_heads = n_heads,
            .head_dim = head_dim,
            .q_dim = q_dim,
            .data = data,
            .step_ids = step_ids,
        };
    }

    pub fn deinit(self: *CausalQueryPool) void {
        if (self.data.len > 0) self.allocator.free(self.data);
        if (self.step_ids.len > 0) self.allocator.free(self.step_ids);
        self.data = &.{};
        self.step_ids = &.{};
        self.count = 0;
        self.write_pos = 0;
        self.has_last_step = false;
    }

    pub fn reset(self: *CausalQueryPool) void {
        self.write_pos = 0;
        self.count = 0;
        self.last_step_id = 0;
        self.has_last_step = false;
    }

    /// Pushes a causal query vector for `step_id`. Rejects non-causal regressions (`step_id < last_step_id`).
    pub fn push(self: *CausalQueryPool, step_id: u64, q: []const f32) RouterError!void {
        if (q.len != self.q_dim) return error.DimensionMismatch;
        if (self.has_last_step and step_id < self.last_step_id) return error.NonCausalStep;
        const slot = self.write_pos;
        const off = slot * self.q_dim;
        @memcpy(self.data[off .. off + self.q_dim], q);
        self.step_ids[slot] = step_id;
        self.write_pos = (self.write_pos + 1) % self.pool_cap;
        if (self.count < self.pool_cap) self.count += 1;
        self.last_step_id = step_id;
        self.has_last_step = true;
    }

    /// Number of queries currently in the pool with `step_id <= max_step_id` (or all if null).
    pub fn activeCount(self: *const CausalQueryPool, max_step_id: ?u64) usize {
        if (max_step_id == null) return self.count;
        const cap_step = max_step_id.?;
        var n: usize = 0;
        for (0..self.count) |i| {
            const slot = self.logicalSlot(i);
            if (self.step_ids[slot] <= cap_step) n += 1;
        }
        return n;
    }

    /// Returns the most recent causal query with `step_id <= max_step_id` (or latest if null).
    pub fn latestQuery(self: *const CausalQueryPool, max_step_id: ?u64) ?[]const f32 {
        if (self.count == 0) return null;
        var i: usize = self.count;
        while (i > 0) {
            i -= 1;
            const slot = self.logicalSlot(i);
            if (max_step_id == null or self.step_ids[slot] <= max_step_id.?) {
                const off = slot * self.q_dim;
                return self.data[off .. off + self.q_dim];
            }
        }
        return null;
    }

    fn logicalSlot(self: *const CausalQueryPool, chronological_idx: usize) usize {
        std.debug.assert(chronological_idx < self.count);
        if (self.count < self.pool_cap) return chronological_idx;
        return (self.write_pos + chronological_idx) % self.pool_cap;
    }

    fn slotQuery(self: *const CausalQueryPool, slot: usize) []const f32 {
        const off = slot * self.q_dim;
        return self.data[off .. off + self.q_dim];
    }
};

pub const PolicyScore = struct {
    score: f64,
    rerank_score: f64,
    bounds: NodeBounds,
};

/// Evaluates a node under the configured `ScoringPolicy` and causal query pool `Q_t`.
pub fn scoreNodeWithPool(
    node: ExtremaSummaryTree.NodeView,
    pool: *const CausalQueryPool,
    tree_n_kv_heads: usize,
    cfg: RefinementConfig,
) RouterError!PolicyScore {
    const q_cur = pool.latestQuery(cfg.max_query_step) orelse return error.EmptyQueryPool;
    const cur_bounds = scoreNodeGqa(
        node,
        q_cur,
        pool.n_heads,
        tree_n_kv_heads,
        pool.head_dim,
        cfg.head_agg,
        cfg.head_lse_tau,
        cfg.quant_bound,
    );

    switch (cfg.policy) {
        .single_query_extrema, .peak_needle_bound => return .{
            .score = cur_bounds.upper_logit,
            .rerank_score = cur_bounds.upper_logit,
            .bounds = cur_bounds,
        },
        .mean_key_centroid => return .{
            .score = cur_bounds.lower_logit,
            .rerank_score = cur_bounds.lower_logit,
            .bounds = cur_bounds,
        },
        .mass_upper_bound => return .{
            .score = cur_bounds.log_mass_upper,
            .rerank_score = cur_bounds.log_mass_upper,
            .bounds = cur_bounds,
        },
        .pool_max_extrema => {
            var max_u: f64 = -std.math.inf(f64);
            for (0..pool.count) |i| {
                const slot = pool.logicalSlot(i);
                if (cfg.max_query_step != null and pool.step_ids[slot] > cfg.max_query_step.?) continue;
                const b = scoreNodeGqa(
                    node,
                    pool.slotQuery(slot),
                    pool.n_heads,
                    tree_n_kv_heads,
                    pool.head_dim,
                    cfg.head_agg,
                    cfg.head_lse_tau,
                    cfg.quant_bound,
                );
                if (b.upper_logit > max_u) max_u = b.upper_logit;
            }
            return .{
                .score = max_u,
                .rerank_score = max_u,
                .bounds = cur_bounds,
            };
        },
        .pool_lse_extrema => {
            const tau = if (cfg.pool_lse_tau > 1.0e-9) cfg.pool_lse_tau else 1.0;
            var max_ut: f64 = -std.math.inf(f64);
            var n_active: usize = 0;
            for (0..pool.count) |i| {
                const slot = pool.logicalSlot(i);
                if (cfg.max_query_step != null and pool.step_ids[slot] > cfg.max_query_step.?) continue;
                const b = scoreNodeGqa(
                    node,
                    pool.slotQuery(slot),
                    pool.n_heads,
                    tree_n_kv_heads,
                    pool.head_dim,
                    cfg.head_agg,
                    cfg.head_lse_tau,
                    cfg.quant_bound,
                );
                const ut = b.upper_logit / tau;
                if (ut > max_ut) max_ut = ut;
                n_active += 1;
            }
            var sum_exp: f64 = 0.0;
            for (0..pool.count) |i| {
                const slot = pool.logicalSlot(i);
                if (cfg.max_query_step != null and pool.step_ids[slot] > cfg.max_query_step.?) continue;
                const b = scoreNodeGqa(
                    node,
                    pool.slotQuery(slot),
                    pool.n_heads,
                    tree_n_kv_heads,
                    pool.head_dim,
                    cfg.head_agg,
                    cfg.head_lse_tau,
                    cfg.quant_bound,
                );
                sum_exp += @exp(b.upper_logit / tau - max_ut);
            }
            const inv_n = 1.0 / @as(f64, @floatFromInt(@max(n_active, 1)));
            const lse = tau * (max_ut + @log(@max(sum_exp * inv_n, 1.0e-300)));
            return .{
                .score = lse,
                .rerank_score = lse,
                .bounds = cur_bounds,
            };
        },
        .two_stage_rerank => {
            // Stage 1: coarse extrema upper bound (max over causal pool if >1 query, else current q).
            var stage1_u: f64 = cur_bounds.upper_logit;
            if (pool.activeCount(cfg.max_query_step) > 1) {
                stage1_u = -std.math.inf(f64);
                for (0..pool.count) |i| {
                    const slot = pool.logicalSlot(i);
                    if (cfg.max_query_step != null and pool.step_ids[slot] > cfg.max_query_step.?) continue;
                    const b = scoreNodeGqa(
                        node,
                        pool.slotQuery(slot),
                        pool.n_heads,
                        tree_n_kv_heads,
                        pool.head_dim,
                        cfg.head_agg,
                        cfg.head_lse_tau,
                        cfg.quant_bound,
                    );
                    if (b.upper_logit > stage1_u) stage1_u = b.upper_logit;
                }
            }
            const alpha = std.math.clamp(cfg.rerank_alpha, 0.0, 1.0);
            const rerank = alpha * cur_bounds.upper_logit + (1.0 - alpha) * cur_bounds.lower_logit;
            return .{
                .score = stage1_u,
                .rerank_score = rerank,
                .bounds = cur_bounds,
            };
        },
    }
}

fn sliceContainsU32(haystack: []const u32, needle: u32) bool {
    for (haystack) |v| {
        if (v == needle) return true;
    }
    return false;
}

fn anyInRangeU32(items: []const u32, lo: usize, hi: usize) bool {
    for (items) |v| {
        if (v >= lo and v < hi) return true;
    }
    return false;
}

fn buildInitialCanonicalCoverRec(
    tree: *const ExtremaSummaryTree,
    level: usize,
    node_idx: usize,
    elig_blocks: usize,
    excluded_exact_blocks: []const u32,
    out: *std.ArrayList(NodeRef),
    allocator: std.mem.Allocator,
) RouterError!void {
    const span = try tree.spanBlocksAtLevel(level);
    const blk_lo = node_idx * span;
    if (blk_lo >= elig_blocks) return;
    const blk_hi = blk_lo + span;

    if (level == 0) {
        if (!sliceContainsU32(excluded_exact_blocks, @intCast(blk_lo))) {
            try out.append(allocator, .{ .level = 0, .index = @intCast(blk_lo) });
        }
        return;
    }

    // Strict causality invariant: ONLY use full canonical subtrees (`blk_hi <= elig_blocks`)
    // that contain ZERO excluded exact blocks! Partial boundary or sink-overlapping ancestors
    // are decomposed immediately so future blocks `>= elig_blocks` can NEVER alter any summary.
    if (blk_hi <= elig_blocks and !anyInRangeU32(excluded_exact_blocks, blk_lo, blk_hi)) {
        try out.append(allocator, .{ .level = @intCast(level), .index = @intCast(node_idx) });
        return;
    }

    const child_base = node_idx * tree.fanout;
    for (0..tree.fanout) |c| {
        const c_idx = child_base + c;
        const c_span = span / tree.fanout;
        if (c_idx * c_span >= elig_blocks) break;
        try buildInitialCanonicalCoverRec(
            tree,
            level - 1,
            c_idx,
            elig_blocks,
            excluded_exact_blocks,
            out,
            allocator,
        );
    }
}

/// Computes the strictly-causal minimal disjoint full-subtree cover size for `[0, elig_blocks) \ excluded_exact_blocks`.
pub fn minDisjointCoverSize(
    allocator: std.mem.Allocator,
    tree: *const ExtremaSummaryTree,
    elig_blocks: usize,
    excluded_exact_blocks: []const u32,
) RouterError!usize {
    if (elig_blocks > tree.leafCount()) return error.InvalidEligibleRange;
    if (elig_blocks == 0) return 0;
    var cover: std.ArrayList(NodeRef) = .empty;
    defer cover.deinit(allocator);
    const top_lvl = tree.height() - 1;
    const top_span = try tree.spanBlocksAtLevel(top_lvl);
    const n_top = (elig_blocks + top_span - 1) / top_span;
    for (0..n_top) |idx| {
        try buildInitialCanonicalCoverRec(tree, top_lvl, idx, elig_blocks, excluded_exact_blocks, &cover, allocator);
    }
    return cover.items.len;
}

const FrontierEntry = struct {
    ref: NodeRef,
    blk_start: u32,
    blk_end: u32,
    tok_start: u32,
    tok_end: u32,
    token_count: u32,
    priority: f64,
    score: f64,
    rerank_score: f64,
    bounds: NodeBounds,
    scored: bool,

    fn toBgNode(self: FrontierEntry, bg_log_w_bias: f32) BgFrontierNode {
        const log_w: f32 = if (self.token_count > 0)
            @as(f32, @floatCast(@log(@as(f64, @floatFromInt(self.token_count))))) + bg_log_w_bias
        else
            -std.math.inf(f32);
        return .{
            .level = self.ref.level,
            .node_index = self.ref.index,
            .blk_start = self.blk_start,
            .blk_end = self.blk_end,
            .tok_start = self.tok_start,
            .tok_end = self.tok_end,
            .token_count = self.token_count,
            .log_weight = log_w,
            .upper_logit = @floatCast(self.bounds.upper_logit),
            .lower_logit = @floatCast(self.bounds.lower_logit),
            .score = @floatCast(self.score),
            .scored = self.scored,
        };
    }
};

fn sanitizePriority(v: f64) f64 {
    return if (std.math.isNan(v)) -std.math.inf(f64) else v;
}

/// Deterministic total ordering for max-heap priority: higher priority first;
/// exact ties broken strictly by smaller absolute `blk_start`, then smaller `level`.
fn entryBetter(a: FrontierEntry, b: FrontierEntry) bool {
    const pa = sanitizePriority(a.priority);
    const pb = sanitizePriority(b.priority);
    if (pa != pb) return pa > pb;
    if (a.blk_start != b.blk_start) return a.blk_start < b.blk_start;
    return a.ref.level < b.ref.level;
}

fn rerankBetter(a: FrontierEntry, b: FrontierEntry) bool {
    const pa = sanitizePriority(a.rerank_score);
    const pb = sanitizePriority(b.rerank_score);
    if (pa != pb) return pa > pb;
    if (a.blk_start != b.blk_start) return a.blk_start < b.blk_start;
    return a.ref.level < b.ref.level;
}

const MaxFrontierHeap = struct {
    items: std.ArrayList(FrontierEntry) = .empty,

    fn deinit(self: *MaxFrontierHeap, allocator: std.mem.Allocator) void {
        self.items.deinit(allocator);
    }

    fn len(self: *const MaxFrontierHeap) usize {
        return self.items.items.len;
    }

    fn push(self: *MaxFrontierHeap, allocator: std.mem.Allocator, item: FrontierEntry) !void {
        try self.items.append(allocator, item);
        var idx = self.items.items.len - 1;
        while (idx > 0) {
            const parent = (idx - 1) / 2;
            if (entryBetter(self.items.items[idx], self.items.items[parent])) {
                std.mem.swap(FrontierEntry, &self.items.items[idx], &self.items.items[parent]);
                idx = parent;
            } else {
                break;
            }
        }
    }

    fn pop(self: *MaxFrontierHeap) FrontierEntry {
        std.debug.assert(self.items.items.len > 0);
        const top = self.items.items[0];
        const last = self.items.pop().?;
        if (self.items.items.len > 0) {
            self.items.items[0] = last;
            var idx: usize = 0;
            const n = self.items.items.len;
            while (true) {
                const left = 2 * idx + 1;
                const right = left + 1;
                var best = idx;
                if (left < n and entryBetter(self.items.items[left], self.items.items[best])) best = left;
                if (right < n and entryBetter(self.items.items[right], self.items.items[best])) best = right;
                if (best == idx) break;
                std.mem.swap(FrontierEntry, &self.items.items[idx], &self.items.items[best]);
                idx = best;
            }
        }
        return top;
    }
};

fn computePriority(metric: PriorityMetric, ps: PolicyScore) f64 {
    return switch (metric) {
        .score => ps.score,
        .mass_upper_bound => ps.bounds.log_mass_upper,
        .upper_lower_mass_gap => ps.bounds.log_mass_gap,
        .logit_uncertainty => ps.bounds.upper_logit - ps.bounds.lower_logit,
    };
}

fn makeScoredEntry(
    tree: *const ExtremaSummaryTree,
    ref: NodeRef,
    pool: *const CausalQueryPool,
    cfg: RefinementConfig,
) RouterError!FrontierEntry {
    const view = tree.nodeView(ref);
    const ps = try scoreNodeWithPool(view, pool, tree.n_kv_heads, cfg);
    return .{
        .ref = ref,
        .blk_start = view.blk_start,
        .blk_end = view.blk_end,
        .tok_start = view.tok_start,
        .tok_end = view.tok_end,
        .token_count = view.token_count,
        .priority = computePriority(cfg.priority_metric, ps),
        .score = ps.score,
        .rerank_score = ps.rerank_score,
        .bounds = ps.bounds,
        .scored = true,
    };
}

fn makeUnscoredEntry(tree: *const ExtremaSummaryTree, ref: NodeRef) FrontierEntry {
    const view = tree.nodeView(ref);
    return .{
        .ref = ref,
        .blk_start = view.blk_start,
        .blk_end = view.blk_end,
        .tok_start = view.tok_start,
        .tok_end = view.tok_end,
        .token_count = view.token_count,
        .priority = -std.math.inf(f64),
        .score = -std.math.inf(f64),
        .rerank_score = -std.math.inf(f64),
        .bounds = .{
            .upper_logit = std.math.inf(f64),
            .lower_logit = -std.math.inf(f64),
            .log_mass_upper = std.math.inf(f64),
            .log_mass_lower = -std.math.inf(f64),
            .log_mass_gap = std.math.inf(f64),
            .is_strict_upper_bound = true,
        },
        .scored = false,
    };
}

fn frontierUpperLogZ(
    heap: *const MaxFrontierHeap,
    held_bg: []const FrontierEntry,
    unscored_bg: []const FrontierEntry,
    extra_bg: []const FrontierEntry,
) f64 {
    if (unscored_bg.len > 0) return std.math.inf(f64);
    var lse: f64 = -std.math.inf(f64);
    for (heap.items.items) |e| lse = logAddExp(lse, e.bounds.log_mass_upper);
    for (held_bg) |e| lse = logAddExp(lse, e.bounds.log_mass_upper);
    for (extra_bg) |e| lse = logAddExp(lse, e.bounds.log_mass_upper);
    return lse;
}

fn exactBlockContributionLogZ(entry: FrontierEntry, cfg: RefinementConfig) f64 {
    if (cfg.exact_block_log_z) |exact_arr| {
        if (entry.blk_start < exact_arr.len) {
            return exact_arr[entry.blk_start];
        }
    }
    // Conservative fallback: Jensen lower bound `log(n_b) + L_b(q) <= exact_log_z(b)`.
    return entry.bounds.log_mass_lower;
}

/// Hierarchical best-first disjoint frontier refinement with explicit operating-point budgets
/// (`V_max`, `K_max`, `M_max`), conservative adaptive-K stopping, deterministic `blk_id` tie-breaking,
/// and strict fail-closed buffer checks (NEVER drops or double-counts eligible history).
pub fn refineDisjointFrontier(
    allocator: std.mem.Allocator,
    tree: *const ExtremaSummaryTree,
    pool: *const CausalQueryPool,
    elig_blocks: usize,
    excluded_exact_blocks: []const u32,
    cfg: RefinementConfig,
    out_exact_blocks: []u32,
    out_bg_nodes: []BgFrontierNode,
) RouterError!RefinementResult {
    if (elig_blocks > tree.leafCount()) return error.InvalidEligibleRange;
    if (cfg.k_min > cfg.k_max) return error.InvalidBudgetConfig;
    if (pool.activeCount(cfg.max_query_step) == 0) return error.EmptyQueryPool;
    if (pool.head_dim != tree.head_dim or (pool.n_heads % tree.n_kv_heads) != 0) {
        return error.IncompatibleHeadGeometry;
    }

    var res = RefinementResult{
        .exact_log_z = cfg.initial_exact_log_z,
        .frontier_upper_log_z = -std.math.inf(f64),
        .is_strict_upper_bound = cfg.quant_bound.mode.isStrictUpperBound(),
    };
    if (elig_blocks == 0) return res;

    // 1. Canonical strictly-causal disjoint cover of `[0, elig_blocks) \ excluded_exact_blocks`.
    var initial_cover: std.ArrayList(NodeRef) = .empty;
    defer initial_cover.deinit(allocator);
    const top_lvl = tree.height() - 1;
    const top_span = try tree.spanBlocksAtLevel(top_lvl);
    const n_top = (elig_blocks + top_span - 1) / top_span;
    for (0..n_top) |idx| {
        try buildInitialCanonicalCoverRec(
            tree,
            top_lvl,
            idx,
            elig_blocks,
            excluded_exact_blocks,
            &initial_cover,
            allocator,
        );
    }
    if (initial_cover.items.len == 0) {
        res.upper_mass_fraction = 0.0;
        return res;
    }

    var heap = MaxFrontierHeap{};
    defer heap.deinit(allocator);
    var held_bg: std.ArrayList(FrontierEntry) = .empty;
    defer held_bg.deinit(allocator);
    var unscored_bg: std.ArrayList(FrontierEntry) = .empty;
    defer unscored_bg.deinit(allocator);
    var exact_blocks: std.ArrayList(FrontierEntry) = .empty;
    defer exact_blocks.deinit(allocator);
    var stage1_candidates: std.ArrayList(FrontierEntry) = .empty;
    defer stage1_candidates.deinit(allocator);

    var visited_nodes: usize = 0;
    var heap_leaf_count: usize = 0;
    var hit_v_max = false;
    var hit_m_max = false;
    var hit_k_max = false;
    var hit_adaptive = false;

    // 2. Score initial cover nodes up to hard V_max cap; unscored nodes stay intact in `unscored_bg`.
    for (initial_cover.items) |ref| {
        if (visited_nodes < cfg.v_max) {
            const entry = try makeScoredEntry(tree, ref, pool, cfg);
            visited_nodes += 1;
            try heap.push(allocator, entry);
            if (ref.level == 0) heap_leaf_count += 1;
        } else {
            hit_v_max = true;
            try unscored_bg.append(allocator, makeUnscoredEntry(tree, ref));
        }
    }

    var active_bg_count: usize = initial_cover.items.len;
    if (active_bg_count > cfg.m_max) {
        hit_m_max = true;
    }

    const is_two_stage = (cfg.policy == .two_stage_rerank);
    const target_stage1: usize = if (cfg.rerank_candidate_k > 0)
        @max(cfg.rerank_candidate_k, cfg.k_max)
    else
        @max(cfg.k_max * 2, cfg.k_max + 4);

    // 3. Best-first refinement loop.
    while (heap.len() > 0) {
        if (!is_two_stage and cfg.adaptive_mass_threshold > 0.0 and exact_blocks.items.len >= cfg.k_min) {
            const f_lz = frontierUpperLogZ(&heap, held_bg.items, unscored_bg.items, stage1_candidates.items);
            const frac = computeUpperMassFraction(res.exact_log_z, f_lz);
            if (frac <= cfg.adaptive_mass_threshold) {
                hit_adaptive = true;
                break;
            }
        }

        if (is_two_stage) {
            if (stage1_candidates.items.len >= target_stage1 and !cfg.refine_bg_after_k_max) {
                hit_k_max = true;
                break;
            }
        } else {
            if (exact_blocks.items.len >= cfg.k_max and !cfg.refine_bg_after_k_max) {
                hit_k_max = true;
                break;
            }
        }

        const u = heap.pop();
        if (u.ref.level == 0) {
            heap_leaf_count -= 1;
            if (is_two_stage) {
                if (stage1_candidates.items.len < target_stage1) {
                    try stage1_candidates.append(allocator, u);
                } else {
                    try held_bg.append(allocator, u);
                }
            } else {
                if (exact_blocks.items.len < cfg.k_max) {
                    try exact_blocks.append(allocator, u);
                    res.exact_log_z = logAddExp(res.exact_log_z, exactBlockContributionLogZ(u, cfg));
                    active_bg_count -= 1;
                } else {
                    try held_bg.append(allocator, u);
                }
            }
            continue;
        }

        // Internal node `u` (full canonical subtree -> always exactly `tree.fanout` eligible children).
        const d = tree.fanout;
        if (visited_nodes + d > cfg.v_max) {
            hit_v_max = true;
            try held_bg.append(allocator, u);
            continue;
        }

        // Check M_max before expanding `u`. NEVER remove `u` unless ALL `d` children can be represented.
        const new_bg_count = active_bg_count - 1 + d;
        const k_rem: usize = if (is_two_stage)
            cfg.k_max
        else
            (cfg.k_max - exact_blocks.items.len);
        const leaves_after = heap_leaf_count + (if (u.ref.level == 1) d else 0) + stage1_candidates.items.len;
        const can_fit_m = (new_bg_count <= cfg.m_max) or
            (u.ref.level == 1 and new_bg_count <= cfg.m_max + @min(k_rem, leaves_after));
        if (!can_fit_m) {
            hit_m_max = true;
            try held_bg.append(allocator, u);
            continue;
        }

        // Atomic expansion: score ALL `d` children and push every child to the frontier.
        const child_level: u8 = u.ref.level - 1;
        const child_base: u32 = u.ref.index * @as(u32, @intCast(d));
        for (0..d) |c| {
            const c_ref = NodeRef{ .level = child_level, .index = child_base + @as(u32, @intCast(c)) };
            const c_entry = try makeScoredEntry(tree, c_ref, pool, cfg);
            visited_nodes += 1;
            try heap.push(allocator, c_entry);
            if (child_level == 0) heap_leaf_count += 1;
        }
        active_bg_count = new_bg_count;
    }

    // 4. Stage 2 reranking for `.two_stage_rerank` (unselected candidates stay in `held_bg`).
    if (is_two_stage and stage1_candidates.items.len > 0) {
        std.mem.sort(FrontierEntry, stage1_candidates.items, {}, struct {
            fn lessThan(_: void, a: FrontierEntry, b: FrontierEntry) bool {
                return rerankBetter(a, b);
            }
        }.lessThan);

        for (stage1_candidates.items, 0..) |cand, idx| {
            const need_for_m = (active_bg_count > cfg.m_max);
            var stop_adaptive = false;
            if (!need_for_m and cfg.adaptive_mass_threshold > 0.0 and exact_blocks.items.len >= cfg.k_min) {
                const rem_slice = stage1_candidates.items[idx..];
                const f_lz = frontierUpperLogZ(&heap, held_bg.items, unscored_bg.items, rem_slice);
                if (computeUpperMassFraction(res.exact_log_z, f_lz) <= cfg.adaptive_mass_threshold) {
                    stop_adaptive = true;
                    hit_adaptive = true;
                }
            }
            if (!stop_adaptive and exact_blocks.items.len < cfg.k_max) {
                try exact_blocks.append(allocator, cand);
                res.exact_log_z = logAddExp(res.exact_log_z, exactBlockContributionLogZ(cand, cfg));
                active_bg_count -= 1;
            } else {
                try held_bg.append(allocator, cand);
            }
        }
        stage1_candidates.clearRetainingCapacity();
    }

    // 5. If `active_bg_count > cfg.m_max` due to adaptive early stop after an L1 expansion,
    // promote highest-priority scored leaves to `exact_blocks` (up to `k_max`) to restore `<= m_max`.
    if (active_bg_count > cfg.m_max and exact_blocks.items.len < cfg.k_max) {
        var extra_leaves: std.ArrayList(FrontierEntry) = .empty;
        defer extra_leaves.deinit(allocator);

        var keep_heap: std.ArrayList(FrontierEntry) = .empty;
        defer keep_heap.deinit(allocator);
        for (heap.items.items) |e| {
            if (e.ref.level == 0 and e.scored) {
                try extra_leaves.append(allocator, e);
            } else {
                try keep_heap.append(allocator, e);
            }
        }
        heap.items.clearRetainingCapacity();
        for (keep_heap.items) |e| try heap.push(allocator, e);

        var keep_held: std.ArrayList(FrontierEntry) = .empty;
        defer keep_held.deinit(allocator);
        for (held_bg.items) |e| {
            if (e.ref.level == 0 and e.scored) {
                try extra_leaves.append(allocator, e);
            } else {
                try keep_held.append(allocator, e);
            }
        }
        held_bg.clearRetainingCapacity();
        try held_bg.appendSlice(allocator, keep_held.items);

        std.mem.sort(FrontierEntry, extra_leaves.items, {}, struct {
            fn lessThan(_: void, a: FrontierEntry, b: FrontierEntry) bool {
                return entryBetter(a, b);
            }
        }.lessThan);

        for (extra_leaves.items) |leaf| {
            if (active_bg_count > cfg.m_max and exact_blocks.items.len < cfg.k_max) {
                try exact_blocks.append(allocator, leaf);
                res.exact_log_z = logAddExp(res.exact_log_z, exactBlockContributionLogZ(leaf, cfg));
                active_bg_count -= 1;
            } else {
                try held_bg.append(allocator, leaf);
            }
        }
    }

    // 6. Fail-closed output buffer check (NEVER truncate history!).
    const final_exact = exact_blocks.items.len;
    const final_bg = heap.len() + held_bg.items.len + unscored_bg.items.len;
    std.debug.assert(final_bg == active_bg_count);
    if (out_exact_blocks.len < final_exact or out_bg_nodes.len < final_bg) {
        return error.OutputBufferTooSmall;
    }

    var covered_tokens: usize = 0;
    for (exact_blocks.items, 0..) |e, i| {
        out_exact_blocks[i] = e.blk_start;
        covered_tokens += e.token_count;
    }
    std.mem.sort(u32, out_exact_blocks[0..final_exact], {}, std.sort.asc(u32));

    var bg_pos: usize = 0;
    for (heap.items.items) |e| {
        out_bg_nodes[bg_pos] = e.toBgNode(cfg.bg_log_w_bias);
        covered_tokens += e.token_count;
        bg_pos += 1;
    }
    for (held_bg.items) |e| {
        out_bg_nodes[bg_pos] = e.toBgNode(cfg.bg_log_w_bias);
        covered_tokens += e.token_count;
        bg_pos += 1;
    }
    for (unscored_bg.items) |e| {
        out_bg_nodes[bg_pos] = e.toBgNode(cfg.bg_log_w_bias);
        covered_tokens += e.token_count;
        bg_pos += 1;
    }
    std.mem.sort(BgFrontierNode, out_bg_nodes[0..final_bg], {}, struct {
        fn lessThan(_: void, a: BgFrontierNode, b: BgFrontierNode) bool {
            if (a.blk_start != b.blk_start) return a.blk_start < b.blk_start;
            return a.level < b.level;
        }
    }.lessThan);

    const f_lz = frontierUpperLogZ(&heap, held_bg.items, unscored_bg.items, &.{});
    res.visited_nodes = visited_nodes;
    res.emitted_bg_nodes = final_bg;
    res.selected_exact_blocks = final_exact;
    res.covered_eligible_tokens = covered_tokens;
    res.frontier_upper_log_z = f_lz;
    res.upper_mass_fraction = computeUpperMassFraction(res.exact_log_z, f_lz);

    res.budget_hit_reason = if (hit_adaptive)
        .adaptive_threshold
    else if (hit_k_max or (cfg.k_max > 0 and final_exact >= cfg.k_max))
        .k_max
    else if (hit_v_max)
        .v_max
    else if (hit_m_max)
        .m_max
    else if (final_bg == 0)
        .exhausted_tree
    else
        .none;

    return res;
}
