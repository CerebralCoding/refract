const std = @import("std");
const sampler_mod = @import("sampler.zig");
const suffix_draft = @import("suffix_draft.zig");

const SamplingConfig = sampler_mod.SamplingConfig;
const SamplerError = sampler_mod.SamplerError;
const SplitMix64 = sampler_mod.SplitMix64;
const AdaptiveSuffixDrafter = suffix_draft.AdaptiveSuffixDrafter;

pub const SpeculativeError = error{
    InvalidDraftCount,
    LogitsShapeMismatch,
    EmptyPrompt,
} || SamplerError || std.mem.Allocator.Error;

/// Exact accounting & timing breakdown for lossless speculative decoding.
pub const SpeculativeStats = struct {
    steps: usize = 0,
    draft_proposed: usize = 0,
    draft_accepted: usize = 0,
    total_emitted: usize = 0,
    draft_ns: u64 = 0,
    verify_ns: u64 = 0,
    rollback_ns: u64 = 0,
    total_decode_ns: u64 = 0,
    suffix_hits: usize = 0,
    suffix_proposed: usize = 0,
    suffix_accepted: usize = 0,
    dflash2_calls: usize = 0,
    dflash2_proposed: usize = 0,
    dflash2_accepted: usize = 0,

    pub fn meanAcceptedPerStep(self: SpeculativeStats) f64 {
        if (self.steps == 0) return 0.0;
        return @as(f64, @floatFromInt(self.draft_accepted)) / @as(f64, @floatFromInt(self.steps));
    }

    pub fn meanEmittedPerStep(self: SpeculativeStats) f64 {
        if (self.steps == 0) return 0.0;
        return @as(f64, @floatFromInt(self.total_emitted)) / @as(f64, @floatFromInt(self.steps));
    }

    pub fn acceptanceRate(self: SpeculativeStats) f64 {
        if (self.draft_proposed == 0) return 0.0;
        return @as(f64, @floatFromInt(self.draft_accepted)) / @as(f64, @floatFromInt(self.draft_proposed));
    }

    pub fn effectiveTokPerSec(self: SpeculativeStats) f64 {
        if (self.total_decode_ns == 0 or self.total_emitted == 0) return 0.0;
        return (@as(f64, @floatFromInt(self.total_emitted)) * 1_000_000_000.0) /
            @as(f64, @floatFromInt(self.total_decode_ns));
    }
};

pub const VerifyOutcome = struct {
    /// Number of draft tokens accepted (`a in [0..K]`).
    accepted_count: usize,
    /// Next committed token: corrected/resampled at position `a < K`, or bonus token at `a == K`.
    next_token: u32,
    /// True iff all `K` draft tokens were accepted.
    all_accepted: bool,
};

/// Exact greedy speculative verification over `K` draft tokens against `K + 1` target logit rows
/// (`target_logits.len == (K + 1) * vocab_size`). Guarantees a 100% identical token sequence to
/// target-only greedy decoding with deterministic lowest-ID tie-breaking.
pub fn verifyGreedy(
    draft_tokens: []const u32,
    target_logits: []const f32,
    vocab_size: usize,
) SpeculativeError!VerifyOutcome {
    const k = draft_tokens.len;
    if (vocab_size == 0) return error.EmptyLogits;
    if (target_logits.len != (k + 1) * vocab_size) return error.LogitsShapeMismatch;

    for (0..k) |i| {
        const row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
        const target_tok = try sampler_mod.sampleGreedy(row);
        if (draft_tokens[i] != target_tok) {
            return .{
                .accepted_count = i,
                .next_token = target_tok,
                .all_accepted = false,
            };
        }
    }

    const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
    const bonus_tok = try sampler_mod.sampleGreedy(bonus_row);
    return .{
        .accepted_count = k,
        .next_token = bonus_tok,
        .all_accepted = true,
    };
}

pub const SparseProb = sampler_mod.SparseProb;
pub const extractFilteredSupport = sampler_mod.extractFilteredSupport;

/// Computes exact FP64 normalized probability distribution after temperature, `top_k`, `min_p`,
/// and `top_p` filtering (matching `sampler.zig` semantics).
pub fn computeFilteredProbs(
    allocator: std.mem.Allocator,
    logits: []const f32,
    cfg: SamplingConfig,
    probs_out: []f64,
) SpeculativeError!void {
    if (logits.len == 0 or logits.len != probs_out.len) return error.EmptyLogits;
    try cfg.validate();

    const needs_filter = (cfg.mode == .stochastic) and
        (cfg.top_k != null or cfg.top_p < 1.0 or cfg.min_p > 0.0);

    if (needs_filter) {
        var active: std.ArrayList(SparseProb) = .empty;
        defer active.deinit(allocator);
        try extractFilteredSupport(allocator, logits, cfg, &active);
        @memset(probs_out, 0.0);
        for (active.items) |c| {
            probs_out[c.idx] = c.p;
        }
        return;
    }

    const inv_temp: f64 = if (cfg.mode == .stochastic) 1.0 / @as(f64, @floatCast(cfg.temperature)) else 1.0;

    var max_logit: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        if (v > max_logit) max_logit = v;
    }
    const max_f64: f64 = @floatCast(max_logit);

    var sum_exp: f64 = 0.0;
    for (logits, 0..) |v, i| {
        const p = @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
        probs_out[i] = p;
        sum_exp += p;
    }
    if (sum_exp <= 0.0 or !std.math.isFinite(sum_exp)) return error.NonFiniteLogits;
    const inv_sum = 1.0 / sum_exp;
    for (probs_out) |*p| p.* *= inv_sum;
}

pub fn sampleFromSparse(active: []const SparseProb, u: f64) u32 {
    std.debug.assert(active.len > 0);
    var cum: f64 = 0.0;
    var last_nz: u32 = active[0].idx;
    for (active) |a| {
        if (a.p > 0.0) {
            last_nz = a.idx;
            cum += a.p;
            if (u < cum) return a.idx;
        }
    }
    return last_nz;
}

pub fn lookupSparseProb(active: []const SparseProb, tok: u32) f64 {
    for (active) |a| {
        if (a.idx == tok) return a.p;
    }
    return 0.0;
}

fn sampleFromProbs(probs: []const f64, u: f64) u32 {
    var cum: f64 = 0.0;
    var last_nz: usize = 0;
    for (probs, 0..) |p, i| {
        if (p > 0.0) {
            last_nz = i;
            cum += p;
            if (u < cum) return @intCast(i);
        }
    }
    return @intCast(last_nz);
}

pub fn sampleDenseSoftmax(logits: []const f32, inv_temp: f64, u: f64) SpeculativeError!u32 {
    if (logits.len == 0) return error.EmptyLogits;
    var max_logit: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        if (v > max_logit) max_logit = v;
    }
    const max_f64: f64 = @floatCast(max_logit);
    var sum_exp: f64 = 0.0;
    for (logits) |v| {
        sum_exp += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
    }
    if (sum_exp <= 0.0 or !std.math.isFinite(sum_exp)) return error.NonFiniteLogits;
    const target_u = u * sum_exp;
    var cum: f64 = 0.0;
    var last_nz: u32 = 0;
    for (logits, 0..) |v, i| {
        const e = @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
        if (e > 0.0) {
            last_nz = @intCast(i);
            cum += e;
            if (target_u < cum) return @intCast(i);
        }
    }
    return last_nz;
}

/// Reusable scratch for zero-allocation sparse speculative verification across steps.
pub const SparseVerifyScratch = struct {
    active: std.ArrayList(SparseProb) = .empty,
    draft_active: std.ArrayList(SparseProb) = .empty,

    pub fn deinit(self: *SparseVerifyScratch, allocator: std.mem.Allocator) void {
        self.active.deinit(allocator);
        self.draft_active.deinit(allocator);
        self.active = .empty;
        self.draft_active = .empty;
    }
};

fn sampleSparseResidualTwoLists(
    target_active: []const SparseProb,
    draft_active: []const SparseProb,
    u: f64,
) u32 {
    std.debug.assert(target_active.len > 0);
    var res_sum: f64 = 0.0;
    for (target_active) |tc| {
        const pd = lookupSparseProb(draft_active, tc.idx);
        const diff = tc.p - pd;
        if (diff > 0.0) res_sum += diff;
    }
    if (res_sum <= 1e-15) {
        return sampleFromSparse(target_active, u);
    }
    const target_u = u * res_sum;
    var cum: f64 = 0.0;
    var last_nz: u32 = target_active[0].idx;
    for (target_active) |tc| {
        const pd = lookupSparseProb(draft_active, tc.idx);
        const diff = tc.p - pd;
        if (diff > 0.0) {
            last_nz = tc.idx;
            cum += diff;
            if (target_u < cum) return tc.idx;
        }
    }
    return last_nz;
}

/// Exact lossless Leviathan et al. (2023) speculative rejection sampling:
/// - Accepts `x_i` if `u < min(1, p_target(x_i) / p_draft(x_i))`
/// - On first rejection at `i`, resamples from normalized `max(0, p_target - p_draft)`
/// - If all `K` tokens accepted, samples bonus token from `p_target[K]`.
/// Sparse-first implementation (avoids per-step 6 MB dense `f64` allocations on 248K vocab).
pub fn verifyStochastic(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits: []const f32,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: SamplingConfig,
    rng: *SplitMix64,
) SpeculativeError!VerifyOutcome {
    var scratch = SparseVerifyScratch{};
    defer scratch.deinit(allocator);
    return verifyStochasticSparseWithScratch(allocator, draft_tokens, draft_logits, target_logits, vocab_size, sampling_cfg, &scratch, rng);
}

/// Reusable-scratch sparse-first exact Leviathan speculative rejection sampling (zero 6 MB allocs).
pub fn verifyStochasticSparseWithScratch(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits: []const f32,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: SamplingConfig,
    scratch: *SparseVerifyScratch,
    rng: *SplitMix64,
) SpeculativeError!VerifyOutcome {
    const k = draft_tokens.len;
    if (vocab_size == 0) return error.EmptyLogits;
    if (draft_logits.len != k * vocab_size or target_logits.len != (k + 1) * vocab_size) {
        return error.LogitsShapeMismatch;
    }
    if (sampling_cfg.mode == .greedy) {
        return verifyGreedy(draft_tokens, target_logits, vocab_size);
    }
    try sampling_cfg.validate();

    const needs_filter = sampling_cfg.top_k != null or sampling_cfg.top_p < 1.0 or sampling_cfg.min_p > 0.0;
    if (needs_filter) {
        try scratch.active.ensureTotalCapacity(allocator, 256);
        try scratch.draft_active.ensureTotalCapacity(allocator, 256);

        for (0..k) |i| {
            const x = draft_tokens[i];
            if (x >= vocab_size) return error.TokenOutOfRange;

            const d_row = draft_logits[i * vocab_size .. (i + 1) * vocab_size];
            const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
            try extractFilteredSupport(allocator, d_row, sampling_cfg, &scratch.draft_active);
            try extractFilteredSupport(allocator, t_row, sampling_cfg, &scratch.active);

            const pd = lookupSparseProb(scratch.draft_active.items, x);
            const pt = lookupSparseProb(scratch.active.items, x);
            const accept_p: f64 = if (pd <= 0.0)
                (if (pt > 0.0) 1.0 else 0.0)
            else
                @min(1.0, pt / pd);

            if (rng.nextUnitF64() < accept_p) continue;

            const next_tok = sampleSparseResidualTwoLists(scratch.active.items, scratch.draft_active.items, rng.nextUnitF64());
            return .{
                .accepted_count = i,
                .next_token = next_tok,
                .all_accepted = false,
            };
        }

        const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
        try extractFilteredSupport(allocator, bonus_row, sampling_cfg, &scratch.active);
        const bonus_tok = sampleFromSparse(scratch.active.items, rng.nextUnitF64());
        return .{
            .accepted_count = k,
            .next_token = bonus_tok,
            .all_accepted = true,
        };
    }

    // Unfiltered pure temperature softmax: zero heap allocations on both accept and reject!
    const inv_temp: f64 = 1.0 / @as(f64, @floatCast(sampling_cfg.temperature));
    for (0..k) |i| {
        const x = draft_tokens[i];
        if (x >= vocab_size) return error.TokenOutOfRange;

        const d_row = draft_logits[i * vocab_size .. (i + 1) * vocab_size];
        const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];

        var max_d: f32 = -std.math.inf(f32);
        var max_t: f32 = -std.math.inf(f32);
        for (d_row, t_row) |dv, tv| {
            if (!std.math.isFinite(dv) or !std.math.isFinite(tv)) return error.NonFiniteLogits;
            if (dv > max_d) max_d = dv;
            if (tv > max_t) max_t = tv;
        }
        const max_d64: f64 = @floatCast(max_d);
        const max_t64: f64 = @floatCast(max_t);
        var sum_d: f64 = 0.0;
        var sum_t: f64 = 0.0;
        for (d_row, t_row) |dv, tv| {
            sum_d += @exp((@as(f64, @floatCast(dv)) - max_d64) * inv_temp);
            sum_t += @exp((@as(f64, @floatCast(tv)) - max_t64) * inv_temp);
        }
        if (sum_d <= 0.0 or !std.math.isFinite(sum_d) or sum_t <= 0.0 or !std.math.isFinite(sum_t)) {
            return error.NonFiniteLogits;
        }
        const inv_sum_d = 1.0 / sum_d;
        const inv_sum_t = 1.0 / sum_t;
        const pd = @exp((@as(f64, @floatCast(d_row[x])) - max_d64) * inv_temp) * inv_sum_d;
        const pt = @exp((@as(f64, @floatCast(t_row[x])) - max_t64) * inv_temp) * inv_sum_t;
        const accept_p: f64 = if (pd <= 0.0)
            (if (pt > 0.0) 1.0 else 0.0)
        else
            @min(1.0, pt / pd);

        if (rng.nextUnitF64() < accept_p) continue;

        // Streaming 2-pass residual sampling (zero vocab-sized heap allocations!).
        var res_sum: f64 = 0.0;
        for (d_row, t_row) |dv, tv| {
            const ptv = @exp((@as(f64, @floatCast(tv)) - max_t64) * inv_temp) * inv_sum_t;
            const pdv = @exp((@as(f64, @floatCast(dv)) - max_d64) * inv_temp) * inv_sum_d;
            const diff = ptv - pdv;
            if (diff > 0.0) res_sum += diff;
        }
        const u_res = rng.nextUnitF64();
        const next_tok: u32 = if (res_sum > 1e-15) blk: {
            const target_u = u_res * res_sum;
            var cum: f64 = 0.0;
            var last_nz: u32 = 0;
            for (d_row, t_row, 0..) |dv, tv, v| {
                const ptv = @exp((@as(f64, @floatCast(tv)) - max_t64) * inv_temp) * inv_sum_t;
                const pdv = @exp((@as(f64, @floatCast(dv)) - max_d64) * inv_temp) * inv_sum_d;
                const diff = ptv - pdv;
                if (diff > 0.0) {
                    last_nz = @intCast(v);
                    cum += diff;
                    if (target_u < cum) break :blk @intCast(v);
                }
            }
            break :blk last_nz;
        } else try sampleDenseSoftmax(t_row, inv_temp, u_res);

        return .{
            .accepted_count = i,
            .next_token = next_tok,
            .all_accepted = false,
        };
    }

    const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
    const bonus_tok = try sampleDenseSoftmax(bonus_row, inv_temp, rng.nextUnitF64());
    return .{
        .accepted_count = k,
        .next_token = bonus_tok,
        .all_accepted = true,
    };
}

/// Zero-alloc variant of `verifyStochastic` using caller-owned reusable `f64` scratch buffers.
pub fn verifyStochasticWithScratch(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits: []const f32,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: SamplingConfig,
    p_draft: []f64,
    p_target: []f64,
    residual: []f64,
    rng: *SplitMix64,
) SpeculativeError!VerifyOutcome {
    const k = draft_tokens.len;
    if (vocab_size == 0) return error.EmptyLogits;
    if (draft_logits.len != k * vocab_size or target_logits.len != (k + 1) * vocab_size or
        p_draft.len != vocab_size or p_target.len != vocab_size or residual.len != vocab_size)
    {
        return error.LogitsShapeMismatch;
    }
    if (sampling_cfg.mode == .greedy) {
        return verifyGreedy(draft_tokens, target_logits, vocab_size);
    }
    try sampling_cfg.validate();

    for (0..k) |i| {
        const x = draft_tokens[i];
        if (x >= vocab_size) return error.TokenOutOfRange;

        const d_row = draft_logits[i * vocab_size .. (i + 1) * vocab_size];
        const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
        try computeFilteredProbs(allocator, d_row, sampling_cfg, p_draft);
        try computeFilteredProbs(allocator, t_row, sampling_cfg, p_target);

        const pd = p_draft[x];
        const pt = p_target[x];
        const accept_p: f64 = if (pd <= 0.0)
            (if (pt > 0.0) 1.0 else 0.0)
        else
            @min(1.0, pt / pd);

        const u = rng.nextUnitF64();
        if (u < accept_p) {
            continue;
        }

        // Rejected: sample from normalized residual `max(0, p_target - p_draft)`
        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| {
            const diff = @max(0.0, p_target[v] - p_draft[v]);
            residual[v] = diff;
            res_sum += diff;
        }
        const u_res = rng.nextUnitF64();
        const next_tok: u32 = if (res_sum > 1e-15) blk: {
            for (residual) |*rv| rv.* /= res_sum;
            break :blk sampleFromProbs(residual, u_res);
        } else sampleFromProbs(p_target, u_res);

        return .{
            .accepted_count = i,
            .next_token = next_tok,
            .all_accepted = false,
        };
    }

    // All K accepted -> sample bonus token from p_target[K]
    const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
    try computeFilteredProbs(allocator, bonus_row, sampling_cfg, p_target);
    const bonus_tok = sampleFromProbs(p_target, rng.nextUnitF64());
    return .{
        .accepted_count = k,
        .next_token = bonus_tok,
        .all_accepted = true,
    };
}

pub const SparseDraftDist = struct {
    ids: []const u32,
    probs: []const f64,
};

pub fn draftProbAt(sparse_dists: ?[]const SparseDraftDist, pos: usize, draft_tok: u32, tok: u32) f64 {
    if (sparse_dists) |sd| {
        const d = sd[pos];
        var sum: f64 = 0.0;
        for (d.ids, d.probs) |id, pr| {
            if (id == tok) sum += pr;
        }
        return sum;
    }
    return if (tok == draft_tok) 1.0 else 0.0;
}

/// Samples from exact normalized residual `max(0, p_target - p_draft)` directly over the
/// tiny sparse active support (`O(|active|)` time, zero dense `vocab_size` allocations).
pub fn sampleSparseResidual(
    active: []const SparseProb,
    sparse_dists: ?[]const SparseDraftDist,
    pos: usize,
    draft_tok: u32,
    u_res: f64,
) u32 {
    var res_sum: f64 = 0.0;
    for (active) |a| {
        const dp = draftProbAt(sparse_dists, pos, draft_tok, a.idx);
        res_sum += @max(0.0, a.p - dp);
    }
    if (res_sum > 1e-15) {
        const target_u = u_res * res_sum;
        var cum: f64 = 0.0;
        var last_nz: u32 = active[0].idx;
        for (active) |a| {
            const dp = draftProbAt(sparse_dists, pos, draft_tok, a.idx);
            const diff = @max(0.0, a.p - dp);
            if (diff > 0.0) {
                last_nz = a.idx;
                cum += diff;
                if (target_u < cum) return a.idx;
            }
        }
        return last_nz;
    }
    return sampleFromSparse(active, u_res);
}

/// Samples from exact normalized residual `max(0, p_target - p_draft)` for an unfiltered dense
/// softmax row (`top_k == null, top_p == 1.0, min_p == 0.0`), allocating `p_target` lazily once.
pub fn sampleDenseResidual(
    allocator: std.mem.Allocator,
    t_row: []const f32,
    max_f64: f64,
    inv_temp: f64,
    sum_exp: f64,
    sparse_dists: ?[]const SparseDraftDist,
    pos: usize,
    draft_tok: u32,
    u_res: f64,
) SpeculativeError!u32 {
    const vocab_size = t_row.len;
    const p_target = try allocator.alloc(f64, vocab_size);
    defer allocator.free(p_target);

    const inv_sum = 1.0 / sum_exp;
    for (t_row, 0..) |v, idx| {
        p_target[idx] = @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp) * inv_sum;
    }

    if (sparse_dists) |sd| {
        const d = sd[pos];
        for (d.ids, d.probs) |id, pr| {
            if (id < vocab_size) {
                p_target[id] = @max(0.0, p_target[id] - pr);
            }
        }
    } else {
        p_target[draft_tok] = 0.0;
    }

    var res_sum: f64 = 0.0;
    for (p_target) |rv| res_sum += rv;

    if (res_sum > 1e-15) {
        const target_u = u_res * res_sum;
        var cum: f64 = 0.0;
        var last_nz: usize = 0;
        for (p_target, 0..) |rv, idx| {
            if (rv > 0.0) {
                last_nz = idx;
                cum += rv;
                if (target_u < cum) return @intCast(idx);
            }
        }
        return @intCast(last_nz);
    }

    // Degenerate zero-residual fallback: sample directly from exact dense p_target.
    for (t_row, 0..) |v, idx| {
        p_target[idx] = @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp) * inv_sum;
    }
    return sampleFromProbs(p_target, u_res);
}

/// Exact lossless Leviathan rejection sampling for sparse/deterministic drafters
/// (AdaptiveSuffixDrafter where `sparse_dists == null` => 1-hot delta at `draft_tokens[i]`,
/// or DFlash-2 pairwise top-K proposals where `sparse_dists[i]` lists the normalized top-K support).
pub fn verifySparseStochastic(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    sparse_dists: ?[]const SparseDraftDist,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: SamplingConfig,
    rng: *SplitMix64,
) SpeculativeError!VerifyOutcome {
    const k = draft_tokens.len;
    if (vocab_size == 0) return error.EmptyLogits;
    if (target_logits.len != (k + 1) * vocab_size) return error.LogitsShapeMismatch;
    if (sparse_dists) |sd| {
        if (sd.len != k) return error.LogitsShapeMismatch;
    }
    if (sampling_cfg.mode == .greedy) {
        return verifyGreedy(draft_tokens, target_logits, vocab_size);
    }
    try sampling_cfg.validate();

    const needs_filter = sampling_cfg.top_k != null or sampling_cfg.top_p < 1.0 or sampling_cfg.min_p > 0.0;

    if (needs_filter) {
        var active: std.ArrayList(SparseProb) = .empty;
        defer active.deinit(allocator);
        try active.ensureTotalCapacity(allocator, 256);

        for (0..k) |i| {
            const x = draft_tokens[i];
            if (x >= vocab_size) return error.TokenOutOfRange;
            if (sparse_dists) |sd| {
                if (sd[i].ids.len != sd[i].probs.len) return error.LogitsShapeMismatch;
            }

            const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
            try extractFilteredSupport(allocator, t_row, sampling_cfg, &active);

            const pd = draftProbAt(sparse_dists, i, x, x);
            const pt = lookupSparseProb(active.items, x);
            const accept_p: f64 = if (pd <= 0.0)
                (if (pt > 0.0) 1.0 else 0.0)
            else
                @min(1.0, pt / pd);

            if (rng.nextUnitF64() < accept_p) {
                continue;
            }

            const next_tok = sampleSparseResidual(active.items, sparse_dists, i, x, rng.nextUnitF64());
            return .{
                .accepted_count = i,
                .next_token = next_tok,
                .all_accepted = false,
            };
        }

        const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
        try extractFilteredSupport(allocator, bonus_row, sampling_cfg, &active);
        const bonus_tok = sampleFromSparse(active.items, rng.nextUnitF64());
        return .{
            .accepted_count = k,
            .next_token = bonus_tok,
            .all_accepted = true,
        };
    }

    // Unfiltered dense temperature softmax (`top_k == null, top_p == 1.0, min_p == 0.0`):
    // zero sorting, zero allocation on accepted positions or bonus token.
    const inv_temp: f64 = 1.0 / @as(f64, @floatCast(sampling_cfg.temperature));
    for (0..k) |i| {
        const x = draft_tokens[i];
        if (x >= vocab_size) return error.TokenOutOfRange;
        if (sparse_dists) |sd| {
            if (sd[i].ids.len != sd[i].probs.len) return error.LogitsShapeMismatch;
        }

        const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
        var max_logit: f32 = -std.math.inf(f32);
        for (t_row) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteLogits;
            if (v > max_logit) max_logit = v;
        }
        const max_f64: f64 = @floatCast(max_logit);
        var sum_exp: f64 = 0.0;
        for (t_row) |v| {
            sum_exp += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
        }
        if (sum_exp <= 0.0 or !std.math.isFinite(sum_exp)) return error.NonFiniteLogits;

        const pt = @exp((@as(f64, @floatCast(t_row[x])) - max_f64) * inv_temp) / sum_exp;
        const pd = draftProbAt(sparse_dists, i, x, x);
        const accept_p: f64 = if (pd <= 0.0)
            (if (pt > 0.0) 1.0 else 0.0)
        else
            @min(1.0, pt / pd);

        if (rng.nextUnitF64() < accept_p) {
            continue;
        }

        const next_tok = try sampleDenseResidual(
            allocator,
            t_row,
            max_f64,
            inv_temp,
            sum_exp,
            sparse_dists,
            i,
            x,
            rng.nextUnitF64(),
        );
        return .{
            .accepted_count = i,
            .next_token = next_tok,
            .all_accepted = false,
        };
    }

    const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
    const bonus_tok = try sampleDenseSoftmax(bonus_row, inv_temp, rng.nextUnitF64());
    return .{
        .accepted_count = k,
        .next_token = bonus_tok,
        .all_accepted = true,
    };
}

fn buildSparseSupportFromTopK(
    allocator: std.mem.Allocator,
    ids: []const u32,
    vals: []const f32,
    cfg: SamplingConfig,
    out_cands: *std.ArrayList(SparseProb),
) SpeculativeError!void {
    out_cands.clearRetainingCapacity();
    var valid_len: usize = 0;
    for (ids, vals) |id, v| {
        if (id == 0xffffffff or !std.math.isFinite(v)) break;
        valid_len += 1;
    }
    if (valid_len == 0) return error.NonFiniteLogits;

    try out_cands.ensureTotalCapacity(allocator, valid_len);
    const max_f64: f64 = @floatCast(vals[0]);
    const inv_temp: f64 = 1.0 / @as(f64, @floatCast(cfg.temperature));

    var pre_mass: f64 = 0.0;
    for (ids[0..valid_len], vals[0..valid_len]) |id, v| {
        const e = @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
        out_cands.appendAssumeCapacity(.{ .idx = id, .p = e });
        pre_mass += e;
    }

    if (cfg.min_p > 0.0 and out_cands.items.len > 1) {
        const thresh: f64 = @as(f64, @floatCast(cfg.min_p)) * out_cands.items[0].p;
        var m_keep: usize = 1;
        while (m_keep < out_cands.items.len and out_cands.items[m_keep].p >= thresh) : (m_keep += 1) {}
        out_cands.items.len = m_keep;
        pre_mass = 0.0;
        for (out_cands.items) |c| pre_mass += c.p;
    }

    if (cfg.top_p < 1.0 and out_cands.items.len > 1) {
        const tp: f64 = @as(f64, @floatCast(cfg.top_p)) * pre_mass;
        var cum: f64 = 0.0;
        var p_keep: usize = out_cands.items.len;
        for (out_cands.items, 0..) |c, idx| {
            cum += c.p;
            if (cum >= tp) {
                p_keep = idx + 1;
                break;
            }
        }
        out_cands.items.len = @max(@as(usize, 1), @min(p_keep, out_cands.items.len));
    }

    var sum: f64 = 0.0;
    for (out_cands.items) |c| sum += c.p;
    if (sum > 0.0) {
        const inv = 1.0 / sum;
        for (out_cands.items) |*c| c.p *= inv;
    } else {
        for (out_cands.items) |*c| c.p = 0.0;
        out_cands.items[0].p = 1.0;
    }
}

/// GPU-accelerated exact lossless Leviathan rejection sampling using pre-extracted GPU top-K
/// `(topk_ids, topk_vals, topk_flags)` for `sampling_cfg.top_k != null`.
/// Falls back transparently to `target_logits` ONLY if a row's GPU flag reports overflow (`flag & 2 != 0`).
pub fn verifySparseStochasticFromTopK(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    sparse_dists: ?[]const SparseDraftDist,
    topk_ids: []const u32,
    topk_vals: []const f32,
    topk_flags: []const u32,
    top_k: usize,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: SamplingConfig,
    rng: *SplitMix64,
) SpeculativeError!VerifyOutcome {
    var scratch = SparseVerifyScratch{};
    defer scratch.deinit(allocator);
    return verifySparseStochasticFromTopKWithScratch(
        allocator,
        draft_tokens,
        sparse_dists,
        topk_ids,
        topk_vals,
        topk_flags,
        top_k,
        target_logits,
        vocab_size,
        sampling_cfg,
        &scratch,
        rng,
    );
}

/// Reusable-scratch variant of `verifySparseStochasticFromTopK` (avoids per-step `ArrayList` allocs).
pub fn verifySparseStochasticFromTopKWithScratch(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    sparse_dists: ?[]const SparseDraftDist,
    topk_ids: []const u32,
    topk_vals: []const f32,
    topk_flags: []const u32,
    top_k: usize,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: SamplingConfig,
    scratch: *SparseVerifyScratch,
    rng: *SplitMix64,
) SpeculativeError!VerifyOutcome {
    const k = draft_tokens.len;
    const m = k + 1;
    if (vocab_size == 0 or top_k == 0) return error.EmptyLogits;
    if (topk_ids.len != m * top_k or topk_vals.len != m * top_k or topk_flags.len != m or target_logits.len != m * vocab_size) {
        return error.LogitsShapeMismatch;
    }
    if (sparse_dists) |sd| {
        if (sd.len != k) return error.LogitsShapeMismatch;
    }
    try sampling_cfg.validate();

    const active = &scratch.active;
    active.clearRetainingCapacity();
    try active.ensureTotalCapacity(allocator, top_k);

    for (0..k) |i| {
        const x = draft_tokens[i];
        if (x >= vocab_size) return error.TokenOutOfRange;
        if (sparse_dists) |sd| {
            if (sd[i].ids.len != sd[i].probs.len) return error.LogitsShapeMismatch;
        }

        const flag = topk_flags[i];
        if ((flag & 1) != 0) return error.NonFiniteLogits;
        if ((flag & 2) != 0) {
            const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
            try extractFilteredSupport(allocator, t_row, sampling_cfg, active);
        } else {
            try buildSparseSupportFromTopK(
                allocator,
                topk_ids[i * top_k .. (i + 1) * top_k],
                topk_vals[i * top_k .. (i + 1) * top_k],
                sampling_cfg,
                active,
            );
        }

        const pd = draftProbAt(sparse_dists, i, x, x);
        const pt = lookupSparseProb(active.items, x);
        const accept_p: f64 = if (pd <= 0.0)
            (if (pt > 0.0) 1.0 else 0.0)
        else
            @min(1.0, pt / pd);

        if (rng.nextUnitF64() < accept_p) {
            continue;
        }

        const next_tok = sampleSparseResidual(active.items, sparse_dists, i, x, rng.nextUnitF64());
        return .{
            .accepted_count = i,
            .next_token = next_tok,
            .all_accepted = false,
        };
    }

    const bflag = topk_flags[k];
    if ((bflag & 1) != 0) return error.NonFiniteLogits;
    if ((bflag & 2) != 0) {
        const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
        try extractFilteredSupport(allocator, bonus_row, sampling_cfg, active);
    } else {
        try buildSparseSupportFromTopK(
            allocator,
            topk_ids[k * top_k .. (k + 1) * top_k],
            topk_vals[k * top_k .. (k + 1) * top_k],
            sampling_cfg,
            active,
        );
    }
    const bonus_tok = sampleFromSparse(active.items, rng.nextUnitF64());
    return .{
        .accepted_count = k,
        .next_token = bonus_tok,
        .all_accepted = true,
    };
}

/// Attempts to construct the exact filtered probability support from GPU Top-K + full-vocab `sum_exp`
/// when `cfg.top_k == null` (`top_p < 1.0` or `min_p > 0.0`). Returns `false` if the support may spill
/// past `top_k` (caller must fall back to scanning `target_logits` for that row).
pub fn tryBuildSparseSupportFromTopKWithSumExp(
    allocator: std.mem.Allocator,
    ids: []const u32,
    vals: []const f32,
    flag: u32,
    full_sum_exp_f32: f32,
    cfg: SamplingConfig,
    out_cands: *std.ArrayList(SparseProb),
) SpeculativeError!bool {
    if ((flag & 1) != 0) return error.NonFiniteLogits;
    if ((flag & 2) != 0) return false;
    if (cfg.top_k) |tk| {
        if (tk == 0 or tk > ids.len) return false;
        try buildSparseSupportFromTopK(allocator, ids[0..tk], vals[0..tk], cfg, out_cands);
        return true;
    }
    if (cfg.min_p <= 0.0 and cfg.top_p >= 1.0) return false;

    const full_sum_exp: f64 = @floatCast(full_sum_exp_f32);
    if (!std.math.isFinite(full_sum_exp) or full_sum_exp <= 0.0) return false;

    out_cands.clearRetainingCapacity();
    var valid_len: usize = 0;
    for (ids, vals) |id, v| {
        if (id == 0xffffffff or !std.math.isFinite(v)) break;
        valid_len += 1;
    }
    if (valid_len == 0) return error.NonFiniteLogits;

    try out_cands.ensureTotalCapacity(allocator, valid_len);
    const max_f64: f64 = @floatCast(vals[0]);
    const inv_temp: f64 = 1.0 / @as(f64, @floatCast(cfg.temperature));

    var sum_k: f64 = 0.0;
    for (ids[0..valid_len], vals[0..valid_len]) |id, v| {
        const e = @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
        out_cands.appendAssumeCapacity(.{ .idx = id, .p = e });
        sum_k += e;
    }

    if (cfg.min_p > 0.0) {
        const thresh: f64 = @as(f64, @floatCast(cfg.min_p)) * out_cands.items[0].p;
        if (valid_len == ids.len and out_cands.items[valid_len - 1].p >= thresh) {
            return false;
        }
        var m_keep: usize = 1;
        while (m_keep < out_cands.items.len and out_cands.items[m_keep].p >= thresh) : (m_keep += 1) {}
        out_cands.items.len = m_keep;
        var pre_mass: f64 = 0.0;
        for (out_cands.items) |c| pre_mass += c.p;

        if (cfg.top_p < 1.0 and out_cands.items.len > 1) {
            const tp: f64 = @as(f64, @floatCast(cfg.top_p)) * pre_mass;
            var cum: f64 = 0.0;
            var p_keep: usize = out_cands.items.len;
            for (out_cands.items, 0..) |c, idx| {
                cum += c.p;
                if (cum >= tp) {
                    p_keep = idx + 1;
                    break;
                }
            }
            out_cands.items.len = @max(@as(usize, 1), @min(p_keep, out_cands.items.len));
        }
    } else {
        // `top_k == null`, `min_p == 0`, `top_p < 1.0`: use exact full-vocab `full_sum_exp`.
        const eff_total = @max(sum_k, full_sum_exp);
        const tp: f64 = @as(f64, @floatCast(cfg.top_p)) * eff_total;
        if (valid_len == ids.len and sum_k < tp * 1.001) {
            return false;
        }
        var cum: f64 = 0.0;
        var p_keep: usize = out_cands.items.len;
        for (out_cands.items, 0..) |c, idx| {
            cum += c.p;
            if (cum >= tp) {
                p_keep = idx + 1;
                break;
            }
        }
        out_cands.items.len = @max(@as(usize, 1), @min(p_keep, out_cands.items.len));
    }

    var sum: f64 = 0.0;
    for (out_cands.items) |c| sum += c.p;
    if (sum > 0.0) {
        const inv = 1.0 / sum;
        for (out_cands.items) |*c| c.p *= inv;
    } else {
        for (out_cands.items) |*c| c.p = 0.0;
        out_cands.items[0].p = 1.0;
    }
    return true;
}

fn sparseGreaterThanDesc(_: void, a: SparseProb, b: SparseProb) bool {
    if (a.p != b.p) return a.p > b.p;
    return a.idx < b.idx;
}

/// Fast 1-pass SIMD `top_p` spill extractor reusing GPU-computed `max_logit` (`topk_vals[0]`),
/// finiteness flag (`(flag & 1) == 0`), and exact full-vocab `full_sum_exp`.
/// Eliminates Pass 1 finiteness/argmax scan and all tail `@exp()` evaluations when `top_p < 1.0`
/// spills past `TOPK_SPLITV_MAX_K` (64). Returns `false` if even a 10-nat band does not cover
/// `top_p * full_sum_exp` (caller falls back to full `extractFilteredSupport`).
pub fn tryExtractTopPFromKnownSumExp(
    allocator: std.mem.Allocator,
    logits: []const f32,
    max_logit: f32,
    flag: u32,
    full_sum_exp_f32: f32,
    cfg: SamplingConfig,
    out_cands: *std.ArrayList(SparseProb),
) SpeculativeError!bool {
    if ((flag & 1) != 0) return error.NonFiniteLogits;
    if (cfg.top_k != null or cfg.min_p > 0.0 or cfg.top_p >= 1.0) return false;
    if (!std.math.isFinite(max_logit)) return false;
    const full_sum_exp: f64 = @floatCast(full_sum_exp_f32);
    if (!std.math.isFinite(full_sum_exp) or full_sum_exp <= 0.0) return false;

    const max_f64: f64 = @floatCast(max_logit);
    const temp_f64: f64 = @floatCast(cfg.temperature);
    const inv_temp: f64 = 1.0 / temp_f64;
    const top_p_f64: f64 = @floatCast(cfg.top_p);
    const band_widths = [_]f64{ 6.0, 10.0 };

    for (band_widths) |band_w| {
        out_cands.clearRetainingCapacity();
        const raw_cut = max_f64 - band_w * temp_f64;
        const cut_f32: f32 = if (raw_cut <= -@as(f64, std.math.floatMax(f32)))
            -std.math.floatMax(f32)
        else
            @as(f32, @floatCast(raw_cut)) - 1e-4;

        const Vec = @Vector(8, f32);
        var i: usize = 0;
        const n = logits.len;
        while (i + 8 <= n) : (i += 8) {
            const vec: Vec = logits[i..][0..8].*;
            if (@reduce(.Max, vec) >= cut_f32) {
                inline for (0..8) |lane| {
                    const v = vec[lane];
                    if (v >= cut_f32) {
                        try out_cands.append(allocator, .{ .idx = @intCast(i + lane), .p = @floatCast(v) });
                    }
                }
            }
        }
        while (i < n) : (i += 1) {
            const v = logits[i];
            if (v >= cut_f32) {
                try out_cands.append(allocator, .{ .idx = @intCast(i), .p = @floatCast(v) });
            }
        }

        if (out_cands.items.len == 0) continue;
        std.mem.sort(SparseProb, out_cands.items, {}, sparseGreaterThanDesc);

        var cand_sum: f64 = 0.0;
        for (out_cands.items) |*c| {
            const e = @exp((c.p - max_f64) * inv_temp);
            c.p = e;
            cand_sum += e;
        }
        const eff_total = @max(cand_sum, full_sum_exp);
        const tp = top_p_f64 * eff_total;
        if (cand_sum >= tp * 1.001) {
            var cum: f64 = 0.0;
            var p_keep: usize = out_cands.items.len;
            for (out_cands.items, 0..) |c, idx| {
                cum += c.p;
                if (cum >= tp) {
                    p_keep = idx + 1;
                    break;
                }
            }
            out_cands.items.len = @max(@as(usize, 1), @min(p_keep, out_cands.items.len));
            var sum: f64 = 0.0;
            for (out_cands.items) |c| sum += c.p;
            if (sum > 0.0) {
                const inv = 1.0 / sum;
                for (out_cands.items) |*c| c.p *= inv;
            } else {
                for (out_cands.items) |*c| c.p = 0.0;
                out_cands.items[0].p = 1.0;
            }
            return true;
        }
    }
    return false;
}

/// GPU-accelerated exact lossless Leviathan rejection sampling using GPU Top-K + full-vocab `sum_exp`
/// (supports `top_k == null` with `top_p < 1.0` or `min_p > 0.0`, falling back per-row to `target_logits`
/// only when filtered support spills past `top_k`).
pub fn verifySparseStochasticFromTopKWithSumExp(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    sparse_dists: ?[]const SparseDraftDist,
    topk_ids: []const u32,
    topk_vals: []const f32,
    topk_flags: []const u32,
    topk_sum_exp: []const f32,
    top_k: usize,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: SamplingConfig,
    rng: *SplitMix64,
) SpeculativeError!VerifyOutcome {
    var scratch = SparseVerifyScratch{};
    defer scratch.deinit(allocator);
    return verifySparseStochasticFromTopKWithSumExpScratch(
        allocator,
        draft_tokens,
        sparse_dists,
        topk_ids,
        topk_vals,
        topk_flags,
        topk_sum_exp,
        top_k,
        target_logits,
        vocab_size,
        sampling_cfg,
        &scratch,
        rng,
    );
}

fn idInTopK(ids: []const u32, tok: u32) bool {
    for (ids) |id| {
        if (id == tok) return true;
    }
    return false;
}

/// Samples from exact normalized residual `max(0, p_target - p_draft)` for an unfiltered dense
/// temperature softmax row (`top_k == null, top_p == 1.0, min_p == 0.0`) using GPU-computed
/// `topk_ids`, `topk_vals`, and full-vocab `sum_exp`.
/// Computes exact `Z_res = 1 - sum_{j in D} min(p_t(j), p_d(j))` in `O(|D|)` time, then checks
/// GPU top-K first (resolves >95% of rejections in `O(top_k)` with zero 200K scan or allocation);
/// only rare tail draws scan `t_row` linearly with 8-wide SIMD filtering (zero sort).
fn sampleDenseResidualFromTopKWithSumExp(
    allocator: std.mem.Allocator,
    t_row: []const f32,
    topk_ids: []const u32,
    topk_vals: []const f32,
    flag: u32,
    max_f64: f64,
    inv_temp: f64,
    sum_exp: f64,
    sparse_dists: ?[]const SparseDraftDist,
    pos: usize,
    draft_tok: u32,
    u_res: f64,
) SpeculativeError!u32 {
    const vocab_size = t_row.len;
    const inv_sum = 1.0 / sum_exp;

    // Exact overlap `sum_{j in D} min(p_t(j), p_d(j))` in O(|D|) time (deduped for safety).
    var overlap: f64 = 0.0;
    if (sparse_dists) |sd| {
        const d = sd[pos];
        for (d.ids, 0..) |id, idx| {
            if (id >= vocab_size) continue;
            var dup = false;
            for (d.ids[0..idx]) |prev_id| {
                if (prev_id == id) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const pd = draftProbAt(sparse_dists, pos, draft_tok, id);
            if (pd <= 0.0) continue;
            const pt = @exp((@as(f64, @floatCast(t_row[id])) - max_f64) * inv_temp) * inv_sum;
            overlap += @min(pt, pd);
        }
    } else {
        const pt = @exp((@as(f64, @floatCast(t_row[draft_tok])) - max_f64) * inv_temp) * inv_sum;
        overlap = @min(pt, 1.0);
    }

    const z_res = 1.0 - overlap;
    if (z_res <= 1e-12 or (flag & 2) != 0) {
        return sampleDenseResidual(allocator, t_row, max_f64, inv_temp, sum_exp, sparse_dists, pos, draft_tok, u_res);
    }

    var valid_len: usize = 0;
    for (topk_ids, topk_vals) |id, v| {
        if (id == 0xffffffff or !std.math.isFinite(v)) break;
        valid_len += 1;
    }
    if (valid_len == 0) {
        return sampleDenseResidual(allocator, t_row, max_f64, inv_temp, sum_exp, sparse_dists, pos, draft_tok, u_res);
    }

    const target_u = u_res * z_res;
    var cum: f64 = 0.0;
    const valid_ids = topk_ids[0..valid_len];
    for (valid_ids, topk_vals[0..valid_len]) |id, v| {
        const pt = @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp) * inv_sum;
        const pd = draftProbAt(sparse_dists, pos, draft_tok, id);
        const diff = @max(0.0, pt - pd);
        if (diff > 0.0) {
            cum += diff;
            if (target_u < cum) return id;
        }
    }

    // Rare tail outside GPU top-K: single SIMD-filtered linear scan (zero allocation, zero sort).
    const last_topk_val = topk_vals[valid_len - 1];
    const temp_f64 = 1.0 / inv_temp;
    const raw_cut = max_f64 - 36.0 * temp_f64;
    const zero_cut_f32: f32 = if (raw_cut <= -@as(f64, std.math.floatMax(f32)))
        -std.math.floatMax(f32)
    else
        @floatCast(raw_cut);

    const Vec = @Vector(8, f32);
    var idx: usize = 0;
    while (idx + 8 <= vocab_size) : (idx += 8) {
        const vec: Vec = t_row[idx..][0..8].*;
        if (@reduce(.Max, vec) < zero_cut_f32) continue;
        inline for (0..8) |lane| {
            const v = vec[lane];
            if (v >= zero_cut_f32) {
                const tok: u32 = @intCast(idx + lane);
                if (v < last_topk_val or !idInTopK(valid_ids, tok)) {
                    const pt = @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp) * inv_sum;
                    const pd = draftProbAt(sparse_dists, pos, draft_tok, tok);
                    const diff = @max(0.0, pt - pd);
                    if (diff > 0.0) {
                        cum += diff;
                        if (target_u < cum) return tok;
                    }
                }
            }
        }
    }
    while (idx < vocab_size) : (idx += 1) {
        const v = t_row[idx];
        if (v < zero_cut_f32) continue;
        const tok: u32 = @intCast(idx);
        if (v < last_topk_val or !idInTopK(valid_ids, tok)) {
            const pt = @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp) * inv_sum;
            const pd = draftProbAt(sparse_dists, pos, draft_tok, tok);
            const diff = @max(0.0, pt - pd);
            if (diff > 0.0) {
                cum += diff;
                if (target_u < cum) return tok;
            }
        }
    }

    // FP32 `sum_exp` rounding overshoot guard: fall back to exact FP64 dense residual.
    return sampleDenseResidual(allocator, t_row, max_f64, inv_temp, sum_exp, sparse_dists, pos, draft_tok, u_res);
}

/// Samples a bonus token from an unfiltered dense temperature softmax row using GPU-computed
/// `topk_ids`, `topk_vals`, and full-vocab `sum_exp`. Resolves >95% of draws in `O(top_k)` with
/// zero 200K scan, zero sort, and zero allocation.
fn sampleDenseBonusFromTopKWithSumExp(
    bonus_row: []const f32,
    topk_ids: []const u32,
    topk_vals: []const f32,
    flag: u32,
    max_f64: f64,
    inv_temp: f64,
    sum_exp: f64,
    u: f64,
) SpeculativeError!u32 {
    if ((flag & 2) != 0) {
        return sampleDenseSoftmax(bonus_row, inv_temp, u);
    }
    var valid_len: usize = 0;
    for (topk_ids, topk_vals) |id, v| {
        if (id == 0xffffffff or !std.math.isFinite(v)) break;
        valid_len += 1;
    }
    if (valid_len == 0) {
        return sampleDenseSoftmax(bonus_row, inv_temp, u);
    }

    const target_u = u * sum_exp;
    var cum: f64 = 0.0;
    const valid_ids = topk_ids[0..valid_len];
    for (valid_ids, topk_vals[0..valid_len]) |id, v| {
        cum += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
        if (target_u < cum) return id;
    }

    const last_topk_val = topk_vals[valid_len - 1];
    const temp_f64 = 1.0 / inv_temp;
    const raw_cut = max_f64 - 36.0 * temp_f64;
    const zero_cut_f32: f32 = if (raw_cut <= -@as(f64, std.math.floatMax(f32)))
        -std.math.floatMax(f32)
    else
        @floatCast(raw_cut);

    const vocab_size = bonus_row.len;
    const Vec = @Vector(8, f32);
    var idx: usize = 0;
    while (idx + 8 <= vocab_size) : (idx += 8) {
        const vec: Vec = bonus_row[idx..][0..8].*;
        if (@reduce(.Max, vec) < zero_cut_f32) continue;
        inline for (0..8) |lane| {
            const v = vec[lane];
            if (v >= zero_cut_f32) {
                const tok: u32 = @intCast(idx + lane);
                if (v < last_topk_val or !idInTopK(valid_ids, tok)) {
                    cum += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                    if (target_u < cum) return tok;
                }
            }
        }
    }
    while (idx < vocab_size) : (idx += 1) {
        const v = bonus_row[idx];
        if (v < zero_cut_f32) continue;
        const tok: u32 = @intCast(idx);
        if (v < last_topk_val or !idInTopK(valid_ids, tok)) {
            cum += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
            if (target_u < cum) return tok;
        }
    }

    return sampleDenseSoftmax(bonus_row, inv_temp, u);
}

/// Reusable-scratch variant of `verifySparseStochasticFromTopKWithSumExp` (zero per-step `ArrayList` allocs).
pub fn verifySparseStochasticFromTopKWithSumExpScratch(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    sparse_dists: ?[]const SparseDraftDist,
    topk_ids: []const u32,
    topk_vals: []const f32,
    topk_flags: []const u32,
    topk_sum_exp: []const f32,
    top_k: usize,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: SamplingConfig,
    scratch: *SparseVerifyScratch,
    rng: *SplitMix64,
) SpeculativeError!VerifyOutcome {
    const k = draft_tokens.len;
    const m = k + 1;
    if (vocab_size == 0 or top_k == 0) return error.EmptyLogits;
    if (topk_ids.len != m * top_k or topk_vals.len != m * top_k or topk_flags.len != m or
        topk_sum_exp.len != m or target_logits.len != m * vocab_size)
    {
        return error.LogitsShapeMismatch;
    }
    if (sparse_dists) |sd| {
        if (sd.len != k) return error.LogitsShapeMismatch;
    }
    try sampling_cfg.validate();

    // Unfiltered pure temperature softmax (`top_k == null, min_p == 0, top_p == 1`):
    // O(1) acceptance test per draft token using GPU `max_logit` + full-vocab `sum_exp`,
    // and O(top_k) fast-path residual/bonus draw (zero 200K sort, zero allocation!).
    const unfiltered_dense = sampling_cfg.top_k == null and sampling_cfg.min_p <= 0.0 and sampling_cfg.top_p >= 1.0;
    if (unfiltered_dense) {
        const inv_temp: f64 = 1.0 / @as(f64, @floatCast(sampling_cfg.temperature));
        for (0..k) |i| {
            const x = draft_tokens[i];
            if (x >= vocab_size) return error.TokenOutOfRange;
            if (sparse_dists) |sd| {
                if (sd[i].ids.len != sd[i].probs.len) return error.LogitsShapeMismatch;
            }
            if ((topk_flags[i] & 1) != 0) return error.NonFiniteLogits;

            const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
            var max_f64: f64 = @floatCast(topk_vals[i * top_k]);
            var sum_exp: f64 = @floatCast(topk_sum_exp[i]);
            if (!std.math.isFinite(max_f64) or !std.math.isFinite(sum_exp) or sum_exp <= 0.0) {
                var max_logit: f32 = -std.math.inf(f32);
                for (t_row) |v| {
                    if (!std.math.isFinite(v)) return error.NonFiniteLogits;
                    if (v > max_logit) max_logit = v;
                }
                max_f64 = @floatCast(max_logit);
                sum_exp = 0.0;
                for (t_row) |v| sum_exp += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                if (!std.math.isFinite(sum_exp) or sum_exp <= 0.0) return error.NonFiniteLogits;
            }

            const pt = @min(1.0, @exp((@as(f64, @floatCast(t_row[x])) - max_f64) * inv_temp) / sum_exp);
            const pd = draftProbAt(sparse_dists, i, x, x);
            const accept_p: f64 = if (pd <= 0.0)
                (if (pt > 0.0) 1.0 else 0.0)
            else
                @min(1.0, pt / pd);

            if (rng.nextUnitF64() < accept_p) {
                continue;
            }

            const next_tok = try sampleDenseResidualFromTopKWithSumExp(
                allocator,
                t_row,
                topk_ids[i * top_k .. (i + 1) * top_k],
                topk_vals[i * top_k .. (i + 1) * top_k],
                topk_flags[i],
                max_f64,
                inv_temp,
                sum_exp,
                sparse_dists,
                i,
                x,
                rng.nextUnitF64(),
            );
            return .{
                .accepted_count = i,
                .next_token = next_tok,
                .all_accepted = false,
            };
        }

        if ((topk_flags[k] & 1) != 0) return error.NonFiniteLogits;
        const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
        const b_max: f64 = @floatCast(topk_vals[k * top_k]);
        const b_sum: f64 = @floatCast(topk_sum_exp[k]);
        const bonus_tok = if (std.math.isFinite(b_max) and std.math.isFinite(b_sum) and b_sum > 0.0)
            try sampleDenseBonusFromTopKWithSumExp(
                bonus_row,
                topk_ids[k * top_k .. (k + 1) * top_k],
                topk_vals[k * top_k .. (k + 1) * top_k],
                topk_flags[k],
                b_max,
                inv_temp,
                b_sum,
                rng.nextUnitF64(),
            )
        else
            try sampleDenseSoftmax(bonus_row, inv_temp, rng.nextUnitF64());

        return .{
            .accepted_count = k,
            .next_token = bonus_tok,
            .all_accepted = true,
        };
    }

    const active = &scratch.active;
    active.clearRetainingCapacity();
    try active.ensureTotalCapacity(allocator, top_k);

    for (0..k) |i| {
        const x = draft_tokens[i];
        if (x >= vocab_size) return error.TokenOutOfRange;
        if (sparse_dists) |sd| {
            if (sd[i].ids.len != sd[i].probs.len) return error.LogitsShapeMismatch;
        }

        const ok = try tryBuildSparseSupportFromTopKWithSumExp(
            allocator,
            topk_ids[i * top_k .. (i + 1) * top_k],
            topk_vals[i * top_k .. (i + 1) * top_k],
            topk_flags[i],
            topk_sum_exp[i],
            sampling_cfg,
            active,
        );
        if (!ok) {
            const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
            const fast_ok = try tryExtractTopPFromKnownSumExp(
                allocator,
                t_row,
                topk_vals[i * top_k],
                topk_flags[i],
                topk_sum_exp[i],
                sampling_cfg,
                active,
            );
            if (!fast_ok) {
                try extractFilteredSupport(allocator, t_row, sampling_cfg, active);
            }
        }

        const pd = draftProbAt(sparse_dists, i, x, x);
        const pt = lookupSparseProb(active.items, x);
        const accept_p: f64 = if (pd <= 0.0)
            (if (pt > 0.0) 1.0 else 0.0)
        else
            @min(1.0, pt / pd);

        if (rng.nextUnitF64() < accept_p) {
            continue;
        }

        const next_tok = sampleSparseResidual(active.items, sparse_dists, i, x, rng.nextUnitF64());
        return .{
            .accepted_count = i,
            .next_token = next_tok,
            .all_accepted = false,
        };
    }

    const bok = try tryBuildSparseSupportFromTopKWithSumExp(
        allocator,
        topk_ids[k * top_k .. (k + 1) * top_k],
        topk_vals[k * top_k .. (k + 1) * top_k],
        topk_flags[k],
        topk_sum_exp[k],
        sampling_cfg,
        active,
    );
    if (!bok) {
        const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
        const fast_bok = try tryExtractTopPFromKnownSumExp(
            allocator,
            bonus_row,
            topk_vals[k * top_k],
            topk_flags[k],
            topk_sum_exp[k],
            sampling_cfg,
            active,
        );
        if (!fast_bok) {
            try extractFilteredSupport(allocator, bonus_row, sampling_cfg, active);
        }
    }
    const bonus_tok = sampleFromSparse(active.items, rng.nextUnitF64());
    return .{
        .accepted_count = k,
        .next_token = bonus_tok,
        .all_accepted = true,
    };
}

pub const RfrtSpeculativeOptions = struct {
    draft_k: usize = 4,
    max_new_tokens: usize = 64,
    eos_token_id: ?u32 = null,
    sampling: SamplingConfig = .{},
};

pub const RfrtSpeculativeResult = struct {
    allocator: std.mem.Allocator,
    tokens: []u32,
    stats: SpeculativeStats,

    pub fn deinit(self: *RfrtSpeculativeResult) void {
        self.allocator.free(self.tokens);
    }
};

fn getNextLogits(sess: anytype) ![]const f32 {
    const Ret = @typeInfo(@TypeOf(@TypeOf(sess.*).nextLogits)).@"fn".return_type.?;
    if (@typeInfo(Ret) == .error_union) {
        return try sess.nextLogits();
    }
    return sess.nextLogits();
}

/// Generic lossless dual-model speculative decoder for any two `RFRT` / `PHOTON` sessions
/// (`DraftSession` + `TargetSession`, e.g. `SmolPHOTON-135M` drafting for `SmolPHOTON-360M`/`3B`,
/// or `Qwen3-0.6B` drafting for `Qwen3-8B` via `MetalSession` or CPU `GenerationSession`!).
///
/// Both session types must support:
/// - `reset() !void`
/// - `prefill(prompt: []const u32) !void`
/// - `nextLogits() []const f32`
/// - `stepForcedToken(token: u32) !StepResult`
///
/// Verification is 100% lossless (greedy exact match or Leviathan rejection sampling) and keeps
/// both sessions strictly synchronized via exact prefix-replay rollback when a draft is rejected.
pub fn runRfrtDualModelSpeculative(
    comptime DraftSession: type,
    comptime TargetSession: type,
    allocator: std.mem.Allocator,
    draft_sess: *DraftSession,
    target_sess: *TargetSession,
    prompt: []const u32,
    vocab_size: usize,
    opts: RfrtSpeculativeOptions,
) !RfrtSpeculativeResult {
    if (prompt.len == 0) return error.EmptyPrompt;
    if (opts.draft_k == 0 or opts.draft_k > 16) return error.InvalidDraftCount;
    try opts.sampling.validate();

    var rng = SplitMix64.init(opts.sampling.seed);

    // Build full committed token history so rollback is 100% bit-exact for ANY RFRT session
    // (including SWA ring-buffer sessions where speculative writes could otherwise wrap).
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(allocator);
    try history.appendSlice(allocator, prompt);

    var emitted: std.ArrayList(u32) = .empty;
    errdefer emitted.deinit(allocator);

    try target_sess.reset();
    try target_sess.prefill(prompt);
    try draft_sess.reset();
    try draft_sess.prefill(prompt);

    var stats = SpeculativeStats{};
    if (opts.max_new_tokens == 0) {
        return .{
            .allocator = allocator,
            .tokens = try emitted.toOwnedSlice(allocator),
            .stats = stats,
        };
    }

    // First token directly from target prefill logits (exact match with target-only!)
    const init_target_logits = try getNextLogits(target_sess);
    var cur_tok: u32 = if (opts.sampling.mode == .greedy)
        try sampler_mod.sampleGreedy(init_target_logits)
    else blk: {
        const p = try allocator.alloc(f64, vocab_size);
        defer allocator.free(p);
        try computeFilteredProbs(allocator, init_target_logits, opts.sampling, p);
        break :blk sampleFromProbs(p, rng.nextUnitF64());
    };

    try emitted.append(allocator, cur_tok);
    stats.total_emitted += 1;
    if (opts.eos_token_id) |eos| {
        if (cur_tok == eos) {
            return .{
                .allocator = allocator,
                .tokens = try emitted.toOwnedSlice(allocator),
                .stats = stats,
            };
        }
    }

    var draft_toks: [16]u32 = undefined;
    const draft_logits = try allocator.alloc(f32, opts.draft_k * vocab_size);
    defer allocator.free(draft_logits);
    const target_logits = try allocator.alloc(f32, (opts.draft_k + 1) * vocab_size);
    defer allocator.free(target_logits);
    var verify_scratch = SparseVerifyScratch{};
    defer verify_scratch.deinit(allocator);
    var sample_active: std.ArrayList(SparseProb) = .empty;
    defer sample_active.deinit(allocator);

    while (emitted.items.len < opts.max_new_tokens) {
        const remaining = opts.max_new_tokens - emitted.items.len;
        const k: usize = @min(opts.draft_k, remaining);

        // 1. Draft K tokens autoregressively starting from `cur_tok`
        _ = try draft_sess.stepForcedToken(cur_tok);
        for (0..k) |i| {
            const dl = try getNextLogits(draft_sess);
            @memcpy(draft_logits[i * vocab_size .. (i + 1) * vocab_size], dl[0..vocab_size]);
            const d_tok: u32 = if (opts.sampling.mode == .greedy)
                try sampler_mod.sampleGreedy(dl[0..vocab_size])
            else blk: {
                try extractFilteredSupport(allocator, dl[0..vocab_size], opts.sampling, &sample_active);
                break :blk sampleFromSparse(sample_active.items, rng.nextUnitF64());
            };
            draft_toks[i] = d_tok;
            if (i + 1 < k) {
                _ = try draft_sess.stepForcedToken(d_tok);
            }
        }

        // 2. Verify `[cur_tok, d_0, ..., d_{k-1}]` on Target (batched if supported, else sequential)
        if (@hasDecl(TargetSession, "verifyBatchForcedTokens")) {
            var verify_toks: [17]u32 = undefined;
            verify_toks[0] = cur_tok;
            @memcpy(verify_toks[1 .. 1 + k], draft_toks[0..k]);
            try target_sess.verifyBatchForcedTokens(verify_toks[0 .. k + 1], target_logits[0 .. (k + 1) * vocab_size]);
        } else {
            _ = try target_sess.stepForcedToken(cur_tok);
            @memcpy(target_logits[0..vocab_size], (try getNextLogits(target_sess))[0..vocab_size]);
            for (0..k) |i| {
                _ = try target_sess.stepForcedToken(draft_toks[i]);
                @memcpy(target_logits[(i + 1) * vocab_size .. (i + 2) * vocab_size], (try getNextLogits(target_sess))[0..vocab_size]);
            }
        }

        // 3. Exact lossless acceptance (greedy or sparse-first Leviathan stochastic)
        const outcome = if (opts.sampling.mode == .greedy)
            try verifyGreedy(draft_toks[0..k], target_logits[0 .. (k + 1) * vocab_size], vocab_size)
        else
            try verifyStochasticSparseWithScratch(
                allocator,
                draft_toks[0..k],
                draft_logits[0 .. k * vocab_size],
                target_logits[0 .. (k + 1) * vocab_size],
                vocab_size,
                opts.sampling,
                &verify_scratch,
                &rng,
            );

        stats.steps += 1;
        stats.draft_proposed += k;
        stats.draft_accepted += outcome.accepted_count;

        // Commit `cur_tok` + accepted drafts to history
        try history.append(allocator, cur_tok);
        var hit_eos = false;
        for (0..outcome.accepted_count) |i| {
            const tok = draft_toks[i];
            try history.append(allocator, tok);
            try emitted.append(allocator, tok);
            stats.total_emitted += 1;
            if (opts.eos_token_id) |eos| {
                if (tok == eos) {
                    hit_eos = true;
                    break;
                }
            }
            if (emitted.items.len >= opts.max_new_tokens) break;
        }
        if (hit_eos or emitted.items.len >= opts.max_new_tokens) break;

        // Emit next token (corrected or bonus)
        cur_tok = outcome.next_token;
        try emitted.append(allocator, cur_tok);
        stats.total_emitted += 1;
        if (opts.eos_token_id) |eos| {
            if (cur_tok == eos) break;
        }
        if (emitted.items.len >= opts.max_new_tokens) break;

        // 4. Synchronize both sessions to exact committed `history` (O(1) truncateTo when supported!)
        if (outcome.all_accepted) {
            // Target already ingested `[cur_tok_prev, d_0..d_{k-1}]`; draft ingested `[cur_tok_prev, d_0..d_{k-2}]`
            _ = try draft_sess.stepForcedToken(draft_toks[k - 1]);
        } else {
            if (@hasDecl(TargetSession, "truncateTo")) {
                try target_sess.truncateTo(history.items.len);
            } else {
                try target_sess.reset();
                try target_sess.prefill(history.items);
            }
            if (@hasDecl(DraftSession, "truncateTo")) {
                try draft_sess.truncateTo(history.items.len);
            } else {
                try draft_sess.reset();
                try draft_sess.prefill(history.items);
            }
        }
    }

    return .{
        .allocator = allocator,
        .tokens = try emitted.toOwnedSlice(allocator),
        .stats = stats,
    };
}

/// Generic lossless zero-weight Adaptive SuffixDecoding speculative runner for any `RFRT` / `PHOTON`
/// session (e.g. `SmolPHOTON-3B`, `Qwen3-8B` via `MetalSession` or CPU `GenerationSession`).
pub fn runRfrtSuffixSpeculative(
    comptime TargetSession: type,
    allocator: std.mem.Allocator,
    target_sess: *TargetSession,
    suffix_drafter: *AdaptiveSuffixDrafter,
    prompt: []const u32,
    vocab_size: usize,
    opts: RfrtSpeculativeOptions,
) !RfrtSpeculativeResult {
    if (prompt.len == 0) return error.EmptyPrompt;
    try opts.sampling.validate();

    const greedy = (opts.sampling.mode == .greedy);
    var rng = SplitMix64.init(opts.sampling.seed);

    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(allocator);
    try history.appendSlice(allocator, prompt);

    var emitted: std.ArrayList(u32) = .empty;
    errdefer emitted.deinit(allocator);

    try target_sess.reset();
    try target_sess.prefill(prompt);
    try suffix_drafter.startNewTurn();
    try suffix_drafter.appendTokens(prompt);

    var stats = SpeculativeStats{};
    if (opts.max_new_tokens == 0) {
        return .{
            .allocator = allocator,
            .tokens = try emitted.toOwnedSlice(allocator),
            .stats = stats,
        };
    }

    var sample_active: std.ArrayList(SparseProb) = .empty;
    defer sample_active.deinit(allocator);

    const init_target_logits = try getNextLogits(target_sess);
    var cur_tok: u32 = if (greedy)
        try sampler_mod.sampleGreedy(init_target_logits)
    else blk: {
        try extractFilteredSupport(allocator, init_target_logits, opts.sampling, &sample_active);
        break :blk sampleFromSparse(sample_active.items, rng.nextUnitF64());
    };

    try emitted.append(allocator, cur_tok);
    try suffix_drafter.appendToken(cur_tok);
    stats.total_emitted += 1;
    if (opts.eos_token_id) |eos| {
        if (cur_tok == eos) {
            return .{
                .allocator = allocator,
                .tokens = try emitted.toOwnedSlice(allocator),
                .stats = stats,
            };
        }
    }

    const max_cap: usize = @min(@max(opts.draft_k, suffix_drafter.config.max_draft), suffix_draft.MAX_SUFFIX_DRAFT);
    const target_logits = try allocator.alloc(f32, (max_cap + 1) * vocab_size);
    defer allocator.free(target_logits);

    while (emitted.items.len < opts.max_new_tokens) {
        const remaining = opts.max_new_tokens - emitted.items.len;
        const cap_k: usize = @min(max_cap, remaining);
        const prop = if (cap_k >= suffix_drafter.config.min_draft)
            suffix_drafter.propose(cap_k)
        else
            suffix_draft.SuffixProposal{};

        if (!prop.shouldUse()) {
            // Defer cleanly to 1-token target decode
            _ = try target_sess.stepForcedToken(cur_tok);
            try history.append(allocator, cur_tok);
            const tl = try getNextLogits(target_sess);
            const next_tok: u32 = if (greedy)
                try sampler_mod.sampleGreedy(tl[0..vocab_size])
            else blk: {
                try extractFilteredSupport(allocator, tl[0..vocab_size], opts.sampling, &sample_active);
                break :blk sampleFromSparse(sample_active.items, rng.nextUnitF64());
            };
            stats.steps += 1;
            cur_tok = next_tok;
            try emitted.append(allocator, cur_tok);
            try suffix_drafter.appendToken(cur_tok);
            stats.total_emitted += 1;
            if (opts.eos_token_id) |eos| {
                if (cur_tok == eos) break;
            }
            continue;
        }

        const k = prop.len;
        const draft_slice = prop.slice();
        stats.suffix_hits += 1;
        stats.suffix_proposed += k;

        if (@hasDecl(TargetSession, "verifyBatchForcedTokens")) {
            var verify_toks: [suffix_draft.MAX_SUFFIX_DRAFT + 1]u32 = undefined;
            verify_toks[0] = cur_tok;
            @memcpy(verify_toks[1 .. 1 + k], draft_slice);
            try target_sess.verifyBatchForcedTokens(verify_toks[0 .. k + 1], target_logits[0 .. (k + 1) * vocab_size]);
        } else {
            _ = try target_sess.stepForcedToken(cur_tok);
            @memcpy(target_logits[0..vocab_size], (try getNextLogits(target_sess))[0..vocab_size]);
            for (0..k) |i| {
                _ = try target_sess.stepForcedToken(draft_slice[i]);
                @memcpy(target_logits[(i + 1) * vocab_size .. (i + 2) * vocab_size], (try getNextLogits(target_sess))[0..vocab_size]);
            }
        }

        const outcome = if (greedy)
            try verifyGreedy(draft_slice, target_logits[0 .. (k + 1) * vocab_size], vocab_size)
        else
            try verifySparseStochastic(allocator, draft_slice, null, target_logits[0 .. (k + 1) * vocab_size], vocab_size, opts.sampling, &rng);

        suffix_drafter.recordOutcome(k, outcome.accepted_count);
        stats.steps += 1;
        stats.draft_proposed += k;
        stats.draft_accepted += outcome.accepted_count;
        stats.suffix_accepted += outcome.accepted_count;

        try history.append(allocator, cur_tok);
        var hit_eos = false;
        for (0..outcome.accepted_count) |i| {
            const tok = draft_slice[i];
            try history.append(allocator, tok);
            try emitted.append(allocator, tok);
            try suffix_drafter.appendToken(tok);
            stats.total_emitted += 1;
            if (opts.eos_token_id) |eos| {
                if (tok == eos) {
                    hit_eos = true;
                    break;
                }
            }
            if (emitted.items.len >= opts.max_new_tokens) break;
        }
        if (hit_eos or emitted.items.len >= opts.max_new_tokens) break;

        cur_tok = outcome.next_token;
        try emitted.append(allocator, cur_tok);
        try suffix_drafter.appendToken(cur_tok);
        stats.total_emitted += 1;
        if (opts.eos_token_id) |eos| {
            if (cur_tok == eos) break;
        }
        if (emitted.items.len >= opts.max_new_tokens) break;

        if (!outcome.all_accepted) {
            if (@hasDecl(TargetSession, "truncateTo")) {
                try target_sess.truncateTo(history.items.len);
            } else {
                try target_sess.reset();
                try target_sess.prefill(history.items);
            }
        }
    }

    return .{
        .allocator = allocator,
        .tokens = try emitted.toOwnedSlice(allocator),
        .stats = stats,
    };
}
