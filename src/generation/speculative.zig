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

    const inv_temp: f64 = if (cfg.mode == .stochastic) 1.0 / @as(f64, cfg.temperature) else 1.0;

    var max_scaled: f64 = -std.math.inf(f64);
    for (logits) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        const sv = @as(f64, v) * inv_temp;
        if (sv > max_scaled) max_scaled = sv;
    }

    var sum_exp: f64 = 0.0;
    for (logits, 0..) |v, i| {
        const p = @exp(@as(f64, v) * inv_temp - max_scaled);
        probs_out[i] = p;
        sum_exp += p;
    }
    if (sum_exp <= 0.0 or !std.math.isFinite(sum_exp)) return error.NonFiniteLogits;
    for (probs_out) |*p| p.* /= sum_exp;

    const needs_filter = (cfg.mode == .stochastic) and
        (cfg.top_k != null or cfg.top_p < 1.0 or cfg.min_p > 0.0);
    if (!needs_filter) return;

    const Candidate = struct { idx: usize, p: f64 };
    const cands = try allocator.alloc(Candidate, logits.len);
    defer allocator.free(cands);
    for (probs_out, 0..) |p, i| cands[i] = .{ .idx = i, .p = p };

    std.mem.sort(Candidate, cands, {}, struct {
        fn gt(_: void, a: Candidate, b: Candidate) bool {
            if (a.p != b.p) return a.p > b.p;
            return a.idx < b.idx;
        }
    }.gt);

    var keep_n: usize = cands.len;
    if (cfg.top_k) |tk| {
        keep_n = @min(keep_n, tk);
    }
    if (cfg.min_p > 0.0 and keep_n > 0) {
        const thresh = cands[0].p * @as(f64, cfg.min_p);
        var m_keep: usize = 1;
        while (m_keep < keep_n and cands[m_keep].p >= thresh) : (m_keep += 1) {}
        keep_n = m_keep;
    }
    if (cfg.top_p < 1.0 and keep_n > 0) {
        var pre_mass: f64 = 0.0;
        for (cands[0..keep_n]) |c| pre_mass += c.p;
        const tp: f64 = @as(f64, cfg.top_p) * (if (pre_mass > 0.0) pre_mass else 1.0);
        var cum: f64 = 0.0;
        var p_keep: usize = 0;
        while (p_keep < keep_n) : (p_keep += 1) {
            cum += cands[p_keep].p;
            if (cum >= tp) {
                p_keep += 1;
                break;
            }
        }
        keep_n = @max(@as(usize, 1), @min(p_keep, keep_n));
    }

    @memset(probs_out, 0.0);
    var renorm: f64 = 0.0;
    for (cands[0..keep_n]) |c| {
        probs_out[c.idx] = c.p;
        renorm += c.p;
    }
    if (renorm > 0.0) {
        for (cands[0..keep_n]) |c| probs_out[c.idx] /= renorm;
    } else {
        probs_out[cands[0].idx] = 1.0;
    }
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

/// Exact lossless Leviathan et al. (2023) speculative rejection sampling:
/// - Accepts `x_i` if `u < min(1, p_target(x_i) / p_draft(x_i))`
/// - On first rejection at `i`, resamples from normalized `max(0, p_target - p_draft)`
/// - If all `K` tokens accepted, samples bonus token from `p_target[K]`.
/// Preserves the exact target distribution `p_target` identically!
pub fn verifyStochastic(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits: []const f32,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: SamplingConfig,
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

    const p_draft = try allocator.alloc(f64, vocab_size);
    defer allocator.free(p_draft);
    const p_target = try allocator.alloc(f64, vocab_size);
    defer allocator.free(p_target);
    const residual = try allocator.alloc(f64, vocab_size);
    defer allocator.free(residual);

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

    const p_target = try allocator.alloc(f64, vocab_size);
    defer allocator.free(p_target);
    const residual = try allocator.alloc(f64, vocab_size);
    defer allocator.free(residual);

    for (0..k) |i| {
        const x = draft_tokens[i];
        if (x >= vocab_size) return error.TokenOutOfRange;

        const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
        try computeFilteredProbs(allocator, t_row, sampling_cfg, p_target);

        var pd: f64 = 0.0;
        if (sparse_dists) |sd| {
            const d = sd[i];
            if (d.ids.len != d.probs.len) return error.LogitsShapeMismatch;
            for (d.ids, d.probs) |id, pr| {
                if (id == x) pd += pr;
            }
        } else {
            pd = 1.0;
        }

        const pt = p_target[x];
        const accept_p: f64 = if (pd <= 0.0)
            (if (pt > 0.0) 1.0 else 0.0)
        else
            @min(1.0, pt / pd);

        if (rng.nextUnitF64() < accept_p) {
            continue;
        }

        @memcpy(residual, p_target);
        if (sparse_dists) |sd| {
            const d = sd[i];
            for (d.ids, d.probs) |id, pr| {
                if (id < vocab_size) {
                    residual[id] = @max(0.0, residual[id] - pr);
                }
            }
        } else {
            residual[x] = 0.0;
        }

        var res_sum: f64 = 0.0;
        for (residual) |rv| res_sum += rv;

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

    const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
    try computeFilteredProbs(allocator, bonus_row, sampling_cfg, p_target);
    const bonus_tok = sampleFromProbs(p_target, rng.nextUnitF64());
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
    const probs_tmp = try allocator.alloc(f64, vocab_size);
    defer allocator.free(probs_tmp);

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
                try computeFilteredProbs(allocator, dl[0..vocab_size], opts.sampling, probs_tmp);
                break :blk sampleFromProbs(probs_tmp, rng.nextUnitF64());
            };
            draft_toks[i] = d_tok;
            if (i + 1 < k) {
                _ = try draft_sess.stepForcedToken(d_tok);
            }
        }

        // 2. Verify `[cur_tok, d_0, ..., d_{k-1}]` on Target
        _ = try target_sess.stepForcedToken(cur_tok);
        @memcpy(target_logits[0..vocab_size], (try getNextLogits(target_sess))[0..vocab_size]);
        for (0..k) |i| {
            _ = try target_sess.stepForcedToken(draft_toks[i]);
            @memcpy(target_logits[(i + 1) * vocab_size .. (i + 2) * vocab_size], (try getNextLogits(target_sess))[0..vocab_size]);
        }

        // 3. Exact lossless acceptance (greedy or Leviathan stochastic)
        const outcome = if (opts.sampling.mode == .greedy)
            try verifyGreedy(draft_toks[0..k], target_logits[0 .. (k + 1) * vocab_size], vocab_size)
        else
            try verifyStochastic(
                allocator,
                draft_toks[0..k],
                draft_logits[0 .. k * vocab_size],
                target_logits[0 .. (k + 1) * vocab_size],
                vocab_size,
                opts.sampling,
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

        // 4. Synchronize both sessions to exact committed `history`
        if (outcome.all_accepted) {
            // Target already ingested `[cur_tok_prev, d_0..d_{k-1}]`; draft ingested `[cur_tok_prev, d_0..d_{k-2}]`
            _ = try draft_sess.stepForcedToken(draft_toks[k - 1]);
        } else {
            // Exact rollback to committed history
            try target_sess.reset();
            try target_sess.prefill(history.items);
            try draft_sess.reset();
            try draft_sess.prefill(history.items);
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

    const probs_tmp: []f64 = if (!greedy) try allocator.alloc(f64, vocab_size) else &.{};
    defer if (!greedy) allocator.free(probs_tmp);

    const init_target_logits = try getNextLogits(target_sess);
    var cur_tok: u32 = if (greedy)
        try sampler_mod.sampleGreedy(init_target_logits)
    else blk: {
        try computeFilteredProbs(allocator, init_target_logits, opts.sampling, probs_tmp);
        break :blk sampleFromProbs(probs_tmp, rng.nextUnitF64());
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
                try computeFilteredProbs(allocator, tl[0..vocab_size], opts.sampling, probs_tmp);
                break :blk sampleFromProbs(probs_tmp, rng.nextUnitF64());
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

        _ = try target_sess.stepForcedToken(cur_tok);
        @memcpy(target_logits[0..vocab_size], (try getNextLogits(target_sess))[0..vocab_size]);
        for (0..k) |i| {
            _ = try target_sess.stepForcedToken(draft_slice[i]);
            @memcpy(target_logits[(i + 1) * vocab_size .. (i + 2) * vocab_size], (try getNextLogits(target_sess))[0..vocab_size]);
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
            try target_sess.reset();
            try target_sess.prefill(history.items);
        }
    }

    return .{
        .allocator = allocator,
        .tokens = try emitted.toOwnedSlice(allocator),
        .stats = stats,
    };
}
