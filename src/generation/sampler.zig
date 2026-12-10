const std = @import("std");

pub const SamplerError = error{
    EmptyLogits,
    NonFiniteLogits,
    InvalidTemperature,
    InvalidTopK,
    InvalidTopP,
    InvalidMinP,
    InvalidRepetitionPenalty,
    InvalidPresencePenalty,
    InvalidFrequencyPenalty,
    TokenOutOfRange,
};

pub const MAX_TOP_LOGPROBS: usize = 20;

pub const TopLogprobEntry = struct {
    token: u32,
    logprob: f32,
};

/// Raw pre-temperature, pre-penalty, pre-mask log-probability summary for one sampled token.
pub const TokenLogprob = struct {
    token: u32,
    logprob: f32,
    top_logprobs: [MAX_TOP_LOGPROBS]TopLogprobEntry = @splat(.{ .token = 0, .logprob = 0.0 }),
    top_count: u8 = 0,

    pub fn topSlice(self: *const TokenLogprob) []const TopLogprobEntry {
        return self.top_logprobs[0..self.top_count];
    }
};

/// Computes exact `f64` numerically stable `log_softmax` log-probabilities from raw
/// pre-temperature, pre-penalty, pre-mask logits with deterministic lowest-ID tie-breaking.
pub fn computeTokenLogprobs(
    raw_logits: []const f32,
    chosen_token: u32,
    top_k: usize,
) SamplerError!TokenLogprob {
    if (raw_logits.len == 0) return error.EmptyLogits;
    if (chosen_token >= raw_logits.len) return error.TokenOutOfRange;

    var max_logit: f64 = -std.math.inf(f64);
    for (raw_logits) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        const vd: f64 = @floatCast(v);
        if (vd > max_logit) max_logit = vd;
    }

    var sum_exp: f64 = 0.0;
    for (raw_logits) |v| {
        const vd: f64 = @floatCast(v);
        sum_exp += @exp(vd - max_logit);
    }
    const log_z: f64 = max_logit + @log(sum_exp);
    const chosen_lp: f32 = @floatCast(@as(f64, @floatCast(raw_logits[chosen_token])) - log_z);

    var res = TokenLogprob{
        .token = chosen_token,
        .logprob = chosen_lp,
    };

    const k_cap: usize = @min(top_k, MAX_TOP_LOGPROBS);
    const k: usize = @min(k_cap, raw_logits.len);
    if (k == 0) return res;

    const TopPair = struct {
        id: u32,
        logit: f32,
    };
    var best: [MAX_TOP_LOGPROBS]TopPair = undefined;
    var best_len: usize = 0;

    for (raw_logits, 0..) |v, idx| {
        const id: u32 = @intCast(idx);
        if (best_len < k) {
            var pos: usize = best_len;
            // Ascending `idx` scan: strictly greater `v` moves ahead, preserving lowest-ID tie-breaking.
            while (pos > 0 and v > best[pos - 1].logit) : (pos -= 1) {
                best[pos] = best[pos - 1];
            }
            best[pos] = .{ .id = id, .logit = v };
            best_len += 1;
        } else if (v > best[k - 1].logit) {
            var pos: usize = k - 1;
            while (pos > 0 and v > best[pos - 1].logit) : (pos -= 1) {
                best[pos] = best[pos - 1];
            }
            best[pos] = .{ .id = id, .logit = v };
        }
    }

    res.top_count = @intCast(best_len);
    for (0..best_len) |i| {
        res.top_logprobs[i] = .{
            .token = best[i].id,
            .logprob = @floatCast(@as(f64, @floatCast(best[i].logit)) - log_z),
        };
    }
    return res;
}

pub const Error = SamplerError || std.mem.Allocator.Error;

/// Deterministic SplitMix64 PRNG for reproducible stochastic token sampling.
pub const SplitMix64 = struct {
    state: u64,

    pub fn init(seed: u64) SplitMix64 {
        return .{ .state = seed };
    }

    pub fn nextU64(self: *SplitMix64) u64 {
        self.state +%= 0x9e3779b97f4a7c15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        return z ^ (z >> 31);
    }

    /// Uniform `f64` in `[0.0, 1.0)` with 53 bits of precision.
    pub fn nextUnitF64(self: *SplitMix64) f64 {
        const top53: u64 = self.nextU64() >> 11;
        return @as(f64, @floatFromInt(top53)) * (1.0 / 9007199254740992.0);
    }
};

pub const SamplingMode = enum {
    /// Argmax with deterministic lowest token-ID tie-breaking.
    greedy,
    /// Seeded SplitMix64 sampling with temperature, top-k, and top-p filtering.
    stochastic,
};

pub const SamplingConfig = struct {
    mode: SamplingMode = .greedy,
    seed: u64 = 0,
    /// Must be finite and `> 0.0` in `.stochastic` mode.
    temperature: f32 = 1.0,
    /// Optional top-k cutoff (`null` disables top-k; `0` is rejected with `error.InvalidTopK`).
    top_k: ?usize = null,
    /// Nucleus probability threshold in `(0.0, 1.0]`.
    top_p: f32 = 1.0,
    /// Minimum relative probability threshold in `[0.0, 1.0]` (`p < min_p * p_max` filtered after temperature scaling, before `top_p`).
    min_p: f32 = 0.0,
    /// HuggingFace/Keskar repetition penalty (`> 0.0`, `1.0` = disabled) applied across prompt + generated tokens.
    repetition_penalty: f32 = 1.0,
    /// OpenAI presence penalty in `[-2.0, 2.0]` (`0.0` = disabled) applied to generated tokens with count >= 1.
    presence_penalty: f32 = 0.0,
    /// OpenAI frequency penalty in `[-2.0, 2.0]` (`0.0` = disabled) scaled by generated token count.
    frequency_penalty: f32 = 0.0,

    pub fn hasPenalties(self: SamplingConfig) bool {
        return self.repetition_penalty != 1.0 or
            self.presence_penalty != 0.0 or
            self.frequency_penalty != 0.0;
    }

    pub fn validate(self: SamplingConfig) SamplerError!void {
        if (!std.math.isFinite(self.min_p) or self.min_p < 0.0 or self.min_p > 1.0) {
            return error.InvalidMinP;
        }
        if (!std.math.isFinite(self.repetition_penalty) or self.repetition_penalty <= 0.0) {
            return error.InvalidRepetitionPenalty;
        }
        if (!std.math.isFinite(self.presence_penalty) or self.presence_penalty < -2.0 or self.presence_penalty > 2.0) {
            return error.InvalidPresencePenalty;
        }
        if (!std.math.isFinite(self.frequency_penalty) or self.frequency_penalty < -2.0 or self.frequency_penalty > 2.0) {
            return error.InvalidFrequencyPenalty;
        }
        switch (self.mode) {
            .greedy => {},
            .stochastic => {
                if (!std.math.isFinite(self.temperature) or self.temperature <= 0.0) {
                    return error.InvalidTemperature;
                }
                if (self.top_k) |k| {
                    if (k == 0) return error.InvalidTopK;
                }
                if (!std.math.isFinite(self.top_p) or self.top_p <= 0.0 or self.top_p > 1.0) {
                    return error.InvalidTopP;
                }
            },
        }
    }
};

/// Per-session token history tracker for `repetition_penalty` (prompt + generated),
/// `presence_penalty` (generated >= 1), and `frequency_penalty` (generated count).
/// Platform-independent and zero-leak.
pub const TokenPenaltyState = struct {
    prompt_seen: std.AutoHashMapUnmanaged(u32, void) = .empty,
    generated_counts: std.AutoHashMapUnmanaged(u32, u32) = .empty,

    pub fn deinit(self: *TokenPenaltyState, allocator: std.mem.Allocator) void {
        self.prompt_seen.deinit(allocator);
        self.generated_counts.deinit(allocator);
    }

    pub fn clearRetainingCapacity(self: *TokenPenaltyState) void {
        self.prompt_seen.clearRetainingCapacity();
        self.generated_counts.clearRetainingCapacity();
    }

    pub fn clearAndFree(self: *TokenPenaltyState, allocator: std.mem.Allocator) void {
        self.prompt_seen.clearAndFree(allocator);
        self.generated_counts.clearAndFree(allocator);
    }

    pub fn recordPromptTokens(
        self: *TokenPenaltyState,
        allocator: std.mem.Allocator,
        tokens: []const u32,
    ) std.mem.Allocator.Error!void {
        for (tokens) |tok| {
            try self.prompt_seen.put(allocator, tok, {});
        }
    }

    pub fn recordGeneratedToken(
        self: *TokenPenaltyState,
        allocator: std.mem.Allocator,
        tok: u32,
    ) std.mem.Allocator.Error!void {
        const gop = try self.generated_counts.getOrPut(allocator, tok);
        if (gop.found_existing) {
            gop.value_ptr.* +|= 1;
        } else {
            gop.value_ptr.* = 1;
        }
    }

    /// Applies HuggingFace `repetition_penalty` (prompt + generated) and OpenAI
    /// `presence_penalty` / `frequency_penalty` (generated only) in-place on `logits`.
    pub fn applyInPlace(self: *const TokenPenaltyState, config: SamplingConfig, logits: []f32) void {
        const do_rep = config.repetition_penalty != 1.0;
        const do_pres = config.presence_penalty != 0.0;
        const do_freq = config.frequency_penalty != 0.0;
        if (!do_rep and !do_pres and !do_freq) return;

        if (do_rep) {
            const rp = config.repetition_penalty;
            var pit = self.prompt_seen.keyIterator();
            while (pit.next()) |tok_ptr| {
                const idx: usize = tok_ptr.*;
                if (idx < logits.len and std.math.isFinite(logits[idx])) {
                    if (logits[idx] > 0.0) {
                        logits[idx] /= rp;
                    } else {
                        logits[idx] *= rp;
                    }
                }
            }
        }

        var git = self.generated_counts.iterator();
        while (git.next()) |entry| {
            const idx: usize = entry.key_ptr.*;
            const cnt = entry.value_ptr.*;
            if (cnt == 0 or idx >= logits.len or !std.math.isFinite(logits[idx])) continue;
            if (do_rep and !self.prompt_seen.contains(entry.key_ptr.*)) {
                const rp = config.repetition_penalty;
                if (logits[idx] > 0.0) {
                    logits[idx] /= rp;
                } else {
                    logits[idx] *= rp;
                }
            }
            if (do_pres) {
                logits[idx] -= config.presence_penalty;
            }
            if (do_freq) {
                logits[idx] -= config.frequency_penalty * @as(f32, @floatFromInt(cnt));
            }
        }
    }
};

const Candidate = struct {
    id: u32,
    logit: f32,
    prob: f64,

    fn greaterThan(_: void, a: Candidate, b: Candidate) bool {
        if (a.logit != b.logit) return a.logit > b.logit;
        // Deterministic lowest-ID tie-breaking.
        return a.id < b.id;
    }
};

/// Optional per-step logit processor (e.g., constrained JSON/tool-call masking)
/// invoked on a mutable FP32 logits buffer `[vocab_size]` prior to sampling.
/// Masked tokens may be set to `-inf`; if every token is masked, the sampler
/// safely falls back to the unmasked finite logits to prevent deadlocks.
pub const LogitProcessor = struct {
    ctx: *anyopaque,
    process_fn: *const fn (ctx: *anyopaque, logits: []f32) void,
    on_token_fn: ?*const fn (ctx: *anyopaque, token: u32) void = null,

    pub fn process(self: LogitProcessor, logits: []f32) void {
        self.process_fn(self.ctx, logits);
    }

    pub fn onToken(self: LogitProcessor, token: u32) void {
        if (self.on_token_fn) |f| f(self.ctx, token);
    }
};

/// Deterministic greedy argmax with lowest-ID tie-breaking.
pub fn sampleGreedy(logits: []const f32) SamplerError!u32 {
    if (logits.len == 0) return error.EmptyLogits;
    if (!std.math.isFinite(logits[0])) return error.NonFiniteLogits;

    var best_id: u32 = 0;
    var best_val: f32 = logits[0];

    for (logits[1..], 1..) |v, idx| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        // Strict `>` guarantees lowest token ID wins exact ties.
        if (v > best_val) {
            best_val = v;
            best_id = @intCast(idx);
        }
    }
    return best_id;
}

/// Stateful deterministic token sampler supporting `.greedy` and seeded `.stochastic` modes.
pub const Sampler = struct {
    config: SamplingConfig,
    rng: SplitMix64,

    pub fn init(config: SamplingConfig) SamplerError!Sampler {
        try config.validate();
        return .{
            .config = config,
            .rng = SplitMix64.init(config.seed),
        };
    }

    /// Resets the internal SplitMix64 RNG state back to `config.seed`.
    pub fn reset(self: *Sampler) void {
        self.rng = SplitMix64.init(self.config.seed);
    }

    pub fn sample(self: *Sampler, allocator: std.mem.Allocator, logits: []const f32) Error!u32 {
        try self.config.validate();
        return switch (self.config.mode) {
            .greedy => sampleGreedy(logits),
            .stochastic => self.sampleStochastic(allocator, logits),
        };
    }

    /// Samples the next token after applying an optional `LogitProcessor` mask.
    /// Masked entries (`-inf`) are excluded from greedy argmax and stochastic top-k/min-p/top-p;
    /// if all entries are masked, falls back cleanly to unmasked `logits`.
    pub fn sampleWithProcessor(
        self: *Sampler,
        allocator: std.mem.Allocator,
        logits: []const f32,
        processor: ?LogitProcessor,
    ) Error!u32 {
        return self.sampleFull(allocator, logits, null, processor);
    }

    /// Samples the next token with optional token-history penalties (applied in BOTH `.greedy`
    /// and `.stochastic` modes when non-default) and optional `LogitProcessor` masking.
    /// Never mutates `logits` so callers can compute raw pre-temperature/pre-penalty `logprobs`.
    pub fn sampleFull(
        self: *Sampler,
        allocator: std.mem.Allocator,
        logits: []const f32,
        penalties: ?*const TokenPenaltyState,
        processor: ?LogitProcessor,
    ) Error!u32 {
        try self.config.validate();
        if (logits.len == 0) return error.EmptyLogits;

        const apply_pen = (penalties != null) and self.config.hasPenalties();
        if (!apply_pen and processor == null) {
            return self.sample(allocator, logits);
        }

        for (logits) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        }

        const work = try allocator.dupe(f32, logits);
        defer allocator.free(work);

        if (apply_pen) {
            penalties.?.applyInPlace(self.config, work);
        }

        if (processor) |proc| {
            proc.process(work);

            var finite_count: usize = 0;
            for (work) |v| {
                if (std.math.isFinite(v)) finite_count += 1;
            }
            if (finite_count == 0) {
                @memcpy(work, logits);
                if (apply_pen) {
                    penalties.?.applyInPlace(self.config, work);
                }
                return switch (self.config.mode) {
                    .greedy => sampleGreedy(work),
                    .stochastic => self.sampleStochastic(allocator, work),
                };
            }

            return switch (self.config.mode) {
                .greedy => blk: {
                    var best_id: u32 = 0;
                    var best_val: f32 = -std.math.inf(f32);
                    var found = false;
                    for (work, 0..) |v, idx| {
                        if (!std.math.isFinite(v)) continue;
                        if (!found or v > best_val) {
                            best_val = v;
                            best_id = @intCast(idx);
                            found = true;
                        }
                    }
                    break :blk best_id;
                },
                .stochastic => self.sampleStochasticFiltered(allocator, work, finite_count),
            };
        }

        return switch (self.config.mode) {
            .greedy => sampleGreedy(work),
            .stochastic => self.sampleStochastic(allocator, work),
        };
    }

    fn selectFromCandidates(self: *Sampler, candidates: []Candidate) u32 {
        std.mem.sort(Candidate, candidates, {}, Candidate.greaterThan);

        const k_limit: usize = if (self.config.top_k) |k|
            @min(k, candidates.len)
        else
            candidates.len;

        var kept = candidates[0..k_limit];
        const max_logit: f64 = @floatCast(kept[0].logit);
        const inv_temp: f64 = 1.0 / @as(f64, @floatCast(self.config.temperature));

        var sum_exp: f64 = 0.0;
        for (kept) |*c| {
            const scaled = (@as(f64, @floatCast(c.logit)) - max_logit) * inv_temp;
            const e = @exp(scaled);
            c.prob = e;
            sum_exp += e;
        }
        const inv_sum = 1.0 / sum_exp;
        for (kept) |*c| {
            c.prob *= inv_sum;
        }

        // Apply min_p filtering after temperature scaling, before top_p, preserving at least top-1.
        if (self.config.min_p > 0.0) {
            const threshold: f64 = @as(f64, @floatCast(self.config.min_p)) * kept[0].prob;
            var min_p_len: usize = 1;
            while (min_p_len < kept.len and kept[min_p_len].prob >= threshold) : (min_p_len += 1) {}
            if (min_p_len < kept.len) {
                kept = kept[0..min_p_len];
                var renorm_sum: f64 = 0.0;
                for (kept) |c| renorm_sum += c.prob;
                const inv_renorm = 1.0 / renorm_sum;
                for (kept) |*c| c.prob *= inv_renorm;
            }
        }

        // Apply nucleus (top-p) truncation, always retaining at least the top-1 candidate.
        var nucleus_len: usize = kept.len;
        if (self.config.top_p < 1.0) {
            const top_p_f64: f64 = @floatCast(self.config.top_p);
            var cum: f64 = 0.0;
            nucleus_len = 0;
            for (kept) |c| {
                cum += c.prob;
                nucleus_len += 1;
                if (cum >= top_p_f64) break;
            }
            if (nucleus_len == 0) nucleus_len = 1;
        }

        const active = kept[0..nucleus_len];
        var active_sum: f64 = 0.0;
        for (active) |c| {
            active_sum += c.prob;
        }

        const draw = self.rng.nextUnitF64() * active_sum;
        var cdf: f64 = 0.0;
        for (active) |c| {
            cdf += c.prob;
            if (draw < cdf) return c.id;
        }
        return active[active.len - 1].id;
    }

    fn sampleStochasticFiltered(
        self: *Sampler,
        allocator: std.mem.Allocator,
        masked_logits: []const f32,
        finite_count: usize,
    ) Error!u32 {
        const candidates = try allocator.alloc(Candidate, finite_count);
        defer allocator.free(candidates);

        var cursor: usize = 0;
        for (masked_logits, 0..) |v, i| {
            if (!std.math.isFinite(v)) continue;
            candidates[cursor] = .{
                .id = @intCast(i),
                .logit = v,
                .prob = 0.0,
            };
            cursor += 1;
        }

        return self.selectFromCandidates(candidates);
    }

    fn sampleStochastic(self: *Sampler, allocator: std.mem.Allocator, logits: []const f32) Error!u32 {
        if (logits.len == 0) return error.EmptyLogits;

        const candidates = try allocator.alloc(Candidate, logits.len);
        defer allocator.free(candidates);

        for (logits, 0..) |v, i| {
            if (!std.math.isFinite(v)) return error.NonFiniteLogits;
            candidates[i] = .{
                .id = @intCast(i),
                .logit = v,
                .prob = 0.0,
            };
        }

        return self.selectFromCandidates(candidates);
    }
};
