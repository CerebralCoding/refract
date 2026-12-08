const std = @import("std");

pub const SamplerError = error{
    EmptyLogits,
    NonFiniteLogits,
    InvalidTemperature,
    InvalidTopK,
    InvalidTopP,
};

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

    pub fn validate(self: SamplingConfig) SamplerError!void {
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

        std.mem.sort(Candidate, candidates, {}, Candidate.greaterThan);

        const k_limit: usize = if (self.config.top_k) |k|
            @min(k, candidates.len)
        else
            candidates.len;

        const kept_k = candidates[0..k_limit];
        const max_logit: f64 = @floatCast(kept_k[0].logit);
        const inv_temp: f64 = 1.0 / @as(f64, @floatCast(self.config.temperature));

        var sum_exp: f64 = 0.0;
        for (kept_k) |*c| {
            const scaled = (@as(f64, @floatCast(c.logit)) - max_logit) * inv_temp;
            const e = @exp(scaled);
            c.prob = e;
            sum_exp += e;
        }
        const inv_sum = 1.0 / sum_exp;
        for (kept_k) |*c| {
            c.prob *= inv_sum;
        }

        // Apply nucleus (top-p) truncation, always retaining at least the top-1 candidate.
        var nucleus_len: usize = kept_k.len;
        if (self.config.top_p < 1.0) {
            const top_p_f64: f64 = @floatCast(self.config.top_p);
            var cum: f64 = 0.0;
            nucleus_len = 0;
            for (kept_k) |c| {
                cum += c.prob;
                nucleus_len += 1;
                if (cum >= top_p_f64) break;
            }
            if (nucleus_len == 0) nucleus_len = 1;
        }

        const active = kept_k[0..nucleus_len];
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
};
