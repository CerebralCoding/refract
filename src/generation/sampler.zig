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
    /// Flat deduplicated list of all seen token IDs (prompt union generated) so `repetition_penalty`
    /// runs as a cache-friendly linear pass with zero per-token hash lookups.
    rep_seen_list: std.ArrayListUnmanaged(u32) = .empty,

    pub fn deinit(self: *TokenPenaltyState, allocator: std.mem.Allocator) void {
        self.prompt_seen.deinit(allocator);
        self.generated_counts.deinit(allocator);
        self.rep_seen_list.deinit(allocator);
    }

    pub fn clearRetainingCapacity(self: *TokenPenaltyState) void {
        self.prompt_seen.clearRetainingCapacity();
        self.generated_counts.clearRetainingCapacity();
        self.rep_seen_list.clearRetainingCapacity();
    }

    pub fn clearAndFree(self: *TokenPenaltyState, allocator: std.mem.Allocator) void {
        self.prompt_seen.clearAndFree(allocator);
        self.generated_counts.clearAndFree(allocator);
        self.rep_seen_list.clearAndFree(allocator);
    }

    pub fn recordPromptTokens(
        self: *TokenPenaltyState,
        allocator: std.mem.Allocator,
        tokens: []const u32,
    ) std.mem.Allocator.Error!void {
        for (tokens) |tok| {
            const gop = try self.prompt_seen.getOrPut(allocator, tok);
            if (!gop.found_existing) {
                if (!self.generated_counts.contains(tok)) {
                    try self.rep_seen_list.append(allocator, tok);
                }
            }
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
            if (!self.prompt_seen.contains(tok)) {
                try self.rep_seen_list.append(allocator, tok);
            }
        }
    }

    pub fn hasApplicableEntries(self: *const TokenPenaltyState, config: SamplingConfig) bool {
        if (config.repetition_penalty != 1.0 and
            (self.prompt_seen.count() > 0 or self.generated_counts.count() > 0))
        {
            return true;
        }
        if ((config.presence_penalty != 0.0 or config.frequency_penalty != 0.0) and
            self.generated_counts.count() > 0)
        {
            return true;
        }
        return false;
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
            const inv_rp = 1.0 / rp;
            if (self.rep_seen_list.items.len > 0) {
                for (self.rep_seen_list.items) |tok| {
                    const idx: usize = tok;
                    if (idx < logits.len and std.math.isFinite(logits[idx])) {
                        logits[idx] = if (logits[idx] > 0.0) logits[idx] * inv_rp else logits[idx] * rp;
                    }
                }
            } else {
                // Fallback if maps were populated manually outside `recordPromptTokens`/`recordGeneratedToken`.
                const has_prompt = self.prompt_seen.count() > 0;
                if (has_prompt) {
                    var pit = self.prompt_seen.keyIterator();
                    while (pit.next()) |tok_ptr| {
                        const idx: usize = tok_ptr.*;
                        if (idx < logits.len and std.math.isFinite(logits[idx])) {
                            logits[idx] = if (logits[idx] > 0.0) logits[idx] * inv_rp else logits[idx] * rp;
                        }
                    }
                }
                if (self.generated_counts.count() > 0) {
                    var git_rep = self.generated_counts.iterator();
                    while (git_rep.next()) |entry| {
                        const idx: usize = entry.key_ptr.*;
                        if (entry.value_ptr.* == 0 or idx >= logits.len or !std.math.isFinite(logits[idx])) continue;
                        if (!has_prompt or !self.prompt_seen.contains(entry.key_ptr.*)) {
                            logits[idx] = if (logits[idx] > 0.0) logits[idx] * inv_rp else logits[idx] * rp;
                        }
                    }
                }
            }
        }

        if ((!do_pres and !do_freq) or self.generated_counts.count() == 0) return;

        var git = self.generated_counts.iterator();
        while (git.next()) |entry| {
            const idx: usize = entry.key_ptr.*;
            const cnt = entry.value_ptr.*;
            if (cnt == 0 or idx >= logits.len or !std.math.isFinite(logits[idx])) continue;
            if (do_pres) {
                logits[idx] -= config.presence_penalty;
            }
            if (do_freq) {
                logits[idx] -= config.frequency_penalty * @as(f32, @floatFromInt(cnt));
            }
        }
    }
};

/// Reusable scratch buffers for zero-allocation sampling across tokens.
pub const SamplerScratch = struct {
    work: std.ArrayList(f32) = .empty,
    active: std.ArrayList(SparseProb) = .empty,
    work_in_use: bool = false,
    active_in_use: bool = false,

    pub fn deinit(self: *SamplerScratch, allocator: std.mem.Allocator) void {
        self.work.deinit(allocator);
        self.active.deinit(allocator);
        self.work = .empty;
        self.active = .empty;
        self.work_in_use = false;
        self.active_in_use = false;
    }
};

const pthread_key_t = c_ulong;
extern "c" fn pthread_key_create(key: *pthread_key_t, destructor: ?*const fn (?*anyopaque) callconv(.c) void) c_int;
extern "c" fn pthread_setspecific(key: pthread_key_t, value: ?*const anyopaque) c_int;

var g_tls_scratch_key: pthread_key_t = 0;
var g_tls_scratch_key_ready: bool = false;
var g_tls_scratch_state: std.atomic.Value(u8) = .init(0); // 0=uninit, 1=initing, 2=done

fn ensureTlsScratchKey() bool {
    if (g_tls_scratch_state.load(.acquire) == 2) return g_tls_scratch_key_ready;
    while (true) {
        const cur = g_tls_scratch_state.cmpxchgWeak(0, 1, .acq_rel, .acquire);
        if (cur == null) {
            g_tls_scratch_key_ready = (pthread_key_create(&g_tls_scratch_key, destroyTlsScratch) == 0);
            g_tls_scratch_state.store(2, .release);
            return g_tls_scratch_key_ready;
        }
        if (cur.? == 2) return g_tls_scratch_key_ready;
        std.atomic.spinLoopHint();
    }
}

fn destroyTlsScratch(raw_ptr: ?*anyopaque) callconv(.c) void {
    const ptr = raw_ptr orelse return;
    const scratch: *SamplerScratch = @ptrCast(@alignCast(ptr));
    scratch.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(scratch);
}

threadlocal var tls_sampler_scratch: ?*SamplerScratch = null;

fn acquireTlsScratch() ?*SamplerScratch {
    if (tls_sampler_scratch) |s| return s;
    if (!ensureTlsScratchKey()) return null;
    const s = std.heap.c_allocator.create(SamplerScratch) catch return null;
    s.* = .{};
    if (pthread_setspecific(g_tls_scratch_key, s) != 0) {
        std.heap.c_allocator.destroy(s);
        return null;
    }
    tls_sampler_scratch = s;
    return s;
}

fn validateAndCopyLogitsSimd(dst: []f32, src: []const f32) SamplerError!void {
    std.debug.assert(dst.len == src.len);
    const Vec = @Vector(8, f32);
    const zero_v: Vec = @splat(0.0);
    var i: usize = 0;
    const n = src.len;
    while (i + 8 <= n) : (i += 8) {
        const vec: Vec = src[i..][0..8].*;
        if (@reduce(.Or, (vec - vec) != zero_v)) return error.NonFiniteLogits;
        dst[i..][0..8].* = vec;
    }
    while (i < n) : (i += 1) {
        const v = src[i];
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        dst[i] = v;
    }
}

pub const SparseProb = struct {
    idx: u32,
    p: f64,
};

fn sparseGreaterThan(_: void, a: SparseProb, b: SparseProb) bool {
    if (a.p != b.p) return a.p > b.p;
    // Deterministic lowest-ID tie-breaking.
    return a.idx < b.idx;
}

fn cutoffLowerBoundF32(val_f64: f64) f32 {
    if (!std.math.isFinite(val_f64)) return -std.math.inf(f32);
    const f32_max: f64 = @floatCast(std.math.floatMax(f32));
    if (val_f64 <= -f32_max) return -std.math.inf(f32);
    if (val_f64 >= f32_max) return std.math.floatMax(f32);
    const approx: f32 = @floatCast(val_f64);
    if (@as(f64, approx) > val_f64) {
        return std.math.nextAfter(f32, approx, -std.math.inf(f32));
    }
    return approx;
}

fn findTopPCutoff(cands: []const SparseProb, target_mass: f64) usize {
    var cum: f64 = 0.0;
    for (cands, 0..) |c, i| {
        cum += c.p;
        if (cum >= target_mass) return i + 1;
    }
    return cands.len + 1;
}

fn normalizeSparse(cands: []SparseProb) void {
    if (cands.len == 0) return;
    var sum: f64 = 0.0;
    for (cands) |c| sum += c.p;
    if (sum > 0.0) {
        const inv = 1.0 / sum;
        for (cands) |*c| c.p *= inv;
    } else {
        for (cands) |*c| c.p = 0.0;
        cands[0].p = 1.0;
    }
}

fn sampleSortedSparse(cands: []const SparseProb, u: f64) u32 {
    std.debug.assert(cands.len > 0);
    var cdf: f64 = 0.0;
    for (cands) |c| {
        cdf += c.p;
        if (u < cdf) return c.idx;
    }
    return cands[cands.len - 1].idx;
}

fn pickIndexInPrefix(cands: []const SparseProb, target_mass: f64) ?u32 {
    var cdf: f64 = 0.0;
    for (cands) |c| {
        cdf += c.p;
        if (target_mass < cdf) return c.idx;
    }
    return null;
}

const TopKEntry = struct {
    val: f32,
    idx: u32,
};

inline fn topKIsWorse(a: TopKEntry, b: TopKEntry) bool {
    if (a.val != b.val) return a.val < b.val;
    return a.idx > b.idx;
}

fn topKGreaterThan(_: void, a: TopKEntry, b: TopKEntry) bool {
    if (a.val != b.val) return a.val > b.val;
    return a.idx < b.idx;
}

fn topKSiftDown(heap: []TopKEntry, start: usize) void {
    const n = heap.len;
    var i = start;
    const item = heap[i];
    while (true) {
        const left = i * 2 + 1;
        if (left >= n) break;
        const right = left + 1;
        var worst = left;
        if (right < n and topKIsWorse(heap[right], heap[left])) {
            worst = right;
        }
        if (!topKIsWorse(heap[worst], item)) break;
        heap[i] = heap[worst];
        i = worst;
    }
    heap[i] = item;
}

/// Single-pass SIMD-accelerated exact bounded top-K extraction (`1 <= tk <= 256`).
/// Validates finiteness across the entire slice (when `!ignore_non_finite`) and maintains exact
/// lowest-ID tie-breaking (strict `>` against the min-heap root during ascending index scan).
fn extractTopKBoundedSimd(
    logits: []const f32,
    tk: usize,
    comptime ignore_non_finite: bool,
    heap_buf: *[256]TopKEntry,
) SamplerError!usize {
    const Vec = @Vector(8, f32);
    const zero_v: Vec = @splat(0.0);

    var heap_len: usize = 0;
    var idx: usize = 0;
    const n = logits.len;

    // Fill the first `tk` finite entries.
    while (idx < n and heap_len < tk) : (idx += 1) {
        const v = logits[idx];
        if (!std.math.isFinite(v)) {
            if (ignore_non_finite) continue;
            return error.NonFiniteLogits;
        }
        heap_buf[heap_len] = .{ .val = v, .idx = @intCast(idx) };
        heap_len += 1;
    }

    if (heap_len == 0) return error.NonFiniteLogits;
    if (idx == n) {
        std.mem.sort(TopKEntry, heap_buf[0..heap_len], {}, topKGreaterThan);
        return heap_len;
    }

    // Build min-heap over `heap_buf[0..tk]` (`heap_buf[0]` holds the smallest value / highest tie idx).
    const heap = heap_buf[0..tk];
    var h: usize = tk / 2;
    while (h > 0) {
        h -= 1;
        topKSiftDown(heap, h);
    }

    var thresh: f32 = heap[0].val;

    // Fast SIMD scan: 8 floats per iteration; >99.9% of chunks skip the scalar heap update.
    if (!ignore_non_finite) {
        while (idx + 8 <= n) : (idx += 8) {
            const vec: Vec = logits[idx..][0..8].*;
            const diff = vec - vec;
            if (@reduce(.Or, diff != zero_v)) return error.NonFiniteLogits;
            if (@reduce(.Max, vec) > thresh) {
                inline for (0..8) |lane| {
                    const v = vec[lane];
                    if (v > thresh) {
                        heap[0] = .{ .val = v, .idx = @intCast(idx + lane) };
                        topKSiftDown(heap, 0);
                        thresh = heap[0].val;
                    }
                }
            }
        }
    } else {
        while (idx + 8 <= n) : (idx += 8) {
            const vec: Vec = logits[idx..][0..8].*;
            const diff = vec - vec;
            const finite_mask = (diff == zero_v);
            if (@reduce(.And, finite_mask)) {
                if (@reduce(.Max, vec) > thresh) {
                    inline for (0..8) |lane| {
                        const v = vec[lane];
                        if (v > thresh) {
                            heap[0] = .{ .val = v, .idx = @intCast(idx + lane) };
                            topKSiftDown(heap, 0);
                            thresh = heap[0].val;
                        }
                    }
                }
            } else {
                inline for (0..8) |lane| {
                    const v = vec[lane];
                    if (std.math.isFinite(v) and v > thresh) {
                        heap[0] = .{ .val = v, .idx = @intCast(idx + lane) };
                        topKSiftDown(heap, 0);
                        thresh = heap[0].val;
                    }
                }
            }
        }
    }

    while (idx < n) : (idx += 1) {
        const v = logits[idx];
        if (!std.math.isFinite(v)) {
            if (ignore_non_finite) continue;
            return error.NonFiniteLogits;
        }
        if (v > thresh) {
            heap[0] = .{ .val = v, .idx = @intCast(idx) };
            topKSiftDown(heap, 0);
            thresh = heap[0].val;
        }
    }

    std.mem.sort(TopKEntry, heap, {}, topKGreaterThan);
    return tk;
}

/// Exact `O(V)` sparse filtered-probability extractor for temperature, `top_k`, `min_p`, and `top_p`.
/// Populates `out_cands` with the sorted active support `(idx, p)` (ordered by logit desc, idx asc)
/// normalized to sum to `1.0`. Mathematically exact in all cases (including flat uniform distributions
/// via exact interval verification and clean full-vocabulary fallback).
pub fn extractFilteredSupport(
    allocator: std.mem.Allocator,
    logits: []const f32,
    cfg: SamplingConfig,
    out_cands: *std.ArrayList(SparseProb),
) Error!void {
    return extractFilteredSupportCore(allocator, logits, cfg, false, false, out_cands);
}

fn extractFilteredSupportCore(
    allocator: std.mem.Allocator,
    logits: []const f32,
    cfg: SamplingConfig,
    comptime ignore_non_finite: bool,
    comptime already_validated: bool,
    out_cands: *std.ArrayList(SparseProb),
) Error!void {
    if (logits.len == 0) return error.EmptyLogits;
    try cfg.validate();
    out_cands.clearRetainingCapacity();

    const has_top_k = cfg.top_k != null;
    const has_min_p = cfg.min_p > 0.0;
    const has_top_p = cfg.top_p < 1.0;

    // Ultra-fast single-pass SIMD min-heap path for `top_k <= 256` (with optional `min_p` and `top_p`):
    // avoids collecting/sorting thousands of sub-threshold logits on large vocabularies (e.g. 248K).
    if (cfg.mode == .stochastic and has_top_k and cfg.top_k.? <= 256) {
        const tk_req = cfg.top_k.?;
        if (tk_req == 1) {
            const best_idx = try sampleGreedyCore(logits, ignore_non_finite, already_validated);
            try out_cands.append(allocator, .{ .idx = best_idx, .p = 1.0 });
            return;
        }
        var heap_buf: [256]TopKEntry = undefined;
        const found = try extractTopKBoundedSimd(logits, tk_req, ignore_non_finite, &heap_buf);
        const top_slice = heap_buf[0..found];
        try out_cands.ensureTotalCapacity(allocator, found);
        const max_f64: f64 = @floatCast(top_slice[0].val);
        const inv_temp: f64 = 1.0 / @as(f64, @floatCast(cfg.temperature));

        var pre_mass: f64 = 0.0;
        for (top_slice) |entry| {
            const e = @exp((@as(f64, @floatCast(entry.val)) - max_f64) * inv_temp);
            out_cands.appendAssumeCapacity(.{ .idx = entry.idx, .p = e });
            pre_mass += e;
        }

        if (has_min_p and out_cands.items.len > 1) {
            const thresh: f64 = @as(f64, @floatCast(cfg.min_p)) * out_cands.items[0].p;
            var m_keep: usize = 1;
            while (m_keep < out_cands.items.len and out_cands.items[m_keep].p >= thresh) : (m_keep += 1) {}
            out_cands.items.len = m_keep;
            pre_mass = 0.0;
            for (out_cands.items) |c| pre_mass += c.p;
        }

        if (has_top_p and out_cands.items.len > 1) {
            const tp: f64 = @as(f64, @floatCast(cfg.top_p)) * pre_mass;
            const p_keep = findTopPCutoff(out_cands.items, tp);
            out_cands.items.len = @max(@as(usize, 1), @min(p_keep, out_cands.items.len));
        }

        normalizeSparse(out_cands.items);
        return;
    }

    // Pass 1: SIMD-accelerated finiteness validation and global argmax with lowest-ID tie-breaking.
    var max_logit: f32 = -std.math.inf(f32);
    var max_idx: u32 = 0;
    var finite_count: usize = 0;
    {
        const Vec = @Vector(8, f32);
        const zero_v: Vec = @splat(0.0);
        const neg_inf_v: Vec = @splat(-std.math.inf(f32));
        var i: usize = 0;
        const n = logits.len;
        if (!ignore_non_finite) {
            while (i + 8 <= n) : (i += 8) {
                const vec: Vec = logits[i..][0..8].*;
                if (!already_validated and @reduce(.Or, (vec - vec) != zero_v)) return error.NonFiniteLogits;
                const vmax = @reduce(.Max, vec);
                if (finite_count == 0 or vmax > max_logit) {
                    inline for (0..8) |lane| {
                        const v = vec[lane];
                        if (finite_count == 0 or v > max_logit) {
                            max_logit = v;
                            max_idx = @intCast(i + lane);
                        }
                        finite_count += 1;
                    }
                } else {
                    finite_count += 8;
                }
            }
        } else {
            while (i + 8 <= n) : (i += 8) {
                const vec: Vec = logits[i..][0..8].*;
                const finite_mask = (vec - vec) == zero_v;
                const mask_bits: u8 = @bitCast(finite_mask);
                if (mask_bits == 0) continue;
                const eff_vec = @select(f32, finite_mask, vec, neg_inf_v);
                const vmax = @reduce(.Max, eff_vec);
                if (finite_count == 0 or vmax > max_logit) {
                    inline for (0..8) |lane| {
                        if (finite_mask[lane]) {
                            const v = vec[lane];
                            if (finite_count == 0 or v > max_logit) {
                                max_logit = v;
                                max_idx = @intCast(i + lane);
                            }
                            finite_count += 1;
                        }
                    }
                } else {
                    finite_count += @popCount(mask_bits);
                }
            }
        }
        while (i < n) : (i += 1) {
            const v = logits[i];
            if (!std.math.isFinite(v)) {
                if (ignore_non_finite) continue;
                return error.NonFiniteLogits;
            }
            if (finite_count == 0 or v > max_logit) {
                max_logit = v;
                max_idx = @intCast(i);
            }
            finite_count += 1;
        }
    }
    if (finite_count == 0) return error.NonFiniteLogits;

    if (cfg.mode == .greedy or finite_count == 1 or (cfg.top_k != null and cfg.top_k.? == 1)) {
        try out_cands.append(allocator, .{ .idx = max_idx, .p = 1.0 });
        return;
    }

    const max_f64: f64 = @floatCast(max_logit);
    const temp_f64: f64 = @floatCast(cfg.temperature);
    const inv_temp: f64 = 1.0 / temp_f64;

    // Fast path A: `min_p > 0.0` (with or without `top_k` / `top_p`).
    // Any token with `exp((v - max_logit) * inv_temp) < min_p` cannot survive `min_p`,
    // and renormalization after `min_p` cancels any pruned mass completely.
    if (has_min_p) {
        const min_scaled = @log(@as(f64, @floatCast(cfg.min_p))) - 1e-5;
        const cutoff_f32 = cutoffLowerBoundF32(max_f64 + min_scaled * temp_f64);
        {
            const Vec = @Vector(8, f32);
            const zero_v: Vec = @splat(0.0);
            const neg_inf_v: Vec = @splat(-std.math.inf(f32));
            var i: usize = 0;
            const n = logits.len;
            while (i + 8 <= n) : (i += 8) {
                const vec: Vec = logits[i..][0..8].*;
                if (!ignore_non_finite) {
                    if (@reduce(.Max, vec) >= cutoff_f32) {
                        inline for (0..8) |lane| {
                            const v = vec[lane];
                            if (v >= cutoff_f32) {
                                try out_cands.append(allocator, .{ .idx = @intCast(i + lane), .p = @floatCast(v) });
                            }
                        }
                    }
                } else {
                    const finite_mask = (vec - vec) == zero_v;
                    const eff_vec = @select(f32, finite_mask, vec, neg_inf_v);
                    if (@reduce(.Max, eff_vec) >= cutoff_f32) {
                        inline for (0..8) |lane| {
                            if (finite_mask[lane]) {
                                const v = vec[lane];
                                if (v >= cutoff_f32) {
                                    try out_cands.append(allocator, .{ .idx = @intCast(i + lane), .p = @floatCast(v) });
                                }
                            }
                        }
                    }
                }
            }
            while (i < n) : (i += 1) {
                const v = logits[i];
                if (ignore_non_finite and !std.math.isFinite(v)) continue;
                if (v >= cutoff_f32) {
                    try out_cands.append(allocator, .{ .idx = @intCast(i), .p = @floatCast(v) });
                }
            }
        }
        std.mem.sort(SparseProb, out_cands.items, {}, sparseGreaterThan);
        if (cfg.top_k) |tk| {
            if (out_cands.items.len > tk) out_cands.items.len = tk;
        }
        for (out_cands.items) |*c| {
            c.p = @exp((c.p - max_f64) * inv_temp);
        }
        const thresh: f64 = @as(f64, @floatCast(cfg.min_p)) * out_cands.items[0].p;
        var m_keep: usize = 1;
        while (m_keep < out_cands.items.len and out_cands.items[m_keep].p >= thresh) : (m_keep += 1) {}
        out_cands.items.len = m_keep;

        if (has_top_p and out_cands.items.len > 1) {
            var pre_mass: f64 = 0.0;
            for (out_cands.items) |c| pre_mass += c.p;
            const tp: f64 = @as(f64, @floatCast(cfg.top_p)) * pre_mass;
            const p_keep = findTopPCutoff(out_cands.items, tp);
            out_cands.items.len = @max(@as(usize, 1), @min(p_keep, out_cands.items.len));
        }
        normalizeSparse(out_cands.items);
        return;
    }

    // Fast path B: `top_k != null` (no `min_p`, with or without `top_p`).
    if (has_top_k) {
        const tk: usize = @min(cfg.top_k.?, finite_count);
        const cutoff_f32 = cutoffLowerBoundF32(max_f64 - 12.0 * temp_f64);
        {
            const Vec = @Vector(8, f32);
            const zero_v: Vec = @splat(0.0);
            const neg_inf_v: Vec = @splat(-std.math.inf(f32));
            var i: usize = 0;
            const n = logits.len;
            while (i + 8 <= n) : (i += 8) {
                const vec: Vec = logits[i..][0..8].*;
                if (!ignore_non_finite) {
                    if (@reduce(.Max, vec) >= cutoff_f32) {
                        inline for (0..8) |lane| {
                            const v = vec[lane];
                            if (v >= cutoff_f32) {
                                try out_cands.append(allocator, .{ .idx = @intCast(i + lane), .p = @floatCast(v) });
                            }
                        }
                    }
                } else {
                    const finite_mask = (vec - vec) == zero_v;
                    const eff_vec = @select(f32, finite_mask, vec, neg_inf_v);
                    if (@reduce(.Max, eff_vec) >= cutoff_f32) {
                        inline for (0..8) |lane| {
                            if (finite_mask[lane]) {
                                const v = vec[lane];
                                if (v >= cutoff_f32) {
                                    try out_cands.append(allocator, .{ .idx = @intCast(i + lane), .p = @floatCast(v) });
                                }
                            }
                        }
                    }
                }
            }
            while (i < n) : (i += 1) {
                const v = logits[i];
                if (ignore_non_finite and !std.math.isFinite(v)) continue;
                if (v >= cutoff_f32) {
                    try out_cands.append(allocator, .{ .idx = @intCast(i), .p = @floatCast(v) });
                }
            }
        }
        if (out_cands.items.len < tk) {
            out_cands.clearRetainingCapacity();
            try out_cands.ensureTotalCapacity(allocator, finite_count);
            for (logits, 0..) |v, i| {
                if (ignore_non_finite and !std.math.isFinite(v)) continue;
                out_cands.appendAssumeCapacity(.{ .idx = @intCast(i), .p = @floatCast(v) });
            }
        }
        std.mem.sort(SparseProb, out_cands.items, {}, sparseGreaterThan);
        out_cands.items.len = tk;

        var pre_mass: f64 = 0.0;
        for (out_cands.items) |*c| {
            const e = @exp((c.p - max_f64) * inv_temp);
            c.p = e;
            pre_mass += e;
        }
        if (has_top_p and out_cands.items.len > 1) {
            const tp: f64 = @as(f64, @floatCast(cfg.top_p)) * pre_mass;
            const p_keep = findTopPCutoff(out_cands.items, tp);
            out_cands.items.len = @max(@as(usize, 1), @min(p_keep, out_cands.items.len));
        }
        normalizeSparse(out_cands.items);
        return;
    }

    // Fast path C: `top_p < 1.0` only (no `top_k`, no `min_p`).
    // SIMD 3-band scan: try tight `[-6, 0]` candidate band first (typically <100 tokens -> microseconds),
    // widen to `[-12, 0]` only if needed, sum exact `exp` for `[-24, band)`, and bound `< -24`.
    if (has_top_p) {
        const band_widths = [_]f64{ 6.0, 12.0 };
        const mid_cutoff_f32 = cutoffLowerBoundF32(max_f64 - 24.0 * temp_f64);
        const top_p_f64: f64 = @floatCast(cfg.top_p);
        var far_sum_cached: ?f64 = null;

        for (band_widths) |band_w| {
            out_cands.clearRetainingCapacity();
            const cand_cutoff_f32 = cutoffLowerBoundF32(max_f64 - band_w * temp_f64);
            var mid_sum: f64 = 0.0;
            var far_count: usize = 0;
            var far_max_logit: f32 = -std.math.inf(f32);

            {
                const Vec = @Vector(8, f32);
                const zero_v: Vec = @splat(0.0);
                const neg_inf_v: Vec = @splat(-std.math.inf(f32));
                var i: usize = 0;
                const n = logits.len;
                while (i + 8 <= n) : (i += 8) {
                    const vec: Vec = logits[i..][0..8].*;
                    if (!ignore_non_finite) {
                        const vmax = @reduce(.Max, vec);
                        if (vmax < mid_cutoff_f32) {
                            far_count += 8;
                            if (vmax > far_max_logit) far_max_logit = vmax;
                            continue;
                        }
                        inline for (0..8) |lane| {
                            const v = vec[lane];
                            if (v >= cand_cutoff_f32) {
                                try out_cands.append(allocator, .{ .idx = @intCast(i + lane), .p = @floatCast(v) });
                            } else if (v >= mid_cutoff_f32) {
                                mid_sum += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                            } else {
                                far_count += 1;
                                if (v > far_max_logit) far_max_logit = v;
                            }
                        }
                    } else {
                        const finite_mask = (vec - vec) == zero_v;
                        const mask_bits: u8 = @bitCast(finite_mask);
                        if (mask_bits == 0) continue;
                        const eff_vec = @select(f32, finite_mask, vec, neg_inf_v);
                        const vmax = @reduce(.Max, eff_vec);
                        if (vmax < mid_cutoff_f32) {
                            far_count += @popCount(mask_bits);
                            if (vmax > far_max_logit) far_max_logit = vmax;
                            continue;
                        }
                        inline for (0..8) |lane| {
                            if (finite_mask[lane]) {
                                const v = vec[lane];
                                if (v >= cand_cutoff_f32) {
                                    try out_cands.append(allocator, .{ .idx = @intCast(i + lane), .p = @floatCast(v) });
                                } else if (v >= mid_cutoff_f32) {
                                    mid_sum += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                                } else {
                                    far_count += 1;
                                    if (v > far_max_logit) far_max_logit = v;
                                }
                            }
                        }
                    }
                }
                while (i < n) : (i += 1) {
                    const v = logits[i];
                    if (ignore_non_finite and !std.math.isFinite(v)) continue;
                    if (v >= cand_cutoff_f32) {
                        try out_cands.append(allocator, .{ .idx = @intCast(i), .p = @floatCast(v) });
                    } else if (v >= mid_cutoff_f32) {
                        mid_sum += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                    } else {
                        far_count += 1;
                        if (v > far_max_logit) far_max_logit = v;
                    }
                }
            }

            std.mem.sort(SparseProb, out_cands.items, {}, sparseGreaterThan);
            var cand_sum: f64 = 0.0;
            for (out_cands.items) |*c| {
                const e = @exp((c.p - max_f64) * inv_temp);
                c.p = e;
                cand_sum += e;
            }

            const far_ub: f64 = if (far_count > 0)
                @as(f64, @floatFromInt(far_count)) * @exp((@as(f64, @floatCast(far_max_logit)) - max_f64) * inv_temp)
            else
                0.0;

            const sum_lo = cand_sum + mid_sum;
            const sum_hi = sum_lo + far_ub;
            const k_lo = findTopPCutoff(out_cands.items, top_p_f64 * sum_lo * (1.0 - 1e-12));
            const k_hi = findTopPCutoff(out_cands.items, top_p_f64 * sum_hi * (1.0 + 1e-12));

            if (k_lo == k_hi and k_lo <= out_cands.items.len) {
                out_cands.items.len = @max(@as(usize, 1), k_lo);
                normalizeSparse(out_cands.items);
                return;
            }

            // Exact tail sum over `[-54, -24)` (`exp(-54) = 3.5e-24` is < 0.01 ULP of `sum_exp >= 1.0`).
            const far_sum: f64 = if (far_sum_cached) |cached| cached else blk: {
                const zero_cutoff_f32 = cutoffLowerBoundF32(max_f64 - 54.0 * temp_f64);
                var acc: f64 = 0.0;
                if (far_count > 0 and far_max_logit >= zero_cutoff_f32) {
                    const Vec = @Vector(8, f32);
                    const zero_v: Vec = @splat(0.0);
                    const neg_inf_v: Vec = @splat(-std.math.inf(f32));
                    var i: usize = 0;
                    const n = logits.len;
                    while (i + 8 <= n) : (i += 8) {
                        const vec: Vec = logits[i..][0..8].*;
                        if (!ignore_non_finite) {
                            if (@reduce(.Max, vec) < zero_cutoff_f32 or @reduce(.Min, vec) >= mid_cutoff_f32) continue;
                            inline for (0..8) |lane| {
                                const v = vec[lane];
                                if (v < mid_cutoff_f32 and v >= zero_cutoff_f32) {
                                    acc += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                                }
                            }
                        } else {
                            const finite_mask = (vec - vec) == zero_v;
                            const eff_vec = @select(f32, finite_mask, vec, neg_inf_v);
                            if (@reduce(.Max, eff_vec) < zero_cutoff_f32) continue;
                            inline for (0..8) |lane| {
                                if (finite_mask[lane]) {
                                    const v = vec[lane];
                                    if (v < mid_cutoff_f32 and v >= zero_cutoff_f32) {
                                        acc += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                                    }
                                }
                            }
                        }
                    }
                    while (i < n) : (i += 1) {
                        const v = logits[i];
                        if (ignore_non_finite and !std.math.isFinite(v)) continue;
                        if (v < mid_cutoff_f32 and v >= zero_cutoff_f32) {
                            acc += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                        }
                    }
                }
                far_sum_cached = acc;
                break :blk acc;
            };
            const total_sum = cand_sum + mid_sum + far_sum;
            const exact_k = findTopPCutoff(out_cands.items, top_p_f64 * total_sum);
            if (exact_k <= out_cands.items.len) {
                out_cands.items.len = @max(@as(usize, 1), exact_k);
                normalizeSparse(out_cands.items);
                return;
            }
        }

        // Ultra-flat distribution fallback: nucleus extends past `-12.0`, sort all finite entries.
        out_cands.clearRetainingCapacity();
        try out_cands.ensureTotalCapacity(allocator, finite_count);
        for (logits, 0..) |v, i| {
            if (ignore_non_finite and !std.math.isFinite(v)) continue;
            out_cands.appendAssumeCapacity(.{ .idx = @intCast(i), .p = @floatCast(v) });
        }
        std.mem.sort(SparseProb, out_cands.items, {}, sparseGreaterThan);
        var full_sum: f64 = 0.0;
        for (out_cands.items) |*c| {
            const e = @exp((c.p - max_f64) * inv_temp);
            c.p = e;
            full_sum += e;
        }
        const full_k = findTopPCutoff(out_cands.items, top_p_f64 * full_sum);
        out_cands.items.len = @max(@as(usize, 1), @min(full_k, out_cands.items.len));
        normalizeSparse(out_cands.items);
        return;
    }

    // No filter active (`top_k == null, min_p == 0, top_p == 1`): return full sorted support.
    try out_cands.ensureTotalCapacity(allocator, finite_count);
    for (logits, 0..) |v, i| {
        if (ignore_non_finite and !std.math.isFinite(v)) continue;
        out_cands.appendAssumeCapacity(.{ .idx = @intCast(i), .p = @floatCast(v) });
    }
    std.mem.sort(SparseProb, out_cands.items, {}, sparseGreaterThan);
    for (out_cands.items) |*c| {
        c.p = @exp((c.p - max_f64) * inv_temp);
    }
    normalizeSparse(out_cands.items);
}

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

fn sampleGreedyCore(logits: []const f32, comptime ignore_non_finite: bool, comptime already_validated: bool) SamplerError!u32 {
    if (logits.len == 0) return error.EmptyLogits;
    const Vec = @Vector(8, f32);
    const zero_v: Vec = @splat(0.0);
    const neg_inf_v: Vec = @splat(-std.math.inf(f32));

    var best_id: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    var found = false;
    var i: usize = 0;
    const n = logits.len;

    if (!ignore_non_finite) {
        while (i + 8 <= n) : (i += 8) {
            const vec: Vec = logits[i..][0..8].*;
            if (!already_validated and @reduce(.Or, (vec - vec) != zero_v)) return error.NonFiniteLogits;
            if (!found or @reduce(.Max, vec) > best_val) {
                inline for (0..8) |lane| {
                    const v = vec[lane];
                    if (!found or v > best_val) {
                        best_val = v;
                        best_id = @intCast(i + lane);
                        found = true;
                    }
                }
            }
        }
    } else {
        while (i + 8 <= n) : (i += 8) {
            const vec: Vec = logits[i..][0..8].*;
            const finite_mask = (vec - vec) == zero_v;
            if (!@reduce(.Or, finite_mask)) continue;
            const eff_vec = @select(f32, finite_mask, vec, neg_inf_v);
            if (!found or @reduce(.Max, eff_vec) > best_val) {
                inline for (0..8) |lane| {
                    if (finite_mask[lane]) {
                        const v = vec[lane];
                        if (!found or v > best_val) {
                            best_val = v;
                            best_id = @intCast(i + lane);
                            found = true;
                        }
                    }
                }
            }
        }
    }

    while (i < n) : (i += 1) {
        const v = logits[i];
        if (!already_validated and !std.math.isFinite(v)) {
            if (ignore_non_finite) continue;
            return error.NonFiniteLogits;
        }
        if (!found or v > best_val) {
            best_val = v;
            best_id = @intCast(i);
            found = true;
        }
    }
    if (!found) return error.NonFiniteLogits;
    return best_id;
}

/// Deterministic greedy argmax with lowest-ID tie-breaking.
pub fn sampleGreedy(logits: []const f32) SamplerError!u32 {
    return sampleGreedyCore(logits, false, false);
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
        return self.sampleFullWithScratch(allocator, logits, penalties, processor, null);
    }

    pub fn sampleFullWithScratch(
        self: *Sampler,
        allocator: std.mem.Allocator,
        logits: []const f32,
        penalties: ?*const TokenPenaltyState,
        processor: ?LogitProcessor,
        caller_scratch: ?*SamplerScratch,
    ) Error!u32 {
        try self.config.validate();
        if (logits.len == 0) return error.EmptyLogits;

        const apply_pen = (penalties != null) and penalties.?.hasApplicableEntries(self.config);
        if (!apply_pen and processor == null) {
            return switch (self.config.mode) {
                .greedy => sampleGreedy(logits),
                .stochastic => self.sampleStochasticCoreWithScratch(allocator, logits, false, false, caller_scratch),
            };
        }

        // Reuse caller-provided or thread-local scratch buffer to avoid 993 KB heap alloc/free per token.
        var fallback_work: ?[]f32 = null;
        defer if (fallback_work) |fw| allocator.free(fw);

        var owned_scratch_ref: ?*SamplerScratch = null;
        defer if (owned_scratch_ref) |s| {
            s.work_in_use = false;
        };

        const work: []f32 = blk: {
            if (caller_scratch) |cs| {
                if (!cs.work_in_use) {
                    cs.work_in_use = true;
                    owned_scratch_ref = cs;
                    try cs.work.resize(allocator, logits.len);
                    break :blk cs.work.items;
                }
            }
            if (acquireTlsScratch()) |ts| {
                if (!ts.work_in_use) {
                    ts.work_in_use = true;
                    owned_scratch_ref = ts;
                    if (ts.work.resize(std.heap.c_allocator, logits.len)) |_| {
                        break :blk ts.work.items;
                    } else |_| {
                        ts.work_in_use = false;
                        owned_scratch_ref = null;
                    }
                }
            }
            const fw = try allocator.alloc(f32, logits.len);
            fallback_work = fw;
            break :blk fw;
        };

        try validateAndCopyLogitsSimd(work, logits);

        if (apply_pen) {
            penalties.?.applyInPlace(self.config, work);
        }

        if (processor) |proc| {
            proc.process(work);

            const masked_res: Error!u32 = switch (self.config.mode) {
                .greedy => sampleGreedyCore(work, true, false),
                .stochastic => self.sampleStochasticCoreWithScratch(allocator, work, true, false, caller_scratch),
            };
            if (masked_res) |tok| {
                return tok;
            } else |err| switch (err) {
                // Deadlock fallback: all logits were masked to `-inf`; fall back to unmasked logits.
                error.NonFiniteLogits => {
                    @memcpy(work, logits);
                    if (apply_pen) {
                        penalties.?.applyInPlace(self.config, work);
                    }
                    return switch (self.config.mode) {
                        .greedy => sampleGreedyCore(work, false, true),
                        .stochastic => self.sampleStochasticCoreWithScratch(allocator, work, false, true, caller_scratch),
                    };
                },
                else => return err,
            }
        }

        return switch (self.config.mode) {
            .greedy => sampleGreedyCore(work, false, true),
            .stochastic => self.sampleStochasticCoreWithScratch(allocator, work, false, true, caller_scratch),
        };
    }

    fn sampleStochasticCore(
        self: *Sampler,
        allocator: std.mem.Allocator,
        logits: []const f32,
        comptime ignore_non_finite: bool,
    ) Error!u32 {
        return self.sampleStochasticCoreWithScratch(allocator, logits, ignore_non_finite, false, null);
    }

    fn sampleStochasticCoreWithScratch(
        self: *Sampler,
        allocator: std.mem.Allocator,
        logits: []const f32,
        comptime ignore_non_finite: bool,
        comptime already_validated: bool,
        caller_scratch: ?*SamplerScratch,
    ) Error!u32 {
        if (logits.len == 0) return error.EmptyLogits;

        var fallback_active: std.ArrayList(SparseProb) = .empty;
        defer fallback_active.deinit(allocator);

        var owned_active_ref: ?*SamplerScratch = null;
        defer if (owned_active_ref) |s| {
            s.active_in_use = false;
        };

        var active_alloc: std.mem.Allocator = allocator;
        const active: *std.ArrayList(SparseProb) = blk: {
            if (caller_scratch) |cs| {
                if (!cs.active_in_use) {
                    cs.active_in_use = true;
                    owned_active_ref = cs;
                    cs.active.clearRetainingCapacity();
                    break :blk &cs.active;
                }
            }
            if (acquireTlsScratch()) |ts| {
                if (!ts.active_in_use) {
                    ts.active_in_use = true;
                    owned_active_ref = ts;
                    ts.active.clearRetainingCapacity();
                    active_alloc = std.heap.c_allocator;
                    break :blk &ts.active;
                }
            }
            break :blk &fallback_active;
        };

        const needs_filter = self.config.top_k != null or self.config.top_p < 1.0 or self.config.min_p > 0.0;
        if (needs_filter) {
            try extractFilteredSupportCore(active_alloc, logits, self.config, ignore_non_finite, already_validated, active);
            const u = self.rng.nextUnitF64();
            return sampleSortedSparse(active.items, u);
        }

        // Pure temperature softmax (`top_k == null, min_p == 0, top_p == 1`):
        // SIMD-accelerated 3-band exact prefix sampling matching full logit-descending CDF order.
        var max_logit: f32 = -std.math.inf(f32);
        var max_idx: u32 = 0;
        var finite_count: usize = 0;
        {
            const Vec = @Vector(8, f32);
            const zero_v: Vec = @splat(0.0);
            const neg_inf_v: Vec = @splat(-std.math.inf(f32));
            var i: usize = 0;
            const n = logits.len;
            if (!ignore_non_finite) {
                while (i + 8 <= n) : (i += 8) {
                    const vec: Vec = logits[i..][0..8].*;
                    if (!already_validated and @reduce(.Or, (vec - vec) != zero_v)) return error.NonFiniteLogits;
                    const vmax = @reduce(.Max, vec);
                    if (finite_count == 0 or vmax > max_logit) {
                        inline for (0..8) |lane| {
                            const v = vec[lane];
                            if (finite_count == 0 or v > max_logit) {
                                max_logit = v;
                                max_idx = @intCast(i + lane);
                            }
                            finite_count += 1;
                        }
                    } else {
                        finite_count += 8;
                    }
                }
            } else {
                while (i + 8 <= n) : (i += 8) {
                    const vec: Vec = logits[i..][0..8].*;
                    const finite_mask = (vec - vec) == zero_v;
                    const mask_bits: u8 = @bitCast(finite_mask);
                    if (mask_bits == 0) continue;
                    const eff_vec = @select(f32, finite_mask, vec, neg_inf_v);
                    const vmax = @reduce(.Max, eff_vec);
                    if (finite_count == 0 or vmax > max_logit) {
                        inline for (0..8) |lane| {
                            if (finite_mask[lane]) {
                                const v = vec[lane];
                                if (finite_count == 0 or v > max_logit) {
                                    max_logit = v;
                                    max_idx = @intCast(i + lane);
                                }
                                finite_count += 1;
                            }
                        }
                    } else {
                        finite_count += @popCount(mask_bits);
                    }
                }
            }
            while (i < n) : (i += 1) {
                const v = logits[i];
                if (!std.math.isFinite(v)) {
                    if (ignore_non_finite) continue;
                    return error.NonFiniteLogits;
                }
                if (finite_count == 0 or v > max_logit) {
                    max_logit = v;
                    max_idx = @intCast(i);
                }
                finite_count += 1;
            }
        }
        if (finite_count == 0) return error.NonFiniteLogits;

        const u = self.rng.nextUnitF64();
        if (finite_count == 1) return max_idx;

        const max_f64: f64 = @floatCast(max_logit);
        const temp_f64: f64 = @floatCast(self.config.temperature);
        const inv_temp: f64 = 1.0 / temp_f64;

        const cand_cutoff_f32 = cutoffLowerBoundF32(max_f64 - 12.0 * temp_f64);
        const mid_cutoff_f32 = cutoffLowerBoundF32(max_f64 - 24.0 * temp_f64);
        var mid_sum: f64 = 0.0;
        var far_count: usize = 0;
        var far_max_logit: f32 = -std.math.inf(f32);

        {
            const Vec = @Vector(8, f32);
            const zero_v: Vec = @splat(0.0);
            const neg_inf_v: Vec = @splat(-std.math.inf(f32));
            var i: usize = 0;
            const n = logits.len;
            while (i + 8 <= n) : (i += 8) {
                const vec: Vec = logits[i..][0..8].*;
                if (!ignore_non_finite) {
                    const vmax = @reduce(.Max, vec);
                    if (vmax < mid_cutoff_f32) {
                        far_count += 8;
                        if (vmax > far_max_logit) far_max_logit = vmax;
                        continue;
                    }
                    inline for (0..8) |lane| {
                        const v = vec[lane];
                        if (v >= cand_cutoff_f32) {
                            try active.append(active_alloc, .{ .idx = @intCast(i + lane), .p = @floatCast(v) });
                        } else if (v >= mid_cutoff_f32) {
                            mid_sum += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                        } else {
                            far_count += 1;
                            if (v > far_max_logit) far_max_logit = v;
                        }
                    }
                } else {
                    const finite_mask = (vec - vec) == zero_v;
                    const mask_bits: u8 = @bitCast(finite_mask);
                    if (mask_bits == 0) continue;
                    const eff_vec = @select(f32, finite_mask, vec, neg_inf_v);
                    const vmax = @reduce(.Max, eff_vec);
                    if (vmax < mid_cutoff_f32) {
                        far_count += @popCount(mask_bits);
                        if (vmax > far_max_logit) far_max_logit = vmax;
                        continue;
                    }
                    inline for (0..8) |lane| {
                        if (finite_mask[lane]) {
                            const v = vec[lane];
                            if (v >= cand_cutoff_f32) {
                                try active.append(active_alloc, .{ .idx = @intCast(i + lane), .p = @floatCast(v) });
                            } else if (v >= mid_cutoff_f32) {
                                mid_sum += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                            } else {
                                far_count += 1;
                                if (v > far_max_logit) far_max_logit = v;
                            }
                        }
                    }
                }
            }
            while (i < n) : (i += 1) {
                const v = logits[i];
                if (ignore_non_finite and !std.math.isFinite(v)) continue;
                if (v >= cand_cutoff_f32) {
                    try active.append(active_alloc, .{ .idx = @intCast(i), .p = @floatCast(v) });
                } else if (v >= mid_cutoff_f32) {
                    mid_sum += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                } else {
                    far_count += 1;
                    if (v > far_max_logit) far_max_logit = v;
                }
            }
        }

        std.mem.sort(SparseProb, active.items, {}, sparseGreaterThan);
        var cand_sum: f64 = 0.0;
        for (active.items) |*c| {
            const e = @exp((c.p - max_f64) * inv_temp);
            c.p = e;
            cand_sum += e;
        }

        const far_ub: f64 = if (far_count > 0)
            @as(f64, @floatFromInt(far_count)) * @exp((@as(f64, @floatCast(far_max_logit)) - max_f64) * inv_temp)
        else
            0.0;

        const sum_lo = cand_sum + mid_sum;
        const sum_hi = sum_lo + far_ub;
        if (pickIndexInPrefix(active.items, u * sum_lo * (1.0 - 1e-12))) |tok_lo| {
            if (pickIndexInPrefix(active.items, u * sum_hi * (1.0 + 1e-12))) |tok_hi| {
                if (tok_lo == tok_hi) return tok_lo;
            }
        }

        // Exact tail sum over `[-54, -24)`.
        const zero_cutoff_f32 = cutoffLowerBoundF32(max_f64 - 54.0 * temp_f64);
        var far_sum: f64 = 0.0;
        if (far_count > 0 and far_max_logit >= zero_cutoff_f32) {
            const Vec = @Vector(8, f32);
            const zero_v: Vec = @splat(0.0);
            const neg_inf_v: Vec = @splat(-std.math.inf(f32));
            var i: usize = 0;
            const n = logits.len;
            while (i + 8 <= n) : (i += 8) {
                const vec: Vec = logits[i..][0..8].*;
                if (!ignore_non_finite) {
                    if (@reduce(.Max, vec) < zero_cutoff_f32 or @reduce(.Min, vec) >= mid_cutoff_f32) continue;
                    inline for (0..8) |lane| {
                        const v = vec[lane];
                        if (v < mid_cutoff_f32 and v >= zero_cutoff_f32) {
                            far_sum += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                        }
                    }
                } else {
                    const finite_mask = (vec - vec) == zero_v;
                    const eff_vec = @select(f32, finite_mask, vec, neg_inf_v);
                    if (@reduce(.Max, eff_vec) < zero_cutoff_f32) continue;
                    inline for (0..8) |lane| {
                        if (finite_mask[lane]) {
                            const v = vec[lane];
                            if (v < mid_cutoff_f32 and v >= zero_cutoff_f32) {
                                far_sum += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                            }
                        }
                    }
                }
            }
            while (i < n) : (i += 1) {
                const v = logits[i];
                if (ignore_non_finite and !std.math.isFinite(v)) continue;
                if (v < mid_cutoff_f32 and v >= zero_cutoff_f32) {
                    far_sum += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
                }
            }
        }
        const total_sum = cand_sum + mid_sum + far_sum;
        if (pickIndexInPrefix(active.items, u * total_sum)) |tok| {
            return tok;
        }

        // Fallback: draw landed in the far tail -> sort all finite candidates.
        active.clearRetainingCapacity();
        try active.ensureTotalCapacity(active_alloc, finite_count);
        for (logits, 0..) |v, i| {
            if (ignore_non_finite and !std.math.isFinite(v)) continue;
            active.appendAssumeCapacity(.{ .idx = @intCast(i), .p = @floatCast(v) });
        }
        std.mem.sort(SparseProb, active.items, {}, sparseGreaterThan);
        var full_sum: f64 = 0.0;
        for (active.items) |*c| {
            const e = @exp((c.p - max_f64) * inv_temp);
            c.p = e;
            full_sum += e;
        }
        return pickIndexInPrefix(active.items, u * full_sum) orelse active.items[active.items.len - 1].idx;
    }

    fn sampleStochastic(self: *Sampler, allocator: std.mem.Allocator, logits: []const f32) Error!u32 {
        return self.sampleStochasticCore(allocator, logits, false);
    }
};
