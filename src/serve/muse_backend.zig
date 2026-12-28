const std = @import("std");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const muse = @import("../muse/mod.zig");
const q38p_backend = @import("q38p_backend.zig");
const q4_backend = @import("q4_backend.zig");
const json_mask = @import("json_mask.zig");

const Device = metal.Device;
const KvPrecision = metal.KvPrecision;
const DraftMode = qwen38.DraftMode;
const Q38pStatsSnapshot = q38p_backend.Q38pStatsSnapshot;
const Q38pRunRequest = q38p_backend.Q38pRunRequest;
const Q38pRunOutcome = q38p_backend.Q38pRunOutcome;
const BatchStepFinished = q38p_backend.BatchStepFinished;
const speculative = generation.speculative;
const suffix_draft = generation.suffix_draft;

pub const DEFAULT_MUSE_MAX_CONTEXT: usize = 32768;
pub const DEFAULT_MUSE_PREFILL_CHUNK: usize = 2048;
pub const MAX_MUSE_CONTEXT: usize = 1_048_576;
pub const MAX_PREFIX_SLOTS: usize = 8;
pub const BATCH_SHORT_PREFILL_FAST_CAP: usize = 2048;
pub const BATCH_INTERLEAVE_PREFILL_CHUNK: usize = 1024;
pub const MAX_SUFFIX_VERIFY_TOKENS: usize = 32;
pub const SUFFIX_MAX_PROMPT_SEED: usize = 32_768;
pub const MAX_PREFIX_HEADER_STEPS: usize = 8;
pub const MAX_SPEC_PREFILL_HEADER: usize = 6;
pub const MIN_HEADER_CACHE_PROMPT_TOKENS: usize = 256;

/// Muse SuffixDecoding config: `draft_length_multiplier = 2.5` breaks the `short_cap = 3`
/// deadlock on initial 3-token matches so SuffixDecoding locks onto verbatim copy spans immediately.
const MUSE_SUFFIX_CONFIG = suffix_draft.SuffixConfig{
    .max_draft = MAX_SUFFIX_VERIFY_TOKENS - 1,
    .draft_length_multiplier = 2.5,
};
const MUSE_GUEST_SUFFIX_CONFIG = suffix_draft.SuffixConfig{
    .max_draft = MAX_SUFFIX_VERIFY_TOKENS - 1,
    .draft_length_multiplier = 2.5,
    .enable_cross_turn = false,
};

const CachedTop64Row = struct {
    ids: [muse.metal_kernels.TOPK_SPLITV_MAX_K]u32 = @splat(0xffffffff),
    vals: [muse.metal_kernels.TOPK_SPLITV_MAX_K]f32 = @splat(-std.math.inf(f32)),
    sum_exp: f32 = 0.0,
    sum_exp_temp: f32 = 1.0,
    stored_k: u16 = 0,
    valid: bool = false,

    /// Returns true iff sampling under `cfg` is mathematically exact from these cached top-K
    /// entries alone (no full-vocab `first_logits` fallback required).
    fn canSatisfySampling(self: *const CachedTop64Row, cfg: generation.SamplingConfig) bool {
        if (!self.valid) return false;
        const cap_k: usize = @min(@as(usize, self.stored_k), self.ids.len);
        if (cap_k == 0) return false;
        if (cfg.mode == .greedy) return self.ids[0] != 0xffffffff and std.math.isFinite(self.vals[0]);
        if (cfg.hasPenalties() or cfg.seed != 0) return false;
        if (!std.math.isFinite(cfg.temperature) or cfg.temperature <= 0.0) return false;

        var valid_len: usize = 0;
        for (self.ids[0..cap_k], self.vals[0..cap_k]) |id, v| {
            if (id == 0xffffffff or !std.math.isFinite(v)) break;
            valid_len += 1;
        }
        if (valid_len == 0) return false;

        if (cfg.top_k) |tk| {
            return tk >= 1 and tk <= cap_k;
        }
        if (cfg.min_p <= 0.0 and cfg.top_p >= 1.0) return false;

        const max_f64: f64 = @floatCast(self.vals[0]);
        const inv_temp: f64 = 1.0 / @as(f64, @floatCast(cfg.temperature));

        if (cfg.min_p > 0.0) {
            const full_se: f64 = @floatCast(self.sum_exp);
            if (!std.math.isFinite(full_se) or full_se <= 0.0) return false;
            const last_e = @exp((@as(f64, @floatCast(self.vals[valid_len - 1])) - max_f64) * inv_temp);
            const thresh: f64 = @as(f64, @floatCast(cfg.min_p));
            if (valid_len == cap_k and last_e >= thresh) return false;
            return true;
        }

        // `top_k == null`, `min_p == 0`, `top_p < 1.0`: requires matching `sum_exp` temperature.
        if (cfg.temperature != self.sum_exp_temp) return false;
        const full_se: f64 = @floatCast(self.sum_exp);
        if (!std.math.isFinite(full_se) or full_se <= 0.0) return false;
        var sum_k: f64 = 0.0;
        for (self.vals[0..valid_len]) |v| {
            sum_k += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
        }
        const eff_total = @max(sum_k, full_se);
        const tp: f64 = @as(f64, @floatCast(cfg.top_p)) * eff_total;
        if (valid_len == cap_k and sum_k < tp * 1.001) return false;
        return true;
    }
};

fn isFastStochTopKStatsSampling(cfg: generation.SamplingConfig) bool {
    if (cfg.mode == .greedy) return false;
    if (!std.math.isFinite(cfg.temperature) or cfg.temperature <= 0.0) return false;
    if (cfg.top_k) |tk| {
        return tk >= 1 and tk <= muse.metal_kernels.TOPK_SPLITV_MAX_K;
    }
    return cfg.top_p < 1.0 or cfg.min_p > 0.0;
}

/// Extracts the exact argmax token ID from one GPU Split-V Top-K+sum_exp row:
/// - Clean row (`flag & 3 == 0`): uses `ids[0]` directly.
/// - Overflow (`flag & 2 != 0`, finite `flag & 1 == 0`): `ids` may be unwritten/stale, so
///   recomputes exact `argmaxSliceF32(row_logits)` (strictly monotonic scale+softcap preserves argmax).
/// - Non-finite (`flag & 1 != 0`) or missing logits: returns `null` so callers never cache garbage.
pub fn extractArgmaxFromTopKStatsRow(
    ids: []const u32,
    flag: u32,
    row_logits: []const f32,
    vocab_size: usize,
) ?u32 {
    if ((flag & 3) == 0) {
        if (ids.len > 0 and ids[0] != 0xffffffff) return ids[0];
        return null;
    }
    if ((flag & 1) == 0 and vocab_size > 0 and row_logits.len >= vocab_size) {
        return argmaxSliceF32(row_logits[0..vocab_size]);
    }
    return null;
}

fn buildCachedTop64RowFromTopKStats(
    ids: []const u32,
    vals: []const f32,
    flag: u32,
    sum_exp: f32,
    temperature: f32,
) CachedTop64Row {
    var out = CachedTop64Row{};
    if ((flag & 3) != 0) return out;
    if (!std.math.isFinite(sum_exp) or sum_exp <= 0.0) return out;
    if (!std.math.isFinite(temperature) or temperature <= 0.0) return out;
    const k = @min(ids.len, @min(vals.len, muse.metal_kernels.TOPK_SPLITV_MAX_K));
    if (k == 0 or ids[0] == 0xffffffff or !std.math.isFinite(vals[0])) return out;
    @memcpy(out.ids[0..k], ids[0..k]);
    @memcpy(out.vals[0..k], vals[0..k]);
    out.sum_exp = sum_exp;
    out.sum_exp_temp = temperature;
    out.stored_k = @intCast(k);
    out.valid = true;
    return out;
}

fn buildCachedTop64Row(logits: []const f32) CachedTop64Row {
    var out = CachedTop64Row{};
    const n = logits.len;
    if (n == 0) return out;

    const Vec = @Vector(8, f32);
    var max_v: f32 = -std.math.inf(f32);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const v: Vec = logits[i..][0..8].*;
        const m = @reduce(.Max, v);
        if (m > max_v) max_v = m;
    }
    while (i < n) : (i += 1) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    if (!std.math.isFinite(max_v)) return out;

    const K = muse.metal_kernels.TOPK_SPLITV_MAX_K;
    const max_f64: f64 = @floatCast(max_v);
    const exp_cut: f32 = max_v - 30.0;
    var sum_exp: f64 = 0.0;
    var count: usize = 0;
    var min_val: f32 = -std.math.inf(f32);
    var min_idx: usize = 0;

    i = 0;
    while (i + 8 <= n) : (i += 8) {
        const vec: Vec = logits[i..][0..8].*;
        if (@reduce(.Max, vec) >= exp_cut or count < K) {
            inline for (0..8) |lane| {
                const v = vec[lane];
                if (!std.math.isFinite(v)) return CachedTop64Row{};
                if (v >= exp_cut) {
                    sum_exp += @exp(@as(f64, @floatCast(v)) - max_f64);
                }
                const tok_id: u32 = @intCast(i + lane);
                if (count < K) {
                    out.ids[count] = tok_id;
                    out.vals[count] = v;
                    count += 1;
                    if (count == K) {
                        min_val = out.vals[0];
                        min_idx = 0;
                        for (1..K) |j| {
                            if (out.vals[j] < min_val or (out.vals[j] == min_val and out.ids[j] > out.ids[min_idx])) {
                                min_val = out.vals[j];
                                min_idx = j;
                            }
                        }
                    }
                } else if (v > min_val or (v == min_val and tok_id < out.ids[min_idx])) {
                    out.ids[min_idx] = tok_id;
                    out.vals[min_idx] = v;
                    min_val = out.vals[0];
                    min_idx = 0;
                    for (1..K) |j| {
                        if (out.vals[j] < min_val or (out.vals[j] == min_val and out.ids[j] > out.ids[min_idx])) {
                            min_val = out.vals[j];
                            min_idx = j;
                        }
                    }
                }
            }
        }
    }
    while (i < n) : (i += 1) {
        const v = logits[i];
        if (!std.math.isFinite(v)) return CachedTop64Row{};
        if (v >= exp_cut) sum_exp += @exp(@as(f64, @floatCast(v)) - max_f64);
        const tok_id: u32 = @intCast(i);
        if (count < K) {
            out.ids[count] = tok_id;
            out.vals[count] = v;
            count += 1;
            if (count == K) {
                min_val = out.vals[0];
                min_idx = 0;
                for (1..K) |j| {
                    if (out.vals[j] < min_val or (out.vals[j] == min_val and out.ids[j] > out.ids[min_idx])) {
                        min_val = out.vals[j];
                        min_idx = j;
                    }
                }
            }
        } else if (v > min_val or (v == min_val and tok_id < out.ids[min_idx])) {
            out.ids[min_idx] = tok_id;
            out.vals[min_idx] = v;
            min_val = out.vals[0];
            min_idx = 0;
            for (1..K) |j| {
                if (out.vals[j] < min_val or (out.vals[j] == min_val and out.ids[j] > out.ids[min_idx])) {
                    min_val = out.vals[j];
                    min_idx = j;
                }
            }
        }
    }

    // Insertion-sort descending by (val, -id)
    for (1..count) |a| {
        const kv = out.vals[a];
        const ki = out.ids[a];
        var b = a;
        while (b > 0 and (kv > out.vals[b - 1] or (kv == out.vals[b - 1] and ki < out.ids[b - 1]))) : (b -= 1) {
            out.vals[b] = out.vals[b - 1];
            out.ids[b] = out.ids[b - 1];
        }
        out.vals[b] = kv;
        out.ids[b] = ki;
    }

    if (sum_exp > 0.0 and std.math.isFinite(sum_exp) and count > 0) {
        out.sum_exp = @floatCast(sum_exp);
        out.sum_exp_temp = 1.0;
        out.stored_k = @intCast(K);
        out.valid = true;
    }
    return out;
}

pub const has_muse_kv_precision = @hasDecl(muse, "MuseKvPrecision");
pub const has_muse_batch_slots = @hasDecl(muse.MuseMetalSession, "MAX_BATCH_SLOTS") and
    @hasDecl(muse.MuseMetalSession, "verifyBatchSlotsGreedy") and
    @hasDecl(muse.MuseMetalSession, "prefillSlotChunk");
pub const has_muse_prefill_batch_slots = has_muse_batch_slots and
    @hasDecl(muse.MuseMetalSession, "prefillBatchSlots");
pub const has_muse_prefill_batch_slots_greedy = has_muse_batch_slots and
    @hasDecl(muse.MuseMetalSession, "prefillBatchSlotsGreedy");
pub const has_muse_prefill_chunk_verify = @hasDecl(muse.MuseMetalSession, "prefillChunkVerifyGreedy") and
    @hasDecl(muse.MuseMetalSession, "prefillChunkVerifyTopKWithSumExp");
pub const has_muse_snap_slack = @hasDecl(muse.MusePrefixSnapshot, "maxRollbackSlack");
pub const has_df_fused_batch_ingest_draft = @hasDecl(qwen38.dflash2.DFlash2MetalSession, "ingestAndDraftBatchStep");
pub const has_df_advance_batch_slot = @hasDecl(qwen38.dflash2.DFlash2MetalSession, "advanceBatchSlotContextLen");

pub const MAX_BATCH_SLOTS: usize = if (has_muse_batch_slots) muse.MuseMetalSession.MAX_BATCH_SLOTS else 1;
pub const MAX_BATCH_VERIFY_ROWS: usize = if (@hasDecl(muse.MuseMetalSession, "MAX_BATCH_VERIFY_ROWS"))
    muse.MuseMetalSession.MAX_BATCH_VERIFY_ROWS
else
    64;

pub const MuseKvFormat = if (has_muse_kv_precision)
    muse.MuseKvPrecision
else
    enum(u8) {
        f32 = 0,
        i8 = 1,
        q4 = 2,

        pub fn name(self: @This()) []const u8 {
            return switch (self) {
                .f32 => "f32",
                .i8 => "i8",
                .q4 => "q4",
            };
        }
    };

pub const MuseServeConfig = struct {
    max_context_tokens: usize = DEFAULT_MUSE_MAX_CONTEXT,
    prefill_chunk: usize = DEFAULT_MUSE_PREFILL_CHUNK,
    kv_precision: KvPrecision = .i8,
    kv_format: ?MuseKvFormat = null,
    /// Optional explicit GPU memory budget for prefix-cache snapshots (`null` auto-caps at
    /// `clamp(15% of recommendedMaxWorkingSetSize, 256 MiB, 8 GiB)` so 128K-1M prompts never OOM).
    max_prefix_cache_gpu_bytes: ?u64 = null,
    draft_mode: DraftMode = .cascade,
    draft_k: usize = 15,
    guest_max_seq: usize = 4096,
    dflash2_dir: ?[]const u8 = null,
    verify_checksum: bool = false,
    async_warmup: bool = true,

    pub fn resolvedKvFormat(self: MuseServeConfig) MuseKvFormat {
        if (self.kv_format) |kf| return kf;
        return switch (self.kv_precision) {
            .f32 => .f32,
            .i8 => .i8,
        };
    }
};

/// Calibrated Apple M5 Max pure-8-bit HINT8-PC Muse Glimmer 1.5 (26.5 GB dense decode weights)
/// verify step latencies (ms) indexed by `M - 1` (`M = 1 + k` for `k in 0..15`).
/// Measured hardware curve: `M = 1` runs pre-rotated HINT8 GEMV (~51.15 ms), `M = 2..16`
/// shares ONE `BM = 16` W8A8 NAX tile (+5.1 ms GEMV->NAX step jump, then flat ~+0.025 ms/row).
pub const MUSE_VERIFY_STEP_TIME_MS = [16]f64{
    51.15, 56.25, 56.28, 56.30, 56.32, 56.35, 56.38, 56.40,
    56.43, 56.46, 56.49, 56.51, 56.54, 56.57, 56.59, 56.62,
};
pub const MUSE_DRAFT_STEP_OVERHEAD_SMALL_MS: f64 = 7.6;
pub const MUSE_DRAFT_STEP_OVERHEAD_LARGE_MS: f64 = 7.6;
pub const MUSE_VERIFY_CTX_COST_MS_PER_1K: f64 = 0.06;

fn selectOptimalMuseVerifyKWithTimings(
    slot_probs: []const f32,
    ctx_len: usize,
    m1_ms: f64,
    mn_ms: f64,
    draft_ms: f64,
) usize {
    const max_k: usize = @min(slot_probs.len, MUSE_VERIFY_STEP_TIME_MS.len - 1);
    const ctx_extra_ms: f64 = @min(6.0, (@as(f64, @floatFromInt(ctx_len)) / 1024.0) * MUSE_VERIFY_CTX_COST_MS_PER_1K);
    const base_overhead = draft_ms + ctx_extra_ms;
    const eff_m1 = @max(1.0, m1_ms);
    const eff_mn = @max(eff_m1, mn_ms);
    var best_k: usize = 0;
    var best_rate: f64 = 1.0 / (base_overhead + eff_m1);

    var cum_accept: f64 = 0.0;
    var prefix_prob: f64 = 1.0;
    for (0..max_k) |i| {
        const raw_p = slot_probs[i];
        const p: f64 = if (std.math.isFinite(raw_p)) std.math.clamp(@as(f64, raw_p), 0.0, 1.0) else 0.0;
        prefix_prob *= p;
        cum_accept += prefix_prob;
        const k = i + 1;
        // Flat BM=16 NAX tile with tiny per-row slope across k = 1..15.
        const row_slope: f64 = @as(f64, @floatFromInt(k - 1)) * 0.025;
        const verify_ms = eff_mn - 0.35 + row_slope;
        const rate = (1.0 + cum_accept) / (base_overhead + @max(eff_m1, verify_ms));
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

/// Ex-ante confidence- and latency-aware optimal verify width `K* in 0..min(slot_probs.len, 15)`
/// for Muse Glimmer 1.5 DFlash-2, maximizing `(1 + E[A(k)]) / (draft_ms + ctx_ms + T_verify(1 + k))`.
pub fn selectOptimalMuseVerifyKForContext(slot_probs: []const f32, ctx_len: usize, eff_dl: usize) usize {
    const draft_ms: f64 = if (eff_dl <= 4) MUSE_DRAFT_STEP_OVERHEAD_SMALL_MS else MUSE_DRAFT_STEP_OVERHEAD_LARGE_MS;
    return selectOptimalMuseVerifyKWithTimings(
        slot_probs,
        ctx_len,
        MUSE_VERIFY_STEP_TIME_MS[0],
        MUSE_VERIFY_STEP_TIME_MS[15],
        draft_ms,
    );
}

/// Muse-calibrated adaptive verify-K, draft-row limit (`eff_dl` in `4..15`), novel-streak skip,
/// and SuffixDecoding cascade router for Muse Glimmer 1.5.
/// - Predictable / code / normal text keeps `eff_dl = 15` to capture full 8..15-token chains.
/// - Sustained novel streaks (`ema_df_accepted < 1.5`) trim `eff_dl` down to `4` (hitting DFlash-2's
///   fast `dl <= 4` pre-rotated HINT8 GEMV + 3.75x smaller Top-K/selector) and skip 2 steps via
///   async tap stash on consecutive zero-accept streaks so novel throughput stays high.
/// - Runtime EMA timing calibration (`ema_m1_verify_ms`, `ema_mn_verify_ms`, `ema_draft_ms`)
///   tracks live hardware speedups automatically.
pub const MuseDFlash2VerifyKController = struct {
    pub const EARLY_EXIT_PROBE_INTERVAL: usize = 4;
    pub const NOVEL_DRAFT_LIMIT_FLOOR: usize = 4;
    pub const NORMAL_DRAFT_LIMIT_FLOOR: usize = 15;
    pub const NOVEL_SKIP_STREAK_THRESHOLD: usize = 2;
    pub const NOVEL_SKIP_STEPS: usize = 2;

    cur_k: usize = 15,
    ema_df_accepted: f32 = 5.0,
    ema_df_step_acc: f32 = 0.72,
    ema_m1_verify_ms: f64 = MUSE_VERIFY_STEP_TIME_MS[0],
    ema_mn_verify_ms: f64 = MUSE_VERIFY_STEP_TIME_MS[15],
    ema_draft_ms: f64 = MUSE_DRAFT_STEP_OVERHEAD_LARGE_MS,
    consecutive_zeros: usize = 0,
    early_exit_streak: usize = 0,
    novel_miss_streak: usize = 0,
    skip_draft_remaining: usize = 0,

    pub fn observeVerifyStepMs(self: *MuseDFlash2VerifyKController, m: usize, elapsed_ms: f64) void {
        if (!std.math.isFinite(elapsed_ms) or elapsed_ms <= 0.5 or elapsed_ms > 500.0) return;
        if (m <= 1) {
            self.ema_m1_verify_ms = 0.85 * self.ema_m1_verify_ms + 0.15 * elapsed_ms;
        } else {
            self.ema_mn_verify_ms = 0.85 * self.ema_mn_verify_ms + 0.15 * elapsed_ms;
        }
    }

    pub fn observeDraftStepMs(self: *MuseDFlash2VerifyKController, elapsed_ms: f64) void {
        if (!std.math.isFinite(elapsed_ms) or elapsed_ms <= 0.1 or elapsed_ms > 100.0) return;
        self.ema_draft_ms = 0.85 * self.ema_draft_ms + 0.15 * elapsed_ms;
    }

    pub fn draftLimit(self: MuseDFlash2VerifyKController, max_k: usize) usize {
        if (max_k == 0) return 0;
        if (self.ema_df_accepted >= 0.75 or self.consecutive_zeros < 3) {
            const floor: usize = @min(max_k, NORMAL_DRAFT_LIMIT_FLOOR);
            return @min(max_k, @max(floor, self.cur_k));
        }
        const floor: usize = @min(max_k, NOVEL_DRAFT_LIMIT_FLOOR);
        return @min(max_k, @max(floor, self.cur_k));
    }

    pub fn adaptiveCascadeMinSuffix(self: MuseDFlash2VerifyKController, base_min: usize) usize {
        if (self.ema_df_accepted < 4.0) return @max(base_min, @as(usize, 3));
        if (self.ema_df_accepted < 7.5) return @max(base_min, @as(usize, 4));
        return @max(base_min, @as(usize, 6));
    }

    pub fn shouldSkipDraft(self: *MuseDFlash2VerifyKController) bool {
        if (self.skip_draft_remaining > 0 and self.early_exit_streak < EARLY_EXIT_PROBE_INTERVAL) {
            self.skip_draft_remaining -= 1;
            self.early_exit_streak += 1;
            return true;
        }
        self.skip_draft_remaining = 0;
        return false;
    }

    pub fn resolveVerifyKForContext(
        self: *MuseDFlash2VerifyKController,
        slot_probs: []const f32,
        max_k: usize,
        ctx_len: usize,
        eff_dl: usize,
    ) usize {
        _ = eff_dl;
        const avail = @min(slot_probs.len, max_k);
        if (avail == 0) return 0;
        const k_star = @min(avail, selectOptimalMuseVerifyKWithTimings(
            slot_probs[0..avail],
            ctx_len,
            self.ema_m1_verify_ms,
            self.ema_mn_verify_ms,
            self.ema_draft_ms,
        ));
        if (k_star > 0) {
            self.early_exit_streak = 0;
            // M=2..16 shares one flat BM=16 NAX tile (+0.02-0.03 ms/row), so never truncate
            // a positive-EV draft from avail down to 8 — capture full chains for free!
            return avail;
        }
        if (self.early_exit_streak >= EARLY_EXIT_PROBE_INTERVAL) {
            self.early_exit_streak = 0;
            return 1;
        }
        self.early_exit_streak += 1;
        return 0;
    }

    /// Nucleus-concentration-calibrated stochastic verify-K selector for Muse DFlash-2.
    /// In stochastic rejection sampling (`min(1, p_t(x)/p_d(x))`), raw top-1 sharpness drops at
    /// `T = 1.0, top_p = 0.95` even when draft and target share a compact high-overlap nucleus;
    /// calibrate per-slot expected acceptance from active nucleus size `n_eff` and empirical step
    /// acceptance `ema_df_step_acc` so creative decode never falsely early-exits to `M = 1`.
    pub fn resolveStochasticVerifyKForContext(
        self: *MuseDFlash2VerifyKController,
        df_res: *const qwen38.dflash2.DFlash2DraftResult,
        max_k: usize,
        ctx_len: usize,
        eff_dl: usize,
    ) usize {
        const avail = @min(df_res.len, @min(max_k, MUSE_VERIFY_STEP_TIME_MS.len - 1));
        if (avail == 0) return 0;
        if (df_res.top_k == 0) {
            return self.resolveVerifyKForContext(df_res.slot_probs[0..avail], avail, ctx_len, eff_dl);
        }
        var eff_probs: [MUSE_VERIFY_STEP_TIME_MS.len - 1]f32 = undefined;
        const emp = std.math.clamp(self.ema_df_step_acc, 0.25, 0.92);
        var chain_decay: f32 = 1.0;
        for (0..avail) |i| {
            const raw_p = df_res.slot_probs[i];
            const raw = if (std.math.isFinite(raw_p)) std.math.clamp(raw_p, 0.0, 1.0) else 0.0;
            var n_eff: usize = 0;
            for (0..df_res.top_k) |k| {
                if (df_res.topk_probs[i][k] > 1e-6) n_eff += 1;
            }
            const conc_acc: f32 = if (n_eff <= 2)
                @max(raw, 0.85)
            else if (n_eff <= 6)
                @max(raw, 0.75)
            else if (n_eff <= 12)
                @max(raw, 0.65)
            else if (n_eff <= 20)
                @max(raw, 0.50)
            else
                @max(raw, 0.30);
            eff_probs[i] = std.math.clamp((0.60 * conc_acc + 0.40 * emp) * chain_decay, 0.0, 0.98);
            chain_decay *= if (n_eff <= 6) @as(f32, 0.95) else if (n_eff <= 16) @as(f32, 0.88) else @as(f32, 0.78);
        }
        const k_star = @min(avail, selectOptimalMuseVerifyKWithTimings(
            eff_probs[0..avail],
            ctx_len,
            self.ema_m1_verify_ms,
            self.ema_mn_verify_ms,
            self.ema_draft_ms,
        ));
        if (k_star > 0) {
            self.early_exit_streak = 0;
            return avail;
        }
        if (self.early_exit_streak >= EARLY_EXIT_PROBE_INTERVAL) {
            self.early_exit_streak = 0;
            return 1;
        }
        self.early_exit_streak += 1;
        return 0;
    }

    pub fn recordEarlyExit(self: *MuseDFlash2VerifyKController, max_k: usize) void {
        if (max_k == 0) return;
        self.ema_df_accepted = 0.70 * self.ema_df_accepted;
        self.ema_df_step_acc = 0.85 * self.ema_df_step_acc;
        self.consecutive_zeros += 1;
        self.novel_miss_streak += 1;
        if (self.novel_miss_streak >= NOVEL_SKIP_STREAK_THRESHOLD and self.ema_df_accepted < 0.70) {
            self.skip_draft_remaining = NOVEL_SKIP_STEPS;
            self.novel_miss_streak = NOVEL_SKIP_STREAK_THRESHOLD - 1;
        }
        const floor: usize = @min(max_k, NOVEL_DRAFT_LIMIT_FLOOR);
        const clamped_k = @min(max_k, @max(floor, self.cur_k));
        self.cur_k = @min(max_k, @max(floor, clamped_k -| 3));
    }

    pub fn recordVerifiedStep(
        self: *MuseDFlash2VerifyKController,
        eff_dl: usize,
        draft_len: usize,
        accepted: usize,
        max_k: usize,
    ) void {
        if (max_k == 0) return;
        if (draft_len == 0) {
            self.recordEarlyExit(max_k);
            return;
        }
        self.ema_df_accepted = 0.70 * self.ema_df_accepted + 0.30 * @as(f32, @floatFromInt(accepted));
        const step_acc = @as(f32, @floatFromInt(accepted)) / @as(f32, @floatFromInt(@min(draft_len, accepted + 1)));
        self.ema_df_step_acc = 0.75 * self.ema_df_step_acc + 0.25 * step_acc;
        if ((accepted >= eff_dl and eff_dl > 0) or (accepted >= draft_len and accepted >= 2) or accepted >= 3) {
            self.consecutive_zeros = 0;
            self.novel_miss_streak = 0;
            self.skip_draft_remaining = 0;
            self.cur_k = @min(max_k, @max(self.cur_k + 6, accepted + 6));
        } else if (accepted == 0) {
            self.consecutive_zeros += 1;
            self.novel_miss_streak += 1;
            if (self.novel_miss_streak >= NOVEL_SKIP_STREAK_THRESHOLD and self.ema_df_accepted < 0.65) {
                self.skip_draft_remaining = NOVEL_SKIP_STEPS;
                self.novel_miss_streak = NOVEL_SKIP_STREAK_THRESHOLD - 1;
            }
            const floor: usize = @min(max_k, NOVEL_DRAFT_LIMIT_FLOOR);
            const clamped_k = @min(max_k, @max(floor, self.cur_k));
            self.cur_k = @min(max_k, @max(floor, clamped_k -| 3));
        } else {
            self.consecutive_zeros = 0;
            self.novel_miss_streak = 0;
            self.skip_draft_remaining = 0;
            const headroom = @max(@min(max_k, NOVEL_DRAFT_LIMIT_FLOOR), accepted + 4);
            const blended = (self.cur_k + accepted + 4) / 2;
            self.cur_k = @min(max_k, @max(headroom, blended));
        }
    }
};

/// Collects Muse's high-ID special/channel/stop tokens (e.g. `200_000..202_047` covering
/// `<|bos|>`, `<|eos|>`, `<|start|>`, `<|end|>`, `<|message|>`, `<|eom|>`, `<|eot|>`, and DFlash-2 mask)
/// so `AdaptiveDraftVocabController` anchors its special-token tail at `199_936..202_048` (`2,112` rows),
/// cutting compact-tier DFlash-2 `lm_head` traffic 3.0x (`202,048 -> 67,648` rows) losslessly!
pub fn buildMuseSpecialTokens(
    mc: *const muse.MuseConfig,
    req_eos: ?u32,
    df_mask: ?u32,
    out_buf: *[8]u32,
) []const u32 {
    var n: usize = 0;
    const candidates = [_]?u32{
        mc.bos_token_id,
        mc.eos_token_id,
        mc.pad_token_id,
        req_eos,
        df_mask,
    };
    for (candidates) |c_opt| {
        if (c_opt) |tok| {
            if (tok < mc.vocab_size and n < out_buf.len) {
                out_buf[n] = tok;
                n += 1;
            }
        }
    }
    for (mc.stop_token_ids[0..mc.stop_token_count]) |st| {
        if (st < mc.vocab_size and n < out_buf.len) {
            out_buf[n] = st;
            n += 1;
        }
    }
    return out_buf[0..n];
}

fn dflash2BlockSizeOverride(cfg: qwen38.dflash2.DFlash2Config) ?usize {
    if (cfg.hidden_size >= 1024 and
        cfg.sliding_window >= qwen38.dflash2.MAX_DFLASH2_BLOCK and
        cfg.block_size < qwen38.dflash2.MAX_DFLASH2_BLOCK)
    {
        return qwen38.dflash2.MAX_DFLASH2_BLOCK;
    }
    return null;
}

fn commonPrefixLen(a: []const u32, b: []const u32) usize {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i < n and a[i] == b[i]) : (i += 1) {}
    return i;
}

fn mergeVocabWindow(
    a: qwen38.dflash2.DFlash2DraftVocabWindow,
    b: qwen38.dflash2.DFlash2DraftVocabWindow,
) qwen38.dflash2.DFlash2DraftVocabWindow {
    if (a.prefix_len == 0 or b.prefix_len == 0) return .full;
    return .{
        .prefix_len = @max(a.prefix_len, b.prefix_len),
        .tail_start = @min(a.tail_start, b.tail_start),
    };
}

fn argmaxSliceF32(row: []const f32) u32 {
    const n = row.len;
    if (n == 0) return 0;
    const Vec = @Vector(8, f32);
    var best_idx: usize = 0;
    var best_val: f32 = -std.math.inf(f32);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const v: Vec = row[i..][0..8].*;
        if (@reduce(.Max, v) > best_val) {
            inline for (0..8) |lane| {
                const lv = v[lane];
                if (lv > best_val) {
                    best_val = lv;
                    best_idx = i + lane;
                }
            }
        }
    }
    while (i < n) : (i += 1) {
        if (row[i] > best_val) {
            best_val = row[i];
            best_idx = i;
        }
    }
    return @intCast(best_idx);
}

fn hasActivePenaltyEntries(
    penalty_state: *const generation.TokenPenaltyState,
    cfg: generation.SamplingConfig,
) bool {
    return penalty_state.hasApplicableEntries(cfg);
}

fn verifyGreedyWithPenalties(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: generation.SamplingConfig,
    penalty_state: *generation.TokenPenaltyState,
    pen_row: []f32,
) speculative.SpeculativeError!speculative.VerifyOutcome {
    const k = draft_tokens.len;
    if (vocab_size == 0) return error.EmptyLogits;
    if (target_logits.len != (k + 1) * vocab_size or pen_row.len != vocab_size) {
        return error.LogitsShapeMismatch;
    }

    for (0..k) |i| {
        const row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
        const eff_row: []const f32 = if (hasActivePenaltyEntries(penalty_state, sampling_cfg)) blk: {
            @memcpy(pen_row, row);
            penalty_state.applyInPlace(sampling_cfg, pen_row);
            break :blk pen_row;
        } else row;
        const target_tok = try generation.sampleGreedy(eff_row);
        if (draft_tokens[i] != target_tok) {
            return .{
                .accepted_count = i,
                .next_token = target_tok,
                .all_accepted = false,
            };
        }
        try penalty_state.recordGeneratedToken(allocator, draft_tokens[i]);
    }

    const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
    const eff_bonus: []const f32 = if (hasActivePenaltyEntries(penalty_state, sampling_cfg)) blk: {
        @memcpy(pen_row, bonus_row);
        penalty_state.applyInPlace(sampling_cfg, pen_row);
        break :blk pen_row;
    } else bonus_row;
    const bonus_tok = try generation.sampleGreedy(eff_bonus);
    return .{
        .accepted_count = k,
        .next_token = bonus_tok,
        .all_accepted = true,
    };
}

fn verifySparseStochasticWithPenalties(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    sparse_dists: ?[]const speculative.SparseDraftDist,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: generation.SamplingConfig,
    penalty_state: *generation.TokenPenaltyState,
    pen_row: []f32,
    rng: *generation.SplitMix64,
) speculative.SpeculativeError!speculative.VerifyOutcome {
    const k = draft_tokens.len;
    if (vocab_size == 0) return error.EmptyLogits;
    if (target_logits.len != (k + 1) * vocab_size or pen_row.len != vocab_size) {
        return error.LogitsShapeMismatch;
    }
    if (sparse_dists) |sd| {
        if (sd.len != k) return error.LogitsShapeMismatch;
    }
    try sampling_cfg.validate();

    const needs_filter = sampling_cfg.top_k != null or sampling_cfg.top_p < 1.0 or sampling_cfg.min_p > 0.0;

    if (needs_filter) {
        var active: std.ArrayList(speculative.SparseProb) = .empty;
        defer active.deinit(allocator);
        try active.ensureTotalCapacity(allocator, 256);

        for (0..k) |i| {
            const x = draft_tokens[i];
            if (x >= vocab_size) return error.TokenOutOfRange;
            if (sparse_dists) |sd| {
                if (sd[i].ids.len != sd[i].probs.len) return error.LogitsShapeMismatch;
            }

            const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
            const eff_row: []const f32 = if (hasActivePenaltyEntries(penalty_state, sampling_cfg)) blk: {
                @memcpy(pen_row, t_row);
                penalty_state.applyInPlace(sampling_cfg, pen_row);
                break :blk pen_row;
            } else t_row;

            try speculative.extractFilteredSupport(allocator, eff_row, sampling_cfg, &active);

            const pd = speculative.draftProbAt(sparse_dists, i, x, x);
            const pt = speculative.lookupSparseProb(active.items, x);
            const accept_p: f64 = if (pd <= 0.0)
                (if (pt > 0.0) 1.0 else 0.0)
            else
                @min(1.0, pt / pd);

            if (rng.nextUnitF64() < accept_p) {
                try penalty_state.recordGeneratedToken(allocator, x);
                continue;
            }

            const next_tok = speculative.sampleSparseResidual(active.items, sparse_dists, i, x, rng.nextUnitF64());
            return .{
                .accepted_count = i,
                .next_token = next_tok,
                .all_accepted = false,
            };
        }

        const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
        const eff_bonus: []const f32 = if (hasActivePenaltyEntries(penalty_state, sampling_cfg)) blk: {
            @memcpy(pen_row, bonus_row);
            penalty_state.applyInPlace(sampling_cfg, pen_row);
            break :blk pen_row;
        } else bonus_row;
        try speculative.extractFilteredSupport(allocator, eff_bonus, sampling_cfg, &active);
        const bonus_tok = speculative.sampleFromSparse(active.items, rng.nextUnitF64());
        return .{
            .accepted_count = k,
            .next_token = bonus_tok,
            .all_accepted = true,
        };
    }

    const inv_temp: f64 = 1.0 / @as(f64, @floatCast(sampling_cfg.temperature));
    for (0..k) |i| {
        const x = draft_tokens[i];
        if (x >= vocab_size) return error.TokenOutOfRange;
        if (sparse_dists) |sd| {
            if (sd[i].ids.len != sd[i].probs.len) return error.LogitsShapeMismatch;
        }

        const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
        const eff_row: []const f32 = if (hasActivePenaltyEntries(penalty_state, sampling_cfg)) blk: {
            @memcpy(pen_row, t_row);
            penalty_state.applyInPlace(sampling_cfg, pen_row);
            break :blk pen_row;
        } else t_row;

        var max_logit: f32 = -std.math.inf(f32);
        for (eff_row) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteLogits;
            if (v > max_logit) max_logit = v;
        }
        const max_f64: f64 = @floatCast(max_logit);
        var sum_exp: f64 = 0.0;
        for (eff_row) |v| {
            sum_exp += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
        }
        if (sum_exp <= 0.0 or !std.math.isFinite(sum_exp)) return error.NonFiniteLogits;

        const pt = @exp((@as(f64, @floatCast(eff_row[x])) - max_f64) * inv_temp) / sum_exp;
        const pd = speculative.draftProbAt(sparse_dists, i, x, x);
        const accept_p: f64 = if (pd <= 0.0)
            (if (pt > 0.0) 1.0 else 0.0)
        else
            @min(1.0, pt / pd);

        if (rng.nextUnitF64() < accept_p) {
            try penalty_state.recordGeneratedToken(allocator, x);
            continue;
        }

        const next_tok = try speculative.sampleDenseResidual(
            allocator,
            eff_row,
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
    const eff_bonus: []const f32 = if (hasActivePenaltyEntries(penalty_state, sampling_cfg)) blk: {
        @memcpy(pen_row, bonus_row);
        penalty_state.applyInPlace(sampling_cfg, pen_row);
        break :blk pen_row;
    } else bonus_row;
    const bonus_tok = try speculative.sampleDenseSoftmax(eff_bonus, inv_temp, rng.nextUnitF64());
    return .{
        .accepted_count = k,
        .next_token = bonus_tok,
        .all_accepted = true,
    };
}

/// Incrementally maintained GPU penalty table (`PenEntry` array + O(1) token->index map)
/// for zero-CPU-scan GPU Top-K / GPU argmax verification with exact HF/OpenAI penalties.
const IncrementalVerifyPenaltyCache = struct {
    entries: std.ArrayList(muse.metal_kernels.PenEntry) = .empty,
    tok_to_idx: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    do_rep: bool = false,
    do_pres: bool = false,
    do_freq: bool = false,

    const MaskSave = struct {
        indices: [MAX_SUFFIX_VERIFY_TOKENS]u32 = undefined,
        saved_toks: [MAX_SUFFIX_VERIFY_TOKENS]u32 = undefined,
        len: usize = 0,
    };

    fn init(
        allocator: std.mem.Allocator,
        penalty_state: *const generation.TokenPenaltyState,
        cfg: generation.SamplingConfig,
    ) !IncrementalVerifyPenaltyCache {
        var self = IncrementalVerifyPenaltyCache{
            .do_rep = cfg.repetition_penalty != 1.0,
            .do_pres = cfg.presence_penalty != 0.0,
            .do_freq = cfg.frequency_penalty != 0.0,
        };
        errdefer self.deinit(allocator);
        if (!self.do_rep and !self.do_pres and !self.do_freq) return self;

        const est_cap = (if (self.do_rep) penalty_state.prompt_seen.count() else 0) + penalty_state.generated_counts.count();
        try self.entries.ensureTotalCapacity(allocator, est_cap + 64);
        try self.tok_to_idx.ensureTotalCapacity(allocator, @intCast(@min(est_cap + 64, std.math.maxInt(u32))));

        if (self.do_rep) {
            var pit = penalty_state.prompt_seen.keyIterator();
            while (pit.next()) |tok_ptr| {
                const tok = tok_ptr.*;
                const idx: u32 = @intCast(self.entries.items.len);
                try self.entries.append(allocator, .{ .token_id = tok, .count_and_prompt = 0x8000_0000 });
                try self.tok_to_idx.put(allocator, tok, idx);
            }
        }
        var git = penalty_state.generated_counts.iterator();
        while (git.next()) |entry| {
            const tok = entry.key_ptr.*;
            const cnt = entry.value_ptr.*;
            if (cnt == 0) continue;
            if (self.tok_to_idx.get(tok)) |idx| {
                self.entries.items[idx].count_and_prompt |= @min(cnt, 0x7fff_ffff);
            } else {
                const idx: u32 = @intCast(self.entries.items.len);
                try self.entries.append(allocator, .{ .token_id = tok, .count_and_prompt = @min(cnt, 0x7fff_ffff) });
                try self.tok_to_idx.put(allocator, tok, idx);
            }
        }
        return self;
    }

    fn deinit(self: *IncrementalVerifyPenaltyCache, allocator: std.mem.Allocator) void {
        self.tok_to_idx.deinit(allocator);
        self.entries.deinit(allocator);
    }

    fn recordGenerated(self: *IncrementalVerifyPenaltyCache, allocator: std.mem.Allocator, tok: u32) !void {
        if (!self.do_rep and !self.do_pres and !self.do_freq) return;
        if (self.tok_to_idx.get(tok)) |idx| {
            const cur = self.entries.items[idx].count_and_prompt;
            const flag = cur & 0x8000_0000;
            const cnt = @min((cur & 0x7fff_ffff) +| 1, 0x7fff_ffff);
            self.entries.items[idx].count_and_prompt = flag | cnt;
        } else {
            const idx: u32 = @intCast(self.entries.items.len);
            try self.entries.append(allocator, .{ .token_id = tok, .count_and_prompt = 1 });
            try self.tok_to_idx.put(allocator, tok, idx);
        }
    }

    fn prepareDraftEntries(
        self: *IncrementalVerifyPenaltyCache,
        draft_tokens: []const u32,
        m: usize,
        draft_out: []muse.metal_kernels.DraftPenEntry,
        draft_len_out: *usize,
        mask_out: *MaskSave,
    ) bool {
        draft_len_out.* = 0;
        mask_out.len = 0;
        if (!self.do_rep and !self.do_pres and !self.do_freq) return true;

        var uniq_draft: [MAX_SUFFIX_VERIFY_TOKENS]u32 = undefined;
        var n_ud: usize = 0;
        for (draft_tokens) |dt| {
            var exists = false;
            for (uniq_draft[0..n_ud]) |u| {
                if (u == dt) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                if (n_ud >= uniq_draft.len) return false;
                uniq_draft[n_ud] = dt;
                n_ud += 1;
            }
        }

        for (uniq_draft[0..n_ud]) |dtok| {
            var cnt: u32 = 0;
            var in_p: u32 = 0;
            if (self.tok_to_idx.get(dtok)) |idx| {
                const cp = self.entries.items[idx].count_and_prompt;
                cnt = cp & 0x7fff_ffff;
                in_p = cp & 0x8000_0000;
                mask_out.indices[mask_out.len] = idx;
                mask_out.saved_toks[mask_out.len] = dtok;
                mask_out.len += 1;
                self.entries.items[idx].token_id = std.math.maxInt(u32);
            }
            for (0..m) |row| {
                if (row > 0 and draft_tokens[row - 1] == dtok) {
                    cnt = @min(cnt +| 1, 0x7fff_ffff);
                }
                if (cnt > 0 or in_p != 0) {
                    if (draft_len_out.* >= draft_out.len) {
                        self.restoreMasked(mask_out);
                        return false;
                    }
                    draft_out[draft_len_out.*] = .{
                        .row = @intCast(row),
                        .token_id = dtok,
                        .count_and_prompt = in_p | cnt,
                    };
                    draft_len_out.* += 1;
                }
            }
        }
        return true;
    }

    fn restoreMasked(self: *IncrementalVerifyPenaltyCache, mask: *const MaskSave) void {
        for (0..mask.len) |i| {
            self.entries.items[mask.indices[i]].token_id = mask.saved_toks[i];
        }
    }
};

fn sparseProbGreaterThanDesc(_: void, a: speculative.SparseProb, b: speculative.SparseProb) bool {
    if (a.p != b.p) return a.p > b.p;
    return a.idx < b.idx;
}

/// Fast 1-pass SIMD `top_p` spill extractor operating directly on raw (unscaled, un-softcapped)
/// Muse logits when `.topk_stats` fused `output_multiplier` + `softcap` into GPU stage1.
/// Inverts `softcap * tanh(output_multiplier * r / softcap)` once to obtain `raw_cut`, skips
/// 99%+ of lanes via `@Vector(8, f32)`, and applies `applyMuseLogitPostF32` only to survivors!
pub fn tryExtractMuseTopPFromRawSumExp(
    allocator: std.mem.Allocator,
    raw_logits: []const f32,
    max_post_logit: f32,
    flag: u32,
    full_sum_exp_f32: f32,
    output_multiplier: f32,
    softcap: f32,
    cfg: generation.SamplingConfig,
    out_cands: *std.ArrayList(speculative.SparseProb),
) speculative.SpeculativeError!bool {
    if ((flag & 1) != 0) return error.NonFiniteLogits;
    if (cfg.top_k != null or cfg.min_p > 0.0 or cfg.top_p >= 1.0) return false;
    if (!std.math.isFinite(max_post_logit) or output_multiplier <= 0.0) return false;
    const full_sum_exp: f64 = @floatCast(full_sum_exp_f32);
    if (!std.math.isFinite(full_sum_exp) or full_sum_exp <= 0.0) return false;

    const max_f64: f64 = @floatCast(max_post_logit);
    const temp_f64: f64 = @floatCast(cfg.temperature);
    const inv_temp: f64 = 1.0 / temp_f64;
    const top_p_f64: f64 = @floatCast(cfg.top_p);
    const mult_f64: f64 = @floatCast(output_multiplier);
    const sc_f64: f64 = @floatCast(softcap);
    const band_widths = [_]f64{ 6.0, 10.0 };

    for (band_widths) |band_w| {
        out_cands.clearRetainingCapacity();
        const post_cut_f64 = max_f64 - band_w * temp_f64;
        const post_cut_f32: f32 = if (post_cut_f64 <= -@as(f64, std.math.floatMax(f32)))
            -std.math.floatMax(f32)
        else
            @as(f32, @floatCast(post_cut_f64)) - 1e-4;

        var raw_cut_f64: f64 = undefined;
        if (softcap > 0.0) {
            if (post_cut_f64 <= -sc_f64 * (1.0 - 1e-6)) {
                return false;
            }
            if (post_cut_f64 >= sc_f64 * (1.0 - 1e-6)) {
                continue;
            }
            const u = post_cut_f64 / sc_f64;
            const atanh_u = 0.5 * @log((1.0 + u) / (1.0 - u));
            raw_cut_f64 = (sc_f64 / mult_f64) * atanh_u;
        } else {
            raw_cut_f64 = post_cut_f64 / mult_f64;
        }
        const raw_cut_f32: f32 = if (raw_cut_f64 <= -@as(f64, std.math.floatMax(f32)))
            -std.math.floatMax(f32)
        else
            @as(f32, @floatCast(raw_cut_f64)) - 1e-3;

        const Vec = @Vector(8, f32);
        var i: usize = 0;
        const n = raw_logits.len;
        while (i + 8 <= n) : (i += 8) {
            const vec: Vec = raw_logits[i..][0..8].*;
            if (@reduce(.Max, vec) >= raw_cut_f32) {
                inline for (0..8) |lane| {
                    const rv = vec[lane];
                    if (rv >= raw_cut_f32) {
                        const pv = muse.session.applyMuseLogitPostF32(rv, output_multiplier, softcap);
                        if (pv >= post_cut_f32) {
                            const e = @exp((@as(f64, @floatCast(pv)) - max_f64) * inv_temp);
                            try out_cands.append(allocator, .{ .idx = @intCast(i + lane), .p = e });
                        }
                    }
                }
            }
        }
        while (i < n) : (i += 1) {
            const rv = raw_logits[i];
            if (rv >= raw_cut_f32) {
                const pv = muse.session.applyMuseLogitPostF32(rv, output_multiplier, softcap);
                if (pv >= post_cut_f32) {
                    const e = @exp((@as(f64, @floatCast(pv)) - max_f64) * inv_temp);
                    try out_cands.append(allocator, .{ .idx = @intCast(i), .p = e });
                }
            }
        }
        if (out_cands.items.len == 0) continue;

        var band_sum: f64 = 0.0;
        for (out_cands.items) |c| band_sum += c.p;
        const eff_total = @max(band_sum, full_sum_exp);
        const tp = top_p_f64 * eff_total;
        if (band_sum < tp * 1.001) continue;

        std.mem.sortUnstable(speculative.SparseProb, out_cands.items, {}, sparseProbGreaterThanDesc);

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
    return false;
}

pub fn extractMuseSupportFromTopKWithSumExp(
    allocator: std.mem.Allocator,
    ids: []const u32,
    vals: []const f32,
    flag: u32,
    sum_exp_f32: f32,
    row_logits: []const f32,
    raw_logits_unscaled: bool,
    output_multiplier: f32,
    softcap: f32,
    cfg: generation.SamplingConfig,
    out_cands: *std.ArrayList(speculative.SparseProb),
) speculative.SpeculativeError!void {
    if (try speculative.tryBuildSparseSupportFromTopKWithSumExp(allocator, ids, vals, flag, sum_exp_f32, cfg, out_cands)) {
        return;
    }
    if (raw_logits_unscaled) {
        if (try tryExtractMuseTopPFromRawSumExp(allocator, row_logits, vals[0], flag, sum_exp_f32, output_multiplier, softcap, cfg, out_cands)) {
            return;
        }
        const tmp = try allocator.alloc(f32, row_logits.len);
        defer allocator.free(tmp);
        for (row_logits, 0..) |rv, idx| {
            tmp[idx] = muse.session.applyMuseLogitPostF32(rv, output_multiplier, softcap);
        }
        try speculative.extractFilteredSupport(allocator, tmp, cfg, out_cands);
    } else {
        if (try speculative.tryExtractTopPFromKnownSumExp(allocator, row_logits, vals[0], flag, sum_exp_f32, cfg, out_cands)) {
            return;
        }
        try speculative.extractFilteredSupport(allocator, row_logits, cfg, out_cands);
    }
}

pub fn verifyMuseSparseStochasticFromTopKWithSumExpScratch(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    sparse_dists: ?[]const speculative.SparseDraftDist,
    topk_ids: []const u32,
    topk_vals: []const f32,
    topk_flags: []const u32,
    sum_exp: []const f32,
    top_k: usize,
    target_logits: []const f32,
    vocab_size: usize,
    raw_logits_unscaled: bool,
    output_multiplier: f32,
    softcap: f32,
    sampling_cfg: generation.SamplingConfig,
    rng: *generation.SplitMix64,
    scratch: *speculative.SparseVerifyScratch,
) speculative.SpeculativeError!speculative.VerifyOutcome {
    const k = draft_tokens.len;
    const m = k + 1;
    if (vocab_size == 0 or top_k == 0) return error.EmptyLogits;
    if (topk_ids.len != m * top_k or topk_vals.len != m * top_k or topk_flags.len != m or sum_exp.len != m or target_logits.len != m * vocab_size) {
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
        try extractMuseSupportFromTopKWithSumExp(
            allocator,
            topk_ids[i * top_k .. (i + 1) * top_k],
            topk_vals[i * top_k .. (i + 1) * top_k],
            topk_flags[i],
            sum_exp[i],
            target_logits[i * vocab_size .. (i + 1) * vocab_size],
            raw_logits_unscaled,
            output_multiplier,
            softcap,
            sampling_cfg,
            active,
        );
        const pd = speculative.draftProbAt(sparse_dists, i, x, x);
        const pt = speculative.lookupSparseProb(active.items, x);
        const accept_p: f64 = if (pd <= 0.0)
            (if (pt > 0.0) 1.0 else 0.0)
        else
            @min(1.0, pt / pd);
        if (rng.nextUnitF64() < accept_p) continue;
        const next_tok = speculative.sampleSparseResidual(active.items, sparse_dists, i, x, rng.nextUnitF64());
        return .{
            .accepted_count = i,
            .next_token = next_tok,
            .all_accepted = false,
        };
    }

    try extractMuseSupportFromTopKWithSumExp(
        allocator,
        topk_ids[k * top_k .. (k + 1) * top_k],
        topk_vals[k * top_k .. (k + 1) * top_k],
        topk_flags[k],
        sum_exp[k],
        target_logits[k * vocab_size .. (k + 1) * vocab_size],
        raw_logits_unscaled,
        output_multiplier,
        softcap,
        sampling_cfg,
        active,
    );
    const bonus_tok = speculative.sampleFromSparse(active.items, rng.nextUnitF64());
    return .{
        .accepted_count = k,
        .next_token = bonus_tok,
        .all_accepted = true,
    };
}

pub fn verifyMuseSparseStochasticFromTopKWithSumExp(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    sparse_dists: ?[]const speculative.SparseDraftDist,
    topk_ids: []const u32,
    topk_vals: []const f32,
    topk_flags: []const u32,
    sum_exp: []const f32,
    top_k: usize,
    target_logits: []const f32,
    vocab_size: usize,
    raw_logits_unscaled: bool,
    output_multiplier: f32,
    softcap: f32,
    sampling_cfg: generation.SamplingConfig,
    rng: *generation.SplitMix64,
) speculative.SpeculativeError!speculative.VerifyOutcome {
    var scratch = speculative.SparseVerifyScratch{};
    defer scratch.deinit(allocator);
    return verifyMuseSparseStochasticFromTopKWithSumExpScratch(
        allocator,
        draft_tokens,
        sparse_dists,
        topk_ids,
        topk_vals,
        topk_flags,
        sum_exp,
        top_k,
        target_logits,
        vocab_size,
        raw_logits_unscaled,
        output_multiplier,
        softcap,
        sampling_cfg,
        rng,
        &scratch,
    );
}

/// Self-calibrating per-template channel-header learner for 100% lossless Speculative
/// Channel-Header Prefill (e.g. Muse's 3-4 token `to=self<|message|>` / `to=user<|message|>`).
/// Keyed by the prompt's trailing 3 tokens so distinct templates/modes never collide.
pub const LearnedChannelHeaderCache = struct {
    const SLOTS: usize = 4;
    const TAIL_KEY_LEN: usize = 3;

    const Entry = struct {
        valid: bool = false,
        confirmed: bool = false,
        tail_key: [TAIL_KEY_LEN]u32 = @splat(0),
        tokens: [MAX_SPEC_PREFILL_HEADER]u32 = @splat(0),
        len: usize = 0,
        miss_streak: u8 = 0,
        cooldown: u8 = 0,
        last_used: u64 = 0,
    };

    entries: [SLOTS]Entry = @splat(.{}),
    clock: u64 = 0,

    fn makeTailKey(prompt: []const u32) ?[TAIL_KEY_LEN]u32 {
        if (prompt.len < TAIL_KEY_LEN) return null;
        return prompt[prompt.len - TAIL_KEY_LEN ..][0..TAIL_KEY_LEN].*;
    }

    fn findSlot(self: *const LearnedChannelHeaderCache, key: [TAIL_KEY_LEN]u32) ?usize {
        for (&self.entries, 0..) |*e, i| {
            if (e.valid and std.mem.eql(u32, &e.tail_key, &key)) return i;
        }
        return null;
    }

    fn detectSpecialHeaderLen(first_toks: []const u32, vocab_size: usize) ?usize {
        if (vocab_size < 65_536) return null;
        const special_floor: u32 = @intCast(vocab_size - 4096);
        const cap = @min(first_toks.len, MAX_SPEC_PREFILL_HEADER);
        // Channel headers contain a short ASCII prefix ("to=self" / "to=user") terminated by a
        // special channel token (`<|message|>` >= vocab_size - 4096).
        for (1..cap) |i| {
            if (first_toks[i] >= special_floor) return i + 1;
        }
        return null;
    }

    pub fn lookup(self: *LearnedChannelHeaderCache, prompt: []const u32) ?[]const u32 {
        const key = makeTailKey(prompt) orelse return null;
        const idx = self.findSlot(key) orelse return null;
        const e = &self.entries[idx];
        if (!e.confirmed or e.len == 0) return null;
        if (e.cooldown > 0) {
            e.cooldown -= 1;
            return null;
        }
        self.clock += 1;
        e.last_used = self.clock;
        return e.tokens[0..e.len];
    }

    pub fn observeEmitted(
        self: *LearnedChannelHeaderCache,
        prompt: []const u32,
        first_toks: []const u32,
        vocab_size: usize,
    ) void {
        const key = makeTailKey(prompt) orelse return;
        if (first_toks.len < 2) return;
        const cap = @min(first_toks.len, MAX_SPEC_PREFILL_HEADER);

        if (self.findSlot(key)) |idx| {
            const e = &self.entries[idx];
            self.clock += 1;
            e.last_used = self.clock;
            if (detectSpecialHeaderLen(first_toks[0..cap], vocab_size)) |sh_len| {
                @memcpy(e.tokens[0..sh_len], first_toks[0..sh_len]);
                e.len = sh_len;
                e.confirmed = true;
                e.miss_streak = 0;
                e.cooldown = 0;
                return;
            }
            const common = commonPrefixLen(e.tokens[0..e.len], first_toks[0..cap]);
            if (common >= 2) {
                e.len = common;
                e.confirmed = true;
                e.miss_streak = 0;
                e.cooldown = 0;
            } else {
                @memcpy(e.tokens[0..cap], first_toks[0..cap]);
                e.len = cap;
                e.confirmed = false;
            }
            return;
        }

        var victim: usize = 0;
        var oldest: u64 = std.math.maxInt(u64);
        for (&self.entries, 0..) |*e, i| {
            if (!e.valid) {
                victim = i;
                break;
            }
            if (e.last_used < oldest) {
                oldest = e.last_used;
                victim = i;
            }
        }
        self.clock += 1;
        var ent = Entry{
            .valid = true,
            .tail_key = key,
            .last_used = self.clock,
        };
        if (detectSpecialHeaderLen(first_toks[0..cap], vocab_size)) |sh_len| {
            @memcpy(ent.tokens[0..sh_len], first_toks[0..sh_len]);
            ent.len = sh_len;
            ent.confirmed = true;
        } else {
            @memcpy(ent.tokens[0..cap], first_toks[0..cap]);
            ent.len = cap;
            ent.confirmed = false;
        }
        self.entries[victim] = ent;
    }

    pub fn recordSpecOutcome(
        self: *LearnedChannelHeaderCache,
        prompt: []const u32,
        proposed_h: usize,
        accepted_h: usize,
        actual_toks: []const u32,
        vocab_size: usize,
    ) void {
        const key = makeTailKey(prompt) orelse return;
        const idx = self.findSlot(key) orelse return;
        const e = &self.entries[idx];
        self.clock += 1;
        e.last_used = self.clock;
        if (accepted_h >= proposed_h) {
            e.miss_streak = 0;
            e.cooldown = 0;
            return;
        }
        if (detectSpecialHeaderLen(actual_toks, vocab_size)) |sh_len| {
            @memcpy(e.tokens[0..sh_len], actual_toks[0..sh_len]);
            e.len = sh_len;
            e.confirmed = true;
            e.miss_streak = 0;
            e.cooldown = 0;
            return;
        }
        if (accepted_h >= 2) {
            e.len = accepted_h;
            e.miss_streak = 0;
            e.cooldown = 0;
            return;
        }
        e.miss_streak +|= 1;
        if (e.miss_streak >= 2) {
            e.cooldown = 4;
            e.confirmed = false;
        }
    }
};

fn computeDefaultPrefixCacheBudget(device: *const Device, weights_gpu_bytes: u64, explicit_bytes: ?u64) u64 {
    return device.computePrefixCacheBudgetBytes(weights_gpu_bytes, 8 * 1024 * 1024 * 1024, explicit_bytes);
}

const PrefixSlot = struct {
    tokens: []u32 = &.{},
    first_logits: []f32 = &.{},
    first_argmax: u32 = 0,
    has_first_argmax: bool = false,
    first_top64: CachedTop64Row = .{},
    header_tokens: [MAX_PREFIX_HEADER_STEPS]u32 = @splat(0),
    header_argmax: [MAX_PREFIX_HEADER_STEPS]u32 = @splat(0),
    header_argmax_valid_len: usize = 0,
    header_top64: [MAX_PREFIX_HEADER_STEPS]CachedTop64Row = @splat(.{}),
    header_logits: []f32 = &.{},
    header_len: usize = 0,
    header_raw_unscaled: bool = false,
    top64_ready: bool = false,
    snap: ?muse.MusePrefixSnapshot = null,
    df_ckpt_slot: ?usize = null,
    last_used: u64 = 0,
    valid: bool = false,

    fn snapPos(self: *const PrefixSlot) usize {
        return if (self.snap) |*s| s.pos else (self.tokens.len + self.header_len);
    }

    fn gpuBytes(self: *const PrefixSlot) u64 {
        if (!self.valid) return 0;
        return if (self.snap) |*s| s.gpuBytes() else 0;
    }

    fn deinit(self: *PrefixSlot, allocator: std.mem.Allocator) void {
        if (self.snap) |*s| s.deinit();
        if (self.header_logits.len > 0) allocator.free(self.header_logits);
        if (self.first_logits.len > 0) allocator.free(self.first_logits);
        if (self.tokens.len > 0) allocator.free(self.tokens);
        self.* = .{};
    }
};

/// Handover state emitted when a single-stream Muse request yields mid-decode so it can
/// seamlessly continue in Batch Slot 0 alongside newly arrived concurrent requests.
pub const MuseBatchHandoverState = struct {
    slot_idx: usize,
    req: Q38pRunRequest,
    sampler: generation.Sampler,
    spec_rng: generation.SplitMix64,
    penalty_state: generation.TokenPenaltyState,
    df_vocab_ctrl: qwen38.dflash2.AdaptiveDraftVocabController,
    df_k_ctrl: MuseDFlash2VerifyKController = .{},
    cached_tokens: usize,
    emitted: usize,
    next_tok: u32,
    has_df_state: bool,

    pub fn deinit(self: *MuseBatchHandoverState, allocator: std.mem.Allocator) void {
        self.penalty_state.deinit(allocator);
    }
};

pub const MuseRunOrHandover = union(enum) {
    completed: Q38pRunOutcome,
    handed_over: MuseBatchHandoverState,
};

pub const MuseServeEngine = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    config: MuseServeConfig,
    max_prefix_cache_gpu_bytes: u64,

    muse_k: muse.MuseKernelLib,
    photon_k: ?metal.PhotonKernelLib = null,
    int8_k: metal.int8_kernels.Int8KernelLib,
    q38_k: ?qwen38.Qwen38KernelLib = null,
    weights: muse.MuseMetalWeights,
    session: muse.MuseMetalSession,

    // Background Metal 4 residency warmup (off Request-1 TTFT critical path)
    warmup_thread: ?std.Thread = null,
    warmup_stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    warmup_done: std.atomic.Value(bool) = std.atomic.Value(bool).init(true),

    // Optional DFlash-2 drafter (embedded in `.rfrt` or loaded from `--dflash2-dir`)
    external_df_weights: ?qwen38.dflash2.DFlash2MetalWeights = null,
    df_kernels: ?qwen38.dflash2.DFlash2KernelLib = null,
    df_session: ?qwen38.dflash2.DFlash2MetalSession = null,
    lm_head_view: qwen38.gdn_metal.MetalLinearWeight = undefined,

    // Suffix drafter for cascade speculative decoding
    suffix_drafter: suffix_draft.AdaptiveSuffixDrafter,

    // Lazy compact GuestScope session sharing `&self.weights` so short disjoint sidecar
    // requests (e.g. background title/summary calls) never clobber live KV or main prefix slots.
    guest_session: ?muse.MuseMetalSession = null,
    guest_df_session: ?qwen38.dflash2.DFlash2MetalSession = null,
    guest_suffix_drafter: ?suffix_draft.AdaptiveSuffixDrafter = null,
    guest_requests_served: u64 = 0,

    // Live session token history for zero-blit multi-turn / exact-prefix / sibling rollback reuse
    committed_tokens: std.ArrayList(u32) = .empty,
    committed_valid: bool = false,
    committed_df_synced: bool = false,
    /// Lowest absolute token position whose SWA KV entry is guaranteed intact in the live session ring.
    live_swa_valid_from: usize = 0,

    // LRU prefix cache (GPU-memory-bounded for 1M-context safety)
    prefix_slots: [MAX_PREFIX_SLOTS]PrefixSlot = @splat(.{}),
    prefix_clock: u64 = 0,
    prefix_hits: u64 = 0,
    prefix_misses: u64 = 0,
    prefix_evictions: u64 = 0,
    cached_prompt_tokens: u64 = 0,
    total_requests: u64 = 0,
    spec_proposed: u64 = 0,
    spec_accepted: u64 = 0,
    total_tokens_emitted: u64 = 0,

    // Reusable buffers & learned speculative channel-header cache
    logit_scratch: []f32 = &.{},
    batch_tok_flat: []u32 = &.{},
    sparse_verify_scratch: speculative.SparseVerifyScratch = .{},
    channel_header_cache: LearnedChannelHeaderCache = .{},

    pub fn create(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        rfrt_path: []const u8,
        cfg: MuseServeConfig,
    ) !*MuseServeEngine {
        const self = try allocator.create(MuseServeEngine);
        errdefer allocator.destroy(self);

        const want_df = (cfg.draft_mode == .dflash2 or cfg.draft_mode == .cascade);

        // Overlap Metal kernel library compilation with RFRT mmap + parallel weight loading!
        // Skip unused `PhotonKernelLib` & `Qwen38KernelLib` compilation when DFlash-2 is disabled.
        const PhotonRes = @typeInfo(@TypeOf(metal.PhotonKernelLib.init)).@"fn".return_type.?;
        const Int8Res = @typeInfo(@TypeOf(metal.int8_kernels.Int8KernelLib.init)).@"fn".return_type.?;
        const Q38Res = @typeInfo(@TypeOf(qwen38.Qwen38KernelLib.init)).@"fn".return_type.?;
        const DfKernRes = @typeInfo(@TypeOf(qwen38.dflash2.DFlash2KernelLib.init)).@"fn".return_type.?;
        const WeightsRes = @typeInfo(@TypeOf(muse.MuseMetalWeights.loadFromRfrt)).@"fn".return_type.?;

        var photon_res: ?PhotonRes = null;
        var int8_res: ?Int8Res = null;
        var q38_res: ?Q38Res = null;
        var dfk_res: ?DfKernRes = null;
        var weights_res: ?WeightsRes = null;

        var rf = try muse.MuseRfrtFile.open(allocator, dir, io, rfrt_path, cfg.verify_checksum);
        defer rf.close();

        const load_embedded_df = want_df and cfg.dflash2_dir == null and rf.header.hasDFlash2();
        const will_have_df = load_embedded_df or (want_df and cfg.dflash2_dir != null);

        const InitWorkers = struct {
            fn initPhoton(dev: *Device, out: *?PhotonRes) void {
                out.* = metal.PhotonKernelLib.init(dev);
            }
            fn initInt8(dev: *Device, out: *?Int8Res) void {
                out.* = metal.int8_kernels.Int8KernelLib.init(dev);
            }
            fn initQ38(dev: *Device, out: *?Q38Res) void {
                out.* = qwen38.Qwen38KernelLib.init(dev);
            }
            fn initDfk(dev: *Device, out: *?DfKernRes) void {
                out.* = qwen38.dflash2.DFlash2KernelLib.init(dev);
            }
            fn loadWeights(a: std.mem.Allocator, dev: *Device, f: *muse.MuseRfrtFile, lv: bool, ld: bool, out: *?WeightsRes) void {
                out.* = muse.MuseMetalWeights.loadFromRfrt(a, dev, f, lv, ld);
            }
        };

        const t_photon = if (will_have_df) std.Thread.spawn(.{}, InitWorkers.initPhoton, .{ device, &photon_res }) catch null else null;
        const t_int8 = std.Thread.spawn(.{}, InitWorkers.initInt8, .{ device, &int8_res }) catch null;
        const t_q38 = if (will_have_df) std.Thread.spawn(.{}, InitWorkers.initQ38, .{ device, &q38_res }) catch null else null;
        const t_dfk = if (will_have_df) std.Thread.spawn(.{}, InitWorkers.initDfk, .{ device, &dfk_res }) catch null else null;
        const t_weights = std.Thread.spawn(.{}, InitWorkers.loadWeights, .{ allocator, device, &rf, rf.header.hasVision(), load_embedded_df, &weights_res }) catch null;

        const muse_res = muse.MuseKernelLib.init(device);
        if (t_photon) |t| t.join() else if (will_have_df) InitWorkers.initPhoton(device, &photon_res);
        if (t_int8) |t| t.join() else InitWorkers.initInt8(device, &int8_res);
        if (t_q38) |t| t.join() else if (will_have_df) InitWorkers.initQ38(device, &q38_res);
        if (t_dfk) |t| t.join() else if (will_have_df) InitWorkers.initDfk(device, &dfk_res);
        if (t_weights) |t| t.join() else InitWorkers.loadWeights(allocator, device, &rf, rf.header.hasVision(), load_embedded_df, &weights_res);

        var muse_k = muse_res catch |err| {
            if (photon_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            if (int8_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            if (q38_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            if (dfk_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            if (weights_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            return err;
        };
        errdefer muse_k.deinit();

        var photon_k: ?metal.PhotonKernelLib = if (will_have_df) (photon_res.? catch |err| {
            if (int8_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            if (q38_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            if (dfk_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            if (weights_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            return err;
        }) else null;
        errdefer if (photon_k) |*pk| pk.deinit();

        var int8_k = int8_res.? catch |err| {
            if (q38_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            if (dfk_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            if (weights_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            return err;
        };
        errdefer int8_k.deinit();

        var q38_k: ?qwen38.Qwen38KernelLib = if (will_have_df) (q38_res.? catch |err| {
            if (dfk_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            if (weights_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            return err;
        }) else null;
        errdefer if (q38_k) |*qk| qk.deinit();

        var precompiled_dfk: ?qwen38.dflash2.DFlash2KernelLib = if (will_have_df) (dfk_res.? catch |err| {
            if (weights_res) |r| if (r) |ok| {
                var tmp = ok;
                tmp.deinit();
            } else |_| {};
            return err;
        }) else null;
        errdefer if (precompiled_dfk) |*dk| dk.deinit();

        var weights = try weights_res.?;
        errdefer weights.deinit();

        var external_df: ?qwen38.dflash2.DFlash2MetalWeights = null;
        errdefer if (external_df) |*df| df.deinit();
        if (want_df and cfg.dflash2_dir != null) {
            external_df = try qwen38.dflash2.DFlash2MetalWeights.loadFromSafetensorsDir(
                allocator,
                io,
                device,
                cfg.dflash2_dir.?,
                .i8,
                .private,
            );
        }

        const df_weights_ptr: ?*const qwen38.dflash2.DFlash2MetalWeights = if (external_df) |*e|
            e
        else if (weights.dflash2) |*emb|
            emb
        else
            null;

        const use_suffix_cfg = (cfg.draft_mode == .suffix or cfg.draft_mode == .cascade);
        const base_max_verify: usize = if (df_weights_ptr) |dfw|
            @max(dflash2BlockSizeOverride(dfw.config) orelse dfw.config.block_size, muse.session.MAX_VERIFY_TOKENS)
        else
            muse.session.MAX_VERIFY_TOKENS;
        const max_verify: usize = if (use_suffix_cfg)
            @max(base_max_verify, MAX_SUFFIX_VERIFY_TOKENS)
        else
            base_max_verify;

        const logit_scratch = try allocator.alloc(f32, weights.config.vocab_size);
        errdefer allocator.free(logit_scratch);

        const max_batch_toks = @max(cfg.prefill_chunk, @max(max_verify, MAX_BATCH_VERIFY_ROWS));
        const batch_tok_flat = try allocator.alloc(u32, max_batch_toks);
        errdefer allocator.free(batch_tok_flat);

        var suffix = try suffix_draft.AdaptiveSuffixDrafter.init(allocator, MUSE_SUFFIX_CONFIG);
        errdefer suffix.deinit();

        const budget = computeDefaultPrefixCacheBudget(device, weights.gpuBytes(), cfg.max_prefix_cache_gpu_bytes);

        self.* = .{
            .allocator = allocator,
            .device = device,
            .config = cfg,
            .max_prefix_cache_gpu_bytes = budget,
            .muse_k = muse_k,
            .photon_k = photon_k,
            .int8_k = int8_k,
            .q38_k = q38_k,
            .weights = weights,
            .session = undefined,
            .external_df_weights = external_df,
            .suffix_drafter = suffix,
            .logit_scratch = logit_scratch,
            .batch_tok_flat = batch_tok_flat,
        };

        var sess_cfg = muse.MuseSessionConfig{
            .max_seq = cfg.max_context_tokens,
            .max_prefill_chunk = cfg.prefill_chunk,
            .max_verify_tokens = max_verify,
            .kv_precision = if (cfg.resolvedKvFormat() == .f32) .f32 else .i8,
        };
        if (comptime @hasField(muse.MuseSessionConfig, "kv_format")) {
            sess_cfg.kv_format = cfg.resolvedKvFormat();
        }

        self.session = try muse.MuseMetalSession.init(
            allocator,
            device,
            &self.muse_k,
            &self.int8_k,
            &self.weights,
            sess_cfg,
        );
        errdefer self.session.deinit();

        const live_df_ptr: ?*const qwen38.dflash2.DFlash2MetalWeights = if (self.external_df_weights) |*e|
            e
        else if (self.weights.dflash2) |*emb|
            emb
        else
            null;

        if (live_df_ptr) |dfw| {
            if (self.photon_k == null) self.photon_k = try metal.PhotonKernelLib.init(device);
            if (self.q38_k == null) self.q38_k = try qwen38.Qwen38KernelLib.init(device);
            self.df_kernels = precompiled_dfk orelse try qwen38.dflash2.DFlash2KernelLib.init(device);
            precompiled_dfk = null;
            errdefer if (self.df_kernels) |*dk| dk.deinit();

            self.df_session = try qwen38.dflash2.DFlash2MetalSession.init(
                allocator,
                device,
                &self.photon_k.?,
                &self.q38_k.?,
                &self.int8_k,
                &self.df_kernels.?,
                dfw,
                .{
                    .max_ctx_chunk = @min(cfg.prefill_chunk, @as(usize, 1024)),
                    .block_size_override = dflash2BlockSizeOverride(dfw.config),
                    .allocate_logits_buffer = true,
                },
            );
            errdefer if (self.df_session) |*ds| ds.deinit();

            try self.session.setTapLayers(dfw.config.targetLayers());
        }

        // Flush Metal 4 residency set in background so Request 1 hits warm GPU page tables!
        if (cfg.async_warmup) {
            self.warmup_done.store(false, .release);
            self.warmup_stop.store(false, .release);
            self.warmup_thread = std.Thread.spawn(.{}, warmupWorker, .{self}) catch null;
            if (self.warmup_thread == null) {
                warmupWorker(self);
            }
        }

        return self;
    }

    fn warmupWorker(self: *MuseServeEngine) void {
        defer self.warmup_done.store(true, .release);
        if (self.warmup_stop.load(.acquire)) return;
        if (self.df_session) |*df| {
            df.prewarmQ4() catch {};
            if (self.warmup_stop.load(.acquire)) return;
            var lm_head_view: qwen38.gdn_metal.MetalLinearWeight = undefined;
            df.prewarmFastLmHead(self.session.sharedDFlash2Ref(&lm_head_view)) catch {};
            if (self.warmup_stop.load(.acquire)) return;
        }
        // Flush Metal 4 residency set so Request 1 hits warm GPU page tables!
        if (self.device.beginCommandBuffer()) |cb_val| {
            var cb = cb_val;
            defer cb.deinit();
            _ = cb.commitAndWait(null, "muse_residency_warmup") catch {};
        } else |_| {}
    }

    pub fn ensureWarmupReady(self: *MuseServeEngine) void {
        if (!self.warmup_done.load(.acquire) or self.warmup_thread != null) {
            if (self.warmup_thread) |t| {
                t.join();
                self.warmup_thread = null;
            }
        }
    }

    pub fn destroy(self: *MuseServeEngine) void {
        self.warmup_stop.store(true, .release);
        if (self.warmup_thread) |t| {
            t.join();
            self.warmup_thread = null;
        }
        for (&self.prefix_slots) |*sl| sl.deinit(self.allocator);
        self.committed_tokens.deinit(self.allocator);
        if (self.guest_suffix_drafter) |*gs| gs.deinit();
        if (self.guest_df_session) |*gdf| gdf.deinit();
        if (self.guest_session) |*gsess| gsess.deinit();
        if (self.df_session) |*ds| ds.deinit();
        if (self.df_kernels) |*dk| dk.deinit();
        self.session.deinit();
        if (self.external_df_weights) |*e| e.deinit();
        self.weights.deinit();
        if (self.q38_k) |*qk| qk.deinit();
        self.int8_k.deinit();
        if (self.photon_k) |*pk| pk.deinit();
        self.muse_k.deinit();
        self.suffix_drafter.deinit();
        self.sparse_verify_scratch.deinit(self.allocator);
        if (self.batch_tok_flat.len > 0) self.allocator.free(self.batch_tok_flat);
        if (self.logit_scratch.len > 0) self.allocator.free(self.logit_scratch);
        self.allocator.destroy(self);
    }

    pub fn modelConfig(self: *const MuseServeEngine) *const muse.MuseConfig {
        return &self.weights.config;
    }

    pub fn hasVision(self: *const MuseServeEngine) bool {
        return self.weights.vision != null;
    }

    pub fn hasDFlash2(self: *const MuseServeEngine) bool {
        return self.df_session != null;
    }

    pub fn supportsContinuousBatching(self: *const MuseServeEngine) bool {
        _ = self;
        return has_muse_batch_slots;
    }

    pub fn maxContextTokens(self: *const MuseServeEngine) usize {
        return self.config.max_context_tokens;
    }

    pub fn quantName(_: *const MuseServeEngine) []const u8 {
        return "hint8-pc";
    }

    pub fn kvQuantName(self: *const MuseServeEngine) []const u8 {
        return self.config.resolvedKvFormat().name();
    }

    pub fn prefixCacheGpuBytes(self: *const MuseServeEngine) u64 {
        var total: u64 = 0;
        for (&self.prefix_slots) |*sl| {
            total += sl.gpuBytes();
        }
        return total;
    }

    pub fn hasExactPrefixCacheHit(self: *const MuseServeEngine, prompt: []const u32) bool {
        if (prompt.len < 32) return false;
        for (&self.prefix_slots) |*sl| {
            if (sl.valid and sl.tokens.len == prompt.len and (sl.first_logits.len == self.weights.config.vocab_size or sl.has_first_argmax or sl.first_top64.valid) and std.mem.eql(u32, sl.tokens, prompt)) {
                return true;
            }
        }
        return false;
    }

    pub const ExactPrefixSlotInfo = struct {
        header_len: usize = 0,
        has_first_logits: bool = false,
        has_first_argmax: bool = false,
        has_first_top64: bool = false,
        header_top64_valid_count: usize = 0,
    };

    pub fn exactPrefixSlotInfo(self: *const MuseServeEngine, prompt: []const u32) ?ExactPrefixSlotInfo {
        if (prompt.len < 32) return null;
        const si = self.findExactPrefixSlot(prompt) orelse return null;
        const sl = &self.prefix_slots[si];
        var ht_cnt: usize = 0;
        for (0..sl.header_len) |hi| {
            if (sl.header_top64[hi].valid) ht_cnt += 1;
        }
        return .{
            .header_len = sl.header_len,
            .has_first_logits = (sl.first_logits.len == self.weights.config.vocab_size),
            .has_first_argmax = sl.has_first_argmax,
            .has_first_top64 = sl.first_top64.valid,
            .header_top64_valid_count = ht_cnt,
        };
    }

    pub fn statsSnapshot(self: *const MuseServeEngine) Q38pStatsSnapshot {
        var entries: usize = 0;
        var max_tokens: usize = if (self.committed_valid) self.committed_tokens.items.len else 0;
        for (&self.prefix_slots) |*sl| {
            if (sl.valid) {
                entries += 1;
                if (sl.tokens.len > max_tokens) max_tokens = sl.tokens.len;
            }
        }
        return .{
            .has_cached_prefix = entries > 0 or max_tokens > 0,
            .cached_prefix_tokens = max_tokens,
            .cached_prefix_slots = entries,
            .prefix_reuse_hits = self.prefix_hits,
            .prefix_reuse_misses = self.prefix_misses,
            .total_cached_prompt_tokens = self.cached_prompt_tokens,
            .total_spec_proposed = self.spec_proposed,
            .total_spec_accepted = self.spec_accepted,
            .total_tokens_emitted = self.total_tokens_emitted,
            .guest_requests_served = self.guest_requests_served,
        };
    }

    fn snapMaxRollbackSlack(self: *const MuseServeEngine, snap: *const muse.MusePrefixSnapshot) usize {
        if (comptime has_muse_snap_slack) {
            return snap.maxRollbackSlack(self.weights.config.sliding_window);
        }
        return self.session.max_batch;
    }

    fn estimateSnapshotGpuBytes(self: *const MuseServeEngine, pos: usize) u64 {
        const mc = &self.weights.config;
        const n_full = mc.numFullAttnLayers();
        const n_swa = mc.numSlidingAttnLayers();
        const swa_len: u64 = if (comptime has_muse_snap_slack)
            @min(@as(u64, @intCast(pos)), @as(u64, @intCast(mc.sliding_window + muse.session.SNAP_SWA_ROLLBACK_SLACK)))
        else
            @as(u64, @intCast(mc.sliding_window + self.session.max_batch));
        const global_len: u64 = @max(@as(u64, 1), @as(u64, @intCast(pos)));
        const kv_heads: u64 = @intCast(mc.num_key_value_heads);
        const hd: u64 = @intCast(mc.head_dim);
        const kv_fmt = self.config.resolvedKvFormat();

        const bytes_per_tok_layer: u64 = switch (kv_fmt) {
            .f32 => 2 * kv_heads * hd * @sizeOf(f32),
            .i8 => blk: {
                const n_groups: u64 = (hd + 63) / 64;
                break :blk 2 * kv_heads * (hd + n_groups * @sizeOf(f16));
            },
            .q4 => blk: {
                const n_groups: u64 = (hd + 31) / 32;
                break :blk 2 * kv_heads * ((hd / 2) + n_groups * 2 * @sizeOf(f16));
            },
        };
        return (@as(u64, @intCast(n_swa)) * swa_len + @as(u64, @intCast(n_full)) * global_len) * bytes_per_tok_layer;
    }

    const PrefixExactPolicy = struct {
        fast_greedy: bool = false,
        fast_stoch_top64: bool = false,
        sampling: generation.SamplingConfig = .{ .mode = .greedy },
    };

    fn prefixExactPolicy(self: *const MuseServeEngine, req: Q38pRunRequest) PrefixExactPolicy {
        const vocab = self.weights.config.vocab_size;
        const fast_base = (!req.sampling.hasPenalties() and maskIsUnconstrained(req.mask, vocab) and !req.return_logprobs);
        return .{
            .fast_greedy = (fast_base and req.sampling.mode == .greedy),
            .fast_stoch_top64 = (fast_base and req.sampling.mode != .greedy and req.sampling.seed == 0),
            .sampling = req.sampling,
        };
    }

    fn slotSatisfiesExactPolicy(self: *const MuseServeEngine, sl: *const PrefixSlot, policy: PrefixExactPolicy) bool {
        if (sl.first_logits.len == self.weights.config.vocab_size) return true;
        if (policy.fast_greedy) return sl.has_first_argmax;
        if (policy.fast_stoch_top64) return sl.first_top64.canSatisfySampling(policy.sampling);
        return false;
    }

    fn findBestPrefixSlot(self: *const MuseServeEngine, prompt: []const u32, policy: PrefixExactPolicy) ?struct { idx: usize, matched: usize, exact: bool } {
        if (prompt.len < 16) return null;
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        var best_full_snap = false;
        for (&self.prefix_slots, 0..) |*sl, si| {
            if (!sl.valid or sl.tokens.len == 0 or sl.snap == null) continue;
            var common = commonPrefixLen(sl.tokens, prompt);
            if (common < 32) continue;

            // Exact full-prompt match (reuse saved `first_logits`, `first_argmax`, or `first_top64` with 0 prefill tokens!)
            const exact_ok = self.slotSatisfiesExactPolicy(sl, policy);
            if (common == prompt.len and common == sl.tokens.len and exact_ok) {
                return .{ .idx = si, .matched = common, .exact = true };
            }
            // Extend match into cached channel-header continuation tokens when `prompt` extends `sl.tokens`!
            if (common == sl.tokens.len and sl.header_len > 0 and prompt.len > sl.tokens.len) {
                var hi: usize = 0;
                while (hi < sl.header_len and sl.tokens.len + hi < prompt.len and prompt[sl.tokens.len + hi] == sl.header_tokens[hi]) : (hi += 1) {}
                common += hi;
            }
            // Partial or strict-prefix extension match: ensure >= 1 uncached token remains and SWA rollback is lossless
            const snap_pos = sl.snap.?.pos;
            const usable = @min(@min(common, prompt.len - 1), snap_pos);
            if (usable < 32) continue;
            const rollback_needed = snap_pos - usable;
            const max_rollback = self.snapMaxRollbackSlack(&sl.snap.?);
            if (rollback_needed > max_rollback) continue;

            const is_full_snap = (rollback_needed == 0);
            // Prefer strictly longer matches; break ties in favor of 0-rollback matches (which preserve DFlash-2 checkpoints!)
            if (usable > best_len or (usable == best_len and is_full_snap and !best_full_snap)) {
                best_len = usable;
                best_idx = si;
                best_full_snap = is_full_snap;
            }
        }
        if (best_idx) |i| return .{ .idx = i, .matched = best_len, .exact = false };
        return null;
    }

    fn findExactPrefixSlot(self: *const MuseServeEngine, tokens: []const u32) ?usize {
        for (&self.prefix_slots, 0..) |*sl, si| {
            if (sl.valid and sl.tokens.len == tokens.len and std.mem.eql(u32, sl.tokens, tokens)) {
                return si;
            }
        }
        return null;
    }

    fn evictLruSlotExcept(self: *MuseServeEngine, protected_a: ?usize, protected_b: ?usize) bool {
        var victim: ?usize = null;
        var oldest_ts: u64 = std.math.maxInt(u64);
        for (&self.prefix_slots, 0..) |*sl, si| {
            if (!sl.valid) continue;
            if ((protected_a != null and si == protected_a.?) or (protected_b != null and si == protected_b.?)) continue;
            if (sl.last_used < oldest_ts) {
                oldest_ts = sl.last_used;
                victim = si;
            }
        }
        if (victim) |v| {
            if (self.prefix_slots[v].df_ckpt_slot) |df_slot| {
                if (self.df_session) |*ds| ds.freePrefixCheckpointAt(df_slot);
            }
            self.prefix_slots[v].deinit(self.allocator);
            self.prefix_evictions += 1;
            return true;
        }
        return false;
    }

    fn savePrefixSlot(
        self: *MuseServeEngine,
        prompt_prefix: []const u32,
        first_logits_opt: ?[]const f32,
        protected_a: ?usize,
        protected_b: ?usize,
    ) ?usize {
        return self.savePrefixSlotWithHeaderAndArgmax(prompt_prefix, first_logits_opt, null, null, &.{}, &.{}, null, null, false, protected_a, protected_b);
    }

    fn savePrefixSlotWithArgmax(
        self: *MuseServeEngine,
        prompt_prefix: []const u32,
        first_argmax_opt: ?u32,
        protected_a: ?usize,
        protected_b: ?usize,
    ) ?usize {
        return self.savePrefixSlotWithHeaderAndArgmax(prompt_prefix, null, first_argmax_opt, null, &.{}, &.{}, null, null, false, protected_a, protected_b);
    }

    fn savePrefixSlotWithHeader(
        self: *MuseServeEngine,
        prompt_prefix: []const u32,
        first_logits_opt: ?[]const f32,
        header_tokens: []const u32,
        header_raw_logits: []const f32,
        header_raw_unscaled: bool,
        protected_a: ?usize,
        protected_b: ?usize,
    ) ?usize {
        return self.savePrefixSlotWithHeaderAndArgmax(
            prompt_prefix,
            first_logits_opt,
            null,
            null,
            header_tokens,
            header_raw_logits,
            null,
            null,
            header_raw_unscaled,
            protected_a,
            protected_b,
        );
    }

    fn savePrefixSlotWithHeaderAndArgmax(
        self: *MuseServeEngine,
        prompt_prefix: []const u32,
        first_logits_opt: ?[]const f32,
        first_argmax_opt: ?u32,
        first_top64_opt: ?CachedTop64Row,
        header_tokens: []const u32,
        header_raw_logits: []const f32,
        header_argmax_opt: ?[]const u32,
        header_top64_opt: ?[]const CachedTop64Row,
        header_raw_unscaled: bool,
        protected_a: ?usize,
        protected_b: ?usize,
    ) ?usize {
        if (prompt_prefix.len < 32) return null;
        const mc = &self.weights.config;
        const vocab = mc.vocab_size;
        const h_len: usize = @min(header_tokens.len, MAX_PREFIX_HEADER_STEPS);
        const snap_pos = prompt_prefix.len + h_len;

        // Update existing exact slot in-place if already cached (unless upgrading header length/tokens or argmax->logits)
        if (self.findExactPrefixSlot(prompt_prefix)) |existing| {
            const sl = &self.prefix_slots[existing];
            const same_hdr_toks = (h_len > 0 and sl.header_len == h_len and std.mem.eql(u32, sl.header_tokens[0..h_len], header_tokens[0..h_len]));
            const hdr_upgrade = (h_len > 0) and (sl.header_len < h_len or
                (!same_hdr_toks and sl.header_len == h_len) or
                (header_raw_logits.len >= h_len * vocab and sl.header_logits.len < h_len * vocab));
            if (!hdr_upgrade) {
                if (first_logits_opt) |lg| {
                    if (sl.first_logits.len != lg.len) {
                        if (sl.first_logits.len > 0) self.allocator.free(sl.first_logits);
                        sl.first_logits = self.allocator.dupe(f32, lg) catch &.{};
                    } else {
                        @memcpy(sl.first_logits, lg);
                    }
                    if (sl.first_logits.len == vocab) {
                        sl.first_argmax = argmaxSliceF32(sl.first_logits);
                        sl.has_first_argmax = true;
                        sl.first_top64 = .{};
                        sl.top64_ready = false;
                    }
                } else {
                    if (first_argmax_opt) |am| {
                        sl.first_argmax = am;
                        sl.has_first_argmax = true;
                    }
                    if (first_top64_opt) |ft64| {
                        if (ft64.valid) {
                            sl.first_top64 = ft64;
                            if (!sl.has_first_argmax) {
                                sl.first_argmax = ft64.ids[0];
                                sl.has_first_argmax = true;
                            }
                        }
                    }
                }
                if (same_hdr_toks) {
                    var valid_am_len: usize = 0;
                    var am_broken = false;
                    for (0..h_len) |hi| {
                        var got_am = (hi < sl.header_argmax_valid_len);
                        if (header_argmax_opt) |ha| {
                            if (hi < ha.len) {
                                sl.header_argmax[hi] = ha[hi];
                                got_am = true;
                            }
                        }
                        if (header_top64_opt) |ht64| {
                            if (hi < ht64.len and ht64[hi].valid) {
                                sl.header_top64[hi] = ht64[hi];
                                if (!got_am) {
                                    sl.header_argmax[hi] = ht64[hi].ids[0];
                                    got_am = true;
                                }
                            }
                        }
                        if (got_am and !am_broken) {
                            valid_am_len += 1;
                        } else {
                            am_broken = true;
                        }
                    }
                    sl.header_argmax_valid_len = valid_am_len;
                }
                self.prefix_clock += 1;
                sl.last_used = self.prefix_clock;
                return existing;
            }
            sl.deinit(self.allocator);
        }

        // Enforce 1M-context safe GPU RAM budget BEFORE allocating new snapshot buffers!
        const est_bytes = self.estimateSnapshotGpuBytes(snap_pos);
        if (est_bytes > self.max_prefix_cache_gpu_bytes) return null;
        while (self.prefixCacheGpuBytes() + est_bytes > self.max_prefix_cache_gpu_bytes) {
            if (!self.evictLruSlotExcept(protected_a, protected_b)) {
                if (!self.evictLruSlotExcept(null, null)) return null;
            }
        }

        var victim: usize = 0;
        var found_free = false;
        var oldest_ts: u64 = std.math.maxInt(u64);
        for (&self.prefix_slots, 0..) |*sl, si| {
            if (!sl.valid) {
                victim = si;
                found_free = true;
                break;
            }
            if ((protected_a != null and si == protected_a.?) or (protected_b != null and si == protected_b.?)) continue;
            if (sl.last_used < oldest_ts) {
                oldest_ts = sl.last_used;
                victim = si;
            }
        }
        if (!found_free) {
            if (self.prefix_slots[victim].valid) {
                self.prefix_evictions += 1;
                self.prefix_slots[victim].deinit(self.allocator);
            }
        }

        // Fuse target KV snapshot blit + DFlash-2 checkpoint blit into ONE CommandBuffer + ONE commitAndWait!
        if (self.df_session) |*ds| {
            if (ds.stashed_tap_count > 0) {
                ds.flushStashedTargetContextGpu() catch {};
            }
        }
        var cb = self.device.beginCommandBuffer() catch return null;
        defer cb.deinit();
        var blit = cb.beginBlitEncoder() catch return null;
        var snap = self.session.encodeSavePrefixSnapshotWithValidFrom(self.allocator, self.live_swa_valid_from, &blit) catch {
            blit.end();
            return null;
        };
        var df_ckpt_encoded = false;
        if (self.df_session) |*ds| {
            if (ds.ctx_len > 0 and ds.ctx_len == snap.pos) {
                df_ckpt_encoded = ds.encodeSavePrefixCheckpointAt(victim, &blit) catch false;
            }
        }
        blit.end();
        _ = cb.commitAndWait(null, "muse_snap_save_fused") catch {
            snap.deinit();
            return null;
        };
        var df_ckpt: ?usize = null;
        if (df_ckpt_encoded) {
            if (self.df_session) |*ds| {
                ds.finishSavePrefixCheckpointAt(victim);
                df_ckpt = victim;
            }
        }

        const toks = self.allocator.dupe(u32, prompt_prefix) catch {
            snap.deinit();
            return null;
        };
        const lg_copy: []f32 = if (first_logits_opt) |lg|
            self.allocator.dupe(f32, lg) catch {
                self.allocator.free(toks);
                snap.deinit();
                return null;
            }
        else
            &.{};

        var hdr_toks: [MAX_PREFIX_HEADER_STEPS]u32 = @splat(0);
        var hdr_am: [MAX_PREFIX_HEADER_STEPS]u32 = @splat(0);
        var hdr_am_valid_len: usize = 0;
        var hdr_t64: [MAX_PREFIX_HEADER_STEPS]CachedTop64Row = @splat(.{});
        var hdr_lg: []f32 = &.{};
        var eff_h_len: usize = 0;
        var hdr_has_top64 = false;
        if (h_len > 0 and header_raw_logits.len >= h_len * vocab and snap.pos == snap_pos) {
            if (self.allocator.alloc(f32, h_len * vocab)) |buf| {
                hdr_lg = buf;
                eff_h_len = h_len;
                hdr_am_valid_len = h_len;
                @memcpy(hdr_lg, header_raw_logits[0 .. h_len * vocab]);
                for (0..h_len) |hi| {
                    hdr_toks[hi] = header_tokens[hi];
                    hdr_am[hi] = argmaxSliceF32(hdr_lg[hi * vocab .. (hi + 1) * vocab]);
                }
            } else |_| {}
        } else if (h_len > 0 and snap.pos == snap_pos and
            ((header_argmax_opt != null and header_argmax_opt.?.len >= h_len) or
                (header_top64_opt != null and header_top64_opt.?.len >= h_len)))
        {
            eff_h_len = h_len;
            var am_broken = false;
            for (0..h_len) |hi| {
                hdr_toks[hi] = header_tokens[hi];
                var got_am = false;
                if (header_argmax_opt) |ha| {
                    if (hi < ha.len) {
                        hdr_am[hi] = ha[hi];
                        got_am = true;
                    }
                }
                if (header_top64_opt) |ht64| {
                    if (hi < ht64.len and ht64[hi].valid) {
                        hdr_t64[hi] = ht64[hi];
                        hdr_has_top64 = true;
                        if (!got_am) {
                            hdr_am[hi] = ht64[hi].ids[0];
                            got_am = true;
                        }
                    }
                }
                if (got_am and !am_broken) {
                    hdr_am_valid_len += 1;
                } else {
                    am_broken = true;
                }
            }
        }

        const first_t64: CachedTop64Row = if (first_top64_opt) |ft| (if (ft.valid) ft else .{}) else .{};
        const first_am: u32 = if (lg_copy.len == vocab)
            argmaxSliceF32(lg_copy)
        else if (first_argmax_opt) |am|
            am
        else if (first_t64.valid)
            first_t64.ids[0]
        else
            0;
        const has_first_am = (lg_copy.len == vocab) or (first_argmax_opt != null) or first_t64.valid;
        const already_top64_ready = (lg_copy.len == 0 and hdr_lg.len == 0 and (first_t64.valid or hdr_has_top64));

        self.prefix_clock += 1;
        self.prefix_slots[victim] = .{
            .tokens = toks,
            .first_logits = lg_copy,
            .first_argmax = first_am,
            .has_first_argmax = has_first_am,
            .first_top64 = first_t64,
            .header_tokens = hdr_toks,
            .header_argmax = hdr_am,
            .header_argmax_valid_len = hdr_am_valid_len,
            .header_top64 = hdr_t64,
            .header_logits = hdr_lg,
            .header_len = eff_h_len,
            .header_raw_unscaled = (eff_h_len > 0 and header_raw_unscaled),
            .top64_ready = already_top64_ready,
            .snap = snap,
            .df_ckpt_slot = df_ckpt,
            .last_used = self.prefix_clock,
            .valid = true,
        };
        return victim;
    }

    fn savePendingPrefillEndSlot(
        self: *MuseServeEngine,
        prompt: []const u32,
        has_logits: bool,
        first_logits: []const f32,
        first_argmax_opt: ?u32,
        spec_out: *const PrefillBalancedOut,
        spec_emitted_hdr: usize,
        protected_a: ?usize,
        protected_b: ?usize,
    ) ?usize {
        if (prompt.len < 32) return null;
        const vocab = self.weights.config.vocab_size;
        const first_lg_arg: ?[]const f32 = if (has_logits and first_logits.len >= vocab) first_logits[0..vocab] else null;
        const first_am_arg: ?u32 = if (first_lg_arg != null) null else first_argmax_opt;
        const first_t64_arg: ?CachedTop64Row = if (first_lg_arg == null and spec_out.first_top64.valid) spec_out.first_top64 else null;

        const h_save: usize = if (spec_out.used_spec_hdr and spec_emitted_hdr > 0 and (spec_out.spec_has_hdr_argmax or spec_out.spec_has_hdr_top64))
            @min(spec_emitted_hdr, MAX_PREFIX_HEADER_STEPS)
        else
            0;
        const target_save_pos = prompt.len + h_save;
        const cur_pos = self.session.pos;
        if (h_save > 0 and self.canLiveRollbackTo(target_save_pos)) {
            self.session.pos = target_save_pos;
            const saved = self.savePrefixSlotWithHeaderAndArgmax(
                prompt,
                first_lg_arg,
                first_am_arg,
                first_t64_arg,
                spec_out.spec_tokens[0..h_save],
                &.{},
                if (spec_out.spec_has_hdr_argmax) spec_out.spec_hdr_argmax[0..h_save] else null,
                if (spec_out.spec_has_hdr_top64) spec_out.spec_hdr_top64[0..h_save] else null,
                false,
                protected_a,
                protected_b,
            );
            self.session.pos = cur_pos;
            return saved;
        }
        if (self.canLiveRollbackTo(prompt.len)) {
            self.session.pos = prompt.len;
            const saved = self.savePrefixSlotWithHeaderAndArgmax(
                prompt,
                first_lg_arg,
                first_am_arg,
                first_t64_arg,
                &.{},
                &.{},
                null,
                null,
                false,
                protected_a,
                protected_b,
            );
            self.session.pos = cur_pos;
            return saved;
        }
        return null;
    }

    fn savePrefixSlotFromBatchSlot(
        self: *MuseServeEngine,
        batch_slot_idx: usize,
        prompt_prefix: []const u32,
        first_logits_opt: ?[]const f32,
        swa_valid_from: usize,
        has_df_state: bool,
        protected_a: ?usize,
        protected_b: ?usize,
    ) ?usize {
        return self.savePrefixSlotFromBatchSlotProtected(
            batch_slot_idx,
            prompt_prefix,
            first_logits_opt,
            swa_valid_from,
            has_df_state,
            protected_a,
            protected_b,
            0,
        );
    }

    fn savePrefixSlotFromBatchSlotProtected(
        self: *MuseServeEngine,
        batch_slot_idx: usize,
        prompt_prefix: []const u32,
        first_logits_opt: ?[]const f32,
        swa_valid_from: usize,
        has_df_state: bool,
        protected_a: ?usize,
        protected_b: ?usize,
        protected_mask: u16,
    ) ?usize {
        if (prompt_prefix.len < 32) return null;
        if (self.session.batchSlotPos(batch_slot_idx) != prompt_prefix.len) return null;
        const mc = &self.weights.config;
        const vocab = mc.vocab_size;

        if (self.findExactPrefixSlot(prompt_prefix)) |existing| {
            const sl = &self.prefix_slots[existing];
            if (first_logits_opt) |lg| {
                if (sl.first_logits.len != lg.len) {
                    if (sl.first_logits.len > 0) self.allocator.free(sl.first_logits);
                    sl.first_logits = self.allocator.dupe(f32, lg) catch &.{};
                } else {
                    @memcpy(sl.first_logits, lg);
                }
                if (sl.first_logits.len == vocab) {
                    sl.first_argmax = argmaxSliceF32(sl.first_logits);
                    sl.has_first_argmax = true;
                    sl.first_top64 = .{};
                    sl.top64_ready = false;
                }
            }
            self.prefix_clock += 1;
            sl.last_used = self.prefix_clock;
            return existing;
        }

        const est_bytes = self.estimateSnapshotGpuBytes(prompt_prefix.len);
        if (est_bytes > self.max_prefix_cache_gpu_bytes) return null;
        while (self.prefixCacheGpuBytes() + est_bytes > self.max_prefix_cache_gpu_bytes) {
            var ev_victim: ?usize = null;
            var oldest_ev: u64 = std.math.maxInt(u64);
            for (&self.prefix_slots, 0..) |*sl, si| {
                if (!sl.valid) continue;
                if ((protected_mask & (@as(u16, 1) << @intCast(si))) != 0) continue;
                if ((protected_a != null and si == protected_a.?) or (protected_b != null and si == protected_b.?)) continue;
                if (sl.last_used < oldest_ev) {
                    oldest_ev = sl.last_used;
                    ev_victim = si;
                }
            }
            if (ev_victim == null) {
                for (&self.prefix_slots, 0..) |*sl, si| {
                    if (!sl.valid) continue;
                    // Never evict a slot in `protected_mask` (active pending restore / exact hit)!
                    if ((protected_mask & (@as(u16, 1) << @intCast(si))) != 0) continue;
                    if (sl.last_used < oldest_ev) {
                        oldest_ev = sl.last_used;
                        ev_victim = si;
                    }
                }
            }
            if (ev_victim) |v| {
                self.prefix_slots[v].deinit(self.allocator);
                self.prefix_evictions += 1;
            } else {
                return null;
            }
        }

        var victim_opt: ?usize = null;
        var oldest_ts: u64 = std.math.maxInt(u64);
        for (&self.prefix_slots, 0..) |*sl, si| {
            if ((protected_mask & (@as(u16, 1) << @intCast(si))) != 0) continue;
            if (!sl.valid) {
                victim_opt = si;
                break;
            }
            if ((protected_a != null and si == protected_a.?) or (protected_b != null and si == protected_b.?)) continue;
            if (sl.last_used < oldest_ts) {
                oldest_ts = sl.last_used;
                victim_opt = si;
            }
        }
        const victim = victim_opt orelse return null;
        if (self.prefix_slots[victim].valid) {
            self.prefix_evictions += 1;
            self.prefix_slots[victim].deinit(self.allocator);
        }

        // Fuse batch-slot KV snapshot blit + DFlash-2 checkpoint blit into ONE CommandBuffer!
        var cb = self.device.beginCommandBuffer() catch return null;
        defer cb.deinit();
        var blit = cb.beginBlitEncoder() catch return null;
        var snap = self.session.encodeSavePrefixSnapshotFromBatchSlot(batch_slot_idx, self.allocator, swa_valid_from, &blit) catch {
            blit.end();
            return null;
        };
        if (snap.pos != prompt_prefix.len) {
            blit.end();
            snap.deinit();
            return null;
        }
        var df_ckpt_encoded = false;
        if (has_df_state) {
            if (self.df_session) |*ds| {
                df_ckpt_encoded = ds.encodeSavePrefixCheckpointFromBatchSlot(batch_slot_idx, victim, &blit) catch false;
            }
        }
        blit.end();
        _ = cb.commitAndWait(null, "muse_batch_snap_save_fused") catch {
            snap.deinit();
            return null;
        };
        var df_ckpt: ?usize = null;
        if (df_ckpt_encoded) {
            if (self.df_session) |*ds| {
                ds.finishSavePrefixCheckpointFromBatchSlot(victim);
                if (ds.prefixCheckpointPosAt(victim)) |ck_pos| {
                    if (ck_pos == snap.pos) {
                        df_ckpt = victim;
                    }
                }
            }
        }

        const toks = self.allocator.dupe(u32, prompt_prefix) catch {
            snap.deinit();
            return null;
        };
        const lg_copy: []f32 = if (first_logits_opt) |lg|
            self.allocator.dupe(f32, lg) catch {
                self.allocator.free(toks);
                snap.deinit();
                return null;
            }
        else
            &.{};

        const first_am: u32 = if (lg_copy.len == vocab) argmaxSliceF32(lg_copy) else 0;
        self.prefix_clock += 1;
        self.prefix_slots[victim] = .{
            .tokens = toks,
            .first_logits = lg_copy,
            .first_argmax = first_am,
            .has_first_argmax = (lg_copy.len == vocab),
            .first_top64 = .{},
            .header_tokens = @splat(0),
            .header_argmax = @splat(0),
            .header_top64 = @splat(.{}),
            .header_logits = &.{},
            .header_len = 0,
            .header_raw_unscaled = false,
            .top64_ready = false,
            .snap = snap,
            .df_ckpt_slot = df_ckpt,
            .last_used = self.prefix_clock,
            .valid = true,
        };
        return victim;
    }

    const BatchPrefixSaveItem = struct {
        batch_slot_idx: usize,
        prompt_prefix: []const u32,
        swa_valid_from: usize,
        has_df_state: bool,
        protected_a: ?usize = null,
        protected_b: ?usize = null,
    };

    /// Saves up to `MAX_BATCH_SLOTS` finished batch slots' KV caches + DFlash-2 checkpoints
    /// into the engine's prefix cache using ONE coalesced `BlitEncoder` CommandBuffer!
    /// Never evicts or overwrites any prefix slot marked in `protected_mask`.
    fn savePrefixSlotsFromBatchSlots(
        self: *MuseServeEngine,
        items: []const BatchPrefixSaveItem,
        protected_mask: u16,
    ) void {
        if (items.len == 0) return;
        if (items.len == 1) {
            const it = items[0];
            _ = self.savePrefixSlotFromBatchSlotProtected(
                it.batch_slot_idx,
                it.prompt_prefix,
                null,
                it.swa_valid_from,
                it.has_df_state,
                it.protected_a,
                it.protected_b,
                protected_mask,
            );
            return;
        }

        const PendingEnc = struct {
            item_idx: usize,
            victim: usize,
            snap: muse.MusePrefixSnapshot,
            df_ckpt_encoded: bool,
        };

        var enc_list: [MAX_BATCH_SLOTS]PendingEnc = undefined;
        var n_enc: usize = 0;
        var reserved_mask: u16 = protected_mask;

        var cb = self.device.beginCommandBuffer() catch return;
        defer cb.deinit();
        var blit = cb.beginBlitEncoder() catch return;
        var blit_ended = false;
        defer if (!blit_ended) blit.end();

        for (items, 0..) |it, idx| {
            if (it.prompt_prefix.len < 32) continue;
            // Validate batch-slot length BEFORE evicting any prefix slot or encoding GPU blits!
            if (self.session.batchSlotPos(it.batch_slot_idx) != it.prompt_prefix.len) continue;
            if (self.findExactPrefixSlot(it.prompt_prefix)) |existing| {
                self.prefix_clock += 1;
                self.prefix_slots[existing].last_used = self.prefix_clock;
                continue;
            }
            const est_bytes = self.estimateSnapshotGpuBytes(it.prompt_prefix.len);
            if (est_bytes > self.max_prefix_cache_gpu_bytes) continue;

            var pending_gpu: u64 = 0;
            for (enc_list[0..n_enc]) |*pe| pending_gpu += pe.snap.gpuBytes();
            while (self.prefixCacheGpuBytes() + pending_gpu + est_bytes > self.max_prefix_cache_gpu_bytes) {
                var ev_victim: ?usize = null;
                var oldest_ev: u64 = std.math.maxInt(u64);
                for (&self.prefix_slots, 0..) |*sl, si| {
                    if (!sl.valid) continue;
                    if ((reserved_mask & (@as(u16, 1) << @intCast(si))) != 0) continue;
                    if ((it.protected_a != null and si == it.protected_a.?) or (it.protected_b != null and si == it.protected_b.?)) continue;
                    if (sl.last_used < oldest_ev) {
                        oldest_ev = sl.last_used;
                        ev_victim = si;
                    }
                }
                if (ev_victim) |v| {
                    self.prefix_slots[v].deinit(self.allocator);
                    self.prefix_evictions += 1;
                } else break;
            }
            if (self.prefixCacheGpuBytes() + pending_gpu + est_bytes > self.max_prefix_cache_gpu_bytes) continue;

            var victim: ?usize = null;
            var oldest_ts: u64 = std.math.maxInt(u64);
            for (&self.prefix_slots, 0..) |*sl, si| {
                if ((reserved_mask & (@as(u16, 1) << @intCast(si))) != 0) continue;
                if (!sl.valid) {
                    victim = si;
                    break;
                }
                if ((it.protected_a != null and si == it.protected_a.?) or (it.protected_b != null and si == it.protected_b.?)) continue;
                if (sl.last_used < oldest_ts) {
                    oldest_ts = sl.last_used;
                    victim = si;
                }
            }
            const v_slot = victim orelse continue;
            if (self.prefix_slots[v_slot].valid) {
                self.prefix_evictions += 1;
                self.prefix_slots[v_slot].deinit(self.allocator);
            }

            const snap = self.session.encodeSavePrefixSnapshotFromBatchSlot(
                it.batch_slot_idx,
                self.allocator,
                it.swa_valid_from,
                &blit,
            ) catch continue;
            var df_encoded = false;
            if (it.has_df_state) {
                if (self.df_session) |*ds| {
                    df_encoded = ds.encodeSavePrefixCheckpointFromBatchSlot(it.batch_slot_idx, v_slot, &blit) catch false;
                }
            }
            reserved_mask |= (@as(u16, 1) << @intCast(v_slot));
            enc_list[n_enc] = .{
                .item_idx = idx,
                .victim = v_slot,
                .snap = snap,
                .df_ckpt_encoded = df_encoded,
            };
            n_enc += 1;
        }

        blit.end();
        blit_ended = true;
        if (n_enc == 0) return;

        _ = cb.commitAndWait(null, "muse_batch_snap_save_coalesced") catch {
            for (enc_list[0..n_enc]) |*pe| pe.snap.deinit();
            return;
        };

        for (enc_list[0..n_enc]) |*pe| {
            const it = items[pe.item_idx];
            var df_ckpt: ?usize = null;
            if (pe.df_ckpt_encoded) {
                if (self.df_session) |*ds| {
                    ds.finishSavePrefixCheckpointFromBatchSlot(pe.victim);
                    if (ds.prefixCheckpointPosAt(pe.victim)) |ck_pos| {
                        if (ck_pos == pe.snap.pos) df_ckpt = pe.victim;
                    }
                }
            }
            const toks = self.allocator.dupe(u32, it.prompt_prefix) catch {
                pe.snap.deinit();
                continue;
            };
            self.prefix_clock += 1;
            self.prefix_slots[pe.victim] = .{
                .tokens = toks,
                .first_logits = &.{},
                .first_argmax = 0,
                .has_first_argmax = false,
                .first_top64 = .{},
                .header_tokens = @splat(0),
                .header_argmax = @splat(0),
                .header_top64 = @splat(.{}),
                .header_logits = &.{},
                .header_len = 0,
                .header_raw_unscaled = false,
                .top64_ready = false,
                .snap = pe.snap,
                .df_ckpt_slot = df_ckpt,
                .last_used = self.prefix_clock,
                .valid = true,
            };
        }
    }

    fn finalizePrefixSlotHeader(self: *MuseServeEngine, slot_idx: usize) void {
        if (slot_idx >= MAX_PREFIX_SLOTS) return;
        const sl = &self.prefix_slots[slot_idx];
        if (!sl.valid or sl.top64_ready) return;
        const mc = &self.weights.config;
        const vocab = mc.vocab_size;
        if (sl.first_logits.len == vocab and !sl.first_top64.valid) {
            sl.first_top64 = buildCachedTop64Row(sl.first_logits);
        }
        if (sl.header_len > 0 and sl.header_logits.len >= sl.header_len * vocab) {
            if (sl.header_raw_unscaled) {
                for (sl.header_logits[0 .. sl.header_len * vocab]) |*lv| {
                    lv.* = muse.session.applyMuseLogitPostF32(lv.*, mc.output_multiplier, mc.final_logit_softcapping);
                }
                sl.header_raw_unscaled = false;
            }
            for (0..sl.header_len) |hi| {
                const row = sl.header_logits[hi * vocab .. (hi + 1) * vocab];
                sl.header_argmax[hi] = argmaxSliceF32(row);
                sl.header_top64[hi] = buildCachedTop64Row(row);
            }
            sl.header_argmax_valid_len = sl.header_len;
        }
        sl.top64_ready = true;
    }

    inline fn maskIsUnconstrained(mask: anytype, model_vocab: usize) bool {
        const m = mask orelse return true;
        return m.isUnconstrained() and m.vocab.vocab_size >= model_vocab;
    }

    fn sampleCachedPrefixRow(
        self: *MuseServeEngine,
        row_logits: []const f32,
        cached_argmax: u32,
        cached_top64: *const CachedTop64Row,
        sampler: *generation.Sampler,
        spec_rng: *generation.SplitMix64,
        pen_state: *const generation.TokenPenaltyState,
        req: Q38pRunRequest,
        sparse_scratch: *std.ArrayList(speculative.SparseProb),
    ) !struct { tok: u32, logprob: ?generation.TokenLogprob } {
        const fast_elig = (maskIsUnconstrained(req.mask, self.weights.config.vocab_size) and !req.return_logprobs and !req.sampling.hasPenalties());
        if (fast_elig and req.sampling.mode == .greedy) {
            return .{ .tok = cached_argmax, .logprob = null };
        }
        if (fast_elig and
            req.sampling.mode != .greedy and
            req.sampling.seed == 0 and
            cached_top64.canSatisfySampling(req.sampling))
        {
            const cap_k: usize = @min(@as(usize, cached_top64.stored_k), cached_top64.ids.len);
            const slice_k: usize = if (req.sampling.top_k) |tk| @min(tk, cap_k) else cap_k;
            if (try speculative.tryBuildSparseSupportFromTopKWithSumExp(
                self.allocator,
                cached_top64.ids[0..slice_k],
                cached_top64.vals[0..slice_k],
                0,
                cached_top64.sum_exp,
                req.sampling,
                sparse_scratch,
            )) {
                return .{
                    .tok = speculative.sampleFromSparse(sparse_scratch.items, spec_rng.nextUnitF64()),
                    .logprob = null,
                };
            }
        }
        const fallback = try self.sampleFromLogits(row_logits, sampler, pen_state, req);
        return .{ .tok = fallback.tok, .logprob = fallback.logprob };
    }

    fn isStop(self: *const MuseServeEngine, req: Q38pRunRequest, tok: u32, emitted_before_this: usize) bool {
        if (emitted_before_this < req.min_tokens) return false;
        if (req.isStopTokenId(tok, emitted_before_this)) return true;
        if (req.ignore_eos) return false;
        return self.weights.config.isStopToken(tok);
    }

    fn sampleFromLogits(
        self: *MuseServeEngine,
        raw_logits: []const f32,
        sampler: *generation.Sampler,
        pen_state: *const generation.TokenPenaltyState,
        req: Q38pRunRequest,
    ) !struct { tok: u32, logprob: ?generation.TokenLogprob } {
        const vocab = self.weights.config.vocab_size;
        const logits_slice = raw_logits[0..vocab];
        const proc_opt: ?generation.LogitProcessor = if (req.mask) |m| m.logitProcessor() else null;
        const tok = try sampler.sampleFull(self.allocator, logits_slice, pen_state, proc_opt);
        const lp: ?generation.TokenLogprob = if (req.return_logprobs)
            try generation.computeTokenLogprobs(logits_slice, tok, req.top_logprobs)
        else
            null;
        return .{ .tok = tok, .logprob = lp };
    }

    fn noteLivePosAdvance(self: *MuseServeEngine, new_pos: usize) void {
        const min_valid = new_pos -| self.session.swa_cap;
        if (min_valid > self.live_swa_valid_from) {
            self.live_swa_valid_from = min_valid;
        }
    }

    fn canLiveRollbackTo(self: *const MuseServeEngine, target_pos: usize) bool {
        if (target_pos > self.session.pos) return false;
        const win_start = target_pos -| self.weights.config.sliding_window;
        return win_start >= self.live_swa_valid_from;
    }

    fn seedSuffixDrafter(
        self: *MuseServeEngine,
        prompt: []const u32,
        extra_toks: []const u32,
    ) !void {
        // Always reset per request so prior independent requests never leak generated spans
        // into a subsequent request's SAM (preserving 100% byte-exact determinism across repeats).
        self.suffix_drafter.resetAll();
        const seed_start = prompt.len -| SUFFIX_MAX_PROMPT_SEED;
        const prompt_tail = prompt[seed_start..];
        try self.suffix_drafter.appendTokens(prompt_tail);
        if (extra_toks.len > 0) {
            try self.suffix_drafter.appendTokens(extra_toks);
        }
    }

    const PrefillBalancedOut = struct {
        logits: []const f32,
        argmax_tok: u32 = 0,
        has_argmax_tok: bool = false,
        has_logits: bool = true,
        first_top64: CachedTop64Row = .{},
        deferred_df_tap_off: usize = 0,
        deferred_df_tail_cnt: usize = 0,
        used_spec_hdr: bool = false,
        spec_proposed_h: usize = 0,
        spec_accepted_h: usize = 0,
        spec_tokens: [MAX_SPEC_PREFILL_HEADER]u32 = @splat(0),
        spec_hdr_argmax: [MAX_SPEC_PREFILL_HEADER]u32 = @splat(0),
        spec_has_hdr_argmax: bool = false,
        spec_hdr_top64: [MAX_SPEC_PREFILL_HEADER]CachedTop64Row = @splat(.{}),
        spec_has_hdr_top64: bool = false,
        spec_bonus_tok: u32 = 0,
    };

    fn prefillBalancedWithDFlash2OnSession(
        self: *MuseServeEngine,
        sess: *muse.MuseMetalSession,
        track_live_swa: bool,
        tokens: []const u32,
        df_opt: ?*qwen38.dflash2.DFlash2MetalSession,
        greedy_fast: bool,
        spec_hdr: []const u32,
        stoch_sumexp_cfg: ?generation.SamplingConfig,
        spec_rng: ?*generation.SplitMix64,
        defer_last_df_ingest: bool,
    ) !PrefillBalancedOut {
        if (tokens.len == 0) return error.EmptyPrompt;
        const mc = &self.weights.config;
        const can_spec_hdr = comptime has_muse_prefill_chunk_verify;
        const use_spec_hdr = can_spec_hdr and
            spec_hdr.len > 0 and
            spec_hdr.len <= MAX_SPEC_PREFILL_HEADER and
            (greedy_fast or (stoch_sumexp_cfg != null and spec_rng != null)) and
            (sess.pos + tokens.len + spec_hdr.len <= sess.max_seq) and
            (1 + spec_hdr.len <= sess.max_batch_verify_rows);
        const h_len: usize = if (use_spec_hdr) spec_hdr.len else 0;

        try sess.ensureGlobalKvCapacity(sess.pos + tokens.len + h_len);
        const saved_taps = sess.num_tap_layers;
        defer sess.num_tap_layers = saved_taps;
        const keep_from: usize = if (df_opt) |df| (tokens.len -| df.ring_cap) else tokens.len;

        const max_last_prompt: usize = if (h_len > 0) @min(sess.max_batch, self.batch_tok_flat.len) -| h_len else sess.max_batch;
        const single_chunk = (tokens.len <= max_last_prompt);

        var off: usize = 0;
        var out = PrefillBalancedOut{
            .logits = &.{},
            .has_logits = !greedy_fast and !use_spec_hdr,
        };

        while (off < tokens.len) {
            const rem = tokens.len - off;
            const take: usize = if (single_chunk)
                rem
            else if (rem <= max_last_prompt)
                rem
            else blk: {
                const cap = if (rem <= sess.max_batch + max_last_prompt and h_len > 0)
                    @min(sess.max_batch, rem -| @min(rem - 1, max_last_prompt))
                else
                    sess.max_batch;
                break :blk q4_backend.nextBalancedChunkLen(rem, @max(@as(usize, 1), cap));
            };
            const chunk_end = off + take;
            const is_last = (chunk_end == tokens.len);
            const want_taps = (df_opt != null and (chunk_end > keep_from or (is_last and h_len > 0)));
            sess.num_tap_layers = if (want_taps) saved_taps else 0;

            if (!is_last) {
                if (!want_taps) {
                    try sess.prefillChunkAsync(tokens[off..chunk_end]);
                } else {
                    _ = try sess.prefillChunk(tokens[off..chunk_end], false);
                }
                if (track_live_swa) self.noteLivePosAdvance(sess.pos);
                if (df_opt) |df| {
                    if (chunk_end > keep_from) {
                        const skip_in_chunk = keep_from -| off;
                        if (skip_in_chunk > 0) df.advanceContextLen(skip_in_chunk);
                        const tail_cnt = chunk_end - @max(off, keep_from);
                        if (sess.tappedHiddenTailRange(tail_cnt)) |tap_slice| {
                            try df.ingestTargetContextGpu(tap_slice, tail_cnt, false);
                        }
                    } else {
                        df.advanceContextLen(take);
                    }
                }
            } else if (use_spec_hdr and take + h_len <= @min(sess.max_batch, self.batch_tok_flat.len)) {
                const base_pos_after_prompt = sess.pos + take;
                @memcpy(self.batch_tok_flat[0..take], tokens[off..chunk_end]);
                @memcpy(self.batch_tok_flat[take .. take + h_len], spec_hdr[0..h_len]);
                const combined = self.batch_tok_flat[0 .. take + h_len];
                const verify_rows = 1 + h_len;

                var accepted_h: usize = 0;
                var bonus_tok: u32 = 0;
                if (greedy_fast) {
                    const target_toks = try sess.prefillChunkVerifyGreedy(combined, verify_rows);
                    out.argmax_tok = target_toks[0];
                    out.has_argmax_tok = true;
                    while (accepted_h < h_len and target_toks[accepted_h] == spec_hdr[accepted_h]) : (accepted_h += 1) {}
                    bonus_tok = target_toks[accepted_h];
                    if (accepted_h > 0) {
                        @memcpy(out.spec_hdr_argmax[0..accepted_h], target_toks[1 .. 1 + accepted_h]);
                        out.spec_has_hdr_argmax = true;
                    }
                } else {
                    const sc = stoch_sumexp_cfg.?;
                    const tk_res = try sess.prefillChunkVerifyTopKWithSumExp(
                        combined,
                        verify_rows,
                        muse.metal_kernels.TOPK_SPLITV_MAX_K,
                        sc.temperature,
                    );
                    const tk_k = tk_res.top_k;
                    const row0_lg = if (tk_res.logits.len >= mc.vocab_size) tk_res.logits[0..mc.vocab_size] else &.{};
                    if (extractArgmaxFromTopKStatsRow(tk_res.ids[0..tk_k], tk_res.flags[0], row0_lg, mc.vocab_size)) |am0| {
                        out.argmax_tok = am0;
                        out.has_argmax_tok = true;
                    }
                    out.first_top64 = buildCachedTop64RowFromTopKStats(
                        tk_res.ids[0..tk_k],
                        tk_res.vals[0..tk_k],
                        tk_res.flags[0],
                        tk_res.sum_exp[0],
                        sc.temperature,
                    );
                    const vo = try verifyMuseSparseStochasticFromTopKWithSumExpScratch(
                        self.allocator,
                        spec_hdr[0..h_len],
                        null,
                        tk_res.ids,
                        tk_res.vals,
                        tk_res.flags,
                        tk_res.sum_exp,
                        tk_k,
                        tk_res.logits,
                        mc.vocab_size,
                        tk_res.raw_logits_unscaled,
                        mc.output_multiplier,
                        mc.final_logit_softcapping,
                        sc,
                        spec_rng.?,
                        &self.sparse_verify_scratch,
                    );
                    accepted_h = vo.accepted_count;
                    bonus_tok = vo.next_token;
                    if (accepted_h > 0) {
                        var all_hdr_am = true;
                        var any_hdr_t64 = false;
                        for (0..accepted_h) |hi| {
                            const row_off = (1 + hi) * tk_k;
                            const lg_off = (1 + hi) * mc.vocab_size;
                            const row_lg = if (tk_res.logits.len >= lg_off + mc.vocab_size) tk_res.logits[lg_off .. lg_off + mc.vocab_size] else &.{};
                            if (extractArgmaxFromTopKStatsRow(tk_res.ids[row_off .. row_off + tk_k], tk_res.flags[1 + hi], row_lg, mc.vocab_size)) |am_h| {
                                out.spec_hdr_argmax[hi] = am_h;
                            } else {
                                all_hdr_am = false;
                            }
                            out.spec_hdr_top64[hi] = buildCachedTop64RowFromTopKStats(
                                tk_res.ids[row_off .. row_off + tk_k],
                                tk_res.vals[row_off .. row_off + tk_k],
                                tk_res.flags[1 + hi],
                                tk_res.sum_exp[1 + hi],
                                sc.temperature,
                            );
                            if (out.spec_hdr_top64[hi].valid) any_hdr_t64 = true;
                        }
                        out.spec_has_hdr_argmax = all_hdr_am;
                        out.spec_has_hdr_top64 = any_hdr_t64;
                    }
                }

                if (track_live_swa) self.noteLivePosAdvance(sess.pos);
                sess.rollbackTo(base_pos_after_prompt + accepted_h);

                out.used_spec_hdr = true;
                out.spec_proposed_h = h_len;
                out.spec_accepted_h = accepted_h;
                if (accepted_h > 0) @memcpy(out.spec_tokens[0..accepted_h], spec_hdr[0..accepted_h]);
                out.spec_bonus_tok = bonus_tok;

                if (df_opt) |df| {
                    const skip_in_chunk = keep_from -| off;
                    if (skip_in_chunk > 0) df.advanceContextLen(skip_in_chunk);
                    const prompt_taps_in_chunk = chunk_end - @max(off, keep_from);
                    const total_valid_taps = prompt_taps_in_chunk + accepted_h;
                    const tap_off = take - prompt_taps_in_chunk;
                    if (total_valid_taps > 0) {
                        if (defer_last_df_ingest and total_valid_taps <= df.max_ctx_chunk) {
                            out.deferred_df_tap_off = tap_off;
                            out.deferred_df_tail_cnt = total_valid_taps;
                        } else if (sess.batchSlotTappedSlice(tap_off, total_valid_taps)) |tap_slice| {
                            try df.ingestTargetContextGpu(tap_slice, total_valid_taps, false);
                        }
                    }
                }
            } else {
                if (greedy_fast) {
                    out.argmax_tok = try sess.prefillChunkGreedy(tokens[off..chunk_end]);
                    out.has_argmax_tok = true;
                    out.has_logits = false;
                } else {
                    if (try sess.prefillChunk(tokens[off..chunk_end], true)) |lg| {
                        out.logits = lg;
                        out.has_logits = true;
                    }
                }
                if (track_live_swa) self.noteLivePosAdvance(sess.pos);
                if (df_opt) |df| {
                    if (chunk_end > keep_from) {
                        const skip_in_chunk = keep_from -| off;
                        if (skip_in_chunk > 0) df.advanceContextLen(skip_in_chunk);
                        const tail_cnt = chunk_end - @max(off, keep_from);
                        const tap_off = take - tail_cnt;
                        if (defer_last_df_ingest and tail_cnt <= df.max_ctx_chunk) {
                            out.deferred_df_tap_off = tap_off;
                            out.deferred_df_tail_cnt = tail_cnt;
                        } else if (sess.batchSlotTappedSlice(tap_off, tail_cnt)) |tap_slice| {
                            try df.ingestTargetContextGpu(tap_slice, tail_cnt, false);
                        }
                    } else {
                        df.advanceContextLen(take);
                    }
                }
            }
            off += take;
        }
        return out;
    }

    fn prefillBalancedWithDFlash2(
        self: *MuseServeEngine,
        tokens: []const u32,
        df_opt: ?*qwen38.dflash2.DFlash2MetalSession,
        greedy_fast: bool,
        defer_last_df_ingest: bool,
    ) !PrefillBalancedOut {
        return self.prefillBalancedWithDFlash2OnSession(
            &self.session,
            true,
            tokens,
            df_opt,
            greedy_fast,
            &.{},
            null,
            null,
            defer_last_df_ingest,
        );
    }

    fn longestValidMainPrefixLen(self: *const MuseServeEngine) usize {
        var best: usize = if (self.committed_valid) self.committed_tokens.items.len else 0;
        for (&self.prefix_slots) |*sl| {
            if (sl.valid and sl.tokens.len > best) best = sl.tokens.len;
        }
        return best;
    }

    fn bestMainPrefixMatchLen(self: *const MuseServeEngine, prompt: []const u32) usize {
        var best: usize = if (self.committed_valid and self.committed_tokens.items.len > 0)
            commonPrefixLen(self.committed_tokens.items, prompt)
        else
            0;
        for (&self.prefix_slots) |*sl| {
            if (!sl.valid or sl.tokens.len == 0) continue;
            const c = commonPrefixLen(sl.tokens, prompt);
            if (c > best) best = c;
        }
        return best;
    }

    fn isShortSidecarPrompt(self: *const MuseServeEngine, prompt: []const u32) bool {
        const main_len = self.longestValidMainPrefixLen();
        if (main_len < q38p_backend.GUEST_MIN_MAIN_PREFIX) return false;
        const guest_cap: usize = @min(self.config.guest_max_seq, self.config.max_context_tokens);
        if (prompt.len >= guest_cap) return false;
        if (prompt.len > q38p_backend.GUEST_MAX_PROMPT_TOKENS) return false;
        if (prompt.len * 2 > main_len) return false;
        const match_len = self.bestMainPrefixMatchLen(prompt);
        return match_len < q38p_backend.GUEST_MAX_SHARED_PREFIX and match_len * 4 < main_len;
    }

    fn shouldUseGuestScope(self: *const MuseServeEngine, req: Q38pRunRequest, muse_images: []const muse.MusePreprocessedImage) bool {
        if (muse_images.len > 0) return false;
        return self.isShortSidecarPrompt(req.prompt);
    }

    fn ensureGuestSession(self: *MuseServeEngine) !*muse.MuseMetalSession {
        const guest_max_seq: usize = @max(
            @as(usize, 64),
            @min(self.config.guest_max_seq, self.config.max_context_tokens),
        );
        if (self.guest_session == null) {
            var sess_cfg = muse.MuseSessionConfig{
                .max_seq = guest_max_seq,
                .max_prefill_chunk = @min(self.config.prefill_chunk, @as(usize, 1024)),
                .max_verify_tokens = self.session.session_cfg.max_verify_tokens,
                .kv_precision = if (self.config.resolvedKvFormat() == .f32) .f32 else .i8,
            };
            if (comptime @hasField(muse.MuseSessionConfig, "kv_format")) {
                sess_cfg.kv_format = self.config.resolvedKvFormat();
            }
            self.guest_session = try muse.MuseMetalSession.init(
                self.allocator,
                self.device,
                &self.muse_k,
                &self.int8_k,
                &self.weights,
                sess_cfg,
            );
            const live_df_ptr: ?*const qwen38.dflash2.DFlash2MetalWeights = if (self.external_df_weights) |*e|
                e
            else if (self.weights.dflash2) |*emb|
                emb
            else
                null;
            if (live_df_ptr) |dfw| {
                try self.guest_session.?.setTapLayers(dfw.config.targetLayers());
            }
        }
        if (self.df_session != null and self.guest_df_session == null) {
            const dfw: *const qwen38.dflash2.DFlash2MetalWeights = if (self.external_df_weights) |*e|
                e
            else
                &self.weights.dflash2.?;
            self.guest_df_session = try qwen38.dflash2.DFlash2MetalSession.init(
                self.allocator,
                self.device,
                &self.photon_k.?,
                &self.q38_k.?,
                &self.int8_k,
                &self.df_kernels.?,
                dfw,
                .{
                    .max_ctx_chunk = 256,
                    .block_size_override = dflash2BlockSizeOverride(dfw.config),
                    .allocate_logits_buffer = true,
                },
            );
        }
        if ((self.config.draft_mode == .suffix or self.config.draft_mode == .cascade) and self.guest_suffix_drafter == null) {
            self.guest_suffix_drafter = try suffix_draft.AdaptiveSuffixDrafter.init(self.allocator, MUSE_GUEST_SUFFIX_CONFIG);
        }
        return &self.guest_session.?;
    }

    fn runGuestRequest(self: *MuseServeEngine, req: Q38pRunRequest) !Q38pRunOutcome {
        const gs = try self.ensureGuestSession();
        gs.reset();
        const mc = &self.weights.config;
        const gdf_ptr: ?*qwen38.dflash2.DFlash2MetalSession = if (self.guest_df_session != null) &self.guest_df_session.? else null;
        if (gdf_ptr) |gds| gds.resetLiveContext();

        // Borrow the main DFlash-2 session's prewarmed Q2 lm_head + Q4 body caches for the duration
        // of this single-threaded guest request (zero duplicate 420 MB alloc/quant stall!).
        const borrowed_flm = (self.df_session != null and gdf_ptr != null and gdf_ptr.?.fast_lm_head == null and self.df_session.?.fast_lm_head != null);
        if (borrowed_flm) {
            gdf_ptr.?.fast_lm_head = self.df_session.?.fast_lm_head;
            self.df_session.?.fast_lm_head = null;
        }
        defer if (borrowed_flm) {
            self.df_session.?.fast_lm_head = gdf_ptr.?.fast_lm_head;
            gdf_ptr.?.fast_lm_head = null;
        };
        const borrowed_q4 = (self.df_session != null and gdf_ptr != null and gdf_ptr.?.q4_body == null and self.df_session.?.q4_body != null);
        if (borrowed_q4) {
            gdf_ptr.?.q4_body = self.df_session.?.q4_body;
            self.df_session.?.q4_body = null;
        }
        defer if (borrowed_q4) {
            self.df_session.?.q4_body = gdf_ptr.?.q4_body;
            gdf_ptr.?.q4_body = null;
        };

        var sampler = try generation.Sampler.init(req.sampling);
        var spec_rng = generation.SplitMix64.init(req.sampling.seed);
        var pen_state = generation.TokenPenaltyState{};
        defer pen_state.deinit(self.allocator);
        if (req.sampling.hasPenalties()) {
            try pen_state.recordPromptTokens(self.allocator, req.prompt);
        }

        const greedy = (req.sampling.mode == .greedy);
        const has_penalties = req.sampling.hasPenalties();
        const seeded_stochastic = (!greedy and req.sampling.seed != 0);
        const fast_greedy_req = (greedy and !has_penalties and maskIsUnconstrained(req.mask, mc.vocab_size) and !req.return_logprobs);
        const fast_stoch_sumexp_req = (!greedy and !seeded_stochastic and !has_penalties and !req.return_logprobs and
            maskIsUnconstrained(req.mask, mc.vocab_size) and isFastStochTopKStatsSampling(req.sampling));

        const spec_hdr_opt: []const u32 = if (req.mask == null and req.max_new_tokens >= 2 and (fast_greedy_req or fast_stoch_sumexp_req)) blk: {
            const raw_hdr = self.channel_header_cache.lookup(req.prompt) orelse break :blk &.{};
            const max_h = @min(raw_hdr.len, req.max_new_tokens - 1);
            break :blk raw_hdr[0..max_h];
        } else &.{};

        const po = try self.prefillBalancedWithDFlash2OnSession(
            gs,
            false,
            req.prompt,
            gdf_ptr,
            fast_greedy_req,
            spec_hdr_opt,
            if (fast_stoch_sumexp_req) req.sampling else null,
            if (fast_stoch_sumexp_req) &spec_rng else null,
            true,
        );
        if (req.max_new_tokens == 0) {
            return .{ .tokens_emitted = 0, .cached_prompt_tokens = 0, .stop_reason = .max_tokens };
        }

        var first_obs_buf: [MAX_SPEC_PREFILL_HEADER]u32 = @splat(0);
        var first_obs_len: usize = 0;
        var replay_burst: [MAX_SPEC_PREFILL_HEADER + 1]u32 = undefined;
        var replay_len: usize = 0;
        var cur_tok: u32 = 0;
        var emitted: usize = 0;
        var pending_df_ingest_off: usize = po.deferred_df_tap_off;
        var pending_df_ingest_n: usize = po.deferred_df_tail_cnt;

        if (po.used_spec_hdr) {
            self.spec_proposed += po.spec_proposed_h;
            var hit_eos = false;
            var stop_in_hdr = false;
            var emitted_hdr: usize = 0;
            for (0..po.spec_accepted_h) |hi| {
                const tok = po.spec_tokens[hi];
                if (self.isStop(req, tok, emitted + replay_len)) {
                    hit_eos = true;
                    stop_in_hdr = true;
                    break;
                }
                replay_burst[replay_len] = tok;
                replay_len += 1;
                emitted_hdr += 1;
                if (first_obs_len < MAX_SPEC_PREFILL_HEADER) {
                    first_obs_buf[first_obs_len] = tok;
                    first_obs_len += 1;
                }
                if (req.mask) |m| m.advanceToken(tok);
                cur_tok = tok;
                if (emitted + replay_len >= req.max_new_tokens) {
                    stop_in_hdr = true;
                    break;
                }
            }
            if (!stop_in_hdr) {
                if (self.isStop(req, po.spec_bonus_tok, emitted + replay_len)) {
                    hit_eos = true;
                } else if (emitted + replay_len < req.max_new_tokens) {
                    replay_burst[replay_len] = po.spec_bonus_tok;
                    replay_len += 1;
                    if (first_obs_len < MAX_SPEC_PREFILL_HEADER) {
                        first_obs_buf[first_obs_len] = po.spec_bonus_tok;
                        first_obs_len += 1;
                    }
                    if (req.mask) |m| m.advanceToken(po.spec_bonus_tok);
                    cur_tok = po.spec_bonus_tok;
                }
            }
            self.spec_accepted += emitted_hdr;
            self.channel_header_cache.recordSpecOutcome(
                req.prompt,
                po.spec_proposed_h,
                po.spec_accepted_h,
                first_obs_buf[0..first_obs_len],
                mc.vocab_size,
            );
            if (emitted_hdr < po.spec_accepted_h) {
                const target_pos = req.prompt.len + emitted_hdr;
                gs.rollbackTo(target_pos);
                if (pending_df_ingest_n > 0) {
                    pending_df_ingest_n = pending_df_ingest_n -| (po.spec_accepted_h - emitted_hdr);
                } else if (gdf_ptr) |gds| {
                    if (gds.ctx_len > target_pos) {
                        if (gds.ctx_len <= gds.ring_cap) {
                            gds.ctx_len = target_pos;
                            gds.stashed_tap_count = 0;
                            gds.undo_base_ctx_len = null;
                            gds.undo_count = 0;
                        } else {
                            gds.resetLiveContext();
                        }
                    }
                }
            }
            if (replay_len > 0) {
                try req.emitter.pushBatch(replay_burst[0..replay_len], null);
                emitted += replay_len;
                self.total_tokens_emitted += replay_len;
            }
            if (hit_eos or emitted >= req.max_new_tokens) {
                return .{
                    .tokens_emitted = emitted,
                    .cached_prompt_tokens = 0,
                    .stop_reason = if (hit_eos) .eos else .max_tokens,
                };
            }
        } else {
            var first_lp: ?generation.TokenLogprob = null;
            if (!po.has_logits) {
                cur_tok = po.argmax_tok;
            } else {
                const first = try self.sampleFromLogits(po.logits, &sampler, &pen_state, req);
                cur_tok = first.tok;
                first_lp = first.logprob;
            }
            if (self.isStop(req, cur_tok, 0)) {
                return .{ .tokens_emitted = 0, .cached_prompt_tokens = 0, .stop_reason = .eos };
            }
            try req.emitter.push(cur_tok, first_lp);
            if (req.mask) |m| m.advanceToken(cur_tok);
            if (has_penalties) try pen_state.recordGeneratedToken(self.allocator, cur_tok);
            replay_burst[0] = cur_tok;
            replay_len = 1;
            first_obs_buf[0] = cur_tok;
            first_obs_len = 1;
            emitted = 1;
            self.total_tokens_emitted += 1;
        }

        const use_suffix = (self.config.draft_mode == .suffix or self.config.draft_mode == .cascade) and self.guest_suffix_drafter != null;
        var suffix_seeded = false;
        if (use_suffix and gdf_ptr == null) {
            const gsuf = &self.guest_suffix_drafter.?;
            gsuf.resetAll();
            const seed_start = req.prompt.len -| SUFFIX_MAX_PROMPT_SEED;
            try gsuf.appendTokens(req.prompt[seed_start..]);
            try gsuf.appendTokens(replay_burst[0..replay_len]);
            suffix_seeded = true;
        }

        var spec_toks_buf: [8]u32 = undefined;
        const special_toks = buildMuseSpecialTokens(
            mc,
            req.eos_token_id,
            if (gdf_ptr) |gds| gds.weights.config.mask_token_id else null,
            &spec_toks_buf,
        );
        var df_vocab_ctrl = qwen38.dflash2.AdaptiveDraftVocabController.init(mc.vocab_size, special_toks);
        df_vocab_ctrl.observePromptTail(req.prompt);
        for (replay_burst[0..replay_len]) |rt| df_vocab_ctrl.observeToken(rt);
        defer if (gdf_ptr) |gds| gds.setDraftVocabWindow(.full);

        var stop_reason: generation.StopReason = .max_tokens;
        const can_fast_greedy_base = (!req.return_logprobs and !has_penalties and greedy);
        const can_greedy_pen_spec_base = (req.mask == null and !req.return_logprobs and has_penalties and greedy);
        const can_stoch_spec_base = (!req.return_logprobs and !greedy and !seeded_stochastic and (req.mask == null or !has_penalties));
        const can_spec_base = ((can_fast_greedy_base or can_greedy_pen_spec_base or can_stoch_spec_base) and (gdf_ptr != null or use_suffix));
        const shared_ref = gs.sharedDFlash2Ref(&self.lm_head_view);
        var df_k_ctrl = MuseDFlash2VerifyKController{};
        var obs_recorded = po.used_spec_hdr;

        var pen_cache = if (has_penalties and req.mask == null and !req.return_logprobs)
            try IncrementalVerifyPenaltyCache.init(self.allocator, &pen_state, req.sampling)
        else
            IncrementalVerifyPenaltyCache{};
        defer pen_cache.deinit(self.allocator);
        const pen_row: []f32 = if (has_penalties and can_spec_base)
            try self.allocator.alloc(f32, mc.vocab_size)
        else
            &.{};
        defer if (pen_row.len > 0) self.allocator.free(pen_row);

        while (emitted < req.max_new_tokens) {
            if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                stop_reason = .cancelled;
                break;
            }
            if (gs.pos + 1 >= gs.max_seq) {
                stop_reason = .context_limit;
                break;
            }

            const step_mask_unconstrained = maskIsUnconstrained(req.mask, mc.vocab_size);
            const can_fast_greedy = can_fast_greedy_base and step_mask_unconstrained;
            const can_greedy_pen_spec = can_greedy_pen_spec_base and step_mask_unconstrained;
            const can_stoch_spec = can_stoch_spec_base and step_mask_unconstrained;
            const can_spec = can_spec_base and step_mask_unconstrained;
            const rem_ctx: usize = (gs.max_seq - 1) -| gs.pos -| 1;

            if (can_spec and emitted + 2 <= req.max_new_tokens and rem_ctx >= 1) {
                var verify_buf: [MAX_SUFFIX_VERIFY_TOKENS + 1]u32 = undefined;
                verify_buf[0] = cur_tok;
                var draft_len: usize = 0;
                var used_suffix = false;
                var used_dflash2 = false;
                var step_df_cap: usize = 0;
                var step_df_eff_dl: usize = 0;
                var step_df_res: qwen38.dflash2.DFlash2DraftResult = .{};

                if (use_suffix and suffix_seeded) {
                    const suf_cfg_cap: usize = if (self.config.draft_k >= 15)
                        MAX_SUFFIX_VERIFY_TOKENS - 1
                    else
                        self.config.draft_k;
                    const max_suf = @min(
                        @min(suf_cfg_cap, gs.session_cfg.max_verify_tokens - 1),
                        @min(req.max_new_tokens - emitted - 1, rem_ctx),
                    );
                    const min_suf: usize = if (gdf_ptr != null) df_k_ctrl.adaptiveCascadeMinSuffix(3) else 2;
                    if (max_suf >= @min(min_suf, @as(usize, 3))) {
                        const prop = self.guest_suffix_drafter.?.propose(max_suf);
                        if (prop.shouldUse() and (prop.len >= min_suf or (prop.warm_cursor_hit and prop.len >= 3))) {
                            const use_len: usize = if (prop.len > 15 and !(prop.confidence >= 0.75 or prop.warm_cursor_hit))
                                15
                            else
                                prop.len;
                            @memcpy(verify_buf[1 .. 1 + use_len], prop.slice()[0..use_len]);
                            draft_len = use_len;
                            used_suffix = true;
                        }
                    }
                }

                if (draft_len == 0) {
                    if (gdf_ptr) |gds| {
                        const df_cap = @min(
                            @min(self.config.draft_k, gs.session_cfg.max_verify_tokens - 1),
                            @min(gds.draftLen(), @min(req.max_new_tokens - emitted - 1, rem_ctx)),
                        );
                        step_df_cap = df_cap;
                        if (df_cap >= 1 and !df_k_ctrl.shouldSkipDraft()) {
                            const eff_dl = df_k_ctrl.draftLimit(df_cap);
                            step_df_eff_dl = eff_dl;
                            gds.setDraftVocabWindow(df_vocab_ctrl.currentWindow());
                            const samp_opt: ?generation.SamplingConfig = if (greedy) null else req.sampling;
                            const rng_opt: ?*generation.SplitMix64 = if (greedy) null else &spec_rng;
                            const t_df0 = metal.profiler.hostTimeNs();
                            step_df_res = if (pending_df_ingest_n > 0 or gds.stashed_tap_count > 0) blk: {
                                const tr = if (pending_df_ingest_n > 0)
                                    (gs.batchSlotTappedSlice(pending_df_ingest_off, pending_df_ingest_n) orelse metal.BufferSlice.whole(&gds.ctx_taps_buf))
                                else
                                    metal.BufferSlice.whole(&gds.ctx_taps_buf);
                                const r = try gds.ingestAndDraftStepWithLimit(tr, pending_df_ingest_n, cur_tok, shared_ref, samp_opt, rng_opt, eff_dl);
                                pending_df_ingest_n = 0;
                                pending_df_ingest_off = 0;
                                break :blk r;
                            } else try gds.draftStepWithLimit(cur_tok, shared_ref, samp_opt, rng_opt, eff_dl);
                            const t_df1 = metal.profiler.hostTimeNs();
                            if (t_df1 > t_df0) df_k_ctrl.observeDraftStepMs(@as(f64, @floatFromInt(t_df1 - t_df0)) / 1_000_000.0);

                            const avail_df = @min(step_df_res.len, eff_dl);
                            const k = if (!greedy and step_df_res.top_k > 0)
                                df_k_ctrl.resolveStochasticVerifyKForContext(&step_df_res, avail_df, gs.pos, eff_dl)
                            else
                                df_k_ctrl.resolveVerifyKForContext(step_df_res.slot_probs[0..avail_df], avail_df, gs.pos, eff_dl);
                            if (k > 0) {
                                @memcpy(verify_buf[1 .. 1 + k], step_df_res.slice()[0..k]);
                                draft_len = k;
                                used_dflash2 = true;
                            } else {
                                df_k_ctrl.recordEarlyExit(df_cap);
                            }
                        }
                    }
                }

                if (pending_df_ingest_n > 0) {
                    if (gdf_ptr) |gds| {
                        if (gs.batchSlotTappedSlice(pending_df_ingest_off, pending_df_ingest_n)) |tr| {
                            try gds.stashTargetContextGpu(tr, pending_df_ingest_n);
                        }
                    }
                    pending_df_ingest_n = 0;
                    pending_df_ingest_off = 0;
                }

                if (draft_len > 0) {
                    const saved_pos = gs.pos;
                    const verify_n = 1 + draft_len;
                    self.spec_proposed += draft_len;

                    var accepted: usize = 0;
                    var bonus_tok: u32 = 0;
                    var cpu_rec = false;
                    const t_v0 = metal.profiler.hostTimeNs();
                    if (can_fast_greedy) {
                        const toks = try gs.verifyTokensGreedy(verify_buf[0..verify_n]);
                        while (accepted < draft_len and toks[accepted] == verify_buf[1 + accepted]) : (accepted += 1) {}
                        bonus_tok = toks[accepted];
                    } else if (greedy) {
                        var draft_pen_buf: [muse.session.MAX_GPU_PENALTY_DRAFT]muse.metal_kernels.DraftPenEntry = undefined;
                        var draft_pen_len: usize = 0;
                        var mask_save = IncrementalVerifyPenaltyCache.MaskSave{};
                        const can_gpu_pen = pen_cache.entries.items.len <= muse.session.MAX_GPU_PENALTY_BASE and
                            pen_cache.prepareDraftEntries(verify_buf[1 .. 1 + draft_len], verify_n, &draft_pen_buf, &draft_pen_len, &mask_save);
                        defer pen_cache.restoreMasked(&mask_save);
                        if (can_gpu_pen) {
                            const pen_spec: muse.session.VerifyPenaltySpec = .{
                                .base_entries = pen_cache.entries.items,
                                .draft_entries = draft_pen_buf[0..draft_pen_len],
                                .rep_penalty = req.sampling.repetition_penalty,
                                .pres_penalty = req.sampling.presence_penalty,
                                .freq_penalty = req.sampling.frequency_penalty,
                            };
                            const toks = try gs.verifyTokensGreedyWithPenalties(verify_buf[0..verify_n], pen_spec);
                            while (accepted < draft_len and toks[accepted] == verify_buf[1 + accepted]) : (accepted += 1) {}
                            bonus_tok = toks[accepted];
                        } else {
                            const lg = try gs.verifyTokens(verify_buf[0..verify_n]);
                            const vo = try verifyGreedyWithPenalties(self.allocator, verify_buf[1 .. 1 + draft_len], lg, mc.vocab_size, req.sampling, &pen_state, pen_row);
                            accepted = vo.accepted_count;
                            bonus_tok = vo.next_token;
                            cpu_rec = true;
                        }
                    } else {
                        var sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                        const sparse_opt: ?[]const speculative.SparseDraftDist = if (used_dflash2 and step_df_res.top_k > 0) sblk: {
                            for (0..draft_len) |j| sparse_dists[j] = .{ .ids = step_df_res.topk_ids[j][0..step_df_res.top_k], .probs = step_df_res.topk_probs[j][0..step_df_res.top_k] };
                            break :sblk sparse_dists[0..draft_len];
                        } else null;
                        const exp_k: usize = req.sampling.top_k orelse 0;
                        const valid_exp_k = (exp_k >= 1 and exp_k <= muse.metal_kernels.TOPK_SPLITV_MAX_K);
                        const want_se = (!has_penalties and valid_exp_k and std.math.isFinite(req.sampling.temperature) and req.sampling.temperature > 0.0) or
                            (req.sampling.top_k == null and (req.sampling.top_p < 1.0 or req.sampling.min_p > 0.0));
                        const gk: usize = if (valid_exp_k) exp_k else if (want_se) muse.metal_kernels.TOPK_SPLITV_MAX_K else 0;
                        const pen_fits_base = !has_penalties or pen_cache.entries.items.len <= muse.session.MAX_GPU_PENALTY_BASE;
                        var can_gpu_topk = (((want_se and gk >= 1) or (!want_se and gk >= 2)) and pen_fits_base);

                        var draft_pen_buf: [muse.session.MAX_GPU_PENALTY_DRAFT]muse.metal_kernels.DraftPenEntry = undefined;
                        var draft_pen_len: usize = 0;
                        var mask_save = IncrementalVerifyPenaltyCache.MaskSave{};
                        var pen_spec_opt: ?muse.session.VerifyPenaltySpec = null;
                        if (can_gpu_topk and has_penalties) {
                            if (pen_cache.prepareDraftEntries(verify_buf[1 .. 1 + draft_len], verify_n, &draft_pen_buf, &draft_pen_len, &mask_save)) {
                                pen_spec_opt = .{
                                    .base_entries = pen_cache.entries.items,
                                    .draft_entries = draft_pen_buf[0..draft_pen_len],
                                    .rep_penalty = req.sampling.repetition_penalty,
                                    .pres_penalty = req.sampling.presence_penalty,
                                    .freq_penalty = req.sampling.frequency_penalty,
                                };
                            } else {
                                can_gpu_topk = false;
                            }
                        }
                        defer pen_cache.restoreMasked(&mask_save);

                        if (can_gpu_topk) {
                            const vo = if (want_se) blk: {
                                const r = try gs.verifyTokensTopKWithSumExp(verify_buf[0..verify_n], gk, req.sampling.temperature, pen_spec_opt);
                                break :blk try verifyMuseSparseStochasticFromTopKWithSumExpScratch(self.allocator, verify_buf[1 .. 1 + draft_len], sparse_opt, r.ids, r.vals, r.flags, r.sum_exp, r.top_k, r.logits, mc.vocab_size, r.raw_logits_unscaled, mc.output_multiplier, mc.final_logit_softcapping, req.sampling, &spec_rng, &self.sparse_verify_scratch);
                            } else blk: {
                                const r = try gs.verifyTokensTopK(verify_buf[0..verify_n], gk, pen_spec_opt);
                                break :blk try speculative.verifySparseStochasticFromTopK(self.allocator, verify_buf[1 .. 1 + draft_len], sparse_opt, r.ids, r.vals, r.flags, r.top_k, r.logits, mc.vocab_size, req.sampling, &spec_rng);
                            };
                            accepted = vo.accepted_count;
                            bonus_tok = vo.next_token;
                        } else {
                            const lg = try gs.verifyTokens(verify_buf[0..verify_n]);
                            const vo = if (has_penalties) pblk: {
                                cpu_rec = true;
                                break :pblk try verifySparseStochasticWithPenalties(self.allocator, verify_buf[1 .. 1 + draft_len], sparse_opt, lg, mc.vocab_size, req.sampling, &pen_state, pen_row, &spec_rng);
                            } else try speculative.verifySparseStochastic(self.allocator, verify_buf[1 .. 1 + draft_len], sparse_opt, lg, mc.vocab_size, req.sampling, &spec_rng);
                            accepted = vo.accepted_count;
                            bonus_tok = vo.next_token;
                        }
                    }
                    const t_v1 = metal.profiler.hostTimeNs();
                    if (t_v1 > t_v0) df_k_ctrl.observeVerifyStepMs(verify_n, @as(f64, @floatFromInt(t_v1 - t_v0)) / 1_000_000.0);

                    var burst: [MAX_SUFFIX_VERIFY_TOKENS + 1]u32 = undefined;
                    var blen: usize = 0;
                    var emitted_drafts: usize = 0;
                    var hit_eos = false;
                    var stop_in_drafts = false;
                    var hit_mask_constrained = false;
                    for (0..accepted) |ai| {
                        const tt = verify_buf[1 + ai];
                        if (self.isStop(req, tt, emitted + blen)) {
                            hit_eos = true;
                            stop_in_drafts = true;
                            break;
                        }
                        burst[blen] = tt;
                        blen += 1;
                        emitted_drafts += 1;
                        if (first_obs_len < MAX_SPEC_PREFILL_HEADER) {
                            first_obs_buf[first_obs_len] = tt;
                            first_obs_len += 1;
                        }
                        df_vocab_ctrl.observeToken(tt);
                        if (req.mask) |m| m.advanceToken(tt);
                        if (has_penalties) {
                            if (!cpu_rec) try pen_state.recordGeneratedToken(self.allocator, tt);
                            try pen_cache.recordGenerated(self.allocator, tt);
                        }
                        if (use_suffix and suffix_seeded) try self.guest_suffix_drafter.?.appendToken(tt);
                        cur_tok = tt;
                        if (emitted + blen >= req.max_new_tokens) {
                            stop_in_drafts = true;
                            break;
                        }
                        if (req.mask) |m| {
                            if (!m.isUnconstrained()) {
                                hit_mask_constrained = true;
                                stop_in_drafts = true;
                                break;
                            }
                        }
                    }
                    if (!stop_in_drafts) {
                        if (self.isStop(req, bonus_tok, emitted + blen)) {
                            hit_eos = true;
                        } else if (emitted + blen < req.max_new_tokens) {
                            burst[blen] = bonus_tok;
                            blen += 1;
                            if (first_obs_len < MAX_SPEC_PREFILL_HEADER) {
                                first_obs_buf[first_obs_len] = bonus_tok;
                                first_obs_len += 1;
                            }
                            df_vocab_ctrl.observeToken(bonus_tok);
                            if (req.mask) |m| m.advanceToken(bonus_tok);
                            if (has_penalties) {
                                try pen_state.recordGeneratedToken(self.allocator, bonus_tok);
                                try pen_cache.recordGenerated(self.allocator, bonus_tok);
                            }
                            if (use_suffix and suffix_seeded) try self.guest_suffix_drafter.?.appendToken(bonus_tok);
                            cur_tok = bonus_tok;
                        }
                    }
                    if (blen > 0) {
                        try req.emitter.pushBatch(burst[0..blen], null);
                        emitted += blen;
                        self.total_tokens_emitted += blen;
                    }
                    if (!obs_recorded and first_obs_len >= MAX_SPEC_PREFILL_HEADER) {
                        self.channel_header_cache.observeEmitted(req.prompt, first_obs_buf[0..first_obs_len], mc.vocab_size);
                        obs_recorded = true;
                    }
                    self.spec_accepted += accepted;
                    if (used_suffix) self.guest_suffix_drafter.?.recordOutcome(draft_len, accepted);
                    if (used_dflash2) df_k_ctrl.recordVerifiedStep(step_df_eff_dl, draft_len, accepted, step_df_cap);

                    const kept = if (hit_mask_constrained) emitted_drafts else 1 + emitted_drafts;
                    gs.rollbackTo(saved_pos + kept);
                    if (use_suffix and !suffix_seeded and !hit_eos and emitted < req.max_new_tokens) {
                        const gsuf = &self.guest_suffix_drafter.?;
                        gsuf.resetAll();
                        const seed_start = req.prompt.len -| SUFFIX_MAX_PROMPT_SEED;
                        try gsuf.appendTokens(req.prompt[seed_start..]);
                        try gsuf.appendTokens(replay_burst[0..replay_len]);
                        try gsuf.appendTokens(burst[0..blen]);
                        suffix_seeded = true;
                    }
                    if (hit_eos) {
                        stop_reason = .eos;
                        break;
                    }
                    pending_df_ingest_off = 0;
                    pending_df_ingest_n = if (gdf_ptr != null) kept else 0;
                    continue;
                }
            }

            if (pending_df_ingest_n > 0) {
                if (gdf_ptr) |gds| {
                    if (gs.batchSlotTappedSlice(pending_df_ingest_off, pending_df_ingest_n)) |tr| {
                        try gds.stashTargetContextGpu(tr, pending_df_ingest_n);
                    }
                }
                pending_df_ingest_n = 0;
                pending_df_ingest_off = 0;
            }
            const fed_tok = cur_tok;
            var step_hit_eos = false;
            const m1_pen_fits = !has_penalties or pen_cache.entries.items.len <= muse.session.MAX_GPU_PENALTY_BASE;
            const m1_explicit_topk: usize = if (!greedy) (req.sampling.top_k orelse 0) else 0;
            const m1_valid_exp = (m1_explicit_topk >= 1 and m1_explicit_topk <= muse.metal_kernels.TOPK_SPLITV_MAX_K and std.math.isFinite(req.sampling.temperature) and req.sampling.temperature > 0.0);
            const m1_want_sumexp = !greedy and (req.sampling.top_k == null) and (req.sampling.top_p < 1.0 or req.sampling.min_p > 0.0);
            const m1_gpu_topk_k: usize = if (m1_valid_exp)
                m1_explicit_topk
            else if (m1_want_sumexp)
                muse.metal_kernels.TOPK_SPLITV_MAX_K
            else
                0;
            const can_m1_gpu_topk = (can_stoch_spec and m1_gpu_topk_k >= 1 and m1_pen_fits);

            const t_m1_0 = metal.profiler.hostTimeNs();
            if (can_fast_greedy) {
                cur_tok = try gs.stepGreedy(fed_tok);
                if (self.isStop(req, cur_tok, emitted)) {
                    step_hit_eos = true;
                } else {
                    try req.emitter.push(cur_tok, null);
                    df_vocab_ctrl.observeToken(cur_tok);
                    if (req.mask) |m| m.advanceToken(cur_tok);
                    if (use_suffix and suffix_seeded) try self.guest_suffix_drafter.?.appendToken(cur_tok);
                    emitted += 1;
                    self.total_tokens_emitted += 1;
                }
            } else if (can_greedy_pen_spec and m1_pen_fits) {
                const pen_spec: muse.session.VerifyPenaltySpec = .{
                    .base_entries = pen_cache.entries.items,
                    .draft_entries = &.{},
                    .rep_penalty = req.sampling.repetition_penalty,
                    .pres_penalty = req.sampling.presence_penalty,
                    .freq_penalty = req.sampling.frequency_penalty,
                };
                cur_tok = try gs.stepGreedyWithPenalties(fed_tok, pen_spec);
                if (self.isStop(req, cur_tok, emitted)) {
                    step_hit_eos = true;
                } else {
                    try req.emitter.push(cur_tok, null);
                    df_vocab_ctrl.observeToken(cur_tok);
                    if (req.mask) |m| m.advanceToken(cur_tok);
                    try pen_state.recordGeneratedToken(self.allocator, cur_tok);
                    try pen_cache.recordGenerated(self.allocator, cur_tok);
                    if (use_suffix and suffix_seeded) try self.guest_suffix_drafter.?.appendToken(cur_tok);
                    emitted += 1;
                    self.total_tokens_emitted += 1;
                }
            } else if (can_m1_gpu_topk) {
                const pen_spec_opt: ?muse.session.VerifyPenaltySpec = if (has_penalties) .{
                    .base_entries = pen_cache.entries.items,
                    .draft_entries = &.{},
                    .rep_penalty = req.sampling.repetition_penalty,
                    .pres_penalty = req.sampling.presence_penalty,
                    .freq_penalty = req.sampling.frequency_penalty,
                } else null;
                const tk_res = try gs.stepTopKWithSumExp(fed_tok, m1_gpu_topk_k, req.sampling.temperature, pen_spec_opt);
                try extractMuseSupportFromTopKWithSumExp(
                    self.allocator,
                    tk_res.ids,
                    tk_res.vals,
                    tk_res.flags[0],
                    tk_res.sum_exp[0],
                    tk_res.logits,
                    tk_res.raw_logits_unscaled,
                    mc.output_multiplier,
                    mc.final_logit_softcapping,
                    req.sampling,
                    &self.sparse_verify_scratch.active,
                );
                cur_tok = speculative.sampleFromSparse(self.sparse_verify_scratch.active.items, spec_rng.nextUnitF64());
                if (self.isStop(req, cur_tok, emitted)) {
                    step_hit_eos = true;
                } else {
                    try req.emitter.push(cur_tok, null);
                    df_vocab_ctrl.observeToken(cur_tok);
                    if (req.mask) |m| m.advanceToken(cur_tok);
                    if (has_penalties) {
                        try pen_state.recordGeneratedToken(self.allocator, cur_tok);
                        try pen_cache.recordGenerated(self.allocator, cur_tok);
                    }
                    if (use_suffix and suffix_seeded) try self.guest_suffix_drafter.?.appendToken(cur_tok);
                    emitted += 1;
                    self.total_tokens_emitted += 1;
                }
            } else {
                const next_logits = try gs.step(fed_tok);
                const next = try self.sampleFromLogits(next_logits, &sampler, &pen_state, req);
                cur_tok = next.tok;
                if (self.isStop(req, cur_tok, emitted)) {
                    step_hit_eos = true;
                } else {
                    try req.emitter.push(cur_tok, next.logprob);
                    df_vocab_ctrl.observeToken(cur_tok);
                    if (req.mask) |m| m.advanceToken(cur_tok);
                    if (has_penalties) {
                        try pen_state.recordGeneratedToken(self.allocator, cur_tok);
                        if (req.mask == null and !req.return_logprobs) try pen_cache.recordGenerated(self.allocator, cur_tok);
                    }
                    if (use_suffix and suffix_seeded) try self.guest_suffix_drafter.?.appendToken(cur_tok);
                    emitted += 1;
                    self.total_tokens_emitted += 1;
                }
            }
            const t_m1_1 = metal.profiler.hostTimeNs();
            if (t_m1_1 > t_m1_0) df_k_ctrl.observeVerifyStepMs(1, @as(f64, @floatFromInt(t_m1_1 - t_m1_0)) / 1_000_000.0);

            if (!step_hit_eos and first_obs_len < MAX_SPEC_PREFILL_HEADER) {
                first_obs_buf[first_obs_len] = cur_tok;
                first_obs_len += 1;
            }
            if (gdf_ptr != null) {
                pending_df_ingest_off = 0;
                pending_df_ingest_n = 1;
            }
            if (use_suffix and !suffix_seeded and !step_hit_eos and emitted < req.max_new_tokens) {
                const gsuf = &self.guest_suffix_drafter.?;
                gsuf.resetAll();
                const seed_start = req.prompt.len -| SUFFIX_MAX_PROMPT_SEED;
                try gsuf.appendTokens(req.prompt[seed_start..]);
                try gsuf.appendTokens(replay_burst[0..replay_len]);
                try gsuf.appendToken(cur_tok);
                suffix_seeded = true;
            }
            if (step_hit_eos) {
                stop_reason = .eos;
                break;
            }
        }
        if (!obs_recorded and first_obs_len >= 2) {
            self.channel_header_cache.observeEmitted(req.prompt, first_obs_buf[0..first_obs_len], mc.vocab_size);
        }
        return .{
            .tokens_emitted = emitted,
            .cached_prompt_tokens = 0,
            .stop_reason = stop_reason,
        };
    }

    pub fn runRequest(
        self: *MuseServeEngine,
        req: Q38pRunRequest,
        muse_images: []const muse.MusePreprocessedImage,
    ) !Q38pRunOutcome {
        return switch (try self.runRequestWithPeerWatch(req, muse_images, null)) {
            .completed => |o| o,
            .handed_over => unreachable,
        };
    }

    /// Runs a single-stream request with 4-slot GPU-budgeted prefix cache, tail-split sibling
    /// checkpointing, zero-stall first-token emission, AdaptiveDraftVocabController (3x faster
    /// DFlash-2 lm_head), Muse-calibrated adaptive verify-K, and lossless greedy+stochastic
    /// speculative decoding. When `waiting_peers` becomes `> 0` mid-decode (and continuous
    /// batching is supported), cleanly hands off to Batch Slot 0!
    pub fn runRequestWithPeerWatch(
        self: *MuseServeEngine,
        req: Q38pRunRequest,
        muse_images: []const muse.MusePreprocessedImage,
        waiting_peers: ?*const std.atomic.Value(usize),
    ) !MuseRunOrHandover {
        if (req.prompt.len == 0) return error.EmptyPrompt;
        const mc = &self.weights.config;
        for (req.prompt) |t| if (t >= mc.vocab_size) return error.InvalidTokenId;
        if (req.prompt.len >= self.config.max_context_tokens) return error.ContextLengthExceeded;

        self.ensureWarmupReady();
        self.total_requests += 1;
        const exact_policy = self.prefixExactPolicy(req);
        const fast_greedy_req = exact_policy.fast_greedy;
        const fast_stoch_top64_req = exact_policy.fast_stoch_top64;

        // Isolate short disjoint background requests (e.g. sidecar summaries/probes) in GuestScope
        // so they never clobber live KV or evict the main long-context conversation's prefix slots.
        if (self.shouldUseGuestScope(req, muse_images)) {
            self.prefix_misses += 1;
            self.guest_requests_served += 1;
            return .{ .completed = try self.runGuestRequest(req) };
        }

        var sampler = try generation.Sampler.init(req.sampling);
        var spec_rng = generation.SplitMix64.init(req.sampling.seed);
        var pen_state = generation.TokenPenaltyState{};
        defer pen_state.deinit(self.allocator);
        if (req.sampling.hasPenalties()) {
            try pen_state.recordPromptTokens(self.allocator, req.prompt);
        }

        // Prefix cache lookup (text-only prompts):
        // IMPORTANT: never call `ds.reset()` before restoring a checkpoint (`ds.reset()` clears
        // `ds.prefix_checkpoints`!); use `ds.resetLiveContext()` whenever we reset live state!
        var cached_tokens: usize = 0;
        var exact_hit_slot: ?usize = null;
        var live_exact_deferred = false;
        var need_restore_exact_slot: ?usize = null;
        var restored_slot: ?usize = null;
        const df_ptr: ?*qwen38.dflash2.DFlash2MetalSession = if (self.df_session != null) &self.df_session.? else null;
        var df_synced = false;

        if (muse_images.len == 0) {
            // 1. Check live resident session first (zero-blit exact repeat, multi-turn extension, or lossless SWA rollback!)
            const live_ok = self.committed_valid and self.committed_tokens.items.len > 0 and self.session.pos == self.committed_tokens.items.len;
            const live_common = if (live_ok) commonPrefixLen(self.committed_tokens.items, req.prompt) else 0;
            const slot_hit = self.findBestPrefixSlot(req.prompt, exact_policy);

            // Zero-blit exact warm hit: live KV already covers `req.prompt` losslessly AND `slot_hit` holds `first_logits`!
            const live_exact_hit = live_ok and
                live_common == req.prompt.len and
                slot_hit != null and
                slot_hit.?.exact and
                self.canLiveRollbackTo(req.prompt.len);

            const live_partial_target: usize = if (live_ok and live_common >= 32)
                @min(live_common, req.prompt.len - 1)
            else
                0;
            const live_usable: usize = if (live_partial_target >= 32 and self.canLiveRollbackTo(live_partial_target))
                live_partial_target
            else
                0;

            const use_live_partial = !live_exact_hit and
                (live_usable > 0) and
                (slot_hit == null or (!slot_hit.?.exact and live_usable >= slot_hit.?.matched));

            if (live_exact_hit) {
                const hit = slot_hit.?;
                const slot = &self.prefix_slots[hit.idx];
                self.prefix_hits += 1;
                self.prefix_clock += 1;
                slot.last_used = self.prefix_clock;
                // Defer live rollback & DFlash-2 reconciliation until AFTER cached channel-header replay!
                live_exact_deferred = true;
                cached_tokens = req.prompt.len;
                restored_slot = hit.idx;
                exact_hit_slot = hit.idx;
                self.cached_prompt_tokens += cached_tokens;
            } else if (use_live_partial) {
                self.prefix_hits += 1;
                const old_committed_len = self.committed_tokens.items.len;
                const no_rollback = (old_committed_len == live_usable);
                if (!no_rollback) {
                    self.session.rollbackTo(live_usable);
                    self.committed_tokens.shrinkRetainingCapacity(live_usable);
                }
                cached_tokens = live_usable;
                self.cached_prompt_tokens += cached_tokens;
                if (df_ptr) |ds| {
                    if (no_rollback) {
                        if (ds.stashed_tap_count > 0) {
                            ds.flushStashedTargetContextGpu() catch {
                                ds.resetLiveContext();
                                self.committed_df_synced = false;
                            };
                        }
                        if (self.committed_df_synced and ds.ctx_len == cached_tokens) {
                            df_synced = true;
                        } else {
                            ds.resetLiveContext();
                            df_synced = false;
                        }
                    } else if (self.committed_df_synced and old_committed_len <= ds.ring_cap and ds.ctx_len >= live_usable and ds.ctx_len <= ds.ring_cap) {
                        // Zero wraparound occurred in the DFlash-2 ring (`<= ring_cap`), so slots
                        // `0 .. live_usable - 1` are 100% bit-exact in place with ZERO GPU blit!
                        ds.ctx_len = live_usable;
                        ds.stashed_tap_count = 0;
                        ds.undo_base_ctx_len = null;
                        ds.undo_count = 0;
                        df_synced = true;
                    } else {
                        // Check `slot_hit` (including header-cached slots whose `snapPos() <= ring_cap`)
                        // or any other cached slot with an exact DFlash-2 checkpoint at `live_usable`.
                        var df_slot_idx: ?usize = null;
                        if (slot_hit) |sh| {
                            const s = &self.prefix_slots[sh.idx];
                            const sp = s.snapPos();
                            if (sh.matched == live_usable and s.df_ckpt_slot != null and (sp == live_usable or (sp > live_usable and sp <= ds.ring_cap))) {
                                df_slot_idx = sh.idx;
                            }
                        }
                        if (df_slot_idx == null) {
                            for (&self.prefix_slots, 0..) |*s, si| {
                                if (!s.valid or s.df_ckpt_slot == null or s.tokens.len < live_usable) continue;
                                const sp = s.snapPos();
                                if (sp != live_usable and !(sp > live_usable and sp <= ds.ring_cap)) continue;
                                if (std.mem.eql(u32, s.tokens[0..live_usable], req.prompt[0..live_usable])) {
                                    df_slot_idx = si;
                                    break;
                                }
                            }
                        }
                        if (df_slot_idx) |dsi| {
                            const slot = &self.prefix_slots[dsi];
                            self.prefix_clock += 1;
                            slot.last_used = self.prefix_clock;
                            restored_slot = dsi;
                            if (ds.restorePrefixCheckpointAt(slot.df_ckpt_slot.?)) |_| {
                                if (ds.ctx_len > live_usable and ds.ctx_len <= ds.ring_cap) {
                                    ds.ctx_len = live_usable;
                                    ds.stashed_tap_count = 0;
                                    ds.undo_base_ctx_len = null;
                                    ds.undo_count = 0;
                                }
                                df_synced = (ds.ctx_len == live_usable);
                                if (!df_synced) ds.resetLiveContext();
                            } else |_| {
                                ds.resetLiveContext();
                                df_synced = false;
                            }
                        } else {
                            ds.resetLiveContext();
                            df_synced = false;
                        }
                    }
                }
            } else if (slot_hit) |hit| {
                self.prefix_hits += 1;
                self.prefix_clock += 1;
                const slot = &self.prefix_slots[hit.idx];
                slot.last_used = self.prefix_clock;
                if (hit.exact) {
                    // Defer GPU KV + DFlash-2 restore until AFTER token 0 + cached header tokens are pushed!
                    need_restore_exact_slot = hit.idx;
                    cached_tokens = hit.matched;
                    restored_slot = hit.idx;
                    exact_hit_slot = hit.idx;
                    self.cached_prompt_tokens += cached_tokens;
                } else {
                    self.session.reset();
                    const snap = &slot.snap.?;
                    const full_snap_match = (hit.matched == snap.pos);
                    const df_can_restore_ckpt = if (df_ptr) |ds|
                        (slot.df_ckpt_slot != null and (full_snap_match or (snap.pos > hit.matched and snap.pos <= ds.ring_cap)))
                    else
                        false;
                    try self.session.prepareRestorePrefixSnapshot(snap);
                    var df_restored = false;
                    if (snap.pos > 0 or df_can_restore_ckpt) {
                        var cb = try self.device.beginCommandBuffer();
                        defer cb.deinit();
                        var blit = try cb.beginBlitEncoder();
                        errdefer blit.end();
                        if (snap.pos > 0) {
                            try self.session.encodeRestorePrefixSnapshot(snap, &blit);
                        }
                        if (df_ptr) |ds| {
                            if (df_can_restore_ckpt) {
                                if (ds.encodeRestorePrefixCheckpointAt(slot.df_ckpt_slot.?, &blit)) |_| {
                                    df_restored = true;
                                } else |_| {}
                            }
                        }
                        blit.end();
                        _ = try cb.commitAndWait(null, "muse_prefix_restore");
                    }
                    self.session.finishRestorePrefixSnapshot(snap);
                    self.live_swa_valid_from = snap.pos -| snap.swa_saved_len;
                    if (!full_snap_match) {
                        self.session.rollbackTo(hit.matched);
                    }
                    self.committed_tokens.clearRetainingCapacity();
                    try self.committed_tokens.appendSlice(self.allocator, req.prompt[0..hit.matched]);
                    self.committed_valid = true;

                    if (df_ptr) |ds| {
                        if (df_restored) {
                            ds.finishRestorePrefixCheckpointAt(slot.df_ckpt_slot.?);
                            if (!full_snap_match and ds.ctx_len > hit.matched and ds.ctx_len <= ds.ring_cap) {
                                ds.ctx_len = hit.matched;
                            }
                            df_synced = (ds.ctx_len == hit.matched);
                            if (!df_synced) ds.resetLiveContext();
                        } else {
                            // Partial rollback: reset live DFlash-2 ring only (preserving other slots' checkpoints!)
                            ds.resetLiveContext();
                            df_synced = false;
                        }
                    }
                    cached_tokens = hit.matched;
                    restored_slot = hit.idx;
                    self.cached_prompt_tokens += cached_tokens;
                }
            } else {
                self.prefix_misses += 1;
                self.session.reset();
                self.live_swa_valid_from = 0;
                self.committed_tokens.clearRetainingCapacity();
                self.committed_valid = true;
                if (df_ptr) |ds| ds.resetLiveContext();
                df_synced = (df_ptr != null);
            }
        } else {
            self.prefix_misses += 1;
            self.session.reset();
            self.live_swa_valid_from = 0;
            self.committed_tokens.clearRetainingCapacity();
            self.committed_valid = false;
            if (df_ptr) |ds| ds.resetLiveContext();
            df_synced = false;
        }
        self.committed_df_synced = df_synced;

        // Compute optional tail-split checkpoint offset inside uncached suffix so sibling questions
        // over a shared long document hit an EXACT 0-rollback checkpoint + intact DFlash-2 ring!
        // Skip tail-split on warm next-turn / sibling deltas (`cached_tokens > 0 and uncached.len < 1024`)
        // so Turn 2 never splits a short follow-up into 2 full 30B passes (+73 ms).
        var tail_saved_slot: ?usize = null;
        const tail_split_abs: ?usize = blk: {
            if (muse_images.len > 0 or exact_hit_slot != null) break :blk null;
            const uncached = req.prompt[cached_tokens..];
            if (uncached.len < 256) break :blk null;
            if (cached_tokens > 0 and uncached.len < 1024) break :blk null;
            const rel = q4_backend.computeTailSplitOffset(
                uncached,
                mc.stop_token_ids[0..mc.stop_token_count],
                if (df_ptr) |ds| ds.ring_cap else null,
                self.config.prefill_chunk,
            ) orelse break :blk null;
            const abs_split = cached_tokens + rel;
            if (abs_split <= cached_tokens or abs_split >= req.prompt.len) break :blk null;
            if (self.estimateSnapshotGpuBytes(abs_split) > self.max_prefix_cache_gpu_bytes) break :blk null;
            if (self.findExactPrefixSlot(req.prompt[0..abs_split]) != null) break :blk null;
            break :blk abs_split;
        };

        // Speculative Channel-Header Prefill eligibility (100% lossless for greedy + unseeded top_k<=128 / top_p / min_p)
        const fast_stoch_sumexp_req = (req.sampling.mode != .greedy and
            req.sampling.seed == 0 and
            !req.sampling.hasPenalties() and
            !req.return_logprobs and
            maskIsUnconstrained(req.mask, mc.vocab_size) and
            isFastStochTopKStatsSampling(req.sampling));
        const spec_hdr_slice: []const u32 = if (muse_images.len == 0 and exact_hit_slot == null and req.mask == null and req.max_new_tokens >= 2 and (fast_greedy_req or fast_stoch_sumexp_req)) blk: {
            const raw_hdr = self.channel_header_cache.lookup(req.prompt) orelse break :blk &.{};
            const max_h = @min(raw_hdr.len, req.max_new_tokens - 1);
            break :blk raw_hdr[0..max_h];
        } else &.{};

        // Prefill uncached suffix (with optional tail-split checkpoint + speculative channel header),
        // multimodal prompt, or reuse exact cached logits
        var prefill_argmax_tok: u32 = 0;
        var prefill_has_logits = true;
        var deferred_df_tap_off: usize = 0;
        var deferred_df_tail_cnt: usize = 0;
        var spec_prefill_out = PrefillBalancedOut{ .logits = &.{} };
        const first_logits: []const f32 = if (exact_hit_slot) |si| blk: {
            const slot = &self.prefix_slots[si];
            prefill_has_logits = (slot.first_logits.len == mc.vocab_size);
            prefill_argmax_tok = slot.first_argmax;
            break :blk slot.first_logits;
        } else if (muse_images.len > 0) blk: {
            const want_cache_capture = (req.vision_cache != null and req.io != null and req.image_cache_keys.len > 0);
            var newly_encoded: []?[]f32 = &.{};
            if (want_cache_capture) {
                newly_encoded = try self.allocator.alloc(?[]f32, muse_images.len);
                @memset(newly_encoded, null);
            }
            defer {
                for (newly_encoded) |emb_opt| {
                    if (emb_opt) |emb| self.allocator.free(emb);
                }
                if (newly_encoded.len > 0) self.allocator.free(newly_encoded);
            }
            const lg = try self.session.prefillMultimodalWithEmbeddings(
                req.prompt,
                muse_images,
                req.muse_preencoded,
                if (want_cache_capture) newly_encoded else null,
                df_ptr,
            );
            if (want_cache_capture) {
                const vc = req.vision_cache.?;
                const io_val = req.io.?;
                for (newly_encoded, 0..) |emb_opt, img_i| {
                    if (emb_opt) |emb| {
                        if (img_i < req.image_cache_keys.len) {
                            if (req.image_cache_keys[img_i]) |ck| {
                                vc.insert(io_val, ck, emb, muse_images[img_i].num_tokens, mc.hidden_size, 1, muse_images[img_i].gh_merged, muse_images[img_i].gw_merged) catch {};
                            }
                        }
                    }
                }
            }
            self.noteLivePosAdvance(self.session.pos);
            break :blk lg;
        } else blk: {
            if (tail_split_abs) |ts| {
                // Prefill [cached_tokens .. ts) without computing logits, capture tail-split checkpoint, then [ts .. end)
                const seg1 = req.prompt[cached_tokens..ts];
                if (seg1.len > 0) {
                    try self.session.ensureGlobalKvCapacity(self.session.pos + seg1.len);
                    const saved_taps = self.session.num_tap_layers;
                    defer self.session.num_tap_layers = saved_taps;
                    const keep_from: usize = if (df_ptr) |ds| (seg1.len -| ds.ring_cap) else seg1.len;
                    var off: usize = 0;
                    while (off < seg1.len) {
                        const take = q4_backend.nextBalancedChunkLen(seg1.len - off, self.session.max_batch);
                        const chunk_end = off + take;
                        const want_taps = (df_ptr != null and chunk_end > keep_from);
                        self.session.num_tap_layers = if (want_taps) saved_taps else 0;
                        if (!want_taps) {
                            try self.session.prefillChunkAsync(seg1[off..chunk_end]);
                        } else {
                            _ = try self.session.prefillChunk(seg1[off..chunk_end], false);
                        }
                        self.noteLivePosAdvance(self.session.pos);
                        if (df_ptr) |ds| {
                            if (chunk_end > keep_from) {
                                const skip_in_chunk = keep_from -| off;
                                if (skip_in_chunk > 0) ds.advanceContextLen(skip_in_chunk);
                                const tail_cnt = chunk_end - @max(off, keep_from);
                                if (self.session.tappedHiddenTailRange(tail_cnt)) |tap_slice| {
                                    try ds.ingestTargetContextGpu(tap_slice, tail_cnt, false);
                                }
                            } else {
                                ds.advanceContextLen(take);
                            }
                        }
                        off += take;
                    }
                    try self.session.waitInFlightPrefill();
                    self.session.num_tap_layers = saved_taps;
                    try self.committed_tokens.appendSlice(self.allocator, seg1);
                    tail_saved_slot = self.savePrefixSlot(req.prompt[0..ts], null, restored_slot, null);
                }
                const seg2 = req.prompt[ts..];
                spec_prefill_out = try self.prefillBalancedWithDFlash2OnSession(
                    &self.session,
                    true,
                    seg2,
                    df_ptr,
                    fast_greedy_req,
                    spec_hdr_slice,
                    if (fast_stoch_sumexp_req) req.sampling else null,
                    if (fast_stoch_sumexp_req) &spec_rng else null,
                    true,
                );
                prefill_argmax_tok = spec_prefill_out.argmax_tok;
                prefill_has_logits = spec_prefill_out.has_logits;
                deferred_df_tap_off = spec_prefill_out.deferred_df_tap_off;
                deferred_df_tail_cnt = spec_prefill_out.deferred_df_tail_cnt;
                try self.committed_tokens.appendSlice(self.allocator, seg2);
                break :blk spec_prefill_out.logits;
            }
            const uncached = req.prompt[cached_tokens..];
            spec_prefill_out = try self.prefillBalancedWithDFlash2OnSession(
                &self.session,
                true,
                uncached,
                df_ptr,
                fast_greedy_req,
                spec_hdr_slice,
                if (fast_stoch_sumexp_req) req.sampling else null,
                if (fast_stoch_sumexp_req) &spec_rng else null,
                true,
            );
            prefill_argmax_tok = spec_prefill_out.argmax_tok;
            prefill_has_logits = spec_prefill_out.has_logits;
            deferred_df_tap_off = spec_prefill_out.deferred_df_tap_off;
            deferred_df_tail_cnt = spec_prefill_out.deferred_df_tail_cnt;
            try self.committed_tokens.appendSlice(self.allocator, uncached);
            break :blk spec_prefill_out.logits;
        };
        if (df_ptr) |ds| {
            if (!live_exact_deferred and need_restore_exact_slot == null) {
                self.committed_df_synced = (muse_images.len == 0 and ds.ctx_len + deferred_df_tail_cnt == self.session.pos);
            }
        }

        var emitted: usize = 0;
        var stop_reason: generation.StopReason = .max_tokens;
        if (req.max_new_tokens == 0) {
            if (deferred_df_tail_cnt > 0) {
                if (df_ptr) |ds| {
                    if (self.session.batchSlotTappedSlice(deferred_df_tap_off, deferred_df_tail_cnt)) |tr| {
                        ds.ingestTargetContextGpu(tr, deferred_df_tail_cnt, false) catch {};
                    }
                    self.committed_df_synced = (muse_images.len == 0 and ds.ctx_len == self.session.pos);
                }
                deferred_df_tail_cnt = 0;
            }
            if (muse_images.len == 0 and exact_hit_slot == null and req.prompt.len >= 32) {
                if (prefill_has_logits) {
                    _ = self.savePrefixSlot(req.prompt, first_logits, tail_saved_slot, restored_slot);
                } else {
                    _ = self.savePrefixSlotWithArgmax(req.prompt, prefill_argmax_tok, tail_saved_slot, restored_slot);
                }
            }
            return .{ .completed = .{
                .tokens_emitted = 0,
                .cached_prompt_tokens = cached_tokens,
                .stop_reason = .max_tokens,
            } };
        }

        const m1_sparse_scratch = &self.sparse_verify_scratch.active;

        var first_obs_buf: [MAX_SPEC_PREFILL_HEADER]u32 = @splat(0);
        var first_obs_len: usize = 0;
        var obs_recorded = (muse_images.len > 0);
        var replay_burst: [MAX_PREFIX_HEADER_STEPS + 1]u32 = undefined;
        var replay_lps: [MAX_PREFIX_HEADER_STEPS + 1]generation.TokenLogprob = undefined;
        var replay_len: usize = 0;
        var spec_emitted_hdr: usize = 0;
        var cur_tok: u32 = 0;

        if (exact_hit_slot) |si| {
            if (req.sampling.mode != .greedy or req.return_logprobs or req.mask != null or req.sampling.hasPenalties()) {
                self.finalizePrefixSlotHeader(si);
            }
            const slot = &self.prefix_slots[si];
            const first: struct { tok: u32, logprob: ?generation.TokenLogprob } = if (slot.first_logits.len == 0 and slot.has_first_argmax and fast_greedy_req)
                .{ .tok = slot.first_argmax, .logprob = null }
            else blk: {
                const s = try self.sampleCachedPrefixRow(
                    slot.first_logits,
                    slot.first_argmax,
                    &slot.first_top64,
                    &sampler,
                    &spec_rng,
                    &pen_state,
                    req,
                    m1_sparse_scratch,
                );
                break :blk .{ .tok = s.tok, .logprob = s.logprob };
            };
            cur_tok = first.tok;
            if (self.isStop(req, cur_tok, 0)) {
                return .{ .completed = .{
                    .tokens_emitted = 0,
                    .cached_prompt_tokens = cached_tokens,
                    .stop_reason = .eos,
                } };
            }
            replay_burst[0] = cur_tok;
            if (first.logprob) |lp| replay_lps[0] = lp;
            replay_len = 1;
            first_obs_buf[0] = cur_tok;
            first_obs_len = 1;
            if (req.mask) |m| m.advanceToken(cur_tok);
            if (req.sampling.hasPenalties()) try pen_state.recordGeneratedToken(self.allocator, cur_tok);
            emitted = 1;

            var matched_h: usize = 0;
            var replay_hit_eos = false;
            const vocab = mc.vocab_size;
            while (matched_h < slot.header_len and emitted < req.max_new_tokens) {
                if (cur_tok != slot.header_tokens[matched_h]) break;
                const nxt: struct { tok: u32, logprob: ?generation.TokenLogprob } = if (slot.header_logits.len < (matched_h + 1) * vocab) blk: {
                    if (fast_greedy_req) {
                        if (matched_h >= slot.header_argmax_valid_len) break;
                        break :blk .{ .tok = slot.header_argmax[matched_h], .logprob = null };
                    }
                    if (fast_stoch_top64_req and slot.header_top64[matched_h].canSatisfySampling(req.sampling)) {
                        const s = try self.sampleCachedPrefixRow(
                            &.{},
                            slot.header_argmax[matched_h],
                            &slot.header_top64[matched_h],
                            &sampler,
                            &spec_rng,
                            &pen_state,
                            req,
                            m1_sparse_scratch,
                        );
                        break :blk .{ .tok = s.tok, .logprob = s.logprob };
                    }
                    break;
                } else blk: {
                    const row_lg = slot.header_logits[matched_h * vocab .. (matched_h + 1) * vocab];
                    const s = try self.sampleCachedPrefixRow(
                        row_lg,
                        slot.header_argmax[matched_h],
                        &slot.header_top64[matched_h],
                        &sampler,
                        &spec_rng,
                        &pen_state,
                        req,
                        m1_sparse_scratch,
                    );
                    break :blk .{ .tok = s.tok, .logprob = s.logprob };
                };
                matched_h += 1;
                if (self.isStop(req, nxt.tok, emitted)) {
                    replay_hit_eos = true;
                    break;
                }
                cur_tok = nxt.tok;
                replay_burst[replay_len] = cur_tok;
                if (nxt.logprob) |lp| replay_lps[replay_len] = lp;
                replay_len += 1;
                if (first_obs_len < MAX_SPEC_PREFILL_HEADER) {
                    first_obs_buf[first_obs_len] = cur_tok;
                    first_obs_len += 1;
                }
                if (req.mask) |m| m.advanceToken(cur_tok);
                if (req.sampling.hasPenalties()) try pen_state.recordGeneratedToken(self.allocator, cur_tok);
                emitted += 1;
            }

            // Emit the full cached channel header + first visible token(s) in ONE sub-ms burst
            // BEFORE any GPU KV / DFlash-2 reconciliation!
            try req.emitter.pushBatch(
                replay_burst[0..replay_len],
                if (req.return_logprobs) replay_lps[0..replay_len] else null,
            );
            self.total_tokens_emitted += replay_len;
            if (first_obs_len >= 2) {
                self.channel_header_cache.observeEmitted(req.prompt, first_obs_buf[0..first_obs_len], mc.vocab_size);
                obs_recorded = true;
            }

            if (replay_hit_eos or emitted >= req.max_new_tokens) {
                return .{ .completed = .{
                    .tokens_emitted = emitted,
                    .cached_prompt_tokens = cached_tokens,
                    .stop_reason = if (replay_hit_eos) .eos else .max_tokens,
                } };
            }

            const target_pos = req.prompt.len + matched_h;
            const live_matches_target = live_exact_deferred and
                self.committed_tokens.items.len >= target_pos and
                std.mem.eql(u32, self.committed_tokens.items[req.prompt.len..target_pos], slot.header_tokens[0..matched_h]) and
                self.canLiveRollbackTo(target_pos);
            if (live_matches_target) {
                const old_cl = self.committed_tokens.items.len;
                const exact_no_rollback = (old_cl == target_pos);
                if (!exact_no_rollback) {
                    self.session.rollbackTo(target_pos);
                    self.committed_tokens.shrinkRetainingCapacity(target_pos);
                }
                if (df_ptr) |ds| {
                    if (exact_no_rollback) {
                        if (ds.stashed_tap_count > 0) {
                            ds.flushStashedTargetContextGpu() catch {
                                ds.resetLiveContext();
                                self.committed_df_synced = false;
                            };
                        }
                        if (self.committed_df_synced and ds.ctx_len == target_pos) {
                            df_synced = true;
                        } else if (matched_h == slot.header_len and slot.df_ckpt_slot != null) {
                            if (ds.restorePrefixCheckpointAt(slot.df_ckpt_slot.?)) |_| {
                                df_synced = true;
                            } else |_| {
                                ds.resetLiveContext();
                                df_synced = false;
                            }
                        } else {
                            ds.resetLiveContext();
                            df_synced = false;
                        }
                    } else if (self.committed_df_synced and old_cl <= ds.ring_cap and ds.ctx_len >= target_pos and ds.ctx_len <= ds.ring_cap) {
                        ds.ctx_len = target_pos;
                        ds.stashed_tap_count = 0;
                        ds.undo_base_ctx_len = null;
                        ds.undo_count = 0;
                        df_synced = true;
                    } else if (matched_h == slot.header_len and slot.df_ckpt_slot != null) {
                        if (ds.restorePrefixCheckpointAt(slot.df_ckpt_slot.?)) |_| {
                            df_synced = true;
                        } else |_| {
                            ds.resetLiveContext();
                            df_synced = false;
                        }
                    } else {
                        ds.resetLiveContext();
                        df_synced = false;
                    }
                    self.committed_df_synced = (ds.ctx_len == self.session.pos);
                }
            } else {
                self.session.reset();
                const snap = &slot.snap.?;
                try self.session.prepareRestorePrefixSnapshot(snap);
                var df_restored = false;
                if (snap.pos > 0 or (df_ptr != null and matched_h == slot.header_len and slot.df_ckpt_slot != null)) {
                    var cb = try self.device.beginCommandBuffer();
                    defer cb.deinit();
                    var blit = try cb.beginBlitEncoder();
                    errdefer blit.end();
                    if (snap.pos > 0) {
                        try self.session.encodeRestorePrefixSnapshot(snap, &blit);
                    }
                    if (df_ptr) |ds| {
                        if (matched_h == slot.header_len and slot.df_ckpt_slot != null) {
                            if (ds.encodeRestorePrefixCheckpointAt(slot.df_ckpt_slot.?, &blit)) |_| {
                                df_restored = true;
                            } else |_| {}
                        }
                    }
                    blit.end();
                    _ = try cb.commitAndWait(null, "muse_exact_prefix_restore");
                }
                self.session.finishRestorePrefixSnapshot(snap);
                self.live_swa_valid_from = snap.pos -| snap.swa_saved_len;
                if (target_pos < snap.pos) {
                    self.session.rollbackTo(target_pos);
                }
                self.committed_tokens.clearRetainingCapacity();
                try self.committed_tokens.appendSlice(self.allocator, req.prompt);
                if (matched_h > 0) {
                    try self.committed_tokens.appendSlice(self.allocator, slot.header_tokens[0..matched_h]);
                }
                self.committed_valid = true;
                if (df_ptr) |ds| {
                    if (df_restored) {
                        ds.finishRestorePrefixCheckpointAt(slot.df_ckpt_slot.?);
                        df_synced = true;
                    } else {
                        ds.resetLiveContext();
                        df_synced = false;
                    }
                    self.committed_df_synced = (ds.ctx_len == self.session.pos);
                }
            }
            live_exact_deferred = false;
            need_restore_exact_slot = null;
        } else if (spec_prefill_out.used_spec_hdr) {
            // 100% lossless Speculative Channel-Header Prefill: emit verified header + first visible
            // token in ONE pushBatch call (cutting short/sibling/next-turn TTFT nearly in half!).
            self.spec_proposed += spec_prefill_out.spec_proposed_h;
            var hit_eos = false;
            var stop_in_hdr = false;
            var emitted_hdr: usize = 0;
            for (0..spec_prefill_out.spec_accepted_h) |hi| {
                const tok = spec_prefill_out.spec_tokens[hi];
                if (self.isStop(req, tok, emitted + replay_len)) {
                    hit_eos = true;
                    stop_in_hdr = true;
                    break;
                }
                replay_burst[replay_len] = tok;
                replay_len += 1;
                emitted_hdr += 1;
                if (first_obs_len < MAX_SPEC_PREFILL_HEADER) {
                    first_obs_buf[first_obs_len] = tok;
                    first_obs_len += 1;
                }
                if (req.mask) |m| m.advanceToken(tok);
                cur_tok = tok;
                if (emitted + replay_len >= req.max_new_tokens) {
                    stop_in_hdr = true;
                    break;
                }
            }
            if (!stop_in_hdr) {
                if (self.isStop(req, spec_prefill_out.spec_bonus_tok, emitted + replay_len)) {
                    hit_eos = true;
                } else if (emitted + replay_len < req.max_new_tokens) {
                    replay_burst[replay_len] = spec_prefill_out.spec_bonus_tok;
                    replay_len += 1;
                    if (first_obs_len < MAX_SPEC_PREFILL_HEADER) {
                        first_obs_buf[first_obs_len] = spec_prefill_out.spec_bonus_tok;
                        first_obs_len += 1;
                    }
                    if (req.mask) |m| m.advanceToken(spec_prefill_out.spec_bonus_tok);
                    cur_tok = spec_prefill_out.spec_bonus_tok;
                }
            }
            spec_emitted_hdr = emitted_hdr;
            self.spec_accepted += emitted_hdr;
            self.channel_header_cache.recordSpecOutcome(
                req.prompt,
                spec_prefill_out.spec_proposed_h,
                spec_prefill_out.spec_accepted_h,
                first_obs_buf[0..first_obs_len],
                mc.vocab_size,
            );
            obs_recorded = true;
            if (emitted_hdr < spec_prefill_out.spec_accepted_h) {
                const target_pos = req.prompt.len + emitted_hdr;
                self.session.rollbackTo(target_pos);
                if (deferred_df_tail_cnt > 0) {
                    deferred_df_tail_cnt = deferred_df_tail_cnt -| (spec_prefill_out.spec_accepted_h - emitted_hdr);
                    if (df_ptr) |ds| {
                        self.committed_df_synced = (ds.ctx_len + deferred_df_tail_cnt == self.session.pos);
                    }
                } else if (df_ptr) |ds| {
                    if (ds.ctx_len > target_pos) {
                        if (ds.ctx_len <= ds.ring_cap) {
                            ds.ctx_len = target_pos;
                            ds.stashed_tap_count = 0;
                            ds.undo_base_ctx_len = null;
                            ds.undo_count = 0;
                        } else {
                            ds.resetLiveContext();
                        }
                    }
                    self.committed_df_synced = (ds.ctx_len == self.session.pos);
                }
            }
            if (emitted_hdr > 0 and self.committed_valid) {
                try self.committed_tokens.appendSlice(self.allocator, spec_prefill_out.spec_tokens[0..emitted_hdr]);
            }
            if (replay_len > 0) {
                try req.emitter.pushBatch(replay_burst[0..replay_len], null);
                emitted += replay_len;
                self.total_tokens_emitted += replay_len;
            }
            if (hit_eos or emitted >= req.max_new_tokens) {
                if (deferred_df_tail_cnt > 0) {
                    if (df_ptr) |ds| {
                        if (self.session.batchSlotTappedSlice(deferred_df_tap_off, deferred_df_tail_cnt)) |tr| {
                            ds.ingestTargetContextGpu(tr, deferred_df_tail_cnt, false) catch {};
                        }
                        self.committed_df_synced = (ds.ctx_len == self.session.pos);
                    }
                    deferred_df_tail_cnt = 0;
                }
                if (req.prompt.len >= 32) {
                    _ = self.savePendingPrefillEndSlot(
                        req.prompt,
                        false,
                        &.{},
                        if (spec_prefill_out.has_argmax_tok) prefill_argmax_tok else null,
                        &spec_prefill_out,
                        spec_emitted_hdr,
                        tail_saved_slot,
                        restored_slot,
                    );
                }
                return .{ .completed = .{
                    .tokens_emitted = emitted,
                    .cached_prompt_tokens = cached_tokens,
                    .stop_reason = if (hit_eos) .eos else .max_tokens,
                } };
            }
        } else {
            // Sample & push token 0 IMMEDIATELY before synchronous DFlash-2 ingest, prefix-cache blit,
            // and suffix indexing so cold TTFT never stalls on snapshot allocation/copy or CPU work!
            var first_lp: ?generation.TokenLogprob = null;
            if (!prefill_has_logits) {
                cur_tok = prefill_argmax_tok;
            } else {
                const first = try self.sampleFromLogits(first_logits, &sampler, &pen_state, req);
                cur_tok = first.tok;
                first_lp = first.logprob;
            }
            if (self.isStop(req, cur_tok, emitted)) {
                if (deferred_df_tail_cnt > 0) {
                    if (df_ptr) |ds| {
                        if (self.session.batchSlotTappedSlice(deferred_df_tap_off, deferred_df_tail_cnt)) |tr| {
                            ds.ingestTargetContextGpu(tr, deferred_df_tail_cnt, false) catch {};
                        }
                        self.committed_df_synced = (muse_images.len == 0 and ds.ctx_len == self.session.pos);
                    }
                    deferred_df_tail_cnt = 0;
                }
                if (muse_images.len == 0 and req.prompt.len >= 32) {
                    if (prefill_has_logits) {
                        _ = self.savePrefixSlot(req.prompt, first_logits, tail_saved_slot, restored_slot);
                    } else {
                        _ = self.savePrefixSlotWithArgmax(req.prompt, cur_tok, tail_saved_slot, restored_slot);
                    }
                }
                return .{ .completed = .{
                    .tokens_emitted = 0,
                    .cached_prompt_tokens = cached_tokens,
                    .stop_reason = .eos,
                } };
            }

            try req.emitter.push(cur_tok, first_lp);
            if (req.mask) |m| m.advanceToken(cur_tok);
            if (req.sampling.hasPenalties()) try pen_state.recordGeneratedToken(self.allocator, cur_tok);
            replay_burst[0] = cur_tok;
            replay_len = 1;
            first_obs_buf[0] = cur_tok;
            first_obs_len = 1;
            emitted += 1;
            self.total_tokens_emitted += 1;
        }

        // Defer synchronous cold prefix-cache snapshot + CPU suffix automaton build past Step 1
        // (and all the way to request end unless SWA is about to wrap!) so cold TTFT never stalls!
        var prefill_end_slot: ?usize = exact_hit_slot;
        var pending_save_prefill_end = false;
        const pending_save_has_logits = prefill_has_logits;
        const pending_save_first_argmax: ?u32 = if (spec_prefill_out.has_argmax_tok) prefill_argmax_tok else null;
        var pending_df_ingest_off: usize = 0;
        var pending_df_ingest_n: usize = 0;
        if (deferred_df_tail_cnt > 0) {
            if (df_ptr) |ds| {
                if (ds.max_ctx_chunk < deferred_df_tail_cnt) {
                    if (self.session.batchSlotTappedSlice(deferred_df_tap_off, deferred_df_tail_cnt)) |tr| {
                        try ds.ingestTargetContextGpu(tr, deferred_df_tail_cnt, false);
                    }
                    self.committed_df_synced = (muse_images.len == 0 and ds.ctx_len == self.session.pos);
                } else {
                    pending_df_ingest_off = deferred_df_tap_off;
                    pending_df_ingest_n = deferred_df_tail_cnt;
                }
            }
            deferred_df_tail_cnt = 0;
        }
        if (muse_images.len == 0 and exact_hit_slot == null and req.prompt.len >= 32) {
            const can_defer_save = (emitted < req.max_new_tokens) and
                (self.session.swa_cap >= mc.sliding_window + self.session.session_cfg.max_verify_tokens) and
                (self.estimateSnapshotGpuBytes(req.prompt.len + MAX_PREFIX_HEADER_STEPS) <= self.max_prefix_cache_gpu_bytes);
            if (can_defer_save) {
                if (pending_save_has_logits) {
                    @memcpy(self.logit_scratch[0..mc.vocab_size], first_logits[0..mc.vocab_size]);
                }
                pending_save_prefill_end = true;
            } else {
                if (pending_df_ingest_n > 0) {
                    if (df_ptr) |ds| {
                        if (self.session.batchSlotTappedSlice(pending_df_ingest_off, pending_df_ingest_n)) |tr| {
                            try ds.ingestTargetContextGpu(tr, pending_df_ingest_n, false);
                        }
                    }
                    pending_df_ingest_n = 0;
                    pending_df_ingest_off = 0;
                }
                prefill_end_slot = self.savePendingPrefillEndSlot(
                    req.prompt,
                    pending_save_has_logits,
                    first_logits,
                    pending_save_first_argmax,
                    &spec_prefill_out,
                    spec_emitted_hdr,
                    tail_saved_slot,
                    restored_slot,
                );
            }
        }

        // Seed suffix drafter immediately in suffix-only mode, or lazily right after Step 1 in cascade mode.
        const use_suffix = (self.config.draft_mode == .suffix or self.config.draft_mode == .cascade);
        var suffix_seeded = false;
        if (use_suffix and df_ptr == null) {
            try self.seedSuffixDrafter(req.prompt, replay_burst[0..replay_len]);
            suffix_seeded = true;
        }

        // Configure adaptive DFlash-2 draft vocabulary window (3.0x smaller lm_head on Muse 202K vocab!)
        var spec_toks_buf: [8]u32 = undefined;
        const special_toks = buildMuseSpecialTokens(
            mc,
            req.eos_token_id,
            if (df_ptr) |ds| ds.weights.config.mask_token_id else null,
            &spec_toks_buf,
        );
        var df_vocab_ctrl = qwen38.dflash2.AdaptiveDraftVocabController.init(mc.vocab_size, special_toks);
        df_vocab_ctrl.observePromptTail(req.prompt);
        for (replay_burst[0..replay_len]) |rt| df_vocab_ctrl.observeToken(rt);
        defer if (df_ptr) |ds| ds.setDraftVocabWindow(.full);

        const greedy = (req.sampling.mode == .greedy);
        const has_penalties = req.sampling.hasPenalties();
        const seeded_stochastic = (!greedy and req.sampling.seed != 0);
        const can_fast_greedy_base = (!req.return_logprobs and !has_penalties and greedy);
        const can_greedy_pen_spec_base = (req.mask == null and !req.return_logprobs and has_penalties and greedy);
        const can_stoch_spec_base = (!req.return_logprobs and !greedy and !seeded_stochastic and (req.mask == null or !has_penalties));
        const can_spec_base = ((can_fast_greedy_base or can_greedy_pen_spec_base or can_stoch_spec_base) and (df_ptr != null or use_suffix));
        const shared_ref = self.session.sharedDFlash2Ref(&self.lm_head_view);
        var df_k_ctrl = MuseDFlash2VerifyKController{};

        var pen_cache = if (has_penalties and req.mask == null and !req.return_logprobs)
            try IncrementalVerifyPenaltyCache.init(self.allocator, &pen_state, req.sampling)
        else
            IncrementalVerifyPenaltyCache{};
        defer pen_cache.deinit(self.allocator);

        const pen_row: []f32 = if (has_penalties and can_spec_base)
            try self.allocator.alloc(f32, mc.vocab_size)
        else
            &.{};
        defer if (pen_row.len > 0) self.allocator.free(pen_row);

        while (emitted < req.max_new_tokens) {
            if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                stop_reason = .cancelled;
                break;
            }
            if (self.session.pos + 1 >= self.config.max_context_tokens) {
                stop_reason = .context_limit;
                break;
            }
            const step_mask_unconstrained = maskIsUnconstrained(req.mask, mc.vocab_size);
            const can_fast_greedy = can_fast_greedy_base and step_mask_unconstrained;
            const can_greedy_pen_spec = can_greedy_pen_spec_base and step_mask_unconstrained;
            const can_stoch_spec = can_stoch_spec_base and step_mask_unconstrained;
            const can_spec = can_spec_base and step_mask_unconstrained;

            // Mid-flight peer arrival handover into Continuous Batch Slot 0!
            if (comptime has_muse_batch_slots) {
                if (waiting_peers) |wp| {
                    if (wp.load(.acquire) > 0 and muse_images.len == 0) {
                        if (df_ptr) |ds| {
                            if (ds.stashed_tap_count > 0) try ds.flushStashedTargetContextGpu();
                            if (pending_df_ingest_n > 0) {
                                if (self.session.batchSlotTappedSlice(pending_df_ingest_off, pending_df_ingest_n)) |tr| {
                                    try ds.ingestTargetContextGpu(tr, pending_df_ingest_n, false);
                                }
                                pending_df_ingest_n = 0;
                                pending_df_ingest_off = 0;
                            }
                        }
                        if (pending_save_prefill_end) {
                            prefill_end_slot = self.savePendingPrefillEndSlot(
                                req.prompt,
                                pending_save_has_logits,
                                self.logit_scratch[0..mc.vocab_size],
                                pending_save_first_argmax,
                                &spec_prefill_out,
                                spec_emitted_hdr,
                                tail_saved_slot,
                                restored_slot,
                            );
                            pending_save_prefill_end = false;
                        }
                        try self.session.prepareCopyFromSessionToBatchSlot(0);
                        {
                            var cb = try self.device.beginCommandBuffer();
                            defer cb.deinit();
                            var blit = try cb.beginBlitEncoder();
                            errdefer blit.end();
                            try self.session.encodeCopyFromSessionToBatchSlot(0, &blit);
                            if (df_ptr) |ds| {
                                try ds.encodeHandoverMainToBatchSlot(0, &blit);
                            }
                            blit.end();
                            _ = try cb.commitAndWait(null, "muse_handover_to_batch");
                        }
                        self.session.finishCopyFromSessionToBatchSlot(0);
                        if (df_ptr) |ds| ds.finishHandoverMainToBatchSlot(0);
                        const handed_pen = pen_state;
                        pen_state = .{};
                        return .{ .handed_over = .{
                            .slot_idx = 0,
                            .req = req,
                            .sampler = sampler,
                            .spec_rng = spec_rng,
                            .penalty_state = handed_pen,
                            .df_vocab_ctrl = df_vocab_ctrl,
                            .df_k_ctrl = df_k_ctrl,
                            .cached_tokens = cached_tokens,
                            .emitted = emitted,
                            .next_tok = cur_tok,
                            .has_df_state = (df_ptr != null),
                        } };
                    }
                }
            }

            const rem_ctx_draft: usize = (self.config.max_context_tokens - 1) -| self.session.pos -| 1;
            if (can_spec and emitted + 2 <= req.max_new_tokens and rem_ctx_draft >= 1) {
                var verify_buf: [MAX_SUFFIX_VERIFY_TOKENS + 1]u32 = undefined;
                verify_buf[0] = cur_tok;
                var draft_len: usize = 0;
                var used_suffix = false;
                var used_dflash2 = false;
                var step_df_cap: usize = 0;
                var step_df_eff_dl: usize = 0;
                var step_df_res: qwen38.dflash2.DFlash2DraftResult = .{};

                // 1. Try SuffixDecoding first (free CPU draft on repetitive/code/JSON spans; up to 31 tokens
                //    when high-confidence so dense 30B amortizes 26.5 GB weights over up to 32 tokens!)
                if (use_suffix and suffix_seeded) {
                    const suf_cfg_cap: usize = if (self.config.draft_k >= 15)
                        MAX_SUFFIX_VERIFY_TOKENS - 1
                    else
                        self.config.draft_k;
                    const max_suf = @min(
                        @min(suf_cfg_cap, self.session.session_cfg.max_verify_tokens - 1),
                        @min(req.max_new_tokens - emitted - 1, rem_ctx_draft),
                    );
                    const min_suf: usize = if (df_ptr != null) df_k_ctrl.adaptiveCascadeMinSuffix(3) else 2;
                    if (max_suf >= @min(min_suf, @as(usize, 3))) {
                        const prop = self.suffix_drafter.propose(max_suf);
                        if (prop.shouldUse() and (prop.len >= min_suf or (prop.warm_cursor_hit and prop.len >= 3))) {
                            const use_len: usize = if (prop.len > 15 and !(prop.confidence >= 0.75 or prop.warm_cursor_hit))
                                15
                            else
                                prop.len;
                            @memcpy(verify_buf[1 .. 1 + use_len], prop.slice()[0..use_len]);
                            draft_len = use_len;
                            used_suffix = true;
                        }
                    }
                }

                // 2. Otherwise use DFlash-2 block-diffusion drafter with adaptive vocab window + adaptive verify-K
                if (draft_len == 0) {
                    if (df_ptr) |ds| {
                        const df_cap = @min(
                            @min(self.config.draft_k, self.session.session_cfg.max_verify_tokens - 1),
                            @min(ds.draftLen(), @min(req.max_new_tokens - emitted - 1, rem_ctx_draft)),
                        );
                        step_df_cap = df_cap;
                        if (df_cap >= 1 and !df_k_ctrl.shouldSkipDraft()) {
                            const eff_dl = df_k_ctrl.draftLimit(df_cap);
                            step_df_eff_dl = eff_dl;
                            ds.setDraftVocabWindow(df_vocab_ctrl.currentWindow());
                            const samp_opt: ?generation.SamplingConfig = if (greedy) null else req.sampling;
                            const rng_opt: ?*generation.SplitMix64 = if (greedy) null else &spec_rng;
                            const t_df0 = metal.profiler.hostTimeNs();
                            step_df_res = if (pending_df_ingest_n > 0 or ds.stashed_tap_count > 0) blk: {
                                const tr = if (pending_df_ingest_n > 0)
                                    (self.session.batchSlotTappedSlice(pending_df_ingest_off, pending_df_ingest_n) orelse metal.BufferSlice.whole(&ds.ctx_taps_buf))
                                else
                                    metal.BufferSlice.whole(&ds.ctx_taps_buf);
                                const r = try ds.ingestAndDraftStepWithLimit(tr, pending_df_ingest_n, cur_tok, shared_ref, samp_opt, rng_opt, eff_dl);
                                pending_df_ingest_n = 0;
                                pending_df_ingest_off = 0;
                                break :blk r;
                            } else try ds.draftStepWithLimit(cur_tok, shared_ref, samp_opt, rng_opt, eff_dl);
                            const t_df1 = metal.profiler.hostTimeNs();
                            if (t_df1 > t_df0) df_k_ctrl.observeDraftStepMs(@as(f64, @floatFromInt(t_df1 - t_df0)) / 1_000_000.0);

                            const avail_df = @min(step_df_res.len, eff_dl);
                            const k = if (!greedy and step_df_res.top_k > 0)
                                df_k_ctrl.resolveStochasticVerifyKForContext(&step_df_res, avail_df, self.session.pos, eff_dl)
                            else
                                df_k_ctrl.resolveVerifyKForContext(step_df_res.slot_probs[0..avail_df], avail_df, self.session.pos, eff_dl);
                            if (k > 0) {
                                @memcpy(verify_buf[1 .. 1 + k], step_df_res.slice()[0..k]);
                                draft_len = k;
                                used_dflash2 = true;
                            } else {
                                df_k_ctrl.recordEarlyExit(df_cap);
                            }
                        }
                    }
                }

                // Async tap stash on suffix hit or skipped/early-exit M=1 step (zero extra DFlash-2 forward!)
                if (pending_df_ingest_n > 0) {
                    if (df_ptr) |ds| {
                        if (self.session.batchSlotTappedSlice(pending_df_ingest_off, pending_df_ingest_n)) |tr| {
                            try ds.stashTargetContextGpu(tr, pending_df_ingest_n);
                        }
                    }
                    pending_df_ingest_n = 0;
                    pending_df_ingest_off = 0;
                }

                if (draft_len > 0) {
                    const saved_pos = self.session.pos;
                    const verify_n = 1 + draft_len;
                    self.spec_proposed += draft_len;
                    const t_v0 = metal.profiler.hostTimeNs();

                    var accepted: usize = 0;
                    var bonus_tok: u32 = 0;
                    var cpu_recorded_accepted_pen = false;
                    var step1_hdr_logits: []const f32 = &.{};
                    var step1_hdr_argmax: [MAX_PREFIX_HEADER_STEPS]u32 = @splat(0);
                    var step1_hdr_argmax_len: usize = 0;
                    var step1_hdr_top64: [MAX_PREFIX_HEADER_STEPS]CachedTop64Row = @splat(.{});
                    var step1_hdr_top64_len: usize = 0;
                    var step1_hdr_unscaled = false;
                    if (can_fast_greedy) {
                        const target_toks = try self.session.verifyTokensGreedy(verify_buf[0..verify_n]);
                        if (pending_save_prefill_end) {
                            const n_copy = @min(MAX_PREFIX_HEADER_STEPS, target_toks.len);
                            @memcpy(step1_hdr_argmax[0..n_copy], target_toks[0..n_copy]);
                            step1_hdr_argmax_len = n_copy;
                        }
                        while (accepted < draft_len and target_toks[accepted] == verify_buf[1 + accepted]) : (accepted += 1) {}
                        bonus_tok = target_toks[accepted];
                    } else if (greedy) {
                        var draft_pen_buf: [muse.session.MAX_GPU_PENALTY_DRAFT]muse.metal_kernels.DraftPenEntry = undefined;
                        var draft_pen_len: usize = 0;
                        var mask_save = IncrementalVerifyPenaltyCache.MaskSave{};
                        const can_gpu_pen = pen_cache.entries.items.len <= muse.session.MAX_GPU_PENALTY_BASE and
                            pen_cache.prepareDraftEntries(verify_buf[1 .. 1 + draft_len], verify_n, &draft_pen_buf, &draft_pen_len, &mask_save);
                        defer pen_cache.restoreMasked(&mask_save);
                        if (can_gpu_pen) {
                            const pen_spec: muse.session.VerifyPenaltySpec = .{
                                .base_entries = pen_cache.entries.items,
                                .draft_entries = draft_pen_buf[0..draft_pen_len],
                                .rep_penalty = req.sampling.repetition_penalty,
                                .pres_penalty = req.sampling.presence_penalty,
                                .freq_penalty = req.sampling.frequency_penalty,
                            };
                            const target_toks = try self.session.verifyTokensGreedyWithPenalties(verify_buf[0..verify_n], pen_spec);
                            while (accepted < draft_len and target_toks[accepted] == verify_buf[1 + accepted]) : (accepted += 1) {}
                            bonus_tok = target_toks[accepted];
                        } else {
                            const target_logits = try self.session.verifyTokens(verify_buf[0..verify_n]);
                            const v_out = try verifyGreedyWithPenalties(
                                self.allocator,
                                verify_buf[1 .. 1 + draft_len],
                                target_logits,
                                mc.vocab_size,
                                req.sampling,
                                &pen_state,
                                pen_row,
                            );
                            accepted = v_out.accepted_count;
                            bonus_tok = v_out.next_token;
                            cpu_recorded_accepted_pen = true;
                        }
                    } else {
                        var sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                        const sparse_opt: ?[]const speculative.SparseDraftDist = if (used_dflash2 and step_df_res.top_k > 0) sblk: {
                            for (0..draft_len) |j| {
                                sparse_dists[j] = .{
                                    .ids = step_df_res.topk_ids[j][0..step_df_res.top_k],
                                    .probs = step_df_res.topk_probs[j][0..step_df_res.top_k],
                                };
                            }
                            break :sblk sparse_dists[0..draft_len];
                        } else null;

                        const explicit_top_k: usize = req.sampling.top_k orelse 0;
                        const valid_exp_k = (explicit_top_k >= 1 and explicit_top_k <= muse.metal_kernels.TOPK_SPLITV_MAX_K);
                        const want_sum_exp_topk = (!has_penalties and valid_exp_k and std.math.isFinite(req.sampling.temperature) and req.sampling.temperature > 0.0) or
                            (req.sampling.top_k == null and (req.sampling.top_p < 1.0 or req.sampling.min_p > 0.0));
                        const gpu_topk_k: usize = if (valid_exp_k)
                            explicit_top_k
                        else if (want_sum_exp_topk)
                            muse.metal_kernels.TOPK_SPLITV_MAX_K
                        else
                            0;
                        const pen_fits_base = !has_penalties or pen_cache.entries.items.len <= muse.session.MAX_GPU_PENALTY_BASE;
                        var can_gpu_topk = (((want_sum_exp_topk and gpu_topk_k >= 1) or (!want_sum_exp_topk and gpu_topk_k >= 2)) and pen_fits_base);

                        var draft_pen_buf: [muse.session.MAX_GPU_PENALTY_DRAFT]muse.metal_kernels.DraftPenEntry = undefined;
                        var draft_pen_len: usize = 0;
                        var mask_save = IncrementalVerifyPenaltyCache.MaskSave{};
                        var pen_spec_opt: ?muse.session.VerifyPenaltySpec = null;

                        if (can_gpu_topk and has_penalties) {
                            if (pen_cache.prepareDraftEntries(verify_buf[1 .. 1 + draft_len], verify_n, &draft_pen_buf, &draft_pen_len, &mask_save)) {
                                pen_spec_opt = .{
                                    .base_entries = pen_cache.entries.items,
                                    .draft_entries = draft_pen_buf[0..draft_pen_len],
                                    .rep_penalty = req.sampling.repetition_penalty,
                                    .pres_penalty = req.sampling.presence_penalty,
                                    .freq_penalty = req.sampling.frequency_penalty,
                                };
                            } else {
                                can_gpu_topk = false;
                            }
                        }
                        defer pen_cache.restoreMasked(&mask_save);

                        if (can_gpu_topk) {
                            const v_out = if (want_sum_exp_topk) sblk: {
                                const tk_res = try self.session.verifyTokensTopKWithSumExp(
                                    verify_buf[0..verify_n],
                                    gpu_topk_k,
                                    req.sampling.temperature,
                                    pen_spec_opt,
                                );
                                if (pending_save_prefill_end and !has_penalties) {
                                    step1_hdr_logits = tk_res.logits;
                                    step1_hdr_unscaled = tk_res.raw_logits_unscaled;
                                    const n_copy = @min(MAX_PREFIX_HEADER_STEPS, verify_n);
                                    var valid_am_prefix: usize = 0;
                                    var am_broken = false;
                                    for (0..n_copy) |ri| {
                                        const ro = ri * tk_res.top_k;
                                        const lg_off = ri * mc.vocab_size;
                                        const row_lg = if (tk_res.logits.len >= lg_off + mc.vocab_size) tk_res.logits[lg_off .. lg_off + mc.vocab_size] else &.{};
                                        if (!am_broken) {
                                            if (extractArgmaxFromTopKStatsRow(tk_res.ids[ro .. ro + tk_res.top_k], tk_res.flags[ri], row_lg, mc.vocab_size)) |am_r| {
                                                step1_hdr_argmax[ri] = am_r;
                                                valid_am_prefix += 1;
                                            } else {
                                                am_broken = true;
                                            }
                                        }
                                        step1_hdr_top64[ri] = buildCachedTop64RowFromTopKStats(
                                            tk_res.ids[ro .. ro + tk_res.top_k],
                                            tk_res.vals[ro .. ro + tk_res.top_k],
                                            tk_res.flags[ri],
                                            tk_res.sum_exp[ri],
                                            req.sampling.temperature,
                                        );
                                    }
                                    step1_hdr_argmax_len = valid_am_prefix;
                                    step1_hdr_top64_len = n_copy;
                                }
                                break :sblk try verifyMuseSparseStochasticFromTopKWithSumExpScratch(
                                    self.allocator,
                                    verify_buf[1 .. 1 + draft_len],
                                    sparse_opt,
                                    tk_res.ids,
                                    tk_res.vals,
                                    tk_res.flags,
                                    tk_res.sum_exp,
                                    tk_res.top_k,
                                    tk_res.logits,
                                    mc.vocab_size,
                                    tk_res.raw_logits_unscaled,
                                    mc.output_multiplier,
                                    mc.final_logit_softcapping,
                                    req.sampling,
                                    &spec_rng,
                                    &self.sparse_verify_scratch,
                                );
                            } else tblk: {
                                const tk_res = try self.session.verifyTokensTopK(verify_buf[0..verify_n], gpu_topk_k, pen_spec_opt);
                                if (pending_save_prefill_end and !has_penalties) {
                                    var any_overflow = false;
                                    for (tk_res.flags) |fl| if ((fl & 2) != 0) {
                                        any_overflow = true;
                                        break;
                                    };
                                    if (!any_overflow) {
                                        step1_hdr_logits = tk_res.logits;
                                        step1_hdr_unscaled = (mc.output_multiplier > 0.0);
                                    }
                                }
                                break :tblk try speculative.verifySparseStochasticFromTopK(
                                    self.allocator,
                                    verify_buf[1 .. 1 + draft_len],
                                    sparse_opt,
                                    tk_res.ids,
                                    tk_res.vals,
                                    tk_res.flags,
                                    tk_res.top_k,
                                    tk_res.logits,
                                    mc.vocab_size,
                                    req.sampling,
                                    &spec_rng,
                                );
                            };
                            accepted = v_out.accepted_count;
                            bonus_tok = v_out.next_token;
                        } else {
                            const target_logits = try self.session.verifyTokens(verify_buf[0..verify_n]);
                            if (pending_save_prefill_end and !has_penalties) {
                                step1_hdr_logits = target_logits;
                                step1_hdr_unscaled = false;
                            }
                            const v_out = if (has_penalties) pblk: {
                                cpu_recorded_accepted_pen = true;
                                break :pblk try verifySparseStochasticWithPenalties(
                                    self.allocator,
                                    verify_buf[1 .. 1 + draft_len],
                                    sparse_opt,
                                    target_logits,
                                    mc.vocab_size,
                                    req.sampling,
                                    &pen_state,
                                    pen_row,
                                    &spec_rng,
                                );
                            } else try speculative.verifySparseStochastic(
                                self.allocator,
                                verify_buf[1 .. 1 + draft_len],
                                sparse_opt,
                                target_logits,
                                mc.vocab_size,
                                req.sampling,
                                &spec_rng,
                            );
                            accepted = v_out.accepted_count;
                            bonus_tok = v_out.next_token;
                        }
                    }
                    const t_v1 = metal.profiler.hostTimeNs();
                    if (t_v1 > t_v0) df_k_ctrl.observeVerifyStepMs(verify_n, @as(f64, @floatFromInt(t_v1 - t_v0)) / 1_000_000.0);
                    self.noteLivePosAdvance(saved_pos + verify_n);

                    // Coalesce all accepted draft tokens + bonus token into ONE emitter.pushBatch call!
                    var burst_toks: [MAX_SUFFIX_VERIFY_TOKENS + 1]u32 = undefined;
                    var burst_len: usize = 0;
                    var emitted_drafts: usize = 0;
                    var hit_eos = false;
                    var stop_in_drafts = false;
                    var hit_mask_constrained = false;

                    for (0..accepted) |ai| {
                        const target_tok = verify_buf[1 + ai];
                        if (self.isStop(req, target_tok, emitted + burst_len)) {
                            hit_eos = true;
                            stop_in_drafts = true;
                            break;
                        }
                        burst_toks[burst_len] = target_tok;
                        burst_len += 1;
                        emitted_drafts += 1;
                        if (first_obs_len < MAX_SPEC_PREFILL_HEADER) {
                            first_obs_buf[first_obs_len] = target_tok;
                            first_obs_len += 1;
                        }
                        df_vocab_ctrl.observeToken(target_tok);
                        if (req.mask) |m| m.advanceToken(target_tok);
                        if (has_penalties) {
                            if (!cpu_recorded_accepted_pen) try pen_state.recordGeneratedToken(self.allocator, target_tok);
                            try pen_cache.recordGenerated(self.allocator, target_tok);
                        }
                        if (use_suffix and suffix_seeded) try self.suffix_drafter.appendToken(target_tok);
                        cur_tok = target_tok;
                        if (emitted + burst_len >= req.max_new_tokens) {
                            stop_in_drafts = true;
                            break;
                        }
                        if (req.mask) |m| {
                            if (!m.isUnconstrained()) {
                                hit_mask_constrained = true;
                                stop_in_drafts = true;
                                break;
                            }
                        }
                    }

                    if (!stop_in_drafts) {
                        if (self.isStop(req, bonus_tok, emitted + burst_len)) {
                            hit_eos = true;
                        } else if (emitted + burst_len < req.max_new_tokens) {
                            burst_toks[burst_len] = bonus_tok;
                            burst_len += 1;
                            if (first_obs_len < MAX_SPEC_PREFILL_HEADER) {
                                first_obs_buf[first_obs_len] = bonus_tok;
                                first_obs_len += 1;
                            }
                            df_vocab_ctrl.observeToken(bonus_tok);
                            if (req.mask) |m| m.advanceToken(bonus_tok);
                            if (has_penalties) {
                                try pen_state.recordGeneratedToken(self.allocator, bonus_tok);
                                try pen_cache.recordGenerated(self.allocator, bonus_tok);
                            }
                            if (use_suffix and suffix_seeded) try self.suffix_drafter.appendToken(bonus_tok);
                            cur_tok = bonus_tok;
                        }
                    }

                    if (burst_len > 0) {
                        try req.emitter.pushBatch(burst_toks[0..burst_len], null);
                        emitted += burst_len;
                        self.total_tokens_emitted += burst_len;
                    }
                    if (!obs_recorded and first_obs_len >= MAX_SPEC_PREFILL_HEADER) {
                        self.channel_header_cache.observeEmitted(req.prompt, first_obs_buf[0..first_obs_len], mc.vocab_size);
                        obs_recorded = true;
                    }

                    self.spec_accepted += accepted;
                    if (used_suffix) self.suffix_drafter.recordOutcome(draft_len, accepted);
                    if (used_dflash2) df_k_ctrl.recordVerifiedStep(step_df_eff_dl, draft_len, accepted, step_df_cap);

                    const kept = if (hit_mask_constrained) emitted_drafts else 1 + emitted_drafts;
                    self.session.rollbackTo(saved_pos + kept);
                    if (self.committed_valid) {
                        try self.committed_tokens.appendSlice(self.allocator, verify_buf[0..kept]);
                    }
                    if (df_ptr != null) {
                        pending_df_ingest_off = 0;
                        pending_df_ingest_n = kept;
                    }

                    // Flush deferred prefill-end snapshot mid-decode ONLY when either:
                    // (a) we captured step-1 / spec-prefill header predictions (argmax, top64, or logits), OR
                    // (b) SWA ring is about to wrap past `req.prompt.len`!
                    // Otherwise keep streaming with ZERO snapshot stall and save cleanly after completion!
                    const swa_slack = self.session.swa_cap -| mc.sliding_window;
                    const near_swa_wrap = (self.session.pos + self.session.session_cfg.max_verify_tokens > req.prompt.len + swa_slack);
                    const is_step1_after_prefill = (saved_pos == req.prompt.len + spec_emitted_hdr);
                    const has_step1_hdr_logits = (is_step1_after_prefill and
                        !spec_prefill_out.used_spec_hdr and
                        pending_save_has_logits and
                        req.prompt.len >= MIN_HEADER_CACHE_PROMPT_TOKENS and
                        !has_penalties and
                        step1_hdr_logits.len >= kept * mc.vocab_size);
                    const has_step1_hdr_argmax = (is_step1_after_prefill and
                        !spec_prefill_out.used_spec_hdr and
                        !pending_save_has_logits and
                        fast_greedy_req and
                        req.prompt.len >= MIN_HEADER_CACHE_PROMPT_TOKENS and
                        step1_hdr_argmax_len >= kept);
                    const has_spec_hdr = (spec_prefill_out.used_spec_hdr and
                        spec_emitted_hdr > 0 and
                        (spec_prefill_out.spec_has_hdr_argmax or spec_prefill_out.spec_has_hdr_top64));
                    const spec_need_step1_ext = (spec_prefill_out.used_spec_hdr and
                        is_step1_after_prefill and
                        (spec_emitted_hdr == 0 or spec_emitted_hdr < spec_prefill_out.spec_proposed_h));
                    const can_spec_ext_am = (spec_need_step1_ext and fast_greedy_req and step1_hdr_argmax_len >= kept);
                    const can_spec_ext_t64 = (spec_need_step1_ext and !fast_greedy_req and !has_penalties and step1_hdr_top64_len >= kept and spec_prefill_out.first_top64.valid);
                    const has_spec_hdr_save = (has_spec_hdr or can_spec_ext_am or can_spec_ext_t64);
                    const has_step1_hdr = has_step1_hdr_logits or has_step1_hdr_argmax or has_spec_hdr_save;
                    if (pending_save_prefill_end and (has_step1_hdr or near_swa_wrap)) {
                        const post_step1_pos = self.session.pos;
                        if (has_spec_hdr_save) {
                            var comb_toks: [MAX_PREFIX_HEADER_STEPS]u32 = @splat(0);
                            var comb_am: [MAX_PREFIX_HEADER_STEPS]u32 = @splat(0);
                            var comb_t64: [MAX_PREFIX_HEADER_STEPS]CachedTop64Row = @splat(.{});
                            const base_h = @min(spec_emitted_hdr, MAX_PREFIX_HEADER_STEPS);
                            if (base_h > 0) {
                                @memcpy(comb_toks[0..base_h], spec_prefill_out.spec_tokens[0..base_h]);
                                if (spec_prefill_out.spec_has_hdr_argmax) {
                                    @memcpy(comb_am[0..base_h], spec_prefill_out.spec_hdr_argmax[0..base_h]);
                                }
                                if (spec_prefill_out.spec_has_hdr_top64) {
                                    @memcpy(comb_t64[0..base_h], spec_prefill_out.spec_hdr_top64[0..base_h]);
                                }
                            }
                            const h_extra: usize = if (can_spec_ext_am or can_spec_ext_t64)
                                @min(@min(@as(usize, 6), MAX_PREFIX_HEADER_STEPS) -| base_h, kept)
                            else
                                0;
                            if (h_extra > 0) {
                                @memcpy(comb_toks[base_h .. base_h + h_extra], verify_buf[0..h_extra]);
                                if (step1_hdr_argmax_len >= h_extra) {
                                    @memcpy(comb_am[base_h .. base_h + h_extra], step1_hdr_argmax[0..h_extra]);
                                }
                                if (can_spec_ext_t64) {
                                    @memcpy(comb_t64[base_h .. base_h + h_extra], step1_hdr_top64[0..h_extra]);
                                }
                            }
                            const h_total = base_h + h_extra;
                            const target_save_pos = req.prompt.len + h_total;
                            const first_t64_arg: ?CachedTop64Row = if (spec_prefill_out.first_top64.valid) spec_prefill_out.first_top64 else null;
                            const has_comb_am = (base_h == 0 or spec_prefill_out.spec_has_hdr_argmax) and
                                (h_extra == 0 or step1_hdr_argmax_len >= h_extra);
                            const has_comb_t64 = (base_h > 0 and spec_prefill_out.spec_has_hdr_top64) or can_spec_ext_t64;
                            if (h_total > 0 and self.canLiveRollbackTo(target_save_pos)) {
                                if (df_ptr) |ds| {
                                    if (ds.stashed_tap_count > 0) {
                                        ds.flushStashedTargetContextGpu() catch {};
                                    }
                                    if (h_extra > 0 and pending_df_ingest_n == kept and ds.ctx_len == saved_pos) {
                                        if (self.session.tappedHiddenRange(h_extra)) |tr_h| {
                                            ds.ingestTargetContextGpu(tr_h, h_extra, false) catch {};
                                        }
                                        self.session.pos = target_save_pos;
                                        prefill_end_slot = self.savePrefixSlotWithHeaderAndArgmax(
                                            req.prompt,
                                            null,
                                            pending_save_first_argmax,
                                            first_t64_arg,
                                            comb_toks[0..h_total],
                                            &.{},
                                            if (has_comb_am) comb_am[0..h_total] else null,
                                            if (has_comb_t64) comb_t64[0..h_total] else null,
                                            false,
                                            tail_saved_slot,
                                            restored_slot,
                                        );
                                        self.session.pos = post_step1_pos;
                                        if (kept > h_extra) {
                                            if (self.session.batchSlotTappedSlice(h_extra, kept - h_extra)) |tr_rem| {
                                                ds.ingestTargetContextGpu(tr_rem, kept - h_extra, false) catch {};
                                            }
                                        }
                                        pending_df_ingest_n = 0;
                                        pending_df_ingest_off = 0;
                                    } else {
                                        self.session.pos = target_save_pos;
                                        prefill_end_slot = self.savePrefixSlotWithHeaderAndArgmax(
                                            req.prompt,
                                            null,
                                            pending_save_first_argmax,
                                            first_t64_arg,
                                            comb_toks[0..h_total],
                                            &.{},
                                            if (has_comb_am) comb_am[0..h_total] else null,
                                            if (has_comb_t64) comb_t64[0..h_total] else null,
                                            false,
                                            tail_saved_slot,
                                            restored_slot,
                                        );
                                        self.session.pos = post_step1_pos;
                                    }
                                } else {
                                    self.session.pos = target_save_pos;
                                    prefill_end_slot = self.savePrefixSlotWithHeaderAndArgmax(
                                        req.prompt,
                                        null,
                                        pending_save_first_argmax,
                                        first_t64_arg,
                                        comb_toks[0..h_total],
                                        &.{},
                                        if (has_comb_am) comb_am[0..h_total] else null,
                                        if (has_comb_t64) comb_t64[0..h_total] else null,
                                        false,
                                        tail_saved_slot,
                                        restored_slot,
                                    );
                                    self.session.pos = post_step1_pos;
                                }
                            } else {
                                prefill_end_slot = self.savePendingPrefillEndSlot(
                                    req.prompt,
                                    pending_save_has_logits,
                                    self.logit_scratch[0..mc.vocab_size],
                                    pending_save_first_argmax,
                                    &spec_prefill_out,
                                    spec_emitted_hdr,
                                    tail_saved_slot,
                                    restored_slot,
                                );
                            }
                        } else {
                            const h_save: usize = if (has_step1_hdr_logits or has_step1_hdr_argmax)
                                @min(@as(usize, 6), @min(MAX_PREFIX_HEADER_STEPS, kept))
                            else
                                0;
                            const target_save_pos = req.prompt.len + h_save;
                            if (h_save > 0 and self.canLiveRollbackTo(target_save_pos)) {
                                const first_lg_arg: ?[]const f32 = if (pending_save_has_logits) self.logit_scratch[0..mc.vocab_size] else null;
                                const first_am_arg: ?u32 = if (pending_save_has_logits) null else pending_save_first_argmax;
                                const hdr_lg_arg: []const f32 = if (has_step1_hdr_logits) step1_hdr_logits[0 .. h_save * mc.vocab_size] else &.{};
                                const hdr_am_arg: ?[]const u32 = if (has_step1_hdr_argmax) step1_hdr_argmax[0..h_save] else null;
                                if (df_ptr) |ds| {
                                    if (pending_df_ingest_n == kept and ds.ctx_len == req.prompt.len) {
                                        if (self.session.tappedHiddenRange(h_save)) |tr_h| {
                                            ds.ingestTargetContextGpu(tr_h, h_save, false) catch {};
                                        }
                                        self.session.pos = target_save_pos;
                                        prefill_end_slot = self.savePrefixSlotWithHeaderAndArgmax(
                                            req.prompt,
                                            first_lg_arg,
                                            first_am_arg,
                                            null,
                                            verify_buf[0..h_save],
                                            hdr_lg_arg,
                                            hdr_am_arg,
                                            null,
                                            step1_hdr_unscaled,
                                            tail_saved_slot,
                                            restored_slot,
                                        );
                                        self.session.pos = post_step1_pos;
                                        if (kept > h_save) {
                                            if (self.session.batchSlotTappedSlice(h_save, kept - h_save)) |tr_rem| {
                                                ds.ingestTargetContextGpu(tr_rem, kept - h_save, false) catch {};
                                            }
                                        }
                                        pending_df_ingest_n = 0;
                                        pending_df_ingest_off = 0;
                                    } else {
                                        self.session.pos = target_save_pos;
                                        prefill_end_slot = self.savePrefixSlotWithHeaderAndArgmax(
                                            req.prompt,
                                            first_lg_arg,
                                            first_am_arg,
                                            null,
                                            verify_buf[0..h_save],
                                            hdr_lg_arg,
                                            hdr_am_arg,
                                            null,
                                            step1_hdr_unscaled,
                                            tail_saved_slot,
                                            restored_slot,
                                        );
                                        self.session.pos = post_step1_pos;
                                    }
                                } else {
                                    self.session.pos = target_save_pos;
                                    prefill_end_slot = self.savePrefixSlotWithHeaderAndArgmax(
                                        req.prompt,
                                        first_lg_arg,
                                        first_am_arg,
                                        null,
                                        verify_buf[0..h_save],
                                        hdr_lg_arg,
                                        hdr_am_arg,
                                        null,
                                        step1_hdr_unscaled,
                                        tail_saved_slot,
                                        restored_slot,
                                    );
                                    self.session.pos = post_step1_pos;
                                }
                            } else {
                                prefill_end_slot = self.savePendingPrefillEndSlot(
                                    req.prompt,
                                    pending_save_has_logits,
                                    self.logit_scratch[0..mc.vocab_size],
                                    pending_save_first_argmax,
                                    &spec_prefill_out,
                                    spec_emitted_hdr,
                                    tail_saved_slot,
                                    restored_slot,
                                );
                            }
                        }
                        pending_save_prefill_end = false;
                    }
                    if (use_suffix and !suffix_seeded and !hit_eos and emitted < req.max_new_tokens) {
                        var seed_extra: [MAX_SUFFIX_VERIFY_TOKENS + MAX_PREFIX_HEADER_STEPS + 2]u32 = undefined;
                        @memcpy(seed_extra[0..replay_len], replay_burst[0..replay_len]);
                        @memcpy(seed_extra[replay_len .. replay_len + burst_len], burst_toks[0..burst_len]);
                        try self.seedSuffixDrafter(req.prompt, seed_extra[0 .. replay_len + burst_len]);
                        suffix_seeded = true;
                    }

                    if (hit_eos) {
                        stop_reason = .eos;
                        break;
                    }
                    continue;
                }
            }

            // Standard single-token decode step (async tap stash if DFlash-2 active)
            if (pending_df_ingest_n > 0) {
                if (df_ptr) |ds| {
                    if (self.session.batchSlotTappedSlice(pending_df_ingest_off, pending_df_ingest_n)) |tr| {
                        try ds.stashTargetContextGpu(tr, pending_df_ingest_n);
                    }
                }
                pending_df_ingest_n = 0;
                pending_df_ingest_off = 0;
            }
            const fed_tok = cur_tok;
            var step_hit_eos = false;
            const m1_pen_fits = !has_penalties or pen_cache.entries.items.len <= muse.session.MAX_GPU_PENALTY_BASE;
            const m1_explicit_topk: usize = if (!greedy) (req.sampling.top_k orelse 0) else 0;
            const m1_valid_exp = (m1_explicit_topk >= 1 and m1_explicit_topk <= muse.metal_kernels.TOPK_SPLITV_MAX_K and std.math.isFinite(req.sampling.temperature) and req.sampling.temperature > 0.0);
            const m1_want_sumexp = !greedy and (req.sampling.top_k == null) and (req.sampling.top_p < 1.0 or req.sampling.min_p > 0.0);
            const m1_gpu_topk_k: usize = if (m1_valid_exp)
                m1_explicit_topk
            else if (m1_want_sumexp)
                muse.metal_kernels.TOPK_SPLITV_MAX_K
            else
                0;
            const can_m1_gpu_topk = (can_stoch_spec and m1_gpu_topk_k >= 1 and m1_pen_fits);

            const t_m1_0 = metal.profiler.hostTimeNs();
            if (can_fast_greedy) {
                cur_tok = try self.session.stepGreedy(fed_tok);
                self.noteLivePosAdvance(self.session.pos);
                if (self.committed_valid) try self.committed_tokens.append(self.allocator, fed_tok);
                if (df_ptr != null) {
                    pending_df_ingest_off = 0;
                    pending_df_ingest_n = 1;
                }
                if (self.isStop(req, cur_tok, emitted)) {
                    step_hit_eos = true;
                } else {
                    try req.emitter.push(cur_tok, null);
                    df_vocab_ctrl.observeToken(cur_tok);
                    if (req.mask) |m| m.advanceToken(cur_tok);
                    if (use_suffix and suffix_seeded) try self.suffix_drafter.appendToken(cur_tok);
                    emitted += 1;
                    self.total_tokens_emitted += 1;
                }
            } else if (can_greedy_pen_spec and m1_pen_fits) {
                const pen_spec: muse.session.VerifyPenaltySpec = .{
                    .base_entries = pen_cache.entries.items,
                    .draft_entries = &.{},
                    .rep_penalty = req.sampling.repetition_penalty,
                    .pres_penalty = req.sampling.presence_penalty,
                    .freq_penalty = req.sampling.frequency_penalty,
                };
                cur_tok = try self.session.stepGreedyWithPenalties(fed_tok, pen_spec);
                self.noteLivePosAdvance(self.session.pos);
                if (self.committed_valid) try self.committed_tokens.append(self.allocator, fed_tok);
                if (df_ptr != null) {
                    pending_df_ingest_off = 0;
                    pending_df_ingest_n = 1;
                }
                if (self.isStop(req, cur_tok, emitted)) {
                    step_hit_eos = true;
                } else {
                    try req.emitter.push(cur_tok, null);
                    df_vocab_ctrl.observeToken(cur_tok);
                    if (req.mask) |m| m.advanceToken(cur_tok);
                    try pen_state.recordGeneratedToken(self.allocator, cur_tok);
                    try pen_cache.recordGenerated(self.allocator, cur_tok);
                    if (use_suffix and suffix_seeded) try self.suffix_drafter.appendToken(cur_tok);
                    emitted += 1;
                    self.total_tokens_emitted += 1;
                }
            } else if (can_m1_gpu_topk) {
                const pen_spec_opt: ?muse.session.VerifyPenaltySpec = if (has_penalties) .{
                    .base_entries = pen_cache.entries.items,
                    .draft_entries = &.{},
                    .rep_penalty = req.sampling.repetition_penalty,
                    .pres_penalty = req.sampling.presence_penalty,
                    .freq_penalty = req.sampling.frequency_penalty,
                } else null;
                const tk_res = try self.session.stepTopKWithSumExp(fed_tok, m1_gpu_topk_k, req.sampling.temperature, pen_spec_opt);
                self.noteLivePosAdvance(self.session.pos);
                if (self.committed_valid) try self.committed_tokens.append(self.allocator, fed_tok);
                if (df_ptr != null) {
                    pending_df_ingest_off = 0;
                    pending_df_ingest_n = 1;
                }
                try extractMuseSupportFromTopKWithSumExp(
                    self.allocator,
                    tk_res.ids,
                    tk_res.vals,
                    tk_res.flags[0],
                    tk_res.sum_exp[0],
                    tk_res.logits,
                    tk_res.raw_logits_unscaled,
                    mc.output_multiplier,
                    mc.final_logit_softcapping,
                    req.sampling,
                    m1_sparse_scratch,
                );
                cur_tok = speculative.sampleFromSparse(m1_sparse_scratch.items, spec_rng.nextUnitF64());
                if (self.isStop(req, cur_tok, emitted)) {
                    step_hit_eos = true;
                } else {
                    try req.emitter.push(cur_tok, null);
                    df_vocab_ctrl.observeToken(cur_tok);
                    if (req.mask) |m| m.advanceToken(cur_tok);
                    if (has_penalties) {
                        try pen_state.recordGeneratedToken(self.allocator, cur_tok);
                        try pen_cache.recordGenerated(self.allocator, cur_tok);
                    }
                    if (use_suffix and suffix_seeded) try self.suffix_drafter.appendToken(cur_tok);
                    emitted += 1;
                    self.total_tokens_emitted += 1;
                }
            } else {
                const logits = try self.session.step(fed_tok);
                self.noteLivePosAdvance(self.session.pos);
                if (self.committed_valid) try self.committed_tokens.append(self.allocator, fed_tok);
                if (df_ptr != null) {
                    pending_df_ingest_off = 0;
                    pending_df_ingest_n = 1;
                }
                const next = try self.sampleFromLogits(logits, &sampler, &pen_state, req);
                cur_tok = next.tok;
                if (self.isStop(req, cur_tok, emitted)) {
                    step_hit_eos = true;
                } else {
                    try req.emitter.push(cur_tok, next.logprob);
                    df_vocab_ctrl.observeToken(cur_tok);
                    if (req.mask) |m| m.advanceToken(cur_tok);
                    if (has_penalties) {
                        try pen_state.recordGeneratedToken(self.allocator, cur_tok);
                        if (req.mask == null and !req.return_logprobs) try pen_cache.recordGenerated(self.allocator, cur_tok);
                    }
                    if (use_suffix and suffix_seeded) try self.suffix_drafter.appendToken(cur_tok);
                    emitted += 1;
                    self.total_tokens_emitted += 1;
                }
            }
            const t_m1_1 = metal.profiler.hostTimeNs();
            if (t_m1_1 > t_m1_0) df_k_ctrl.observeVerifyStepMs(1, @as(f64, @floatFromInt(t_m1_1 - t_m1_0)) / 1_000_000.0);
            if (!step_hit_eos and first_obs_len < MAX_SPEC_PREFILL_HEADER) {
                first_obs_buf[first_obs_len] = cur_tok;
                first_obs_len += 1;
            }

            const swa_slack_m1 = self.session.swa_cap -| mc.sliding_window;
            const has_spec_hdr_m1 = (spec_prefill_out.used_spec_hdr and
                spec_emitted_hdr > 0 and
                (spec_prefill_out.spec_has_hdr_argmax or spec_prefill_out.spec_has_hdr_top64));
            if (pending_save_prefill_end and (has_spec_hdr_m1 or self.session.pos + self.session.session_cfg.max_verify_tokens > req.prompt.len + swa_slack_m1)) {
                prefill_end_slot = self.savePendingPrefillEndSlot(
                    req.prompt,
                    pending_save_has_logits,
                    self.logit_scratch[0..mc.vocab_size],
                    pending_save_first_argmax,
                    &spec_prefill_out,
                    spec_emitted_hdr,
                    tail_saved_slot,
                    restored_slot,
                );
                pending_save_prefill_end = false;
            }
            if (use_suffix and !suffix_seeded and !step_hit_eos and emitted < req.max_new_tokens) {
                var seed_extra: [MAX_PREFIX_HEADER_STEPS + 2]u32 = undefined;
                @memcpy(seed_extra[0..replay_len], replay_burst[0..replay_len]);
                seed_extra[replay_len] = cur_tok;
                try self.seedSuffixDrafter(req.prompt, seed_extra[0 .. replay_len + 1]);
                suffix_seeded = true;
            }
            if (step_hit_eos) {
                stop_reason = .eos;
                break;
            }
        }

        if (!obs_recorded and first_obs_len >= 2) {
            self.channel_header_cache.observeEmitted(req.prompt, first_obs_buf[0..first_obs_len], mc.vocab_size);
        }

        // Flush deferred prefill-end snapshot and finalize Top64/post-scaled header logits
        // AFTER all tokens have been streamed!
        if (pending_save_prefill_end) {
            prefill_end_slot = self.savePendingPrefillEndSlot(
                req.prompt,
                pending_save_has_logits,
                self.logit_scratch[0..mc.vocab_size],
                pending_save_first_argmax,
                &spec_prefill_out,
                spec_emitted_hdr,
                tail_saved_slot,
                restored_slot,
            );
            pending_save_prefill_end = false;
        }
        if (prefill_end_slot) |psi| {
            self.finalizePrefixSlotHeader(psi);
        }

        // Flush any deferred DFlash-2 taps so live session & decode-end checkpoint stay 100% synced
        // for zero-reprefill multi-turn follow-ups!
        if (df_ptr) |ds| {
            if (ds.stashed_tap_count > 0) {
                ds.flushStashedTargetContextGpu() catch {
                    self.committed_df_synced = false;
                };
            }
            if (pending_df_ingest_n > 0) {
                if (self.session.batchSlotTappedSlice(pending_df_ingest_off, pending_df_ingest_n)) |tr| {
                    ds.ingestTargetContextGpu(tr, pending_df_ingest_n, false) catch {
                        self.committed_df_synced = false;
                    };
                } else {
                    self.committed_df_synced = false;
                }
                pending_df_ingest_n = 0;
                pending_df_ingest_off = 0;
            }
            self.committed_df_synced = (self.committed_valid and ds.ctx_len == self.session.pos);
        }

        if (muse_images.len == 0 and stop_reason != .cancelled and self.committed_valid and
            self.committed_tokens.items.len == self.session.pos and
            self.committed_tokens.items.len > req.prompt.len + 16)
        {
            _ = self.savePrefixSlot(
                self.committed_tokens.items,
                null,
                prefill_end_slot,
                tail_saved_slot orelse restored_slot,
            );
        }

        return .{ .completed = .{
            .tokens_emitted = emitted,
            .cached_prompt_tokens = cached_tokens,
            .stop_reason = stop_reason,
        } };
    }

    pub fn weightsGpuBytes(self: *const MuseServeEngine) u64 {
        var total = self.weights.gpuBytes();
        if (self.external_df_weights) |*e| total += e.gpuByteLen();
        return total;
    }
};

/// Soft total-row cap keeping target verify inside 1 `BM=64` NAX tile (`total_m <= 64`)
/// and DFlash-2 inside `b=8` truncated drafting (`total_b <= 64`) at normal EMA `< 6.0`.
/// Expanding to `M=65..128` adds ~+18 ms target verify (2nd `BM=64` tile) + ~+8 ms DFlash-2
/// (`b=16`, `total_b=128`), so expansion only pays back when combined slot EMA `>= 6.0`.
pub const BATCH_VERIFY_SOFT_ROW_BUDGET: usize = 64;
pub const BATCH_VERIFY_EXPAND_EMA_THRESHOLD: f32 = 6.0;

/// EMA-aware batch draft-budget allocator:
/// - Defaults to soft row budget `64` (`total_m <= 64`, `eff_budget <= 64 - b_len`) when slots
///   have normal combined EMA `< 6.0`, keeping target GEMMs in 1 `BM=64` tile and capping
///   normal-EMA `B >= 5` batches to `k <= 7` so DFlash-2 stays in `b=8` truncation (`total_b <= 64`).
/// - Expands above `64` up to `total_budget` (`MAX_BATCH_VERIFY_ROWS - b_len`, `total_m <= 128`)
///   ONLY when slots' combined mean acceptance weight (`>= 6.0`, e.g. predictable/copy workloads)
///   pays back the 2nd `BM=64` tile + `b=16` DFlash-2 cost.
/// - Distributes the effective budget proportionally to per-slot weights with water-filling so
///   novel slots never starve high-acceptance peers.
pub fn allocateMuseBatchDraftBudget(
    want_k: []const usize,
    weights: []const f32,
    total_budget: usize,
    out_alloc: []usize,
) void {
    const b_len = want_k.len;
    @memset(out_alloc[0..b_len], 0);
    if (b_len == 0 or total_budget == 0) return;

    var active_draft_slots: usize = 0;
    var sum_weight: f32 = 0.0;
    var max_weight: f32 = 0.0;
    for (0..b_len) |bi| {
        if (want_k[bi] > 0) {
            active_draft_slots += 1;
            const w = @max(@as(f32, 0.0), weights[bi]);
            sum_weight += w;
            if (w > max_weight) max_weight = w;
        }
    }
    if (active_draft_slots == 0) return;

    const mean_weight: f32 = sum_weight / @as(f32, @floatFromInt(active_draft_slots));
    const soft_budget: usize = @min(total_budget, BATCH_VERIFY_SOFT_ROW_BUDGET -| b_len);
    const expand_above_soft = (mean_weight >= BATCH_VERIFY_EXPAND_EMA_THRESHOLD);
    const eff_budget: usize = if (expand_above_soft) total_budget else soft_budget;
    if (eff_budget == 0) return;

    // When staying inside the soft 64-row tile with >= 5 drafting slots and no high-EMA slot,
    // cap per-slot draft width to 7 so DFlash-2 stays in `b=8` truncation (`total_b <= 64`).
    const per_slot_cap: usize = if (!expand_above_soft and active_draft_slots >= 5 and max_weight < BATCH_VERIFY_EXPAND_EMA_THRESHOLD)
        7
    else
        std.math.maxInt(usize);

    var sum_want_k: usize = 0;
    for (0..b_len) |bi| {
        if (want_k[bi] > 0) {
            sum_want_k += @min(want_k[bi], per_slot_cap);
        }
    }
    if (sum_want_k <= eff_budget) {
        for (0..b_len) |bi| {
            out_alloc[bi] = @min(want_k[bi], per_slot_cap);
        }
        return;
    }
    if (sum_weight <= 0.0) {
        var rem = eff_budget;
        while (rem > 0) {
            var progressed = false;
            for (0..b_len) |bi| {
                const cap_i = @min(want_k[bi], per_slot_cap);
                if (out_alloc[bi] < cap_i and rem > 0) {
                    out_alloc[bi] += 1;
                    rem -= 1;
                    progressed = true;
                }
            }
            if (!progressed) break;
        }
        return;
    }

    var used_budget: usize = 0;
    for (0..b_len) |bi| {
        const cap_i = @min(want_k[bi], per_slot_cap);
        if (cap_i == 0) continue;
        const share_f = (@as(f32, @floatFromInt(eff_budget)) * @max(@as(f32, 0.0), weights[bi])) / sum_weight;
        const share = std.math.clamp(@as(usize, @intFromFloat(@floor(share_f))), @as(usize, 1), cap_i);
        const take = @min(share, eff_budget -| used_budget);
        out_alloc[bi] = take;
        used_budget += take;
    }
    while (used_budget < eff_budget) {
        var best_bi: ?usize = null;
        var best_w: f32 = -1.0;
        for (0..b_len) |bi| {
            const cap_i = @min(want_k[bi], per_slot_cap);
            if (out_alloc[bi] < cap_i and weights[bi] > best_w) {
                best_w = weights[bi];
                best_bi = bi;
            }
        }
        const target_bi = best_bi orelse break;
        out_alloc[target_bi] += 1;
        used_budget += 1;
    }
}

/// True Continuous Batched Speculative Engine for Muse Glimmer 1.5 (`B = 1..MAX_BATCH_SLOTS`):
/// - Packs multi-slot prefill (`stepPrefillBatch`) across all admitted prompts into ONE dense pass
///   (with `prefillBatchSlotsGreedy` + coalesced 1-CB prefix restores), skipping redundant DFlash-2
///   tap capture/ingest for chunks outside `ring_cap`.
/// - Reuses BOTH exact (0 prefill tokens via saved `first_logits`!) and partial prefix snapshots
///   directly into batch slots via fused `restorePrefixSnapshotToSlot` + DFlash-2 batch checkpoint blit.
/// - Runs Tier-1 per-slot adaptive SuffixDecoding + Tier-2 per-slot `MuseDFlash2VerifyKController`
///   with EMA-weighted `MAX_BATCH_VERIFY_ROWS` (128) budget allocation + novel-slot skipping in `B >= 2`
///   + single-CB fused `ingestAndDraftBatchStep` + ONE W8A8 NAX verify pass + O(1) pure-KV rollback.
/// - Defers and coalesces finished-slot DFlash-2 ingests and prefix snapshot saves into ONE Blit CB
///   at batch drain so active decoding peers never stall mid-batch!
pub const MuseContinuousBatch = struct {
    const Phase = enum {
        empty,
        prefilling,
        decoding,
    };

    const PendingRestore = struct {
        active: bool = false,
        prefix_slot_idx: usize = 0,
        matched: usize = 0,
        exact: bool = false,
        full_snap: bool = false,
        df_ckpt_slot: ?usize = null,
    };

    const PendingPrefixSave = struct {
        active: bool = false,
        tokens: std.ArrayList(u32) = .empty,
        swa_valid_from: usize = 0,
        has_df_state: bool = false,
        protected_a: ?usize = null,
        protected_b: ?usize = null,

        fn deinit(self: *PendingPrefixSave, allocator: std.mem.Allocator) void {
            self.tokens.deinit(allocator);
            self.* = .{};
        }
    };

    const Slot = struct {
        phase: Phase = .empty,
        user_ctx: ?*anyopaque = null,
        req: Q38pRunRequest = undefined,
        sampler: generation.Sampler = undefined,
        spec_rng: generation.SplitMix64 = generation.SplitMix64.init(0x9E3779B97F4A7C15),
        penalty_state: generation.TokenPenaltyState = .{},
        suffix: ?generation.AdaptiveSuffixDrafter = null,
        df_vocab_ctrl: qwen38.dflash2.AdaptiveDraftVocabController = undefined,
        df_k_ctrl: MuseDFlash2VerifyKController = .{},
        exact_hit_slot: ?usize = null,
        restored_slot: ?usize = null,
        prefill_saved_slot: ?usize = null,
        committed_tokens: std.ArrayList(u32) = .empty,
        swa_valid_from: usize = 0,
        cached_tokens: usize = 0,
        prefill_off: usize = 0,
        emitted: usize = 0,
        next_tok: u32 = 0,
        has_df_state: bool = false,

        fn notePosAdvance(self: *Slot, new_pos: usize, swa_cap: usize) void {
            const min_valid = new_pos -| swa_cap;
            if (min_valid > self.swa_valid_from) {
                self.swa_valid_from = min_valid;
            }
        }
    };

    engine: *MuseServeEngine,
    slots: [MAX_BATCH_SLOTS]Slot = @splat(.{}),
    pending_restores: [MAX_BATCH_SLOTS]PendingRestore = @splat(.{}),
    pending_saves: [MAX_BATCH_SLOTS]PendingPrefixSave = @splat(.{}),
    active_count: usize = 0,
    pending_ing_slots: [MAX_BATCH_SLOTS]usize = @splat(0),
    pending_ing_row_offs: [MAX_BATCH_SLOTS]usize = @splat(0),
    pending_ing_counts: [MAX_BATCH_SLOTS]usize = @splat(0),
    pending_ing_n: usize = 0,

    pub fn init(engine: *MuseServeEngine) !MuseContinuousBatch {
        if (!has_muse_batch_slots) return error.InvalidConfig;
        return .{ .engine = engine };
    }

    pub fn deinit(self: *MuseContinuousBatch) void {
        self.flushPendingPrefixSaves();
        self.pending_ing_n = 0;
        for (0..MAX_BATCH_SLOTS) |si| {
            self.pending_restores[si] = .{};
            if (self.slots[si].phase != .empty) {
                self.releaseSlot(si);
            }
        }
    }

    fn flushPendingBatchIngest(self: *MuseContinuousBatch) !void {
        if (self.pending_ing_n == 0) return;
        const n_raw = self.pending_ing_n;
        self.pending_ing_n = 0;
        const df = self.activeDFlash2() orelse return;
        const tb = if (self.engine.session.tap_hidden_buf) |*b| b else return;

        var slots: [MAX_BATCH_SLOTS]usize = undefined;
        var offs: [MAX_BATCH_SLOTS]usize = undefined;
        var cnts: [MAX_BATCH_SLOTS]usize = undefined;
        var n: usize = 0;
        for (0..n_raw) |i| {
            const si = self.pending_ing_slots[i];
            const eligible = si < MAX_BATCH_SLOTS and
                ((self.slots[si].phase == .decoding and self.slots[si].has_df_state) or
                    (self.pending_saves[si].active and self.pending_saves[si].has_df_state));
            if (eligible) {
                slots[n] = si;
                offs[n] = self.pending_ing_row_offs[i];
                cnts[n] = self.pending_ing_counts[i];
                n += 1;
            }
        }
        if (n > 0) {
            try df.ingestBatchTargetContextGpu(slots[0..n], tb, offs[0..n], cnts[0..n]);
        }
    }

    /// Coalesces all admitted slots' prefix-cache restores into ONE `BlitEncoder` CB + ONE wait.
    fn flushPendingRestores(self: *MuseContinuousBatch) !void {
        var r_slots: [MAX_BATCH_SLOTS]usize = undefined;
        var n_r: usize = 0;
        for (0..MAX_BATCH_SLOTS) |si| {
            if (self.pending_restores[si].active) {
                if (self.slots[si].phase == .empty) {
                    self.pending_restores[si] = .{};
                    continue;
                }
                r_slots[n_r] = si;
                n_r += 1;
            }
        }
        if (n_r == 0) return;

        const sess = &self.engine.session;
        const df_opt = self.activeDFlash2();
        var df_restored: [MAX_BATCH_SLOTS]bool = @splat(false);
        var need_cb = false;
        for (0..n_r) |ri| {
            const si = r_slots[ri];
            const pr = self.pending_restores[si];
            const pslot = &self.engine.prefix_slots[pr.prefix_slot_idx];
            if (!pslot.valid or pslot.snap == null) continue;
            const snap = &pslot.snap.?;
            if (snap.pos > 0 or (df_opt != null and pr.df_ckpt_slot != null)) {
                need_cb = true;
                break;
            }
        }

        if (need_cb) {
            var cb = try self.engine.device.beginCommandBuffer();
            defer cb.deinit();
            var blit = try cb.beginBlitEncoder();
            errdefer blit.end();

            for (0..n_r) |ri| {
                const si = r_slots[ri];
                const pr = self.pending_restores[si];
                const pslot = &self.engine.prefix_slots[pr.prefix_slot_idx];
                if (!pslot.valid or pslot.snap == null) continue;
                const snap = &pslot.snap.?;
                if (snap.pos > 0) {
                    try sess.encodeRestorePrefixSnapshotToSlot(si, snap, &blit);
                }
                if (df_opt) |df| {
                    if (pr.df_ckpt_slot) |ck| {
                        const can_df = pr.exact or pr.full_snap or (snap.pos > pr.matched and snap.pos <= df.ring_cap);
                        if (can_df) {
                            df_restored[ri] = df.encodeRestorePrefixCheckpointToBatchSlot(ck, si, &blit) catch false;
                        }
                    }
                }
            }
            blit.end();
            _ = try cb.commitAndWait(null, "muse_batch_prefix_restore_fused");
        }

        for (0..n_r) |ri| {
            const si = r_slots[ri];
            const pr = self.pending_restores[si];
            self.pending_restores[si] = .{};
            const sl = &self.slots[si];
            const pslot = &self.engine.prefix_slots[pr.prefix_slot_idx];
            if (!pslot.valid or pslot.snap == null) continue;
            const snap = &pslot.snap.?;

            sess.finishRestorePrefixSnapshotToSlot(si, snap);
            sl.swa_valid_from = snap.pos -| snap.swa_saved_len;
            if (!pr.exact and !pr.full_snap) {
                sess.rollbackBatchSlot(si, pr.matched);
            }
            if (df_opt) |df| {
                if (df_restored[ri]) {
                    df.finishRestorePrefixCheckpointToBatchSlot(pr.df_ckpt_slot.?, si);
                    if (!pr.exact and !pr.full_snap) {
                        if (df.batch_slots[si]) |*bsl| {
                            if (bsl.ctx_len > pr.matched and bsl.ctx_len <= df.ring_cap) {
                                bsl.ctx_len = pr.matched;
                            } else if (bsl.ctx_len != pr.matched) {
                                df.resetBatchSlot(si) catch {};
                                sl.has_df_state = false;
                            }
                        }
                    }
                } else {
                    df.resetBatchSlot(si) catch {};
                    if (pr.exact or (pr.full_snap and pr.df_ckpt_slot != null)) {
                        sl.has_df_state = false;
                    }
                }
            }
        }
    }

    fn activeProtectedPrefixMask(self: *const MuseContinuousBatch) u16 {
        var mask: u16 = 0;
        for (0..MAX_BATCH_SLOTS) |si| {
            if (self.pending_restores[si].active) {
                const pi = self.pending_restores[si].prefix_slot_idx;
                if (pi < MAX_PREFIX_SLOTS) mask |= (@as(u16, 1) << @intCast(pi));
            }
            if (self.slots[si].phase == .prefilling) {
                if (self.slots[si].exact_hit_slot) |ei| {
                    if (ei < MAX_PREFIX_SLOTS) mask |= (@as(u16, 1) << @intCast(ei));
                }
            }
        }
        return mask;
    }

    /// Flushes all deferred finished-slot prefix saves in ONE coalesced Blit CB (and releases their GPU KV slots).
    fn flushPendingPrefixSaves(self: *MuseContinuousBatch) void {
        var items: [MAX_BATCH_SLOTS]MuseServeEngine.BatchPrefixSaveItem = undefined;
        var save_slots: [MAX_BATCH_SLOTS]usize = undefined;
        var n_save: usize = 0;

        for (0..MAX_BATCH_SLOTS) |si| {
            if (!self.pending_saves[si].active) continue;
            save_slots[n_save] = si;
            n_save += 1;
        }
        if (n_save == 0) return;

        // Ensure any deferred last-step DFlash-2 tap rows for finishing slots are ingested first!
        self.flushPendingBatchIngest() catch {};

        const protected_mask = self.activeProtectedPrefixMask();
        var n_items: usize = 0;
        for (0..n_save) |k| {
            const si = save_slots[k];
            const ps = &self.pending_saves[si];
            if (ps.tokens.items.len == self.engine.session.batchSlotPos(si) and ps.tokens.items.len >= 32) {
                items[n_items] = .{
                    .batch_slot_idx = si,
                    .prompt_prefix = ps.tokens.items,
                    .swa_valid_from = ps.swa_valid_from,
                    .has_df_state = ps.has_df_state,
                    .protected_a = ps.protected_a,
                    .protected_b = ps.protected_b,
                };
                n_items += 1;
            }
        }
        if (n_items > 0) {
            self.engine.savePrefixSlotsFromBatchSlots(items[0..n_items], protected_mask);
        }
        for (0..n_save) |k| {
            const si = save_slots[k];
            self.pending_saves[si].deinit(self.engine.allocator);
            if (self.slots[si].phase == .empty) {
                if (comptime has_muse_batch_slots) {
                    self.engine.session.releaseBatchSlot(si);
                }
            }
        }
    }

    pub fn hasFreeSlot(self: *const MuseContinuousBatch) bool {
        return self.active_count < MAX_BATCH_SLOTS;
    }

    pub fn hasDecodingSlots(self: *const MuseContinuousBatch) bool {
        for (self.slots) |sl| {
            if (sl.phase == .decoding) return true;
        }
        return false;
    }

    pub fn nextPrefillingSlot(self: *const MuseContinuousBatch) ?usize {
        for (self.slots, 0..) |sl, si| {
            if (sl.phase == .prefilling) return si;
        }
        return null;
    }

    pub fn hasShortPrefillOnly(self: *const MuseContinuousBatch) bool {
        var found = false;
        for (self.slots) |sl| {
            if (sl.phase != .prefilling) continue;
            found = true;
            if (sl.req.prompt.len -| sl.cached_tokens > BATCH_SHORT_PREFILL_FAST_CAP) return false;
        }
        return found;
    }

    fn activeDFlash2(self: *MuseContinuousBatch) ?*qwen38.dflash2.DFlash2MetalSession {
        return if (self.engine.df_session != null) &self.engine.df_session.? else null;
    }

    fn useSuffix(self: *const MuseContinuousBatch) bool {
        return self.engine.config.draft_mode == .suffix or self.engine.config.draft_mode == .cascade;
    }

    fn releaseSlot(self: *MuseContinuousBatch, slot_idx: usize) void {
        const sl = &self.slots[slot_idx];
        if (sl.phase == .empty) return;
        self.pending_restores[slot_idx] = .{};
        sl.penalty_state.deinit(self.engine.allocator);
        sl.penalty_state = .{};
        sl.committed_tokens.deinit(self.engine.allocator);
        sl.committed_tokens = .empty;
        if (sl.suffix) |*suf| suf.deinit();
        sl.suffix = null;
        sl.exact_hit_slot = null;
        sl.restored_slot = null;
        sl.prefill_saved_slot = null;
        sl.swa_valid_from = 0;
        sl.phase = .empty;
        sl.user_ctx = null;
        if (self.activeDFlash2()) |df| {
            df.releaseBatchSlot(slot_idx);
        }
        if (comptime has_muse_batch_slots) {
            self.engine.session.releaseBatchSlot(slot_idx);
        }
        self.active_count -= 1;
    }

    pub fn failSlot(self: *MuseContinuousBatch, slot_idx: usize) ?*anyopaque {
        if (slot_idx >= MAX_BATCH_SLOTS or self.slots[slot_idx].phase == .empty) return null;
        const ctx = self.slots[slot_idx].user_ctx;
        self.releaseSlot(slot_idx);
        return ctx;
    }

    pub fn failAllActive(self: *MuseContinuousBatch, out_ctxs: *[MAX_BATCH_SLOTS]*anyopaque) usize {
        self.pending_ing_n = 0;
        for (0..MAX_BATCH_SLOTS) |si| {
            self.pending_restores[si] = .{};
            if (self.pending_saves[si].active) {
                self.pending_saves[si].deinit(self.engine.allocator);
                if (comptime has_muse_batch_slots) {
                    self.engine.session.releaseBatchSlot(si);
                }
            }
        }
        var n: usize = 0;
        for (0..MAX_BATCH_SLOTS) |si| {
            if (self.failSlot(si)) |ctx| {
                out_ctxs[n] = ctx;
                n += 1;
            }
        }
        return n;
    }

    /// Adopts a single-stream request handed over mid-decode into `handover.slot_idx`.
    pub fn adoptHandover(self: *MuseContinuousBatch, handover: *MuseBatchHandoverState, user_ctx: *anyopaque) !usize {
        if (!has_muse_batch_slots) return error.InvalidConfig;
        const si = handover.slot_idx;
        if (si >= MAX_BATCH_SLOTS or self.slots[si].phase != .empty) return error.InvalidConfig;
        if (self.pending_saves[si].active) self.flushPendingPrefixSaves();

        var suf_opt: ?generation.AdaptiveSuffixDrafter = null;
        errdefer if (suf_opt) |*s| s.deinit();
        if (self.useSuffix()) {
            var suf = try generation.AdaptiveSuffixDrafter.init(self.engine.allocator, MUSE_SUFFIX_CONFIG);
            errdefer suf.deinit();
            const seed_start = handover.req.prompt.len -| SUFFIX_MAX_PROMPT_SEED;
            try suf.appendTokens(handover.req.prompt[seed_start..]);
            try suf.appendToken(handover.next_tok);
            suf_opt = suf;
        }

        var committed_toks: std.ArrayList(u32) = .empty;
        errdefer committed_toks.deinit(self.engine.allocator);
        const slot_pos = self.engine.session.batchSlotPos(si);
        if (self.engine.committed_valid and self.engine.committed_tokens.items.len == slot_pos) {
            try committed_toks.appendSlice(self.engine.allocator, self.engine.committed_tokens.items);
        }

        self.slots[si] = .{
            .phase = .decoding,
            .user_ctx = user_ctx,
            .req = handover.req,
            .sampler = handover.sampler,
            .spec_rng = handover.spec_rng,
            .penalty_state = handover.penalty_state,
            .suffix = suf_opt,
            .df_vocab_ctrl = handover.df_vocab_ctrl,
            .df_k_ctrl = handover.df_k_ctrl,
            .exact_hit_slot = null,
            .restored_slot = null,
            .prefill_saved_slot = null,
            .committed_tokens = committed_toks,
            .swa_valid_from = self.engine.live_swa_valid_from,
            .cached_tokens = handover.cached_tokens,
            .prefill_off = handover.req.prompt.len,
            .emitted = handover.emitted,
            .next_tok = handover.next_tok,
            .has_df_state = handover.has_df_state,
        };
        handover.penalty_state = .{};
        self.active_count += 1;
        return si;
    }

    /// Validates and admits a text-only request into the first free batch slot,
    /// reusing ANY matching prefix-cache snapshot (both exact 0-prefill hits via saved `first_logits`
    /// and strict/partial prefix hits!) directly into that slot!
    pub fn admitRequest(self: *MuseContinuousBatch, req: Q38pRunRequest, user_ctx: *anyopaque) !usize {
        if (!has_muse_batch_slots) return error.InvalidConfig;
        if (req.prompt.len == 0) return error.EmptyPrompt;
        const mc = &self.engine.weights.config;
        for (req.prompt) |tok| {
            if (tok >= mc.vocab_size) return error.InvalidTokenId;
        }
        if (req.prompt.len >= self.engine.config.max_context_tokens) return error.ContextLengthExceeded;

        self.engine.ensureWarmupReady();

        // Prefer a free slot without a deferred prefix save so we avoid premature Blit CBs
        // while peers are decoding; if only pending-save slots remain, flush them in 1 fused CB!
        var free_si: ?usize = null;
        for (self.slots, 0..) |sl, si| {
            if (sl.phase == .empty and !self.pending_saves[si].active) {
                free_si = si;
                break;
            }
        }
        if (free_si == null) {
            for (self.slots, 0..) |sl, si| {
                if (sl.phase == .empty) {
                    free_si = si;
                    break;
                }
            }
        }
        const si = free_si orelse return error.InvalidConfig;
        if (self.pending_saves[si].active) {
            self.flushPendingPrefixSaves();
        }

        const sampler = try generation.Sampler.init(req.sampling);
        var pen_state = generation.TokenPenaltyState{};
        errdefer pen_state.deinit(self.engine.allocator);
        if (req.sampling.hasPenalties()) {
            try pen_state.recordPromptTokens(self.engine.allocator, req.prompt);
        }

        const df_opt = self.activeDFlash2();
        var suf_opt: ?generation.AdaptiveSuffixDrafter = null;
        errdefer if (suf_opt) |*s| s.deinit();
        if (self.useSuffix()) {
            var suf = try generation.AdaptiveSuffixDrafter.init(self.engine.allocator, MUSE_SUFFIX_CONFIG);
            errdefer suf.deinit();
            const batch_seed_cap: usize = if (df_opt != null) 4096 else SUFFIX_MAX_PROMPT_SEED;
            const seed_start = req.prompt.len -| batch_seed_cap;
            try suf.appendTokens(req.prompt[seed_start..]);
            suf_opt = suf;
        }

        var spec_buf: [8]u32 = undefined;
        const specials = buildMuseSpecialTokens(
            mc,
            req.eos_token_id,
            if (df_opt) |df| df.weights.config.mask_token_id else null,
            &spec_buf,
        );
        var df_vctrl = qwen38.dflash2.AdaptiveDraftVocabController.init(mc.vocab_size, specials);
        df_vctrl.observePromptTail(req.prompt);

        const sess = &self.engine.session;
        try sess.resetBatchSlot(si);
        errdefer sess.releaseBatchSlot(si);

        var cached_toks: usize = 0;
        var exact_slot: ?usize = null;
        var restored_slot: ?usize = null;
        const swa_valid_from: usize = 0;
        const has_df_state = (df_opt != null);
        var pending_restore = PendingRestore{};

        // Defer GPU KV + DFlash-2 restore blits across all admitted slots into ONE fused Blit CB
        // flushed at the start of `stepPrefillBatch()` (eliminates up to 8 sequential GPU waits!).
        const exact_policy = self.engine.prefixExactPolicy(req);
        if (comptime @hasDecl(muse.MuseMetalSession, "restorePrefixSnapshotToSlot")) {
            if (self.engine.findBestPrefixSlot(req.prompt, exact_policy)) |hit| {
                const pslot = &self.engine.prefix_slots[hit.idx];
                const snap = &pslot.snap.?;
                const exact_usable = hit.exact and hit.matched == req.prompt.len and
                    self.engine.slotSatisfiesExactPolicy(pslot, exact_policy);
                if (exact_usable) {
                    self.engine.prefix_hits += 1;
                    self.engine.prefix_clock += 1;
                    pslot.last_used = self.engine.prefix_clock;
                    try sess.prepareRestorePrefixSnapshotToSlot(si, snap);
                    cached_toks = req.prompt.len;
                    exact_slot = hit.idx;
                    restored_slot = hit.idx;
                    self.engine.cached_prompt_tokens += cached_toks;
                    pending_restore = .{
                        .active = true,
                        .prefix_slot_idx = hit.idx,
                        .matched = req.prompt.len,
                        .exact = true,
                        .full_snap = true,
                        .df_ckpt_slot = pslot.df_ckpt_slot,
                    };
                } else if (!hit.exact and hit.matched < req.prompt.len) {
                    self.engine.prefix_hits += 1;
                    self.engine.prefix_clock += 1;
                    pslot.last_used = self.engine.prefix_clock;
                    const full_snap = (hit.matched == snap.pos);
                    try sess.prepareRestorePrefixSnapshotToSlot(si, snap);
                    cached_toks = hit.matched;
                    restored_slot = hit.idx;
                    self.engine.cached_prompt_tokens += cached_toks;
                    pending_restore = .{
                        .active = true,
                        .prefix_slot_idx = hit.idx,
                        .matched = hit.matched,
                        .exact = false,
                        .full_snap = full_snap,
                        .df_ckpt_slot = pslot.df_ckpt_slot,
                    };
                } else {
                    self.engine.prefix_misses += 1;
                    if (df_opt) |df| try df.resetBatchSlot(si);
                }
            } else {
                self.engine.prefix_misses += 1;
                if (df_opt) |df| try df.resetBatchSlot(si);
            }
        } else {
            if (df_opt) |df| try df.resetBatchSlot(si);
        }

        var committed_toks: std.ArrayList(u32) = .empty;
        errdefer committed_toks.deinit(self.engine.allocator);
        if (cached_toks > 0) {
            try committed_toks.appendSlice(self.engine.allocator, req.prompt[0..cached_toks]);
        }

        const seed_val: u64 = if (req.sampling.seed != 0)
            req.sampling.seed
        else
            (@as(u64, @intCast(si + 1)) *% 0xBF58476D1CE4E5B9);
        self.slots[si] = .{
            .phase = .prefilling,
            .user_ctx = user_ctx,
            .req = req,
            .sampler = sampler,
            .spec_rng = generation.SplitMix64.init(seed_val),
            .penalty_state = pen_state,
            .suffix = suf_opt,
            .df_vocab_ctrl = df_vctrl,
            .df_k_ctrl = .{},
            .exact_hit_slot = exact_slot,
            .restored_slot = restored_slot,
            .prefill_saved_slot = exact_slot,
            .committed_tokens = committed_toks,
            .swa_valid_from = swa_valid_from,
            .cached_tokens = cached_toks,
            .prefill_off = cached_toks,
            .emitted = 0,
            .next_tok = 0,
            .has_df_state = has_df_state,
        };
        self.pending_restores[si] = pending_restore;
        self.active_count += 1;
        return si;
    }

    fn finishSlotDeferred(
        self: *MuseContinuousBatch,
        slot_idx: usize,
        stop_reason: generation.StopReason,
        allow_flush_on_idle: bool,
    ) struct { fin: BatchStepFinished, queued_save: bool } {
        const sl = &self.slots[slot_idx];
        const sess = &self.engine.session;
        const min_save_toks: usize = if (self.engine.weights.config.hidden_size >= 1024) 256 else 32;
        const want_save = (stop_reason != .cancelled and
            sl.committed_tokens.items.len == sess.batchSlotPos(slot_idx) and
            sl.committed_tokens.items.len > sl.req.prompt.len + 16 and
            sl.committed_tokens.items.len >= min_save_toks and
            !self.engine.isShortSidecarPrompt(sl.req.prompt));

        const ctx = sl.user_ctx.?;
        const out = Q38pRunOutcome{
            .stop_reason = stop_reason,
            .cached_prompt_tokens = sl.cached_tokens,
            .tokens_emitted = sl.emitted,
        };

        if (want_save) {
            if (self.pending_saves[slot_idx].active) {
                self.pending_saves[slot_idx].deinit(self.engine.allocator);
            }
            self.pending_saves[slot_idx] = .{
                .active = true,
                .tokens = sl.committed_tokens,
                .swa_valid_from = sl.swa_valid_from,
                .has_df_state = sl.has_df_state,
                .protected_a = sl.prefill_saved_slot,
                .protected_b = sl.restored_slot,
            };
            sl.committed_tokens = .empty;
            self.pending_restores[slot_idx] = .{};
            sl.penalty_state.deinit(self.engine.allocator);
            sl.penalty_state = .{};
            if (sl.suffix) |*suf| suf.deinit();
            sl.suffix = null;
            sl.exact_hit_slot = null;
            sl.restored_slot = null;
            sl.prefill_saved_slot = null;
            sl.swa_valid_from = 0;
            sl.phase = .empty;
            sl.user_ctx = null;
            self.active_count -= 1;
            if (allow_flush_on_idle and self.active_count == 0) {
                self.flushPendingPrefixSaves();
            }
        } else {
            self.releaseSlot(slot_idx);
            if (allow_flush_on_idle and self.active_count == 0) {
                self.flushPendingPrefixSaves();
            }
        }
        return .{
            .fin = .{
                .slot_idx = slot_idx,
                .user_ctx = ctx,
                .outcome = out,
            },
            .queued_save = want_save,
        };
    }

    fn finishSlot(self: *MuseContinuousBatch, slot_idx: usize, stop_reason: generation.StopReason) BatchStepFinished {
        return self.finishSlotDeferred(slot_idx, stop_reason, true).fin;
    }

    fn observeEmittedToken(self: *MuseContinuousBatch, sl: *Slot, tok: u32, record_pen: bool) !void {
        if (record_pen and sl.req.sampling.hasPenalties()) {
            try sl.penalty_state.recordGeneratedToken(self.engine.allocator, tok);
        }
        if (sl.req.mask) |m| m.advanceToken(tok);
        if (sl.suffix) |*suf| try suf.appendToken(tok);
        sl.df_vocab_ctrl.observeToken(tok);
        sl.next_tok = tok;
    }

    fn sampleSlotFromLogits(
        self: *MuseContinuousBatch,
        sl: *Slot,
        logits: []const f32,
    ) !struct { tok: u32, lp: ?generation.TokenLogprob } {
        const vocab = self.engine.weights.config.vocab_size;
        const lg = logits[0..vocab];
        const proc_opt: ?generation.LogitProcessor = if (sl.req.mask) |m| m.logitProcessor() else null;
        const tok = try sl.sampler.sampleFull(self.engine.allocator, lg, &sl.penalty_state, proc_opt);
        const lp: ?generation.TokenLogprob = if (sl.req.return_logprobs)
            try generation.computeTokenLogprobs(lg, tok, sl.req.top_logprobs)
        else
            null;
        return .{ .tok = tok, .lp = lp };
    }

    /// Resolves token 0 for a slot whose prefill just completed (or hit an exact prefix snapshot)
    /// and transitions it to `.decoding` or finishes it immediately.
    fn completePrefillSlotWithLogits(
        self: *MuseContinuousBatch,
        si: usize,
        row_lg: []const f32,
        finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished,
        fin_count: *usize,
    ) !void {
        const sess = &self.engine.session;
        const sl = &self.slots[si];
        const exact_slot_idx = sl.exact_hit_slot;
        sl.exact_hit_slot = null;

        if (sl.req.max_new_tokens == 0) {
            finished_out[fin_count.*] = self.finishSlot(si, .max_tokens);
            fin_count.* += 1;
            return;
        }
        if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
            finished_out[fin_count.*] = self.finishSlot(si, .cancelled);
            fin_count.* += 1;
            return;
        }

        if (exact_slot_idx) |ei| {
            if (sl.req.sampling.mode != .greedy or sl.req.return_logprobs or sl.req.mask != null or sl.req.sampling.hasPenalties()) {
                self.engine.finalizePrefixSlotHeader(ei);
            }
            const pslot = &self.engine.prefix_slots[ei];
            if (pslot.valid and pslot.header_len > 0) {
                const vocab = self.engine.weights.config.vocab_size;
                const slot_exact_policy = self.engine.prefixExactPolicy(sl.req);
                const fast_greedy_slot = slot_exact_policy.fast_greedy;
                const fast_stoch_top64_slot = slot_exact_policy.fast_stoch_top64;
                const scratch = &self.engine.sparse_verify_scratch.active;

                const first: struct { tok: u32, logprob: ?generation.TokenLogprob } = if (pslot.first_logits.len < vocab and pslot.has_first_argmax and fast_greedy_slot)
                    .{ .tok = pslot.first_argmax, .logprob = null }
                else blk: {
                    const s = try self.engine.sampleCachedPrefixRow(
                        pslot.first_logits,
                        pslot.first_argmax,
                        &pslot.first_top64,
                        &sl.sampler,
                        &sl.spec_rng,
                        &sl.penalty_state,
                        sl.req,
                        scratch,
                    );
                    break :blk .{ .tok = s.tok, .logprob = s.logprob };
                };
                if (self.engine.isStop(sl.req, first.tok, sl.emitted)) {
                    finished_out[fin_count.*] = self.finishSlot(si, .eos);
                    fin_count.* += 1;
                    return;
                }
                var burst: [MAX_PREFIX_HEADER_STEPS + 1]u32 = undefined;
                var lps: [MAX_PREFIX_HEADER_STEPS + 1]generation.TokenLogprob = undefined;
                burst[0] = first.tok;
                if (first.logprob) |lp| lps[0] = lp;
                var blen: usize = 1;
                sl.emitted += 1;
                try self.observeEmittedToken(sl, first.tok, true);

                var matched_h: usize = 0;
                var hit_eos = false;
                while (matched_h < pslot.header_len and sl.emitted < sl.req.max_new_tokens) {
                    if (sl.next_tok != pslot.header_tokens[matched_h]) break;
                    const nxt: struct { tok: u32, logprob: ?generation.TokenLogprob } = if (pslot.header_logits.len < (matched_h + 1) * vocab) blk: {
                        if (fast_greedy_slot) {
                            if (matched_h >= pslot.header_argmax_valid_len) break;
                            break :blk .{ .tok = pslot.header_argmax[matched_h], .logprob = null };
                        }
                        if (fast_stoch_top64_slot and pslot.header_top64[matched_h].canSatisfySampling(sl.req.sampling)) {
                            const s = try self.engine.sampleCachedPrefixRow(
                                &.{},
                                pslot.header_argmax[matched_h],
                                &pslot.header_top64[matched_h],
                                &sl.sampler,
                                &sl.spec_rng,
                                &sl.penalty_state,
                                sl.req,
                                scratch,
                            );
                            break :blk .{ .tok = s.tok, .logprob = s.logprob };
                        }
                        break;
                    } else blk: {
                        const h_lg = pslot.header_logits[matched_h * vocab .. (matched_h + 1) * vocab];
                        const s = try self.engine.sampleCachedPrefixRow(
                            h_lg,
                            pslot.header_argmax[matched_h],
                            &pslot.header_top64[matched_h],
                            &sl.sampler,
                            &sl.spec_rng,
                            &sl.penalty_state,
                            sl.req,
                            scratch,
                        );
                        break :blk .{ .tok = s.tok, .logprob = s.logprob };
                    };
                    matched_h += 1;
                    if (self.engine.isStop(sl.req, nxt.tok, sl.emitted)) {
                        hit_eos = true;
                        break;
                    }
                    burst[blen] = nxt.tok;
                    if (nxt.logprob) |lp| lps[blen] = lp;
                    blen += 1;
                    sl.emitted += 1;
                    try self.observeEmittedToken(sl, nxt.tok, true);
                }

                try sl.req.emitter.pushBatch(burst[0..blen], if (sl.req.return_logprobs) lps[0..blen] else null);
                self.engine.total_tokens_emitted += blen;

                const target_pos = sl.req.prompt.len + matched_h;
                if (target_pos < sess.batchSlotPos(si)) {
                    sess.rollbackBatchSlot(si, target_pos);
                }
                if (matched_h > 0 and sl.committed_tokens.items.len == sl.req.prompt.len) {
                    try sl.committed_tokens.appendSlice(self.engine.allocator, pslot.header_tokens[0..matched_h]);
                }
                if (matched_h < pslot.header_len and sl.has_df_state) {
                    if (self.activeDFlash2()) |df| {
                        df.resetBatchSlot(si) catch {};
                        sl.has_df_state = false;
                    }
                }
                if (hit_eos) {
                    finished_out[fin_count.*] = self.finishSlot(si, .eos);
                    fin_count.* += 1;
                    return;
                }
                if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.max_seq) {
                    finished_out[fin_count.*] = self.finishSlot(si, .max_tokens);
                    fin_count.* += 1;
                    return;
                }
                sl.phase = .decoding;
                return;
            }
        }

        const first: struct { tok: u32, lp: ?generation.TokenLogprob } = if (row_lg.len == 0 and exact_slot_idx != null) blk: {
            const pslot = &self.engine.prefix_slots[exact_slot_idx.?];
            const slot_policy = self.engine.prefixExactPolicy(sl.req);
            if (slot_policy.fast_greedy and pslot.has_first_argmax) {
                break :blk .{ .tok = pslot.first_argmax, .lp = null };
            }
            const s = try self.engine.sampleCachedPrefixRow(
                &.{},
                pslot.first_argmax,
                &pslot.first_top64,
                &sl.sampler,
                &sl.spec_rng,
                &sl.penalty_state,
                sl.req,
                &self.engine.sparse_verify_scratch.active,
            );
            break :blk .{ .tok = s.tok, .lp = s.logprob };
        } else blk: {
            const s = try self.sampleSlotFromLogits(sl, row_lg);
            break :blk .{ .tok = s.tok, .lp = s.lp };
        };
        if (self.engine.isStop(sl.req, first.tok, sl.emitted)) {
            if (exact_slot_idx == null and
                row_lg.len > 0 and
                sl.req.prompt.len >= 32 and
                sl.committed_tokens.items.len == sess.batchSlotPos(si) and
                !self.engine.isShortSidecarPrompt(sl.req.prompt))
            {
                sl.prefill_saved_slot = self.engine.savePrefixSlotFromBatchSlotProtected(
                    si,
                    sl.req.prompt,
                    row_lg,
                    sl.swa_valid_from,
                    sl.has_df_state,
                    sl.restored_slot,
                    null,
                    self.activeProtectedPrefixMask(),
                );
            }
            finished_out[fin_count.*] = self.finishSlot(si, .eos);
            fin_count.* += 1;
            return;
        }
        try sl.req.emitter.push(first.tok, first.lp);
        sl.emitted += 1;
        self.engine.total_tokens_emitted += 1;
        try self.observeEmittedToken(sl, first.tok, true);
        if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.max_seq) {
            if (exact_slot_idx == null and
                row_lg.len > 0 and
                sl.req.prompt.len >= 32 and
                sl.committed_tokens.items.len == sess.batchSlotPos(si) and
                !self.engine.isShortSidecarPrompt(sl.req.prompt))
            {
                sl.prefill_saved_slot = self.engine.savePrefixSlotFromBatchSlotProtected(
                    si,
                    sl.req.prompt,
                    row_lg,
                    sl.swa_valid_from,
                    sl.has_df_state,
                    sl.restored_slot,
                    null,
                    self.activeProtectedPrefixMask(),
                );
            }
            finished_out[fin_count.*] = self.finishSlot(si, .max_tokens);
            fin_count.* += 1;
            return;
        }
        sl.phase = .decoding;
    }

    /// Fast greedy prefill completion using GPU argmax token directly (zero FP32 logit readback).
    fn completePrefillSlotWithArgmax(
        self: *MuseContinuousBatch,
        si: usize,
        first_tok: u32,
        finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished,
        fin_count: *usize,
    ) !void {
        const sess = &self.engine.session;
        const sl = &self.slots[si];
        sl.exact_hit_slot = null;

        if (sl.req.max_new_tokens == 0) {
            finished_out[fin_count.*] = self.finishSlot(si, .max_tokens);
            fin_count.* += 1;
            return;
        }
        if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
            finished_out[fin_count.*] = self.finishSlot(si, .cancelled);
            fin_count.* += 1;
            return;
        }
        if (self.engine.isStop(sl.req, first_tok, sl.emitted)) {
            finished_out[fin_count.*] = self.finishSlot(si, .eos);
            fin_count.* += 1;
            return;
        }
        try sl.req.emitter.push(first_tok, null);
        sl.emitted += 1;
        self.engine.total_tokens_emitted += 1;
        try self.observeEmittedToken(sl, first_tok, false);
        if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.max_seq) {
            finished_out[fin_count.*] = self.finishSlot(si, .max_tokens);
            fin_count.* += 1;
            return;
        }
        sl.phase = .decoding;
    }

    /// Packed multi-slot prefill step:
    /// - Coalesces all newly admitted prefix-cache restores into ONE fused Blit CB!
    /// - Resolves exact prefix-cache hits with ZERO GPU prefill tokens using saved `first_logits`!
    /// - Concatenates all remaining `.prefilling` slots up to `total_budget` into ONE
    ///   `prefillBatchSlotsGreedy` (when all completing slots are fast-greedy) or `prefillBatchSlots`
    ///   dense pass, skipping DFlash-2 tap capture/ingest on early chunks outside `ring_cap`!
    pub fn stepPrefillBatch(
        self: *MuseContinuousBatch,
        total_budget: usize,
        finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished,
    ) !usize {
        if (!has_muse_batch_slots) return 0;

        // Flush all deferred prefix-cache restores across newly admitted slots in ONE Blit CB!
        try self.flushPendingRestores();

        const sess = &self.engine.session;
        const vocab_size = self.engine.weights.config.vocab_size;

        var fin_count: usize = 0;
        var slot_ids: [MAX_BATCH_SLOTS]usize = undefined;
        var n_pref: usize = 0;
        var sum_rem: usize = 0;

        for (0..MAX_BATCH_SLOTS) |si| {
            const sl = &self.slots[si];
            if (sl.phase != .prefilling) continue;
            if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
                finished_out[fin_count] = self.finishSlot(si, .cancelled);
                fin_count += 1;
                continue;
            }
            if (sl.exact_hit_slot) |ei| {
                const pslot = &self.engine.prefix_slots[ei];
                const slot_policy = self.engine.prefixExactPolicy(sl.req);
                if (pslot.valid and self.engine.slotSatisfiesExactPolicy(pslot, slot_policy)) {
                    try self.completePrefillSlotWithLogits(si, pslot.first_logits, finished_out, &fin_count);
                    continue;
                }
                sl.exact_hit_slot = null;
            }
            if (sl.prefill_off >= sl.req.prompt.len) continue;
            slot_ids[n_pref] = si;
            sum_rem += (sl.req.prompt.len - sl.prefill_off);
            n_pref += 1;
        }
        if (n_pref == 0) return fin_count;

        // Flush any deferred decode taps before `prefillBatchSlots` overwrites `sess.tap_hidden_buf`!
        try self.flushPendingBatchIngest();

        const budget = @max(n_pref, @min(total_budget, @min(sess.max_batch, self.engine.batch_tok_flat.len)));
        const df_opt = self.activeDFlash2();

        if (comptime has_muse_prefill_batch_slots) {
            if (sum_rem > budget and n_pref > 1) {
                for (1..n_pref) |i| {
                    const key_si = slot_ids[i];
                    const key_rem = self.slots[key_si].req.prompt.len - self.slots[key_si].prefill_off;
                    var j = i;
                    while (j > 0) : (j -= 1) {
                        const prev_si = slot_ids[j - 1];
                        const prev_rem = self.slots[prev_si].req.prompt.len - self.slots[prev_si].prefill_off;
                        if (prev_rem <= key_rem) break;
                        slot_ids[j] = prev_si;
                    }
                    slot_ids[j] = key_si;
                }
            }

            var lens: [MAX_BATCH_SLOTS]usize = undefined;
            var comp_lg: [MAX_BATCH_SLOTS]bool = undefined;
            var row_offs: [MAX_BATCH_SLOTS]usize = undefined;
            var used_m: usize = 0;
            var any_in_df_win = false;
            var any_comp = false;
            var all_comp_fast_greedy = true;

            for (0..n_pref) |bi| {
                const si = slot_ids[bi];
                const sl = &self.slots[si];
                const rem = sl.req.prompt.len - sl.prefill_off;
                const take: usize = if (sum_rem <= budget)
                    rem
                else blk: {
                    const slots_left = n_pref - bi - 1;
                    const max_here = budget - used_m - slots_left;
                    break :blk @min(rem, max_here);
                };
                row_offs[bi] = used_m;
                lens[bi] = take;
                @memcpy(self.engine.batch_tok_flat[used_m .. used_m + take], sl.req.prompt[sl.prefill_off .. sl.prefill_off + take]);
                comp_lg[bi] = (sl.prefill_off + take == sl.req.prompt.len);
                if (comp_lg[bi]) {
                    any_comp = true;
                    if (sl.req.sampling.mode != .greedy or sl.req.sampling.hasPenalties() or sl.req.return_logprobs or !MuseServeEngine.maskIsUnconstrained(sl.req.mask, vocab_size)) {
                        all_comp_fast_greedy = false;
                    }
                }
                if (df_opt) |df| {
                    if (sl.has_df_state) {
                        const keep_from = sl.req.prompt.len -| df.ring_cap;
                        if (sl.prefill_off + take > keep_from) any_in_df_win = true;
                    }
                }
                used_m += take;
            }

            const saved_taps = sess.num_tap_layers;
            defer sess.num_tap_layers = saved_taps;
            if (df_opt != null and !any_in_df_win and has_df_advance_batch_slot) {
                sess.num_tap_layers = 0;
            }

            const use_greedy_batch_prefill = (comptime has_muse_prefill_batch_slots_greedy) and any_comp and all_comp_fast_greedy;
            var all_argmax: []const u32 = &.{};
            var all_logits: []const f32 = &.{};
            if (use_greedy_batch_prefill) {
                all_argmax = try sess.prefillBatchSlotsGreedy(
                    slot_ids[0..n_pref],
                    self.engine.batch_tok_flat[0..used_m],
                    lens[0..n_pref],
                    comp_lg[0..n_pref],
                );
            } else {
                all_logits = try sess.prefillBatchSlots(
                    slot_ids[0..n_pref],
                    self.engine.batch_tok_flat[0..used_m],
                    lens[0..n_pref],
                    comp_lg[0..n_pref],
                );
            }
            sess.num_tap_layers = saved_taps;

            if (df_opt) |df| {
                if (sess.tap_hidden_buf) |*tb| {
                    if (comptime has_df_advance_batch_slot) {
                        var ing_slots: [MAX_BATCH_SLOTS]usize = undefined;
                        var ing_offs: [MAX_BATCH_SLOTS]usize = undefined;
                        var ing_lens: [MAX_BATCH_SLOTS]usize = undefined;
                        var n_ing: usize = 0;
                        for (0..n_pref) |bi| {
                            const si = slot_ids[bi];
                            const sl = &self.slots[si];
                            if (!sl.has_df_state) continue;
                            const start = sl.prefill_off;
                            const end = start + lens[bi];
                            const keep_from = sl.req.prompt.len -| df.ring_cap;
                            if (end <= keep_from) {
                                try df.advanceBatchSlotContextLen(si, lens[bi]);
                            } else {
                                const skip = keep_from -| start;
                                if (skip > 0) try df.advanceBatchSlotContextLen(si, skip);
                                ing_slots[n_ing] = si;
                                ing_offs[n_ing] = row_offs[bi] + skip;
                                ing_lens[n_ing] = lens[bi] - skip;
                                n_ing += 1;
                            }
                        }
                        if (n_ing > 0) {
                            try df.ingestBatchTargetContextGpu(ing_slots[0..n_ing], tb, ing_offs[0..n_ing], ing_lens[0..n_ing]);
                        }
                    } else {
                        try df.ingestBatchTargetContextGpu(slot_ids[0..n_pref], tb, row_offs[0..n_pref], lens[0..n_pref]);
                    }
                }
            }

            var lg_idx: usize = 0;
            for (0..n_pref) |bi| {
                const si = slot_ids[bi];
                const sl = &self.slots[si];
                const prev_off = sl.prefill_off;
                sl.prefill_off += lens[bi];
                if (sl.committed_tokens.items.len == prev_off) {
                    try sl.committed_tokens.appendSlice(self.engine.allocator, sl.req.prompt[prev_off .. prev_off + lens[bi]]);
                }
                sl.notePosAdvance(sess.batchSlotPos(si), sess.swa_cap);
                if (!comp_lg[bi]) continue;

                if (use_greedy_batch_prefill) {
                    const am_tok = all_argmax[lg_idx];
                    lg_idx += 1;
                    try self.completePrefillSlotWithArgmax(si, am_tok, finished_out, &fin_count);
                } else {
                    const row_lg = all_logits[lg_idx * vocab_size ..][0..vocab_size];
                    lg_idx += 1;
                    try self.completePrefillSlotWithLogits(si, row_lg, finished_out, &fin_count);
                }
            }
            return fin_count;
        } else {
            // Single-slot chunk fallback if `prefillBatchSlots` is not present
            const si = slot_ids[0];
            const sl = &self.slots[si];
            const rem = sl.req.prompt.len - sl.prefill_off;
            const take = @min(rem, budget);
            const is_last = (sl.prefill_off + take == sl.req.prompt.len);
            const lg_opt = try sess.prefillSlotChunk(si, sl.req.prompt[sl.prefill_off .. sl.prefill_off + take], is_last);
            if (df_opt) |df| {
                if (sess.tap_hidden_buf) |*tb| {
                    try df.ingestBatchTargetContextGpu(&.{si}, tb, &.{0}, &.{take});
                }
            }
            const prev_off = sl.prefill_off;
            sl.prefill_off += take;
            if (sl.committed_tokens.items.len == prev_off) {
                try sl.committed_tokens.appendSlice(self.engine.allocator, sl.req.prompt[prev_off .. prev_off + take]);
            }
            sl.notePosAdvance(sess.batchSlotPos(si), sess.swa_cap);
            if (!is_last) return fin_count;
            try self.completePrefillSlotWithLogits(si, lg_opt.?, finished_out, &fin_count);
            return fin_count;
        }
    }

    /// Executes ONE Batched Continuous Speculative Verification step across all active `.decoding` slots:
    /// - Per-slot `MuseDFlash2VerifyKController` + adaptive SuffixDecoding + dynamic `MAX_BATCH_VERIFY_ROWS`
    ///   (64) water-filling so high-EMA / suffix slots claim unused verify rows from novel / finishing slots!
    /// - Single-CB fused `ingestAndDraftBatchStep` (when available) or `draftBatchStep` with merged
    ///   `AdaptiveDraftVocabController` -> ONE 52-layer Muse verify sweep -> O(1) pure-KV rollback ->
    ///   coalesced `emitter.pushBatch`!
    pub fn stepDecode(self: *MuseContinuousBatch, finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished) !usize {
        if (!has_muse_batch_slots) return 0;

        const sess = &self.engine.session;
        const mc = &self.engine.weights.config;
        const vocab_size = mc.vocab_size;
        const df_opt = self.activeDFlash2();

        var fin_count: usize = 0;
        var slot_ids: [MAX_BATCH_SLOTS]usize = undefined;
        var saved_pos: [MAX_BATCH_SLOTS]usize = undefined;
        var b_len: usize = 0;
        var all_fast_greedy = true;

        for (0..MAX_BATCH_SLOTS) |si| {
            const sl = &self.slots[si];
            if (sl.phase != .decoding) continue;

            if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
                finished_out[fin_count] = self.finishSlot(si, .cancelled);
                fin_count += 1;
                continue;
            }
            const cur_p = sess.batchSlotPos(si);
            if (sl.emitted >= sl.req.max_new_tokens or cur_p + 1 >= sess.max_seq) {
                finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                fin_count += 1;
                continue;
            }

            if (sl.req.sampling.mode != .greedy or sl.req.sampling.hasPenalties() or sl.req.return_logprobs or !MuseServeEngine.maskIsUnconstrained(sl.req.mask, vocab_size)) {
                all_fast_greedy = false;
            }
            slot_ids[b_len] = si;
            saved_pos[b_len] = cur_p;
            b_len += 1;
        }
        if (b_len == 0) {
            self.pending_ing_n = 0;
            return fin_count;
        }

        // Phase 1: Per-slot SuffixDecoding + desired draft widths (`want_k`), then allocate
        // `MAX_BATCH_VERIFY_ROWS - b_len` rows proportionally to per-slot EMA acceptance weight!
        var verify_bufs: [MAX_BATCH_SLOTS][MAX_SUFFIX_VERIFY_TOKENS + 1]u32 = undefined;
        var slot_k: [MAX_BATCH_SLOTS]usize = @splat(0);
        var want_k: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_weight: [MAX_BATCH_SLOTS]f32 = @splat(0.0);
        var slot_df_cap: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_used_suffix: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_want_df: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_used_df: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_df_eff_dl: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_df_res: [MAX_BATCH_SLOTS]qwen38.dflash2.DFlash2DraftResult = undefined;

        const max_v_per_slot = self.engine.session.session_cfg.max_verify_tokens - 1;
        const suf_cfg_cap: usize = if (self.engine.config.draft_k >= 15)
            MAX_SUFFIX_VERIFY_TOKENS - 1
        else
            self.engine.config.draft_k;

        for (0..b_len) |bi| {
            const si = slot_ids[bi];
            const sl = &self.slots[si];
            verify_bufs[bi][0] = sl.next_tok;

            const seeded_stochastic = (sl.req.sampling.mode != .greedy and sl.req.sampling.seed != 0);
            const can_spec = !seeded_stochastic and MuseServeEngine.maskIsUnconstrained(sl.req.mask, vocab_size) and (sl.req.mask == null or !sl.req.sampling.hasPenalties()) and !sl.req.return_logprobs and
                (self.engine.config.draft_mode == .suffix or self.engine.config.draft_mode == .dflash2 or self.engine.config.draft_mode == .cascade);
            if (!can_spec or max_v_per_slot == 0) continue;

            const rem_gen = sl.req.max_new_tokens - sl.emitted;
            const rem_ctx = (sess.max_seq - 1) -| saved_pos[bi];
            const hard_cap = @min(max_v_per_slot, @min(rem_gen, rem_ctx) -| 1);
            if (hard_cap == 0) continue;

            if (sl.suffix) |*suf| {
                const max_suf = @min(suf_cfg_cap, hard_cap);
                const min_suf: usize = if (df_opt != null and sl.has_df_state)
                    (if (b_len >= 2)
                        @max(sl.df_k_ctrl.adaptiveCascadeMinSuffix(4), @as(usize, 4))
                    else
                        sl.df_k_ctrl.adaptiveCascadeMinSuffix(3))
                else
                    2;
                if (max_suf >= @min(min_suf, @as(usize, 3))) {
                    const prop = suf.propose(max_suf);
                    if (prop.shouldUse() and (prop.len >= min_suf or (prop.warm_cursor_hit and prop.len >= 3))) {
                        const use_len: usize = if (prop.len > 15 and !(prop.confidence >= 0.75 or prop.warm_cursor_hit))
                            15
                        else
                            prop.len;
                        @memcpy(verify_bufs[bi][1 .. 1 + use_len], prop.slice()[0..use_len]);
                        want_k[bi] = use_len;
                        slot_weight[bi] = @max(@as(f32, 2.0), @as(f32, @floatFromInt(use_len)));
                        slot_used_suffix[bi] = true;
                        continue;
                    }
                }
            }

            if (sl.has_df_state) {
                if (df_opt) |df| {
                    const df_cap = @min(@min(self.engine.config.draft_k, df.draftLen()), hard_cap);
                    slot_df_cap[bi] = df_cap;
                    // Enable `shouldSkipDraft()` + EMA-weighted adaptive width in BOTH `B == 1`
                    // and `B >= 2` so novel slots yield verify rows & DFlash-2 bandwidth to
                    // high-acceptance peers!
                    if (df_cap > 0 and !sl.df_k_ctrl.shouldSkipDraft()) {
                        want_k[bi] = sl.df_k_ctrl.draftLimit(df_cap);
                        slot_weight[bi] = @max(@as(f32, 0.5), sl.df_k_ctrl.ema_df_accepted);
                        slot_want_df[bi] = true;
                    }
                }
            }
        }

        // EMA-weighted allocation of `MAX_BATCH_VERIFY_ROWS - b_len` verify rows across active slots!
        var alloc_k: [MAX_BATCH_SLOTS]usize = @splat(0);
        allocateMuseBatchDraftBudget(
            want_k[0..b_len],
            slot_weight[0..b_len],
            MAX_BATCH_VERIFY_ROWS -| b_len,
            alloc_k[0..b_len],
        );

        var df_req_slots: [MAX_BATCH_SLOTS]usize = undefined;
        var df_req_bi: [MAX_BATCH_SLOTS]usize = undefined;
        var df_req_anchors: [MAX_BATCH_SLOTS]u32 = undefined;
        var df_req_samplings: [MAX_BATCH_SLOTS]?generation.SamplingConfig = undefined;
        var df_req_rngs: [MAX_BATCH_SLOTS]?*generation.SplitMix64 = undefined;
        var n_df_req: usize = 0;
        var df_batch_max_k: usize = 0;
        var merged_win: ?qwen38.dflash2.DFlash2DraftVocabWindow = null;

        for (0..b_len) |bi| {
            if (slot_used_suffix[bi]) {
                if (alloc_k[bi] >= 2) {
                    slot_k[bi] = alloc_k[bi];
                } else {
                    slot_used_suffix[bi] = false;
                }
            } else if (slot_want_df[bi] and alloc_k[bi] > 0) {
                const si = slot_ids[bi];
                const sl = &self.slots[si];
                df_req_slots[n_df_req] = si;
                df_req_bi[n_df_req] = bi;
                df_req_anchors[n_df_req] = sl.next_tok;
                const is_g = (sl.req.sampling.mode == .greedy);
                df_req_samplings[n_df_req] = if (is_g) null else sl.req.sampling;
                df_req_rngs[n_df_req] = if (is_g) null else &sl.spec_rng;
                slot_df_eff_dl[bi] = alloc_k[bi];
                if (alloc_k[bi] > df_batch_max_k) df_batch_max_k = alloc_k[bi];
                const w = sl.df_vocab_ctrl.currentWindow();
                merged_win = if (merged_win) |mw| mergeVocabWindow(mw, w) else w;
                n_df_req += 1;
            }
        }

        if (n_df_req > 0) {
            const df = df_opt.?;
            df.setDraftVocabWindow(merged_win orelse .full);
            defer df.setDraftVocabWindow(.full);
            var df_out: [MAX_BATCH_SLOTS]qwen38.dflash2.DFlash2DraftResult = undefined;
            const shared_ref = sess.sharedDFlash2Ref(&self.engine.lm_head_view);

            if (comptime has_df_fused_batch_ingest_draft) {
                var act_ing_slots: [MAX_BATCH_SLOTS]usize = undefined;
                var act_ing_offs: [MAX_BATCH_SLOTS]usize = undefined;
                var act_ing_cnts: [MAX_BATCH_SLOTS]usize = undefined;
                var n_act_ing: usize = 0;
                const n_raw = self.pending_ing_n;
                self.pending_ing_n = 0;
                for (0..n_raw) |i| {
                    const psi = self.pending_ing_slots[i];
                    const eligible = psi < MAX_BATCH_SLOTS and
                        ((self.slots[psi].phase == .decoding and self.slots[psi].has_df_state) or
                            (self.pending_saves[psi].active and self.pending_saves[psi].has_df_state));
                    if (eligible) {
                        act_ing_slots[n_act_ing] = psi;
                        act_ing_offs[n_act_ing] = self.pending_ing_row_offs[i];
                        act_ing_cnts[n_act_ing] = self.pending_ing_counts[i];
                        n_act_ing += 1;
                    }
                }
                const tb_ptr: *const metal.Buffer = if (sess.tap_hidden_buf) |*tb| tb else &df.ctx_taps_buf;
                try df.ingestAndDraftBatchStep(
                    act_ing_slots[0..n_act_ing],
                    tb_ptr,
                    act_ing_offs[0..n_act_ing],
                    act_ing_cnts[0..n_act_ing],
                    df_req_slots[0..n_df_req],
                    df_req_anchors[0..n_df_req],
                    df_batch_max_k,
                    shared_ref,
                    df_req_samplings[0..n_df_req],
                    df_req_rngs[0..n_df_req],
                    df_out[0..n_df_req],
                );
            } else {
                try self.flushPendingBatchIngest();
                try df.draftBatchStep(
                    df_req_slots[0..n_df_req],
                    df_req_anchors[0..n_df_req],
                    df_batch_max_k,
                    shared_ref,
                    df_req_samplings[0..n_df_req],
                    df_req_rngs[0..n_df_req],
                    df_out[0..n_df_req],
                );
            }

            for (0..n_df_req) |di| {
                const bi = df_req_bi[di];
                const si = slot_ids[bi];
                const sl = &self.slots[si];
                const avail = @min(df_out[di].len, alloc_k[bi]);
                if (avail > 0) {
                    const k_take: usize = if (sl.req.sampling.mode != .greedy and df_out[di].top_k > 0)
                        sl.df_k_ctrl.resolveStochasticVerifyKForContext(
                            &df_out[di],
                            avail,
                            saved_pos[bi],
                            slot_df_eff_dl[bi],
                        )
                    else if (b_len >= 2 and sl.df_k_ctrl.ema_df_accepted >= 1.5)
                        avail
                    else
                        sl.df_k_ctrl.resolveVerifyKForContext(
                            df_out[di].slot_probs[0..avail],
                            avail,
                            saved_pos[bi],
                            slot_df_eff_dl[bi],
                        );
                    if (k_take > 0) {
                        @memcpy(verify_bufs[bi][1 .. 1 + k_take], df_out[di].tokens[0..k_take]);
                        slot_k[bi] = k_take;
                        slot_used_df[bi] = true;
                        slot_df_res[bi] = df_out[di];
                    } else {
                        sl.df_k_ctrl.recordEarlyExit(slot_df_cap[bi]);
                    }
                }
            }
        } else {
            // Flush any deferred taps before `verifyBatchSlots*` overwrites `sess.tap_hidden_buf`!
            try self.flushPendingBatchIngest();
        }

        // Pack flat tokens + lens for ONE 52-layer Muse batched verify sweep!
        var flat_toks: [MAX_BATCH_VERIFY_ROWS]u32 = undefined;
        var lens: [MAX_BATCH_SLOTS]usize = undefined;
        var row_offs: [MAX_BATCH_SLOTS]usize = undefined;
        var total_m: usize = 0;
        for (0..b_len) |bi| {
            row_offs[bi] = total_m;
            const m_b = 1 + slot_k[bi];
            @memcpy(flat_toks[total_m .. total_m + m_b], verify_bufs[bi][0..m_b]);
            lens[bi] = m_b;
            total_m += m_b;
            self.engine.spec_proposed += slot_k[bi];
        }

        // Detect uniform GPU-eligible stochastic verify across all active batch slots
        // (eliminates up to 51.7 MB/step CPU FP32 logit scans during concurrent creative/top_p decode!).
        var batch_gpu_mode: enum { greedy, topk, topk_stats, logits } = if (all_fast_greedy) .greedy else .logits;
        var batch_gpu_topk_k: usize = 0;
        var batch_gpu_temp: f32 = 1.0;
        if (!all_fast_greedy) {
            var all_stats_ok = true;
            var any_need_full_sumexp = false;
            var max_explicit_k: usize = 0;
            var first_sumexp_temp: ?f32 = null;
            var first_any_temp: ?f32 = null;
            for (0..b_len) |bi| {
                const sl = &self.slots[slot_ids[bi]];
                const sc = sl.req.sampling;
                if (sl.req.return_logprobs or !MuseServeEngine.maskIsUnconstrained(sl.req.mask, vocab_size) or sc.hasPenalties() or !isFastStochTopKStatsSampling(sc)) {
                    all_stats_ok = false;
                    break;
                }
                if (first_any_temp == null) first_any_temp = sc.temperature;
                if (sc.top_k) |ek| {
                    if (ek > max_explicit_k) max_explicit_k = ek;
                } else {
                    any_need_full_sumexp = true;
                    if (first_sumexp_temp) |ft| {
                        if (ft != sc.temperature) {
                            all_stats_ok = false;
                            break;
                        }
                    } else {
                        first_sumexp_temp = sc.temperature;
                    }
                }
            }
            if (all_stats_ok) {
                if (first_sumexp_temp orelse first_any_temp) |t_use| {
                    batch_gpu_mode = .topk_stats;
                    batch_gpu_topk_k = if (any_need_full_sumexp)
                        muse.metal_kernels.TOPK_SPLITV_MAX_K
                    else
                        max_explicit_k;
                    batch_gpu_temp = t_use;
                }
            }
        }

        var argmax_all: []const u32 = &.{};
        var logits_all: []const f32 = &.{};
        var topk_res_opt: ?muse.session.VerifyTopKResult = null;
        var topk_stats_opt: ?muse.session.VerifyTopKStatsResult = null;
        switch (batch_gpu_mode) {
            .greedy => {
                argmax_all = try sess.verifyBatchSlotsGreedy(slot_ids[0..b_len], flat_toks[0..total_m], lens[0..b_len]);
            },
            .topk => {
                topk_res_opt = try sess.verifyBatchSlotsTopK(slot_ids[0..b_len], flat_toks[0..total_m], lens[0..b_len], batch_gpu_topk_k);
            },
            .topk_stats => {
                topk_stats_opt = try sess.verifyBatchSlotsTopKWithSumExp(slot_ids[0..b_len], flat_toks[0..total_m], lens[0..b_len], batch_gpu_topk_k, batch_gpu_temp);
            },
            .logits => {
                logits_all = try sess.verifyBatchSlots(slot_ids[0..b_len], flat_toks[0..total_m], lens[0..b_len]);
            },
        }

        var ing_slots: [MAX_BATCH_SLOTS]usize = undefined;
        var ing_row_offs: [MAX_BATCH_SLOTS]usize = undefined;
        var ing_counts: [MAX_BATCH_SLOTS]usize = undefined;
        var n_ing: usize = 0;

        for (0..b_len) |bi| {
            const si = slot_ids[bi];
            const sl = &self.slots[si];
            const k_b = slot_k[bi];
            const ro = row_offs[bi];
            const m_b = 1 + k_b;

            var accepted: usize = 0;
            var bonus_tok: u32 = 0;
            var bonus_lp: ?generation.TokenLogprob = null;
            var pen_recorded_in_verify = false;

            if (batch_gpu_mode == .greedy) {
                const row_am = argmax_all[ro .. ro + m_b];
                while (accepted < k_b and row_am[accepted] == verify_bufs[bi][1 + accepted]) : (accepted += 1) {}
                bonus_tok = row_am[accepted];
            } else if (batch_gpu_mode == .topk_stats) {
                const tks = topk_stats_opt.?;
                const tk = tks.top_k;
                var sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                const sparse_opt: ?[]const speculative.SparseDraftDist = if (k_b > 0 and slot_used_df[bi] and slot_df_res[bi].top_k > 0) sblk: {
                    for (0..k_b) |j| {
                        sparse_dists[j] = .{
                            .ids = slot_df_res[bi].topk_ids[j][0..slot_df_res[bi].top_k],
                            .probs = slot_df_res[bi].topk_probs[j][0..slot_df_res[bi].top_k],
                        };
                    }
                    break :sblk sparse_dists[0..k_b];
                } else null;
                const v_out = try verifyMuseSparseStochasticFromTopKWithSumExpScratch(
                    self.engine.allocator,
                    verify_bufs[bi][1 .. 1 + k_b],
                    sparse_opt,
                    tks.ids[ro * tk .. (ro + m_b) * tk],
                    tks.vals[ro * tk .. (ro + m_b) * tk],
                    tks.flags[ro .. ro + m_b],
                    tks.sum_exp[ro .. ro + m_b],
                    tk,
                    tks.logits[ro * vocab_size .. (ro + m_b) * vocab_size],
                    vocab_size,
                    tks.raw_logits_unscaled,
                    mc.output_multiplier,
                    mc.final_logit_softcapping,
                    sl.req.sampling,
                    if (k_b == 0) &sl.sampler.rng else &sl.spec_rng,
                    &self.engine.sparse_verify_scratch,
                );
                accepted = v_out.accepted_count;
                bonus_tok = v_out.next_token;
            } else if (batch_gpu_mode == .topk) {
                const tkr = topk_res_opt.?;
                const tk = tkr.top_k;
                var sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                const sparse_opt: ?[]const speculative.SparseDraftDist = if (k_b > 0 and slot_used_df[bi] and slot_df_res[bi].top_k > 0) sblk: {
                    for (0..k_b) |j| {
                        sparse_dists[j] = .{
                            .ids = slot_df_res[bi].topk_ids[j][0..slot_df_res[bi].top_k],
                            .probs = slot_df_res[bi].topk_probs[j][0..slot_df_res[bi].top_k],
                        };
                    }
                    break :sblk sparse_dists[0..k_b];
                } else null;
                const v_out = try speculative.verifySparseStochasticFromTopK(
                    self.engine.allocator,
                    verify_bufs[bi][1 .. 1 + k_b],
                    sparse_opt,
                    tkr.ids[ro * tk .. (ro + m_b) * tk],
                    tkr.vals[ro * tk .. (ro + m_b) * tk],
                    tkr.flags[ro .. ro + m_b],
                    tk,
                    tkr.logits[ro * vocab_size .. (ro + m_b) * vocab_size],
                    vocab_size,
                    sl.req.sampling,
                    if (k_b == 0) &sl.sampler.rng else &sl.spec_rng,
                );
                accepted = v_out.accepted_count;
                bonus_tok = v_out.next_token;
            } else {
                const slot_logits = logits_all[ro * vocab_size .. (ro + m_b) * vocab_size];
                const slot_has_pen = sl.req.sampling.hasPenalties();
                if (k_b == 0) {
                    const sampled = try self.sampleSlotFromLogits(sl, slot_logits[0..vocab_size]);
                    bonus_tok = sampled.tok;
                    bonus_lp = sampled.lp;
                } else if (sl.req.sampling.mode == .greedy) {
                    if (slot_has_pen) {
                        const v_out = try verifyGreedyWithPenalties(
                            self.engine.allocator,
                            verify_bufs[bi][1 .. 1 + k_b],
                            slot_logits,
                            vocab_size,
                            sl.req.sampling,
                            &sl.penalty_state,
                            self.engine.logit_scratch[0..vocab_size],
                        );
                        accepted = v_out.accepted_count;
                        bonus_tok = v_out.next_token;
                        pen_recorded_in_verify = true;
                    } else {
                        while (accepted < k_b) : (accepted += 1) {
                            const am = argmaxSliceF32(slot_logits[accepted * vocab_size ..][0..vocab_size]);
                            if (am != verify_bufs[bi][1 + accepted]) {
                                bonus_tok = am;
                                break;
                            }
                        }
                        if (accepted == k_b) {
                            bonus_tok = argmaxSliceF32(slot_logits[k_b * vocab_size ..][0..vocab_size]);
                        }
                    }
                } else {
                    var sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                    const sparse_opt: ?[]const speculative.SparseDraftDist = if (slot_used_df[bi] and slot_df_res[bi].top_k > 0) sblk: {
                        for (0..k_b) |j| {
                            sparse_dists[j] = .{
                                .ids = slot_df_res[bi].topk_ids[j][0..slot_df_res[bi].top_k],
                                .probs = slot_df_res[bi].topk_probs[j][0..slot_df_res[bi].top_k],
                            };
                        }
                        break :sblk sparse_dists[0..k_b];
                    } else null;
                    const v_out = if (slot_has_pen) pblk: {
                        pen_recorded_in_verify = true;
                        break :pblk try verifySparseStochasticWithPenalties(
                            self.engine.allocator,
                            verify_bufs[bi][1 .. 1 + k_b],
                            sparse_opt,
                            slot_logits,
                            vocab_size,
                            sl.req.sampling,
                            &sl.penalty_state,
                            self.engine.logit_scratch[0..vocab_size],
                            &sl.spec_rng,
                        );
                    } else try speculative.verifySparseStochastic(
                        self.engine.allocator,
                        verify_bufs[bi][1 .. 1 + k_b],
                        sparse_opt,
                        slot_logits,
                        vocab_size,
                        sl.req.sampling,
                        &sl.spec_rng,
                    );
                    accepted = v_out.accepted_count;
                    bonus_tok = v_out.next_token;
                }
            }

            self.engine.spec_accepted += accepted;
            if (sl.suffix) |*suf| {
                if (k_b > 0 and slot_used_suffix[bi]) suf.recordOutcome(k_b, accepted);
            }
            if (slot_used_df[bi]) {
                sl.df_k_ctrl.recordVerifiedStep(slot_df_eff_dl[bi], k_b, accepted, slot_df_cap[bi]);
            }

            var burst_toks: [MAX_SUFFIX_VERIFY_TOKENS + 1]u32 = undefined;
            var burst_lps: [MAX_SUFFIX_VERIFY_TOKENS + 1]generation.TokenLogprob = undefined;
            var burst_len: usize = 0;
            var emitted_drafts: usize = 0;
            var stop_reason_opt: ?generation.StopReason = null;
            var hit_mask_constrained = false;

            for (0..accepted) |j| {
                const tok = verify_bufs[bi][1 + j];
                if (self.engine.isStop(sl.req, tok, sl.emitted + burst_len)) {
                    stop_reason_opt = .eos;
                    break;
                }
                burst_toks[burst_len] = tok;
                burst_len += 1;
                emitted_drafts += 1;
                try self.observeEmittedToken(sl, tok, !pen_recorded_in_verify);
                if (sl.emitted + burst_len >= sl.req.max_new_tokens) {
                    stop_reason_opt = .max_tokens;
                    break;
                }
                if (sl.req.mask) |m| {
                    if (!m.isUnconstrained()) {
                        hit_mask_constrained = true;
                        break;
                    }
                }
            }

            const commit_n = if (hit_mask_constrained) emitted_drafts else 1 + emitted_drafts;
            sl.notePosAdvance(saved_pos[bi] + m_b, sess.swa_cap);
            sess.rollbackBatchSlot(si, saved_pos[bi] + commit_n);
            if (sl.committed_tokens.items.len == saved_pos[bi]) {
                try sl.committed_tokens.appendSlice(self.engine.allocator, verify_bufs[bi][0..commit_n]);
            }

            if (stop_reason_opt == null and !hit_mask_constrained) {
                if (self.engine.isStop(sl.req, bonus_tok, sl.emitted + burst_len)) {
                    stop_reason_opt = .eos;
                } else {
                    burst_toks[burst_len] = bonus_tok;
                    if (bonus_lp) |lp| burst_lps[burst_len] = lp;
                    burst_len += 1;
                    try self.observeEmittedToken(sl, bonus_tok, true);
                    if (sl.emitted + burst_len >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.max_seq) {
                        stop_reason_opt = .max_tokens;
                    }
                }
            }

            if (burst_len > 0) {
                try sl.req.emitter.pushBatch(
                    burst_toks[0..burst_len],
                    if (sl.req.return_logprobs and k_b == 0) burst_lps[0..burst_len] else null,
                );
                sl.emitted += burst_len;
                self.engine.total_tokens_emitted += burst_len;
            }

            if (stop_reason_opt) |sr| {
                const had_df = sl.has_df_state;
                const fin_res = self.finishSlotDeferred(si, sr, false);
                finished_out[fin_count] = fin_res.fin;
                fin_count += 1;
                // Fold finishing slot's last DFlash-2 tap rows into the shared `ing_slots`
                // list (zero extra per-slot GPU sync!) only if a deferred prefix save was queued.
                if (fin_res.queued_save and had_df and commit_n > 0) {
                    ing_slots[n_ing] = si;
                    ing_row_offs[n_ing] = ro;
                    ing_counts[n_ing] = commit_n;
                    n_ing += 1;
                }
            } else if (sl.has_df_state) {
                ing_slots[n_ing] = si;
                ing_row_offs[n_ing] = ro;
                ing_counts[n_ing] = commit_n;
                n_ing += 1;
            }
        }

        if (df_opt) |df| {
            if (n_ing > 0) {
                if ((comptime has_df_fused_batch_ingest_draft) and self.active_count > 0) {
                    // Defer tap ingest to fuse into next step's single-CB `ingestAndDraftBatchStep`!
                    @memcpy(self.pending_ing_slots[0..n_ing], ing_slots[0..n_ing]);
                    @memcpy(self.pending_ing_row_offs[0..n_ing], ing_row_offs[0..n_ing]);
                    @memcpy(self.pending_ing_counts[0..n_ing], ing_counts[0..n_ing]);
                    self.pending_ing_n = n_ing;
                } else if (sess.tap_hidden_buf) |*tb| {
                    try df.ingestBatchTargetContextGpu(ing_slots[0..n_ing], tb, ing_row_offs[0..n_ing], ing_counts[0..n_ing]);
                }
            }
        }

        // Flush all deferred finished-slot prefix saves in ONE coalesced Blit CB once batch drains!
        if (self.active_count == 0) {
            self.flushPendingPrefixSaves();
        }

        return fin_count;
    }
};

test "MuseDFlash2VerifyKController and Muse special-token adaptive vocab window" {
    const alloc = std.testing.allocator;
    const lts = try alloc.alloc(muse.LayerType, 4);
    defer alloc.free(lts);
    @memset(lts, .sliding_attention);
    lts[3] = .full_attention;
    const thetas = try alloc.alloc(f32, 4);
    defer alloc.free(thetas);
    @memset(thetas, 500_000.0);
    thetas[3] = 0.0;

    const mc = muse.MuseConfig{
        .allocator = alloc,
        .layer_types = lts,
        .layer_rope_theta = thetas,
    };

    // 1. Verify Muse 202,048 vocab window anchors special tail at 199,936..202,048 (covering 200_000..202_047)
    var spec_buf: [8]u32 = undefined;
    const specials = buildMuseSpecialTokens(&mc, 200_008, 200_019, &spec_buf);
    var vctrl = qwen38.dflash2.AdaptiveDraftVocabController.init(mc.vocab_size, specials);
    try std.testing.expectEqual(@as(usize, 65_536), vctrl.compact_prefix);
    try std.testing.expectEqual(@as(usize, 199_936), vctrl.tail_start);
    const chat_prompt = [_]u32{ 200_000, 120, 450, 9000, 200_008, 200_002, 200_005 };
    vctrl.observePromptTail(&chat_prompt);
    try std.testing.expectEqual(qwen38.dflash2.AdaptiveDraftVocabController.Tier.compact, vctrl.tier);
    const w = vctrl.currentWindow();
    try std.testing.expectEqual(@as(usize, 65_536), w.prefix_len);
    try std.testing.expectEqual(@as(usize, 199_936), w.tail_start);

    // 2. Verify MuseDFlash2VerifyKController adapts draftLimit & suffix thresholds cleanly
    var kctrl = MuseDFlash2VerifyKController{};
    try std.testing.expectEqual(@as(usize, 15), kctrl.draftLimit(15));
    try std.testing.expectEqual(@as(usize, 4), kctrl.adaptiveCascadeMinSuffix(3));

    // Predictable high-accept streak keeps eff_dl=15 and raises suffix threshold to 6
    for (0..6) |_| kctrl.recordVerifiedStep(15, 15, 11, 15);
    try std.testing.expectEqual(@as(usize, 15), kctrl.draftLimit(15));
    try std.testing.expectEqual(@as(usize, 6), kctrl.adaptiveCascadeMinSuffix(3));

    // Novel zero-accept streak lowers eff_dl toward 4, lowers suffix threshold to 3, and activates skip
    for (0..10) |_| kctrl.recordVerifiedStep(kctrl.draftLimit(15), 4, 0, 15);
    try std.testing.expectEqual(@as(usize, 4), kctrl.draftLimit(15));
    try std.testing.expectEqual(@as(usize, 3), kctrl.adaptiveCascadeMinSuffix(3));
    try std.testing.expect(kctrl.shouldSkipDraft());

    // Recovery on 1 burst of accepted >= 3 immediately clears skip and ramps back up
    kctrl.recordVerifiedStep(4, 4, 4, 15);
    try std.testing.expect(!kctrl.shouldSkipDraft());
    try std.testing.expect(kctrl.cur_k >= 10);

    // 3. Flat M=2..16 curve: low-EV draft early-exits to fast M=1 GEMV, positive-EV verifies full avail
    const low_probs = [_]f32{ 0.02, 0.02, 0.02, 0.02 };
    try std.testing.expectEqual(@as(usize, 0), kctrl.resolveVerifyKForContext(&low_probs, 4, 512, 4));
    const med_probs = [_]f32{ 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12 };
    try std.testing.expectEqual(@as(usize, 15), kctrl.resolveVerifyKForContext(&med_probs, 15, 512, 15));

    // 4. Nucleus-concentration-calibrated stochastic verify-K avoids false K=0 early-exit at T=1.0
    var stoch_res = qwen38.dflash2.DFlash2DraftResult{ .len = 15, .top_k = 16 };
    for (0..15) |j| {
        stoch_res.slot_probs[j] = 0.04; // low unscaled top-1 would falsely early-exit under greedy formula
        for (0..5) |k| stoch_res.topk_probs[j][k] = 0.20; // compact 5-token nucleus -> high overlap
    }
    try std.testing.expectEqual(@as(usize, 15), kctrl.resolveStochasticVerifyKForContext(&stoch_res, 15, 4096, 15));

    // 5. Runtime EMA latency calibration tracks live verify & draft timing smoothly
    kctrl.observeVerifyStepMs(1, 44.0);
    kctrl.observeVerifyStepMs(16, 48.0);
    kctrl.observeDraftStepMs(4.5);
    try std.testing.expect(kctrl.ema_m1_verify_ms < MUSE_VERIFY_STEP_TIME_MS[0]);
    try std.testing.expect(kctrl.ema_mn_verify_ms < MUSE_VERIFY_STEP_TIME_MS[15]);
    try std.testing.expect(kctrl.ema_draft_ms < MUSE_DRAFT_STEP_OVERHEAD_LARGE_MS);
}

test "allocateMuseBatchDraftBudget, LearnedChannelHeaderCache, and MUSE_SUFFIX_CONFIG 3-tok unlock" {
    const alloc = std.testing.allocator;

    // 1. EMA-aware batch budget allocation:
    //    - Normal EMA (< 6.0) stays within soft 64-row tile (total_m <= 64, k <= 7 -> DFlash-2 b=8!)
    //    - Mixed EMA (< 6.0 mean, high-EMA peers) stays <= 64 while favoring high-EMA slots
    //    - High EMA (>= 6.0 mean) expands above 64 up to MAX_BATCH_VERIFY_ROWS=128 (full K=15!)
    {
        const wants = [_]usize{ 15, 15, 15, 15, 15, 15, 15, 15 };
        var out: [8]usize = undefined;

        // Normal EMA (~3.5) at B=8 stays <= 64 total rows and k <= 7 per slot
        const normal_w = [_]f32{ 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5 };
        allocateMuseBatchDraftBudget(&wants, &normal_w, MAX_BATCH_VERIFY_ROWS - 8, &out);
        var sum_norm: usize = 0;
        for (out) |v| {
            sum_norm += v;
            try std.testing.expect(v <= 7);
        }
        try std.testing.expect(8 + sum_norm <= BATCH_VERIFY_SOFT_ROW_BUDGET);
        try std.testing.expectEqual(@as(usize, 56), sum_norm);

        // Mixed EMA (mean 5.25 < 6.0) stays in soft 64-row tile while favoring high-EMA slots
        const mixed_w = [_]f32{ 10.0, 10.0, 10.0, 10.0, 0.5, 0.5, 0.5, 0.5 };
        allocateMuseBatchDraftBudget(&wants, &mixed_w, MAX_BATCH_VERIFY_ROWS - 8, &out);
        var sum_mix: usize = 0;
        for (out) |v| sum_mix += v;
        try std.testing.expectEqual(@as(usize, 56), sum_mix);
        try std.testing.expect(out[0] >= 12);
        try std.testing.expect(out[4] <= 2);

        // High EMA (~10.0 >= 6.0) at B=8 expands above 64 up to MAX_BATCH_VERIFY_ROWS=128 (full K=15!)
        const high_w = [_]f32{ 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0 };
        allocateMuseBatchDraftBudget(&wants, &high_w, MAX_BATCH_VERIFY_ROWS - 8, &out);
        var sum_high: usize = 0;
        for (out) |v| {
            sum_high += v;
            try std.testing.expectEqual(@as(usize, 15), v);
        }
        try std.testing.expectEqual(@as(usize, 120), sum_high);
    }

    // 2. LearnedChannelHeaderCache learns Muse 202K special-terminated channel headers on Request 1
    {
        var cache = LearnedChannelHeaderCache{};
        const p1 = [_]u32{ 10, 20, 30, 200_008, 200_002, 200_005 };
        const p2 = [_]u32{ 99, 88, 77, 200_008, 200_002, 200_005 }; // different body, same assistant suffix
        const hdr = [_]u32{ 101, 102, 103, 200_010, 555, 666 }; // 200_010 = <|message|>
        try std.testing.expect(cache.lookup(&p1) == null);
        cache.observeEmitted(&p1, &hdr, 202_048);
        const got = cache.lookup(&p2) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(u32, hdr[0..4], got);

        // Mode switch to to=user<|message|> updates immediately on mismatch
        const hdr_user = [_]u32{ 101, 102, 104, 200_010, 777 };
        cache.recordSpecOutcome(&p2, 4, 2, &hdr_user, 202_048);
        const got2 = cache.lookup(&p2) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(u32, hdr_user[0..4], got2);
    }

    // 3. MUSE_SUFFIX_CONFIG breaks short_cap=3 deadlock so initial 3-token matches propose >= 4 tokens
    {
        var suf = try suffix_draft.AdaptiveSuffixDrafter.init(alloc, MUSE_SUFFIX_CONFIG);
        defer suf.deinit();
        const prompt = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 222, 333, 444, 11, 22, 33 };
        try suf.appendTokens(&prompt);
        const prop = suf.propose(15);
        try std.testing.expect(prop.shouldUse());
        try std.testing.expectEqual(@as(usize, 3), prop.match_len);
        try std.testing.expect(prop.len >= 4);
    }
}
