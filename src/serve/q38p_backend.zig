const std = @import("std");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const json_mask = @import("json_mask.zig");
const vision_cache_mod = @import("vision_cache.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const KvPrecision = metal.KvPrecision;
const speculative = generation.speculative;

pub const DEFAULT_Q38P_MAX_CONTEXT: usize = 32768;
pub const MAX_Q38P_CONTEXT: usize = 262144;

/// GuestScope thresholds: disjoint short-prompt requests (e.g. background title/summary calls
/// that only share a generic system/chat header) run in a reusable compact guest session sharing
/// the loaded GPU weights so a hot long-context main session and its prefix checkpoints are never
/// evicted. Requests whose output outgrows the guest context window transparently spill over to
/// the main session with zero truncation.
pub const GUEST_MIN_MAIN_PREFIX: usize = 512;
pub const GUEST_MAX_PROMPT_TOKENS: usize = 2048;
pub const GUEST_MAX_NEW_TOKENS: usize = 128;
pub const GUEST_SESSION_MAX_SEQ: usize = 4096;
pub const GUEST_MAX_SHARED_PREFIX: usize = 128;

pub const MAX_PREFIX_SLOTS: usize = qwen38.Qwen38HybridPhotonSession.MAX_PREFIX_CHECKPOINTS;
pub const MAX_BATCH_SLOTS: usize = qwen38.Qwen38HybridPhotonSession.MAX_BATCH_SLOTS;
pub const BATCH_SHORT_PREFILL_FAST_CAP: usize = 640;
pub const BATCH_INTERLEAVE_PREFILL_CHUNK: usize = 256;
pub const BATCH_INTERLEAVE_DECODE_STEPS: usize = 3;
pub const MAX_PREFIX_HEADER_STEPS: usize = 8;
pub const SUFFIX_PROMPT_SEED_CAP_SPEC: usize = 4096;
pub const SUFFIX_PROMPT_SEED_CAP_ONLY: usize = 32768;

pub const BatchStepFinished = struct {
    slot_idx: usize,
    user_ctx: *anyopaque,
    outcome: Q38pRunOutcome,
};

const PrefixSlot = struct {
    tokens: std.ArrayList(u32) = .empty,
    prefill_logits: []f32 = &.{},
    has_prefill_logits: bool = false,
    first_argmax: u32 = 0,
    has_first_argmax: bool = false,
    header_tokens: [MAX_PREFIX_HEADER_STEPS]u32 = @splat(0),
    header_len: usize = 0,
    valid: bool = false,
    df_valid: bool = false,
    last_used_seq: u64 = 0,
};

fn mtpGateV2ForContext(emp_step_acc: f32, ctx_len: usize) qwen38.drafter.MtpGateV2Config {
    const ctx_ms: f32 = @min(
        @as(f32, 16.0),
        (@as(f32, @floatFromInt(ctx_len)) / 1024.0) * @as(f32, @floatCast(Q38_VERIFY_CTX_COST_MS_PER_1K)),
    );
    return .{
        .emp_step_acc = std.math.clamp(emp_step_acc, 0.35, 0.94),
        .cur_verify_ms = 58.0 + ctx_ms,
        .step_draft_ms = 1.9,
        .next_verify_delta_ms = 0.35,
    };
}

fn seedSuffixPrompt(s: *generation.AdaptiveSuffixDrafter, prompt: []const u32, cap: usize) !void {
    const start = prompt.len -| cap;
    try s.appendTokens(prompt[start..]);
}

/// Measured Apple M5 Max pure-8-bit Qwen3.8-27B (28.88 GiB dense) short-context verify step
/// latencies (ms) indexed by `M - 1` (`M = 1 + k` for `k in 0..15`). Because dense 27B streams
/// all 28.88 GiB weights regardless of `M`, the incremental slope is flat (~0.32 ms/token).
pub const Q38_VERIFY_STEP_TIME_MS = [16]f64{
    49.5, 57.8, 58.1, 58.4, 58.7, 59.1, 59.4, 59.7,
    60.0, 60.3, 60.7, 61.0, 61.3, 61.6, 61.9, 62.3,
};
pub const Q38_DRAFT_STEP_OVERHEAD_B8_MS: f64 = 3.2;
pub const Q38_DRAFT_STEP_OVERHEAD_B16_MS: f64 = 4.6;
pub const Q38_VERIFY_CTX_COST_MS_PER_1K: f64 = 0.45;

/// Ex-ante confidence- and latency-aware optimal verify width `K* in 0..min(slot_probs.len, 15)`
/// for Qwen3.8-27B DFlash-2, maximizing `(1 + E[A(k)]) / (draft_overhead + T_verify(1 + k))`.
pub fn selectOptimalQ38VerifyKForContext(slot_probs: []const f32, ctx_len: usize, eff_dl: usize) usize {
    const max_k: usize = @min(slot_probs.len, Q38_VERIFY_STEP_TIME_MS.len - 1);
    const draft_ms: f64 = if (eff_dl <= 7) Q38_DRAFT_STEP_OVERHEAD_B8_MS else Q38_DRAFT_STEP_OVERHEAD_B16_MS;
    const ctx_extra_ms: f64 = @min(12.0, (@as(f64, @floatFromInt(ctx_len)) / 1024.0) * Q38_VERIFY_CTX_COST_MS_PER_1K);
    const base_overhead = draft_ms + ctx_extra_ms;
    var best_k: usize = 0;
    var best_rate: f64 = 1.0 / (base_overhead + Q38_VERIFY_STEP_TIME_MS[0]);

    var cum_accept: f64 = 0.0;
    var prefix_prob: f64 = 1.0;
    for (0..max_k) |i| {
        const raw_p = slot_probs[i];
        const p: f64 = if (std.math.isFinite(raw_p)) std.math.clamp(@as(f64, raw_p), 0.0, 1.0) else 0.0;
        prefix_prob *= p;
        cum_accept += prefix_prob;
        const k = i + 1;
        const rate = (1.0 + cum_accept) / (base_overhead + Q38_VERIFY_STEP_TIME_MS[k]);
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

/// Adaptive verify-width, runtime `B` (`8` vs `16`), adaptive `cascade_min_suf`, and
/// `MTP-1 + DFlash-2 + Suffix` hybrid router for Qwen3.8-27B.
pub const Q38DFlash2VerifyKController = struct {
    pub const EARLY_EXIT_PROBE_INTERVAL: usize = 4;
    pub const DRAFT_LIMIT_FLOOR: usize = 7;
    pub const NOVEL_DRAFT_LIMIT_FLOOR: usize = 12;
    pub const NORMAL_DRAFT_LIMIT_FLOOR: usize = 15;
    pub const NOVEL_SKIP_STREAK_THRESHOLD: usize = 3;
    pub const NOVEL_SKIP_STEPS: usize = 2;
    pub const SUSTAINED_NOVEL_SKIP_STEPS: usize = 3;
    pub const MTP_PROBE_INTERVAL: usize = 8;
    pub const MTP_LONG_CTX_THRESHOLD: usize = 2048;
    pub const MTP_LONG_CTX_PROBE_INTERVAL: usize = 12;
    pub const MTP_MAX_PROBE_INTERVAL: usize = 32;

    cur_k: usize = 15,
    ema_df_accepted: f32 = 3.5,
    ema_df_step_acc: f32 = 0.72,
    ema_mtp_accepted: f32 = 2.5,
    ema_mtp_step_acc: f32 = 0.68,
    df_steps_observed: usize = 0,
    consecutive_zeros: usize = 0,
    low_df_streak: usize = 0,
    early_exit_streak: usize = 0,
    novel_miss_streak: usize = 0,
    skip_draft_remaining: usize = 0,
    mtp_active: bool = false,
    long_ctx_df_hot: bool = false,
    mtp_steps_since_probe: usize = 0,
    mtp_probe_fail_streak: usize = 0,
    mtp_cur_k: usize = 6,
    mtp_zero_streak: usize = 0,

    pub fn draftLimit(self: Q38DFlash2VerifyKController, max_k: usize) usize {
        if (max_k == 0) return 0;
        if (self.ema_df_accepted >= 1.5 and self.consecutive_zeros < 2) {
            const floor: usize = @min(max_k, NORMAL_DRAFT_LIMIT_FLOOR);
            return @min(max_k, @max(floor, self.cur_k));
        }
        const floor: usize = @min(max_k, if (self.consecutive_zeros >= 3 and self.ema_df_accepted < 0.75) DRAFT_LIMIT_FLOOR else NOVEL_DRAFT_LIMIT_FLOOR);
        return @min(max_k, @max(floor, self.cur_k));
    }

    pub fn adaptiveCascadeMinSuffix(self: Q38DFlash2VerifyKController, base_min: usize) usize {
        if (self.mtp_active or self.ema_df_accepted < 2.5) return @max(base_min, @as(usize, 3));
        if (self.ema_df_accepted < 6.0) return @max(base_min, @as(usize, 4));
        return @max(base_min, @as(usize, 6));
    }

    pub fn adaptiveCascadeMinSuffixForContext(
        self: Q38DFlash2VerifyKController,
        base_min: usize,
        ctx_len: usize,
        df_ring_cap: usize,
    ) usize {
        if (self.mtp_active or ctx_len > df_ring_cap or self.ema_df_accepted < 2.5) return @max(base_min, @as(usize, 3));
        if (self.ema_df_accepted < 6.0) return @max(base_min, @as(usize, 4));
        return @max(base_min, @as(usize, 6));
    }

    pub fn shouldUseMtp(self: *Q38DFlash2VerifyKController, has_mtp: bool) bool {
        return self.shouldUseMtpWithPrefill(has_mtp, 0, false);
    }

    pub fn shouldUseMtpForContext(self: *Q38DFlash2VerifyKController, has_mtp: bool, ctx_len: usize) bool {
        return self.shouldUseMtpWithPrefill(has_mtp, ctx_len, false);
    }

    /// Context-aware seamless `DFlash-2 <-> Zero-Drift MTP-N` hybrid router:
    /// Whenever `hybrid_mtp` is continuously KV-synced (`mtp_synced == true`), switches immediately
    /// to Zero-Drift MTP-N on novel text (`ema_df < 2.0`, 2 consecutive `<=1`-accept steps) or
    /// long-context degradation (`ctx_len > 2048` & `ema_df < 2.6`), instead of dropping to raw
    /// `M=1` decode or wasting verify on blind DFlash-2. Probes DFlash-2 every 8..12 steps so
    /// structured/predictable passages snap back to 200+ tok/s DFlash-2!
    pub fn shouldUseMtpWithPrefill(
        self: *Q38DFlash2VerifyKController,
        has_mtp: bool,
        ctx_len: usize,
        mtp_synced: bool,
    ) bool {
        if (!has_mtp) return false;
        const long_ctx = ctx_len > MTP_LONG_CTX_THRESHOLD;
        const switch_ema: f32 = if (mtp_synced) (if (long_ctx) 2.60 else 2.00) else 0.75;
        const base_probe: usize = if (long_ctx) MTP_LONG_CTX_PROBE_INTERVAL else MTP_PROBE_INTERVAL;
        const shift: u6 = @intCast(@min(self.mtp_probe_fail_streak, @as(usize, 2)));
        const probe_interval: usize = @min(MTP_MAX_PROBE_INTERVAL, base_probe << shift);
        if (!self.mtp_active) {
            const low_trigger = if (mtp_synced)
                ((self.ema_df_accepted < switch_ema and self.low_df_streak >= 2) or self.consecutive_zeros >= 2)
            else
                (self.ema_df_accepted < switch_ema and self.novel_miss_streak >= NOVEL_SKIP_STREAK_THRESHOLD);
            if (low_trigger) {
                self.mtp_active = true;
                self.mtp_steps_since_probe = 0;
                self.mtp_zero_streak = 0;
                self.mtp_cur_k = if (mtp_synced) 6 else 4;
                return true;
            }
            return false;
        }
        if (self.mtp_steps_since_probe >= probe_interval) {
            self.mtp_steps_since_probe = 0;
            return false; // periodic DFlash-2 probe with exponential backoff (8->16->32 / 12->24->32)
        }
        return true;
    }

    pub fn recommendMtpK(self: Q38DFlash2VerifyKController, max_k: usize) usize {
        if (max_k == 0) return 0;
        const cap = @min(max_k, qwen38.drafter.MAX_MTP_CHAIN_K);
        return @min(cap, @max(@as(usize, 2), self.mtp_cur_k));
    }

    pub fn recordMtpStep(self: *Q38DFlash2VerifyKController, proposed: usize, accepted: usize) void {
        self.mtp_steps_since_probe += 1;
        if (proposed > 0) {
            self.ema_mtp_accepted = 0.70 * self.ema_mtp_accepted + 0.30 * @as(f32, @floatFromInt(accepted));
            const step_acc = @as(f32, @floatFromInt(accepted)) / @as(f32, @floatFromInt(@min(proposed, accepted + 1)));
            self.ema_mtp_step_acc = 0.75 * self.ema_mtp_step_acc + 0.25 * step_acc;
        }
        if (accepted >= proposed and proposed > 0) {
            self.mtp_zero_streak = 0;
            self.mtp_cur_k = @min(qwen38.drafter.MAX_MTP_CHAIN_K, self.mtp_cur_k + 2);
        } else if (accepted == 0) {
            self.mtp_zero_streak += 1;
            self.mtp_cur_k = @max(@as(usize, 2), self.mtp_cur_k -| 1);
            if (self.mtp_zero_streak >= 3) {
                self.mtp_active = false;
                self.mtp_zero_streak = 0;
            }
        } else {
            self.mtp_zero_streak = 0;
            self.mtp_cur_k = @min(qwen38.drafter.MAX_MTP_CHAIN_K, @max(@as(usize, 4), accepted + 3));
        }
    }

    pub fn shouldSkipDraft(self: *Q38DFlash2VerifyKController) bool {
        if (self.skip_draft_remaining > 0 and self.early_exit_streak < EARLY_EXIT_PROBE_INTERVAL) {
            self.skip_draft_remaining -= 1;
            self.early_exit_streak += 1;
            return true;
        }
        self.skip_draft_remaining = 0;
        return false;
    }

    pub fn resolveVerifyKForContext(
        self: *Q38DFlash2VerifyKController,
        slot_probs: []const f32,
        max_k: usize,
        ctx_len: usize,
        eff_dl: usize,
    ) usize {
        const avail = @min(slot_probs.len, max_k);
        if (avail == 0) return 0;
        const k_star = @min(avail, selectOptimalQ38VerifyKForContext(slot_probs[0..avail], ctx_len, eff_dl));
        if (k_star > 0) {
            self.early_exit_streak = 0;
            const p0: f32 = if (std.math.isFinite(slot_probs[0])) slot_probs[0] else 0.0;
            if (p0 >= 0.30 and self.ema_df_accepted >= 2.0) return avail;
            return @min(avail, @max(k_star, @as(usize, 12)));
        }
        const p0_raw: f32 = if (std.math.isFinite(slot_probs[0])) slot_probs[0] else 0.0;
        if (p0_raw >= 0.14) {
            self.early_exit_streak = 0;
            return @min(avail, @as(usize, 7));
        }
        if (self.early_exit_streak >= EARLY_EXIT_PROBE_INTERVAL) {
            self.early_exit_streak = 0;
            return @min(avail, @as(usize, 4));
        }
        self.early_exit_streak += 1;
        return 0;
    }

    /// Nucleus-concentration-calibrated stochastic verify-K selector for Qwen3.8 DFlash-2.
    pub fn resolveStochasticVerifyKForContext(
        self: *Q38DFlash2VerifyKController,
        df_res: *const qwen38.dflash2.DFlash2DraftResult,
        max_k: usize,
        ctx_len: usize,
        eff_dl: usize,
    ) usize {
        const avail = @min(df_res.len, @min(max_k, Q38_VERIFY_STEP_TIME_MS.len - 1));
        if (avail == 0) return 0;
        if (df_res.top_k == 0) {
            return self.resolveVerifyKForContext(df_res.slot_probs[0..avail], avail, ctx_len, eff_dl);
        }
        var eff_probs: [Q38_VERIFY_STEP_TIME_MS.len - 1]f32 = undefined;
        const emp = std.math.clamp(self.ema_df_step_acc, 0.25, 0.92);
        var chain_decay: f32 = 1.0;
        for (0..avail) |i| {
            const raw_p = df_res.slot_probs[i];
            const raw = if (std.math.isFinite(raw_p)) std.math.clamp(raw_p, 0.0, 1.0) else 0.0;
            var n_eff: usize = 0;
            for (0..df_res.top_k) |ti| {
                if (df_res.topk_probs[i][ti] > 1e-6) n_eff += 1;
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
        const k_star = @min(avail, selectOptimalQ38VerifyKForContext(eff_probs[0..avail], ctx_len, eff_dl));
        if (k_star > 0) {
            self.early_exit_streak = 0;
            if (eff_probs[0] >= 0.40 and self.ema_df_accepted >= 1.8) return avail;
            return @min(avail, @max(k_star, @as(usize, 8)));
        }
        if (self.early_exit_streak >= EARLY_EXIT_PROBE_INTERVAL) {
            self.early_exit_streak = 0;
            return @min(avail, @as(usize, 4));
        }
        self.early_exit_streak += 1;
        return 0;
    }

    pub fn recordEarlyExit(self: *Q38DFlash2VerifyKController, max_k: usize) void {
        if (max_k == 0) return;
        self.ema_df_accepted = if (self.df_steps_observed == 0) 0.0 else 0.70 * self.ema_df_accepted;
        self.df_steps_observed += 1;
        self.ema_df_step_acc = 0.85 * self.ema_df_step_acc;
        self.consecutive_zeros += 1;
        self.low_df_streak += 1;
        self.novel_miss_streak += 1;
        if (self.mtp_active) {
            self.mtp_probe_fail_streak += 1;
        }
        if (self.novel_miss_streak >= NOVEL_SKIP_STREAK_THRESHOLD and self.ema_df_accepted < 0.50) {
            self.skip_draft_remaining = if (self.ema_df_accepted < 0.25) SUSTAINED_NOVEL_SKIP_STEPS else NOVEL_SKIP_STEPS;
            self.novel_miss_streak = NOVEL_SKIP_STREAK_THRESHOLD - 1;
        }
        const floor: usize = @min(max_k, NOVEL_DRAFT_LIMIT_FLOOR);
        const clamped_k = @min(max_k, @max(floor, self.cur_k));
        self.cur_k = @min(max_k, @max(floor, clamped_k -| 2));
    }

    pub fn recordVerifiedStep(
        self: *Q38DFlash2VerifyKController,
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
        const acc_f: f32 = @floatFromInt(accepted);
        if (self.df_steps_observed == 0) {
            self.ema_df_accepted = acc_f;
        } else if (self.df_steps_observed == 1) {
            self.ema_df_accepted = 0.50 * self.ema_df_accepted + 0.50 * acc_f;
        } else {
            self.ema_df_accepted = 0.70 * self.ema_df_accepted + 0.30 * acc_f;
        }
        self.df_steps_observed += 1;
        const step_acc = acc_f / @as(f32, @floatFromInt(@min(draft_len, accepted + 1)));
        self.ema_df_step_acc = 0.75 * self.ema_df_step_acc + 0.25 * step_acc;
        const mtp_beat_thresh: usize = if (self.mtp_active)
            @max(@as(usize, 3), @as(usize, @intFromFloat(@ceil(self.ema_mtp_accepted))))
        else
            2;
        if (accepted >= mtp_beat_thresh) {
            self.mtp_active = false;
            self.mtp_probe_fail_streak = 0;
            self.low_df_streak = 0;
            self.long_ctx_df_hot = (accepted >= 3);
            self.mtp_steps_since_probe = 0;
        } else {
            self.long_ctx_df_hot = false;
            if (self.mtp_active) {
                self.mtp_probe_fail_streak += 1;
            }
            if (accepted <= 1) {
                self.low_df_streak += 1;
            } else {
                self.low_df_streak = 0;
            }
        }
        const floor: usize = @min(max_k, NOVEL_DRAFT_LIMIT_FLOOR);
        const clamped_k = @min(max_k, @max(floor, self.cur_k));
        if ((accepted >= eff_dl and eff_dl > 0) or (accepted >= draft_len and accepted >= 2) or accepted >= 3) {
            self.consecutive_zeros = 0;
            self.novel_miss_streak = 0;
            self.skip_draft_remaining = 0;
            self.cur_k = @min(max_k, @max(clamped_k + 4, accepted + 5));
        } else if (accepted == 0) {
            self.consecutive_zeros += 1;
            self.novel_miss_streak += 1;
            if (self.novel_miss_streak >= NOVEL_SKIP_STREAK_THRESHOLD and self.ema_df_accepted < 0.50) {
                self.skip_draft_remaining = if (self.ema_df_accepted < 0.25) SUSTAINED_NOVEL_SKIP_STEPS else NOVEL_SKIP_STEPS;
                self.novel_miss_streak = NOVEL_SKIP_STREAK_THRESHOLD - 1;
            }
            self.cur_k = @min(max_k, @max(floor, clamped_k -| 2));
        } else {
            self.consecutive_zeros = 0;
            self.novel_miss_streak = 0;
            self.skip_draft_remaining = 0;
            const headroom = @max(floor, accepted + 4);
            const blended = (clamped_k + accepted + 4) / 2;
            self.cur_k = @min(max_k, @max(headroom, blended));
        }
    }
};

/// Dedicated dynamic draft-width, novel-skip, SAM-threshold & stochastic verify-K controller
/// for native Qwen3.8-27B MTP (`--draft-mode mtp`).
pub const Q38MtpController = struct {
    pub const EARLY_EXIT_PROBE_INTERVAL: usize = 4;
    pub const NOVEL_SKIP_STREAK_THRESHOLD: usize = 4;
    pub const NOVEL_SKIP_STEPS: usize = 2;

    cur_k: usize = 6,
    ema_mtp_accepted: f32 = 3.5,
    ema_mtp_step_acc: f32 = 0.68,
    novel_zero_streak: usize = 0,
    skip_remaining: usize = 0,
    early_exit_streak: usize = 0,

    pub fn shouldSkipMtpDraft(self: *Q38MtpController) bool {
        if (self.skip_remaining > 0 and self.early_exit_streak < EARLY_EXIT_PROBE_INTERVAL) {
            self.skip_remaining -= 1;
            self.early_exit_streak += 1;
            return true;
        }
        self.skip_remaining = 0;
        return false;
    }

    pub fn adaptiveMtpMinSuffix(self: Q38MtpController, base_min: usize) usize {
        const ema_floor: usize = @intFromFloat(@max(0.0, @floor(self.ema_mtp_accepted)));
        const clamped = std.math.clamp(ema_floor, @as(usize, 3), @as(usize, 5));
        return @max(base_min, clamped);
    }

    pub fn recommendK(self: Q38MtpController, max_k: usize) usize {
        if (max_k == 0) return 0;
        const raw_floor: usize = if (self.ema_mtp_accepted < 0.70 and self.novel_zero_streak >= 3) 1 else 2;
        const floor = @min(max_k, raw_floor);
        return @min(max_k, @max(floor, self.cur_k));
    }

    /// Active-nucleus calibrated verify-K for already-drafted stochastic MTP chains (`T > 0`).
    /// Draft cost is already sunk when this runs, and `M=2` (`k=1`) stays on HINT8 decode (~+1.5 ms
    /// over `M=1`), so discarding a valid drafted chain to `k=0` is only warranted when `eff_probs[0]`
    /// is negligible.
    pub fn resolveStochasticVerifyKForContext(
        self: *Q38MtpController,
        mtp_res: *const qwen38.drafter.MtpChainDraftResult,
        max_k: usize,
        ctx_len: usize,
    ) usize {
        const avail = @min(mtp_res.len, @min(max_k, qwen38.drafter.MAX_MTP_CHAIN_K));
        if (avail == 0) return 0;
        var eff_probs: [qwen38.drafter.MAX_MTP_CHAIN_K]f32 = undefined;
        const emp = std.math.clamp(self.ema_mtp_step_acc, 0.25, 0.92);
        var chain_decay: f32 = 1.0;
        for (0..avail) |i| {
            const raw_p = mtp_res.top1_probs[i];
            const raw = if (std.math.isFinite(raw_p)) std.math.clamp(raw_p, 0.0, 1.0) else 0.0;
            const nl = mtp_res.topk_lens[i];
            var n_eff: usize = 0;
            for (0..nl) |ti| {
                if (mtp_res.topk_probs[i][ti] > 1e-6) n_eff += 1;
            }
            const conc_acc: f32 = if (n_eff <= 2)
                @max(raw, 0.88)
            else if (n_eff <= 6)
                @max(raw, 0.80)
            else if (n_eff <= 12)
                @max(raw, 0.72)
            else if (n_eff <= 24)
                @max(raw, 0.60)
            else if (n_eff <= 48)
                @max(raw, 0.48)
            else
                @max(raw, 0.36);
            eff_probs[i] = std.math.clamp((0.60 * conc_acc + 0.40 * emp) * chain_decay, 0.0, 0.98);
            chain_decay *= if (n_eff <= 6) @as(f32, 0.95) else if (n_eff <= 24) @as(f32, 0.88) else @as(f32, 0.80);
        }
        // Sunk-cost verify latency curve for already-drafted MTP chains (`M=1..9`).
        const mtp_verify_ms = [9]f64{ 49.0, 50.5, 53.2, 53.6, 54.0, 54.4, 54.8, 55.2, 55.6 };
        const ctx_extra_ms: f64 = @min(12.0, (@as(f64, @floatFromInt(ctx_len)) / 1024.0) * Q38_VERIFY_CTX_COST_MS_PER_1K);
        var best_k: usize = 0;
        var best_rate: f64 = 1.0 / (mtp_verify_ms[0] + ctx_extra_ms);
        var cum_accept: f64 = 0.0;
        var prefix_prob: f64 = 1.0;
        for (0..avail) |i| {
            prefix_prob *= @as(f64, eff_probs[i]);
            cum_accept += prefix_prob;
            const k_cand = i + 1;
            const rate = (1.0 + cum_accept) / (mtp_verify_ms[k_cand] + ctx_extra_ms);
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k_cand;
            }
        }
        if (best_k > 0) {
            self.early_exit_streak = 0;
            if (eff_probs[0] >= 0.35 and self.ema_mtp_accepted >= 1.0) return avail;
            return @min(avail, @max(best_k, @as(usize, 2)));
        }
        // Keep at least k=1 on HINT8 M=2 unless step-0 probability is truly negligible.
        if (eff_probs[0] >= 0.08) {
            self.early_exit_streak = 0;
            return 1;
        }
        if (self.early_exit_streak >= EARLY_EXIT_PROBE_INTERVAL) {
            self.early_exit_streak = 0;
            return 1;
        }
        self.early_exit_streak += 1;
        return 0;
    }

    pub fn recordStep(self: *Q38MtpController, proposed: usize, accepted: usize, max_k: usize) void {
        if (max_k == 0 or proposed == 0) return;
        self.ema_mtp_accepted = 0.70 * self.ema_mtp_accepted + 0.30 * @as(f32, @floatFromInt(accepted));
        const step_acc = @as(f32, @floatFromInt(accepted)) / @as(f32, @floatFromInt(@min(proposed, accepted + 1)));
        self.ema_mtp_step_acc = 0.75 * self.ema_mtp_step_acc + 0.25 * step_acc;
        const raw_floor: usize = if (self.ema_mtp_accepted < 0.70 and self.novel_zero_streak >= 3) 1 else 2;
        const floor = @min(max_k, raw_floor);
        if (accepted >= proposed) {
            self.novel_zero_streak = 0;
            self.skip_remaining = 0;
            self.early_exit_streak = 0;
            self.cur_k = @min(max_k, @max(floor, self.cur_k + 2));
        } else if (accepted == 0) {
            self.novel_zero_streak += 1;
            if (self.novel_zero_streak >= NOVEL_SKIP_STREAK_THRESHOLD and self.ema_mtp_accepted < 0.25) {
                self.skip_remaining = NOVEL_SKIP_STEPS;
                self.novel_zero_streak = NOVEL_SKIP_STREAK_THRESHOLD - 1;
            }
            self.cur_k = @min(max_k, @max(floor, self.cur_k -| 1));
        } else {
            self.novel_zero_streak = 0;
            self.skip_remaining = 0;
            self.early_exit_streak = 0;
            self.cur_k = @min(max_k, @max(floor, accepted + 3));
        }
    }
};

/// Opt-in thinking budget configuration: once `max_thinking_tokens` tokens have been emitted
/// inside `<think>` without closing, the engine force-injects `close_tokens` (e.g. `</think>\n`)
/// and continues generating the final answer.
pub const ThinkBudgetConfig = struct {
    max_thinking_tokens: usize,
    prompt_opened_think: bool = false,
    think_open_token_id: ?u32 = null,
    think_close_token_id: ?u32 = null,
    close_tokens: []const u32 = &.{},
};

/// Lightweight EMA adaptive speculative controller:
/// - Tracks moving acceptance rate across speculative steps.
/// - Dynamically scales non-suffix `draft_k` down or enters a short cooldown during
///   low-acceptance turns so M=1 decode avoids wasted draft/verify overhead.
/// - ALWAYS permits strong suffix hits (`>= min_suffix_bypass_len`, default 4) to bypass cooldown.
pub const AdaptiveSpecController = struct {
    ema_accept_rate: f32 = 0.65,
    ema_accepted: f32 = 2.0,
    ema_alpha: f32 = 0.25,
    fixed_block_drafter: bool = false,
    base_k: usize = 4,
    min_k: usize = 1,
    cooldown_steps_remaining: usize = 0,
    consecutive_low_steps: usize = 0,
    low_accept_threshold: f32 = 0.25,
    cooldown_duration: usize = 4,
    min_suffix_bypass_len: usize = 4,

    pub fn init(base_k: usize) AdaptiveSpecController {
        return .{
            .base_k = @max(@as(usize, 1), base_k),
        };
    }

    pub fn initFixedBlock(base_k: usize) AdaptiveSpecController {
        return .{
            .base_k = @max(@as(usize, 1), base_k),
            .fixed_block_drafter = true,
            .ema_accepted = 2.0,
            .cooldown_duration = 3,
        };
    }

    pub fn reset(self: *AdaptiveSpecController) void {
        self.ema_accept_rate = 0.65;
        self.ema_accepted = 2.0;
        self.cooldown_steps_remaining = 0;
        self.consecutive_low_steps = 0;
    }

    pub fn allowSuffixProposal(self: *const AdaptiveSpecController, suffix_len: usize) bool {
        if (suffix_len >= self.min_suffix_bypass_len) return true;
        return self.cooldown_steps_remaining == 0;
    }

    pub fn recommendNonSuffixDraftK(self: *AdaptiveSpecController, max_k: usize) usize {
        if (max_k == 0) return 0;
        if (self.cooldown_steps_remaining > 0) {
            self.cooldown_steps_remaining -= 1;
            return 0;
        }
        const capped_base = @min(self.base_k, max_k);
        if (self.fixed_block_drafter) {
            return capped_base;
        }
        if (self.ema_accept_rate < 0.35) {
            return @max(self.min_k, @min(capped_base, @as(usize, 2)));
        }
        if (self.ema_accept_rate < 0.50) {
            const half = (capped_base + 1) / 2;
            return @max(self.min_k, @min(capped_base, half));
        }
        return capped_base;
    }

    pub fn recordStep(self: *AdaptiveSpecController, proposed: usize, accepted: usize, used_suffix: bool) void {
        if (proposed == 0) return;
        const clamped_acc = @min(accepted, proposed);
        const rate: f32 = @as(f32, @floatFromInt(clamped_acc)) / @as(f32, @floatFromInt(proposed));
        self.ema_accept_rate = (1.0 - self.ema_alpha) * self.ema_accept_rate + self.ema_alpha * rate;

        if (self.fixed_block_drafter) {
            const fixed_alpha: f32 = 0.35;
            self.ema_accepted = (1.0 - fixed_alpha) * self.ema_accepted + fixed_alpha * @as(f32, @floatFromInt(clamped_acc));
            if (clamped_acc >= 1) {
                self.consecutive_low_steps = 0;
                self.cooldown_steps_remaining = 0;
            } else if (!used_suffix) {
                self.consecutive_low_steps += 1;
                if (self.consecutive_low_steps >= 4 and self.ema_accepted < 0.45) {
                    self.cooldown_steps_remaining = self.cooldown_duration;
                }
            }
            return;
        }

        if (clamped_acc >= 2 or rate >= 0.50) {
            self.consecutive_low_steps = 0;
            self.cooldown_steps_remaining = 0;
        } else if (!used_suffix and rate < self.low_accept_threshold) {
            self.consecutive_low_steps += 1;
            if (self.consecutive_low_steps >= 2 and self.ema_accept_rate < self.low_accept_threshold) {
                self.cooldown_steps_remaining = self.cooldown_duration;
            }
        }
    }
};

const ThinkBudgetTracker = struct {
    enabled: bool = false,
    in_think: bool = false,
    forced_closed: bool = false,
    think_tokens: usize = 0,
    max_thinking_tokens: usize = 0,
    open_id: ?u32 = null,
    close_id: ?u32 = null,
    close_tokens: []const u32 = &.{},

    fn init(cfg_opt: ?ThinkBudgetConfig) ThinkBudgetTracker {
        const cfg = cfg_opt orelse return .{};
        if (cfg.close_tokens.len == 0) return .{};
        return .{
            .enabled = true,
            .in_think = cfg.prompt_opened_think,
            .forced_closed = false,
            .think_tokens = 0,
            .max_thinking_tokens = cfg.max_thinking_tokens,
            .open_id = cfg.think_open_token_id,
            .close_id = cfg.think_close_token_id,
            .close_tokens = cfg.close_tokens,
        };
    }

    fn observeEmitted(self: *ThinkBudgetTracker, tok: u32) void {
        if (!self.enabled or self.forced_closed) return;
        if (self.in_think) {
            if (self.close_id) |cid| {
                if (tok == cid) {
                    self.in_think = false;
                    return;
                }
            }
            self.think_tokens += 1;
        } else if (self.open_id) |oid| {
            if (tok == oid) {
                self.in_think = true;
                self.think_tokens = 0;
            }
        }
    }

    fn shouldForceClose(self: *const ThinkBudgetTracker) bool {
        return self.enabled and !self.forced_closed and self.in_think and
            self.think_tokens >= self.max_thinking_tokens;
    }

    fn remainingBeforeClose(self: *const ThinkBudgetTracker) ?usize {
        if (!self.enabled or self.forced_closed or !self.in_think) return null;
        return self.max_thinking_tokens -| self.think_tokens;
    }
};

fn commonPrefixLen(a: []const u32, b: []const u32) usize {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i < n and a[i] == b[i]) : (i += 1) {}
    return i;
}

/// For real-scale DFlash-2 checkpoints (e.g. `Qwen3.8-27B-DFlash2` trained with `block_size=8`,
/// `sliding_window=2048`), extend runtime draft block size to `MAX_DFLASH2_BLOCK = 16` (`15` draft
/// tokens per diffusion pass) while keeping compact unit-test checkpoints at their exact config.
fn dflash2BlockSizeOverride(cfg: qwen38.dflash2.DFlash2Config) ?usize {
    if (cfg.hidden_size >= 1024 and
        cfg.sliding_window >= qwen38.dflash2.MAX_DFLASH2_BLOCK and
        cfg.block_size < qwen38.dflash2.MAX_DFLASH2_BLOCK)
    {
        return qwen38.dflash2.MAX_DFLASH2_BLOCK;
    }
    return null;
}

/// Chooses an optional intermediate prefix-cache checkpoint offset inside `uncached` (`< uncached.len`)
/// so follow-up questions over a shared long document/system prompt reuse ~99.5% of KV/GDN state.
fn computeTailSplitOffset(
    uncached: []const u32,
    stop_tokens: []const u32,
    df_ring_cap: ?usize,
    max_prefill_chunk: usize,
) ?usize {
    if (uncached.len < 256) return null;

    const max_margin_cap: usize = if (df_ring_cap) |rc|
        @max(@as(usize, 1), rc / 2)
    else
        256;

    const min_sem_margin: usize = 10;
    const max_sem_margin: usize = @min(@as(usize, 256), max_margin_cap);
    if (stop_tokens.len > 0 and max_sem_margin >= min_sem_margin and uncached.len > min_sem_margin) {
        const hi_split = uncached.len - min_sem_margin;
        const lo_split = if (uncached.len > max_sem_margin) uncached.len - max_sem_margin else 1;
        var split: usize = hi_split;
        while (split >= lo_split) : (split -= 1) {
            const tok = uncached[split - 1];
            for (stop_tokens) |st| {
                if (tok == st) return split;
            }
            if (split == lo_split) break;
        }
    }

    const raw_margin: usize = 40;
    const margin: usize = @min(raw_margin, max_margin_cap);
    if (margin == 0 or uncached.len <= margin) return null;
    var split = uncached.len - margin;
    if (max_prefill_chunk >= 256 and split > max_prefill_chunk) {
        const rem = split % max_prefill_chunk;
        const snap_cap: usize = @min(@as(usize, 64), max_margin_cap);
        if (rem > 0 and rem <= 24 and margin + rem <= snap_cap) {
            split -= rem;
        }
    }
    return split;
}

pub const Q38pMode = enum {
    photon,
    vanilla,

    pub fn name(self: Q38pMode) []const u8 {
        return switch (self) {
            .photon => "photon",
            .vanilla => "vanilla",
        };
    }
};

pub const Q38pServeConfig = struct {
    mode: Q38pMode = .photon,
    draft_mode: qwen38.DraftMode = .none,
    draft_mode_explicit: bool = false,
    dflash2_dir: ?[]const u8 = null,
    draft_k: usize = 4,
    max_context_tokens: usize = DEFAULT_Q38P_MAX_CONTEXT,
    prefill_chunk_tokens: usize = qwen38.PREFILL_CHUNK_TOKENS,
    prefill_w8a8: bool = true,
    kv_precision: KvPrecision = .i8,
    /// Optional explicit GPU memory budget for prefix-cache Full-KV snapshots (`null` auto-sizes from remaining headroom).
    max_prefix_cache_gpu_bytes: ?u64 = null,
    verify_checksum: bool = true,
    load_vision: bool = true,
    vision_resize: ?qwen38.SmartResizeOptions = null,
    async_warmup: bool = false,
};

pub const Q38pStatsSnapshot = struct {
    has_cached_prefix: bool = false,
    cached_prefix_tokens: usize = 0,
    cached_prefix_slots: usize = 0,
    prefix_reuse_hits: u64 = 0,
    prefix_reuse_misses: u64 = 0,
    total_cached_prompt_tokens: u64 = 0,
    total_spec_proposed: u64 = 0,
    total_spec_accepted: u64 = 0,
    total_tokens_emitted: u64 = 0,
    guest_requests_served: u64 = 0,
};

pub const TokenEmitter = struct {
    ctx: *anyopaque,
    push_fn: *const fn (ctx: *anyopaque, tok: u32, lp: ?generation.TokenLogprob) anyerror!void,
    push_batch_fn: ?*const fn (ctx: *anyopaque, toks: []const u32, lps: ?[]const generation.TokenLogprob) anyerror!void = null,

    pub fn push(self: TokenEmitter, tok: u32, lp: ?generation.TokenLogprob) !void {
        return self.push_fn(self.ctx, tok, lp);
    }

    pub fn pushBatch(self: TokenEmitter, toks: []const u32, lps: ?[]const generation.TokenLogprob) !void {
        if (toks.len == 0) return;
        if (self.push_batch_fn) |bfn| {
            return bfn(self.ctx, toks, lps);
        }
        for (toks, 0..) |t, i| {
            try self.push_fn(self.ctx, t, if (lps) |ls| ls[i] else null);
        }
    }
};

pub const Q38pRunRequest = struct {
    prompt: []const u32,
    preprocessed_images: []const qwen38.PreprocessedImage = &.{},
    preencoded_images: []const qwen38.EncodedImageResult = &.{},
    muse_preencoded: []const ?[]const f32 = &.{},
    vision_cache: ?*vision_cache_mod.VisionEmbedCache = null,
    image_cache_keys: []const ?vision_cache_mod.VisionCacheKey = &.{},
    max_new_tokens: usize,
    sampling: generation.SamplingConfig,
    eos_token_id: ?u32 = null,
    ignore_eos: bool = false,
    min_tokens: usize = 0,
    stop_token_ids: []const u32 = &.{},
    return_logprobs: bool = false,
    top_logprobs: u8 = 0,
    mask: ?*json_mask.ConstrainedJsonMask = null,
    think_budget: ?ThinkBudgetConfig = null,
    think_open_token_id: ?u32 = null,
    cancel_requested: *const std.atomic.Value(bool),
    server_stopping: *const std.atomic.Value(bool),
    emitter: TokenEmitter,
    io: ?Io = null,
    test_tick_delay_ms: u64 = 0,

    pub inline fn isStopTokenId(self: Q38pRunRequest, tok: u32, emitted_before_this: usize) bool {
        if (emitted_before_this < self.min_tokens) return false;
        if (!self.ignore_eos) {
            if (self.eos_token_id) |eos| if (tok == eos) return true;
        }
        for (self.stop_token_ids) |st| {
            if (tok == st) return true;
        }
        return false;
    }
};

pub const Q38pRunOutcome = struct {
    stop_reason: generation.StopReason,
    cached_prompt_tokens: usize,
    tokens_emitted: usize,
    used_guest_scope: bool = false,
    think_budget_forced_close: bool = false,
};

pub fn canUseW8A8Prefill(cfg: *const qwen38.Qwen38Config) bool {
    const b = metal.int8_kernels.w8a8_hadamard_block_size;
    if (cfg.hidden_size == 0 or (cfg.hidden_size % b) != 0) return false;
    if (cfg.intermediate_size == 0 or (cfg.intermediate_size % b) != 0) return false;
    if (cfg.valueDim() == 0 or (cfg.valueDim() % b) != 0) return false;
    if (cfg.qDim() == 0 or (cfg.qDim() % b) != 0) return false;
    return true;
}

/// Reusable single-GPU serving engine for `Q38P` (`Qwen3.8-27B` / `Qwen3.5`) checkpoints.
/// Heap-allocated so internal Metal session pointers into owned weights/kernels remain stable.
pub const Q38pServeEngine = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    config: Q38pServeConfig,

    qwen38_kernels: qwen38.Qwen38KernelLib,
    int8_kernels: ?Int8KernelLib = null,
    vision_kernels: ?qwen38.Qwen38VisionKernelLib = null,
    loaded: qwen38.LoadedQ38pMetal,
    w8a8_active: bool = false,

    // Target session (exactly one active depending on `config.mode`).
    hybrid_session: ?qwen38.Qwen38HybridPhotonSession = null,
    vanilla_session: ?qwen38.Qwen38MetalSession = null,

    // Lazy reusable compact GuestScope session sharing `&self.loaded.weights` so disjoint
    // background requests (e.g. title generation) incur 0 ms setup and never evict main cache.
    // Includes its own lazy speculative drafter sessions so short disjoint requests get full speed.
    guest_hybrid_session: ?qwen38.Qwen38HybridPhotonSession = null,
    guest_vanilla_session: ?qwen38.Qwen38MetalSession = null,
    guest_mtp_session: ?qwen38.MtpMetalSession = null,
    guest_dflash2_session: ?qwen38.dflash2.DFlash2MetalSession = null,
    guest_suffix_drafter: ?generation.AdaptiveSuffixDrafter = null,
    guest_session_max_seq: usize = 0,

    // Optional speculative drafter resources.
    mtp_session: ?qwen38.MtpMetalSession = null,
    suffix_drafter: ?generation.AdaptiveSuffixDrafter = null,
    dflash2_kernels: ?qwen38.dflash2.DFlash2KernelLib = null,
    dflash2_weights: ?qwen38.dflash2.DFlash2MetalWeights = null,
    dflash2_session: ?qwen38.dflash2.DFlash2MetalSession = null,

    // Exact committed token sequence currently resident in the target session for safe prefix reuse.
    committed_tokens: std.ArrayList(u32) = .empty,
    committed_valid: bool = false,
    committed_dflash2_synced: bool = false,

    // Multi-slot prompt-boundary prefix checkpoints (saved immediately after text prefill, before
    // generation) so branching requests (e.g. title forks) and `<think>` stripping preserve earlier
    // conversation branch roots without duplicating Full-Attn KV buffers.
    prefix_slots: [MAX_PREFIX_SLOTS]PrefixSlot = @splat(.{}),
    prefix_seq_counter: u64 = 0,
    logits_scratch: []f32 = &.{},

    // Lazily allocated reusable f64 scratch buffers for dense stochastic verify (zero per-step 6 MB allocs).
    stoch_p_draft: []f64 = &.{},
    stoch_p_target: []f64 = &.{},
    stoch_residual: []f64 = &.{},

    // Live telemetry counters (updated on the single dedicated GPU worker thread).
    prefix_reuse_hits: u64 = 0,
    prefix_reuse_misses: u64 = 0,
    total_cached_prompt_tokens: u64 = 0,
    total_spec_proposed: u64 = 0,
    total_spec_accepted: u64 = 0,
    total_tokens_emitted: u64 = 0,
    guest_requests_served: u64 = 0,

    // Background residency-set & MTP Q4/Coarse-2 pre-quantization warmup worker.
    warmup_thread: ?std.Thread = null,
    warmup_done: std.atomic.Value(bool) = std.atomic.Value(bool).init(true),
    warmup_stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    warmup_err: ?anyerror = null,

    pub fn initFromPath(
        allocator: std.mem.Allocator,
        io: Io,
        device: *Device,
        photon_kernels: *const PhotonKernelLib,
        model_path: []const u8,
        config: Q38pServeConfig,
    ) !*Q38pServeEngine {
        if (config.max_context_tokens == 0) return error.InvalidConfig;
        if (config.draft_mode == .external) return error.InvalidConfig;

        const self = try allocator.create(Q38pServeEngine);
        errdefer allocator.destroy(self);

        var transferred = false;

        const want_embedded_drafter = (config.dflash2_dir == null) and
            (if (config.draft_mode_explicit)
                (config.draft_mode == .dflash2 or config.draft_mode == .cascade)
            else
                (config.draft_mode == .none or config.draft_mode == .dflash2 or config.draft_mode == .cascade));
        const want_dflash2_kernels = (config.dflash2_dir != null) or want_embedded_drafter or
            (config.draft_mode == .dflash2 or config.draft_mode == .cascade);

        // Compile Metal kernel libraries in parallel with 8-thread weight streaming!
        const KernelInitResult = struct {
            q38: ?qwen38.Qwen38KernelLib = null,
            i8k: ?Int8KernelLib = null,
            vis: ?qwen38.Qwen38VisionKernelLib = null,
            dfk: ?qwen38.dflash2.DFlash2KernelLib = null,
            err: ?anyerror = null,

            fn deinitUnused(r: *@This()) void {
                if (r.dfk) |*k| k.deinit();
                if (r.vis) |*k| k.deinit();
                if (r.i8k) |*k| k.deinit();
                if (r.q38) |*k| k.deinit();
                r.* = .{};
            }
        };
        const kernelCompileWorker = struct {
            fn run(dev: *Device, want_vis: bool, want_df: bool, out: *KernelInitResult) void {
                out.q38 = qwen38.Qwen38KernelLib.init(dev) catch |e| {
                    out.err = e;
                    return;
                };
                out.i8k = Int8KernelLib.init(dev) catch |e| {
                    out.err = e;
                    return;
                };
                if (want_vis) {
                    out.vis = qwen38.Qwen38VisionKernelLib.init(dev) catch |e| {
                        out.err = e;
                        return;
                    };
                }
                if (want_df) {
                    out.dfk = qwen38.dflash2.DFlash2KernelLib.init(dev) catch |e| {
                        out.err = e;
                        return;
                    };
                }
            }
        }.run;

        var k_res = KernelInitResult{};
        const k_thread_opt = std.Thread.spawn(.{}, kernelCompileWorker, .{ device, config.load_vision, want_dflash2_kernels, &k_res }) catch null;
        if (k_thread_opt == null) {
            kernelCompileWorker(device, config.load_vision, want_dflash2_kernels, &k_res);
        }

        const loaded_res = qwen38.loadQ38pToMetal(allocator, io, device, model_path, .{
            .verify_checksum = config.verify_checksum,
            .load_hybrid_coarse = (config.mode == .photon),
            .load_mtp = (config.draft_mode == .mtp or want_embedded_drafter or config.draft_mode == .dflash2 or config.draft_mode == .cascade),
            .load_vision = config.load_vision,
            .load_drafter = want_embedded_drafter,
        });
        if (k_thread_opt) |kt| kt.join();

        var loaded = loaded_res catch |e| {
            k_res.deinitUnused();
            return e;
        };
        errdefer if (!transferred) loaded.deinit();

        if (k_res.err) |ke| {
            k_res.deinitUnused();
            return ke;
        }
        var qwen38_kernels = k_res.q38.?;
        k_res.q38 = null;
        errdefer if (!transferred) qwen38_kernels.deinit();

        var int8_kernels = k_res.i8k;
        k_res.i8k = null;
        errdefer if (!transferred) {
            if (int8_kernels) |*ik| ik.deinit();
        };

        var precompiled_vis = k_res.vis;
        k_res.vis = null;
        errdefer if (!transferred) {
            if (precompiled_vis) |*vk| vk.deinit();
        };

        var precompiled_dfk = k_res.dfk;
        k_res.dfk = null;
        errdefer if (!transferred) {
            if (precompiled_dfk) |*dk| dk.deinit();
        };

        var w8a8_active = false;
        const has_w8a8_nax = if (int8_kernels) |*ik| ik.hasW8A8Nax() else false;
        if (loaded.weights.w8a8_prefill != null) {
            w8a8_active = true;
        } else if (config.prefill_w8a8 and
            loaded.weights.precision == .i8 and
            has_w8a8_nax and
            canUseW8A8Prefill(&loaded.weights.config))
        {
            try loaded.weights.prepareW8A8PrefillWeights(device, &qwen38_kernels);
            w8a8_active = true;
        }

        const effective_prefill_chunk: usize = if (config.prefill_chunk_tokens == 0)
            qwen38.PREFILL_CHUNK_TOKENS
        else
            config.prefill_chunk_tokens;

        var resolved_cfg = config;
        resolved_cfg.prefill_chunk_tokens = effective_prefill_chunk;
        resolved_cfg.draft_k = @max(@as(usize, 1), @min(config.draft_k, @as(usize, 8)));
        if (!config.draft_mode_explicit and
            config.draft_mode == .none and
            config.dflash2_dir == null and
            loaded.dflash2_weights != null)
        {
            resolved_cfg.draft_mode = .cascade;
        }

        if (loaded.vision_weights == null) {
            if (precompiled_vis) |*vk| vk.deinit();
            precompiled_vis = null;
        }
        if (resolved_cfg.draft_mode != .dflash2 and resolved_cfg.draft_mode != .cascade) {
            if (precompiled_dfk) |*dk| dk.deinit();
            precompiled_dfk = null;
        }

        self.* = .{
            .allocator = allocator,
            .device = device,
            .photon_kernels = photon_kernels,
            .config = resolved_cfg,
            .qwen38_kernels = qwen38_kernels,
            .int8_kernels = int8_kernels,
            .vision_kernels = precompiled_vis,
            .dflash2_kernels = precompiled_dfk,
            .loaded = loaded,
            .w8a8_active = w8a8_active,
        };
        transferred = true;
        errdefer self.deinitInner();

        self.logits_scratch = try allocator.alloc(f32, self.loaded.weights.config.vocab_size);

        if (self.loaded.vision_weights != null and self.vision_kernels == null) {
            self.vision_kernels = try qwen38.Qwen38VisionKernelLib.init(device);
        }

        const max_verify: usize = switch (resolved_cfg.draft_mode) {
            .none => 1,
            .suffix, .dflash2, .cascade, .mtp => qwen38.Qwen38HybridPhotonSession.MAX_BATCH_VERIFY_M,
            .external => 8,
        };
        const int8_ptr: ?*const Int8KernelLib = if (self.int8_kernels) |*ik| ik else null;

        switch (resolved_cfg.mode) {
            .photon => {
                const cw = &(self.loaded.coarse_weights orelse return error.InvalidConfig);
                self.hybrid_session = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
                    allocator,
                    device,
                    photon_kernels,
                    &self.qwen38_kernels,
                    int8_ptr,
                    &self.loaded.weights,
                    cw,
                    self.loaded.hcfg,
                    resolved_cfg.max_context_tokens,
                    max_verify,
                    effective_prefill_chunk,
                );
                self.hybrid_session.?.prefix_kv_budget_bytes = device.computePrefixCacheBudgetBytes(
                    @intCast(self.loaded.totalGpuWeightBytes()),
                    qwen38.Qwen38HybridPhotonSession.PREFIX_FULL_KV_BUDGET_BYTES,
                    resolved_cfg.max_prefix_cache_gpu_bytes,
                );
            },
            .vanilla => {
                self.vanilla_session = try qwen38.Qwen38MetalSession.init(
                    allocator,
                    device,
                    photon_kernels,
                    &self.qwen38_kernels,
                    int8_ptr,
                    &self.loaded.weights,
                    .{
                        .max_seq = resolved_cfg.max_context_tokens,
                        .max_prefill_chunk = effective_prefill_chunk,
                        .kv_precision = resolved_cfg.kv_precision,
                        .use_wy_prefill = true,
                        .max_verify_tokens = max_verify,
                    },
                );
            },
        }

        switch (resolved_cfg.draft_mode) {
            .none => {},
            .mtp => {
                self.suffix_drafter = try generation.AdaptiveSuffixDrafter.init(allocator, .{ .max_draft = 15 });
                const mw = &(self.loaded.mtp_weights orelse return error.InvalidConfig);
                self.mtp_session = try qwen38.MtpMetalSession.init(
                    device,
                    photon_kernels,
                    &self.qwen38_kernels,
                    int8_ptr,
                    &self.loaded.weights,
                    mw,
                    resolved_cfg.max_context_tokens,
                    resolved_cfg.kv_precision,
                );
                if (self.hybrid_session) |*hs| {
                    try self.mtp_session.?.attachFastKernels(&hs.fast_kernels);
                }
            },
            .suffix => {
                self.suffix_drafter = try generation.AdaptiveSuffixDrafter.init(allocator, .{ .max_draft = 15 });
            },
            .dflash2 => {
                if (self.dflash2_kernels == null) {
                    self.dflash2_kernels = try qwen38.dflash2.DFlash2KernelLib.init(device);
                }
                const df_weights_ptr: *const qwen38.dflash2.DFlash2MetalWeights = if (resolved_cfg.dflash2_dir) |df_dir| blk: {
                    self.dflash2_weights = try qwen38.dflash2.DFlash2MetalWeights.loadFromSafetensorsDir(
                        allocator,
                        io,
                        device,
                        df_dir,
                        .i8,
                        .private,
                    );
                    break :blk &self.dflash2_weights.?;
                } else if (self.loaded.dflash2_weights) |*emb|
                    emb
                else
                    return error.InvalidConfig;
                self.dflash2_session = try qwen38.dflash2.DFlash2MetalSession.init(
                    allocator,
                    device,
                    photon_kernels,
                    &self.qwen38_kernels,
                    int8_ptr,
                    &self.dflash2_kernels.?,
                    df_weights_ptr,
                    .{
                        .max_ctx_chunk = effective_prefill_chunk,
                        .block_size_override = dflash2BlockSizeOverride(df_weights_ptr.config),
                    },
                );
                if (self.loaded.mtp_weights) |*mw| {
                    self.mtp_session = try qwen38.MtpMetalSession.init(
                        device,
                        photon_kernels,
                        &self.qwen38_kernels,
                        int8_ptr,
                        &self.loaded.weights,
                        mw,
                        resolved_cfg.max_context_tokens,
                        resolved_cfg.kv_precision,
                    );
                    if (self.hybrid_session) |*hs| {
                        try self.mtp_session.?.attachFastKernels(&hs.fast_kernels);
                    }
                }
            },
            .cascade => {
                self.suffix_drafter = try generation.AdaptiveSuffixDrafter.init(allocator, .{ .max_draft = 15 });
                if (self.dflash2_kernels == null) {
                    self.dflash2_kernels = try qwen38.dflash2.DFlash2KernelLib.init(device);
                }
                const df_weights_ptr: *const qwen38.dflash2.DFlash2MetalWeights = if (resolved_cfg.dflash2_dir) |df_dir| blk: {
                    self.dflash2_weights = try qwen38.dflash2.DFlash2MetalWeights.loadFromSafetensorsDir(
                        allocator,
                        io,
                        device,
                        df_dir,
                        .i8,
                        .private,
                    );
                    break :blk &self.dflash2_weights.?;
                } else if (self.loaded.dflash2_weights) |*emb|
                    emb
                else
                    return error.InvalidConfig;
                self.dflash2_session = try qwen38.dflash2.DFlash2MetalSession.init(
                    allocator,
                    device,
                    photon_kernels,
                    &self.qwen38_kernels,
                    int8_ptr,
                    &self.dflash2_kernels.?,
                    df_weights_ptr,
                    .{
                        .max_ctx_chunk = effective_prefill_chunk,
                        .block_size_override = dflash2BlockSizeOverride(df_weights_ptr.config),
                    },
                );
                if (self.loaded.mtp_weights) |*mw| {
                    self.mtp_session = try qwen38.MtpMetalSession.init(
                        device,
                        photon_kernels,
                        &self.qwen38_kernels,
                        int8_ptr,
                        &self.loaded.weights,
                        mw,
                        resolved_cfg.max_context_tokens,
                        resolved_cfg.kv_precision,
                    );
                    if (self.hybrid_session) |*hs| {
                        try self.mtp_session.?.attachFastKernels(&hs.fast_kernels);
                    }
                }
            },
            .external => return error.InvalidConfig,
        }

        // Flush Metal residency set & pre-build MTP Q4-G64 / Coarse-2 weights off Request-1 critical path.
        if (resolved_cfg.async_warmup) {
            self.warmup_done.store(false, .release);
            self.warmup_stop.store(false, .release);
            self.warmup_thread = std.Thread.spawn(.{}, warmupWorker, .{self}) catch null;
            if (self.warmup_thread == null) {
                warmupWorker(self);
                if (self.warmup_err) |e| return e;
            }
        }

        return self;
    }

    fn warmupWorker(self: *Q38pServeEngine) void {
        defer self.warmup_done.store(true, .release);
        if (self.warmup_stop.load(.acquire)) return;
        if (self.dflash2_session) |*df| {
            df.prewarmQ4() catch {};
            if (self.warmup_stop.load(.acquire)) return;
            df.prewarmFastLmHead(self.targetSession().sharedDFlash2Ref()) catch {};
            if (self.warmup_stop.load(.acquire)) return;
        }
        if (self.mtp_session) |*ms| {
            ms.warmupOptimizedWeights();
            if (self.warmup_stop.load(.acquire)) return;
        }
        // Flush Metal 4 residency set so Request 1 hits warm GPU page tables!
        if (self.device.beginCommandBuffer()) |cb_val| {
            var cb = cb_val;
            defer cb.deinit();
            _ = cb.commitAndWait(null, "q38p_residency_warmup") catch {};
        } else |_| {}
    }

    pub fn ensureWarmupReady(self: *Q38pServeEngine) !void {
        if (!self.warmup_done.load(.acquire) or self.warmup_thread != null) {
            if (self.warmup_thread) |t| {
                t.join();
                self.warmup_thread = null;
            }
        }
        if (self.warmup_err) |e| return e;
    }

    fn deinitInner(self: *Q38pServeEngine) void {
        self.warmup_stop.store(true, .release);
        if (self.warmup_thread) |t| {
            t.join();
            self.warmup_thread = null;
        }
        if (self.stoch_residual.len > 0) self.allocator.free(self.stoch_residual);
        if (self.stoch_p_target.len > 0) self.allocator.free(self.stoch_p_target);
        if (self.stoch_p_draft.len > 0) self.allocator.free(self.stoch_p_draft);
        if (self.logits_scratch.len > 0) self.allocator.free(self.logits_scratch);
        for (&self.prefix_slots) |*slot| {
            slot.tokens.deinit(self.allocator);
            if (slot.prefill_logits.len > 0) self.allocator.free(slot.prefill_logits);
        }
        self.committed_tokens.deinit(self.allocator);
        if (self.guest_suffix_drafter) |*s| s.deinit();
        if (self.guest_dflash2_session) |*s| s.deinit();
        if (self.guest_mtp_session) |*s| s.deinit();
        if (self.guest_vanilla_session) |*s| s.deinit();
        if (self.guest_hybrid_session) |*s| s.deinit();
        if (self.dflash2_session) |*s| s.deinit();
        if (self.dflash2_weights) |*w| w.deinit();
        if (self.dflash2_kernels) |*k| k.deinit();
        if (self.suffix_drafter) |*s| s.deinit();
        if (self.mtp_session) |*m| m.deinit();
        if (self.vanilla_session) |*s| s.deinit();
        if (self.hybrid_session) |*s| s.deinit();
        if (self.vision_kernels) |*vk| vk.deinit();
        self.loaded.deinit();
        if (self.int8_kernels) |*ik| ik.deinit();
        self.qwen38_kernels.deinit();
    }

    pub fn deinit(self: *Q38pServeEngine) void {
        self.deinitInner();
        self.allocator.destroy(self);
    }

    pub fn vocabSize(self: *const Q38pServeEngine) u32 {
        return @intCast(self.loaded.weights.config.vocab_size);
    }

    pub fn maxContextTokens(self: *const Q38pServeEngine) usize {
        return self.config.max_context_tokens;
    }

    pub fn mode(self: *const Q38pServeEngine) Q38pMode {
        return self.config.mode;
    }

    pub fn draftMode(self: *const Q38pServeEngine) qwen38.DraftMode {
        return self.config.draft_mode;
    }

    pub fn w8a8Active(self: *const Q38pServeEngine) bool {
        return self.w8a8_active;
    }

    pub fn hasVision(self: *const Q38pServeEngine) bool {
        return self.loaded.vision_weights != null and self.vision_kernels != null;
    }

    pub fn hasEmbeddedDrafter(self: *const Q38pServeEngine) bool {
        return self.loaded.dflash2_weights != null;
    }

    pub fn visionConfig(self: *const Q38pServeEngine) ?qwen38.VisionMetadata {
        if (self.loaded.vision_weights) |*vw| return vw.config;
        return null;
    }

    pub fn modelConfig(self: *const Q38pServeEngine) *const qwen38.Qwen38Config {
        return &self.loaded.weights.config;
    }

    pub fn smartResizeOptions(self: *const Q38pServeEngine) qwen38.SmartResizeOptions {
        if (self.config.vision_resize) |vr| return vr;
        if (self.loaded.vision_weights) |*vw| {
            const vm = vw.config;
            // For compact synthetic test towers (e.g. 4x4 grid = 16 pos embeds), avoid upscaling
            // tiny test images to 448x448 while keeping full Qwen3.8/Qwen3.5 defaults for real towers.
            if (vm.num_position_embeddings > 0 and vm.num_position_embeddings < 256) {
                const factor = vm.spatialFactor();
                const grid_side = std.math.sqrt(vm.num_position_embeddings);
                const max_side = @max(factor, grid_side * vm.patch_size);
                return .{
                    .min_pixels = factor * factor,
                    .max_pixels = @min(qwen38.vision.DEFAULT_MAX_PIXELS, max_side * max_side),
                };
            }
        }
        return .{};
    }

    pub fn mropePosOffset(self: *const Q38pServeEngine) i64 {
        return switch (self.config.mode) {
            .photon => self.hybrid_session.?.mrope_pos_offset,
            .vanilla => self.vanilla_session.?.mrope_pos_offset,
        };
    }

    pub fn quantName(self: *const Q38pServeEngine) []const u8 {
        if (self.w8a8_active) {
            if (self.loaded.weights.w8a8_prefill) |*w8| {
                if (w8.isPerChannel()) return "hint8-pc";
            }
            return "hint8-b256";
        }
        return switch (self.loaded.weights.precision) {
            .i8 => "i8",
            .f32 => "f32",
        };
    }

    pub fn kvQuantName(self: *const Q38pServeEngine) []const u8 {
        return switch (self.config.mode) {
            .photon => self.loaded.hcfg.coarse_kv_precision.name(),
            .vanilla => self.config.kv_precision.name(),
        };
    }

    pub fn totalGpuWeightBytes(self: *const Q38pServeEngine) usize {
        var total = self.loaded.totalGpuWeightBytes();
        if (self.dflash2_weights) |*dw| total += dw.gpuByteLen();
        return total;
    }

    fn nextPrefixSeq(self: *Q38pServeEngine) u64 {
        self.prefix_seq_counter += 1;
        return self.prefix_seq_counter;
    }

    fn invalidateAllPrefixSlots(self: *Q38pServeEngine) void {
        for (&self.prefix_slots, 0..) |*slot, idx| {
            slot.tokens.clearRetainingCapacity();
            slot.has_prefill_logits = false;
            slot.has_first_argmax = false;
            slot.header_len = 0;
            slot.valid = false;
            slot.df_valid = false;
            slot.last_used_seq = 0;
            if (self.dflash2_session) |*df| df.freePrefixCheckpointAt(idx);
        }
        if (self.mtp_session) |*m| m.invalidateAllPrefixCheckpoints();
    }

    fn invalidateDeeperPrefixSlots(self: *Q38pServeEngine, max_keep_pos: usize, target: qwen38.Qwen38TargetSession) void {
        for (&self.prefix_slots, 0..) |*slot, idx| {
            if (slot.valid and slot.tokens.items.len > max_keep_pos and !target.prefixCheckpointHasFullKv(idx)) {
                slot.tokens.clearRetainingCapacity();
                slot.has_prefill_logits = false;
                slot.has_first_argmax = false;
                slot.header_len = 0;
                slot.valid = false;
                slot.df_valid = false;
                slot.last_used_seq = 0;
                if (self.dflash2_session) |*df| df.freePrefixCheckpointAt(idx);
            }
        }
    }

    fn longestValidMainPrefixLen(self: *const Q38pServeEngine) usize {
        var best: usize = if (self.committed_valid) self.committed_tokens.items.len else 0;
        for (&self.prefix_slots) |*slot| {
            if (slot.valid and slot.tokens.items.len > best) {
                best = slot.tokens.items.len;
            }
        }
        return best;
    }

    fn bestMainPrefixMatchLen(self: *const Q38pServeEngine, prompt: []const u32) usize {
        var best: usize = if (self.committed_valid and self.committed_tokens.items.len > 0)
            commonPrefixLen(prompt, self.committed_tokens.items)
        else
            0;
        for (&self.prefix_slots) |*slot| {
            if (slot.valid and slot.tokens.items.len > 0) {
                const m = commonPrefixLen(prompt, slot.tokens.items);
                if (m > best) best = m;
            }
        }
        return best;
    }

    fn countValidPrefixSlots(self: *const Q38pServeEngine) usize {
        var cnt: usize = 0;
        for (&self.prefix_slots) |*slot| {
            if (slot.valid and slot.tokens.items.len > 0) cnt += 1;
        }
        if (cnt == 0 and self.committed_valid and self.committed_tokens.items.len > 0) {
            return 1;
        }
        return cnt;
    }

    fn findExactPrefixSlot(self: *const Q38pServeEngine, tokens: []const u32) ?usize {
        for (&self.prefix_slots, 0..) |*slot, idx| {
            if (slot.valid and slot.tokens.items.len == tokens.len and std.mem.eql(u32, slot.tokens.items, tokens)) {
                return idx;
            }
        }
        return null;
    }

    pub fn supportsContinuousBatching(self: *const Q38pServeEngine) bool {
        return self.config.mode == .photon and self.hybrid_session != null and self.hybrid_session.?.supportsBatchSlots();
    }

    pub fn hasExactPrefixCacheHit(self: *const Q38pServeEngine, prompt: []const u32) bool {
        if (prompt.len == 0) return false;
        if (self.findExactPrefixSlot(prompt) != null) return true;
        return self.committed_valid and std.mem.eql(u32, self.committed_tokens.items, prompt);
    }

    fn pickSavePrefixSlot(self: *const Q38pServeEngine, protected_slot: ?usize) usize {
        return self.pickSavePrefixSlot2(protected_slot, null);
    }

    fn pickSavePrefixSlot2(self: *const Q38pServeEngine, protected_a: ?usize, protected_b: ?usize) usize {
        for (&self.prefix_slots, 0..) |*slot, idx| {
            if (!slot.valid) return idx;
        }
        var victim: usize = 0;
        var oldest_seq: u64 = std.math.maxInt(u64);
        var found_non_protected = false;
        for (&self.prefix_slots, 0..) |*slot, idx| {
            if ((protected_a != null and idx == protected_a.?) or (protected_b != null and idx == protected_b.?)) continue;
            if (!found_non_protected or slot.last_used_seq < oldest_seq) {
                oldest_seq = slot.last_used_seq;
                victim = idx;
                found_non_protected = true;
            }
        }
        if (found_non_protected) return victim;
        return 0;
    }

    fn ensureStochScratch(self: *Q38pServeEngine, vocab_size: usize) !void {
        if (self.stoch_p_draft.len != vocab_size) {
            if (self.stoch_p_draft.len > 0) self.allocator.free(self.stoch_p_draft);
            self.stoch_p_draft = try self.allocator.alloc(f64, vocab_size);
        }
        if (self.stoch_p_target.len != vocab_size) {
            if (self.stoch_p_target.len > 0) self.allocator.free(self.stoch_p_target);
            self.stoch_p_target = try self.allocator.alloc(f64, vocab_size);
        }
        if (self.stoch_residual.len != vocab_size) {
            if (self.stoch_residual.len > 0) self.allocator.free(self.stoch_residual);
            self.stoch_residual = try self.allocator.alloc(f64, vocab_size);
        }
    }

    fn savePrefixSlotWithOptionalLogits(
        self: *Q38pServeEngine,
        target: qwen38.Qwen38TargetSession,
        df_opt: ?*qwen38.dflash2.DFlash2MetalSession,
        tokens: []const u32,
        logits_opt: ?[]const f32,
        first_argmax_opt: ?u32,
        mtp_seed_opt: ?metal.BufferSlice,
        protected_a: ?usize,
        protected_b: ?usize,
    ) !?usize {
        if (tokens.len == 0) return null;
        if (self.findExactPrefixSlot(tokens)) |existing_idx| {
            const slot = &self.prefix_slots[existing_idx];
            if (logits_opt) |lg| {
                if (slot.prefill_logits.len != lg.len) {
                    if (slot.prefill_logits.len > 0) self.allocator.free(slot.prefill_logits);
                    slot.prefill_logits = try self.allocator.alloc(f32, lg.len);
                }
                @memcpy(slot.prefill_logits, lg);
                slot.has_prefill_logits = true;
            }
            if (first_argmax_opt) |fa| {
                slot.first_argmax = fa;
                slot.has_first_argmax = true;
            }
            slot.last_used_seq = self.nextPrefixSeq();
            return existing_idx;
        }

        if (df_opt) |df| {
            if (df.stashed_tap_count > 0) {
                try df.flushStashedTargetContextGpu();
            }
        }

        const dst_slot = self.pickSavePrefixSlot2(protected_a, protected_b);
        var saved_ok = false;
        var df_saved = false;
        var mtp_saved = false;
        const mtp_save_opt: ?*qwen38.MtpMetalSession = if (self.mtp_session != null and self.mtp_session.?.pos > 0 and self.mtp_session.?.pos <= tokens.len)
            &self.mtp_session.?
        else
            null;

        if (comptime qwen38.Qwen38TargetSession.has_batched_ckpt_encode) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            saved_ok = try target.encodeSavePrefixCheckpointAt(dst_slot, &blit);
            if (saved_ok) {
                if (df_opt) |df| {
                    if (self.committed_dflash2_synced and df.ctx_len == tokens.len) {
                        df_saved = try df.encodeSavePrefixCheckpointAt(dst_slot, &blit);
                    }
                }
                if (mtp_save_opt) |ms| {
                    mtp_saved = try ms.encodeSavePrefixCheckpointWithSeedAt(dst_slot, &blit, mtp_seed_opt);
                }
            }
            blit.end();
            if (saved_ok) {
                _ = try cmd.commitAndWait(null, "q38p_save_prefix_ckpt");
                target.finishSavePrefixCheckpointAt(dst_slot);
                if (df_saved) {
                    df_opt.?.finishSavePrefixCheckpointAt(dst_slot);
                }
                if (mtp_saved) {
                    mtp_save_opt.?.finishSavePrefixCheckpointAt(dst_slot);
                }
            }
        } else {
            saved_ok = try target.savePrefixCheckpointAt(dst_slot);
            if (saved_ok) {
                if (df_opt) |df| {
                    if (self.committed_dflash2_synced and df.ctx_len == tokens.len) {
                        df_saved = try df.savePrefixCheckpointAt(dst_slot);
                    }
                }
                if (mtp_save_opt) |ms| {
                    mtp_saved = try ms.savePrefixCheckpointWithSeedAt(dst_slot, mtp_seed_opt);
                }
            }
        }

        const slot = &self.prefix_slots[dst_slot];
        if (saved_ok) {
            slot.tokens.clearRetainingCapacity();
            try slot.tokens.appendSlice(self.allocator, tokens);
            if (logits_opt) |lg| {
                if (slot.prefill_logits.len != lg.len) {
                    if (slot.prefill_logits.len > 0) self.allocator.free(slot.prefill_logits);
                    slot.prefill_logits = try self.allocator.alloc(f32, lg.len);
                }
                @memcpy(slot.prefill_logits, lg);
                slot.has_prefill_logits = true;
            } else {
                slot.has_prefill_logits = false;
            }
            if (first_argmax_opt) |fa| {
                slot.first_argmax = fa;
                slot.has_first_argmax = true;
            } else {
                slot.has_first_argmax = false;
            }
            slot.header_len = 0;
            slot.valid = true;
            slot.df_valid = df_saved;
            slot.last_used_seq = self.nextPrefixSeq();
            return dst_slot;
        } else {
            slot.tokens.clearRetainingCapacity();
            slot.has_prefill_logits = false;
            slot.has_first_argmax = false;
            slot.header_len = 0;
            slot.valid = false;
            slot.df_valid = false;
            slot.last_used_seq = 0;
            return null;
        }
    }

    fn restorePrefixSlotPair(
        self: *Q38pServeEngine,
        target: qwen38.Qwen38TargetSession,
        df_opt: ?*qwen38.dflash2.DFlash2MetalSession,
        slot_idx: usize,
        expected_len: usize,
    ) !void {
        const restore_df = if (df_opt) |df| (df.prefixCheckpointPosAt(slot_idx) == expected_len) else false;
        const mtp_restore_opt: ?*qwen38.MtpMetalSession = if (self.mtp_session != null)
            &self.mtp_session.?
        else
            null;
        const restore_mtp = if (mtp_restore_opt) |ms| blk: {
            if (ms.prefixCheckpointPosAt(slot_idx)) |mp| {
                // MTP KV has length `expected_len - 1` after prompt prefill (shifted by 1 token).
                break :blk (mp == expected_len -| 1 or mp == expected_len);
            }
            break :blk false;
        } else false;

        if (comptime qwen38.Qwen38TargetSession.has_batched_ckpt_encode) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            try target.encodeRestorePrefixCheckpointAt(slot_idx, &blit);
            if (restore_df) {
                try df_opt.?.encodeRestorePrefixCheckpointAt(slot_idx, &blit);
            }
            if (restore_mtp) {
                _ = try mtp_restore_opt.?.encodeRestorePrefixCheckpointWithSeedAt(slot_idx, &blit, true);
            }
            blit.end();
            _ = try cmd.commitAndWait(null, "q38p_restore_prefix_ckpt");
            target.finishRestorePrefixCheckpointAt(slot_idx);
            if (restore_df) {
                df_opt.?.finishRestorePrefixCheckpointAt(slot_idx);
            }
            if (restore_mtp) {
                mtp_restore_opt.?.finishRestorePrefixCheckpointWithSeedAt(slot_idx, true);
            }
        } else {
            try target.restorePrefixCheckpointAt(slot_idx);
            if (restore_df) {
                try df_opt.?.restorePrefixCheckpointAt(slot_idx);
            }
            if (restore_mtp) {
                _ = try mtp_restore_opt.?.restorePrefixCheckpointWithSeedAt(slot_idx, true);
            }
        }
        if (mtp_restore_opt) |ms| {
            if (!restore_mtp) ms.reset();
        }
        if (df_opt) |df| {
            if (!restore_df) {
                df.ctx_len = expected_len;
                df.stashed_tap_count = 0;
                df.undo_base_ctx_len = null;
                df.undo_count = 0;
            }
            self.committed_dflash2_synced = true;
        } else {
            self.committed_dflash2_synced = false;
        }
    }

    pub fn hasValidPrefixCheckpoint(self: *const Q38pServeEngine) bool {
        for (&self.prefix_slots) |*slot| {
            if (slot.valid and slot.tokens.items.len > 0) return true;
        }
        return false;
    }

    pub fn longestPrefixCheckpointLen(self: *const Q38pServeEngine) usize {
        var best: usize = 0;
        for (&self.prefix_slots) |*slot| {
            if (slot.valid and slot.tokens.items.len > best) {
                best = slot.tokens.items.len;
            }
        }
        return best;
    }

    pub fn statsSnapshot(self: *const Q38pServeEngine) Q38pStatsSnapshot {
        const best_len = self.longestValidMainPrefixLen();
        return .{
            .has_cached_prefix = best_len > 0,
            .cached_prefix_tokens = best_len,
            .cached_prefix_slots = self.countValidPrefixSlots(),
            .prefix_reuse_hits = self.prefix_reuse_hits,
            .prefix_reuse_misses = self.prefix_reuse_misses,
            .total_cached_prompt_tokens = self.total_cached_prompt_tokens,
            .total_spec_proposed = self.total_spec_proposed,
            .total_spec_accepted = self.total_spec_accepted,
            .total_tokens_emitted = self.total_tokens_emitted,
            .guest_requests_served = self.guest_requests_served,
        };
    }

    fn targetSession(self: *Q38pServeEngine) qwen38.Qwen38TargetSession {
        return switch (self.config.mode) {
            .photon => .{ .hybrid = &self.hybrid_session.? },
            .vanilla => .{ .vanilla = &self.vanilla_session.? },
        };
    }

    fn resetTarget(self: *Q38pServeEngine) qwen38.MetalRuntimeError!void {
        switch (self.config.mode) {
            .photon => try self.hybrid_session.?.reset(),
            .vanilla => self.vanilla_session.?.reset(),
        }
    }

    fn activeDrafter(self: *Q38pServeEngine) qwen38.Qwen38Drafter {
        return switch (self.config.draft_mode) {
            .none => .none,
            .mtp => .{ .mtp = &self.mtp_session.? },
            .suffix => .{ .suffix = &self.suffix_drafter.? },
            .dflash2 => .{ .dflash2 = &self.dflash2_session.? },
            .cascade => .{ .cascade = .{
                .suffix = &self.suffix_drafter.?,
                .dflash2 = &self.dflash2_session.?,
            } },
            .external => .none,
        };
    }

    fn isCancelled(req: Q38pRunRequest) bool {
        return req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire);
    }

    fn maybeTestDelay(req: Q38pRunRequest) void {
        if (req.test_tick_delay_ms > 0) {
            if (req.io) |io| {
                io.sleep(.fromMilliseconds(@intCast(req.test_tick_delay_ms)), .awake) catch {};
            }
        }
    }

    fn shouldUseGuestScope(self: *const Q38pServeEngine, req: Q38pRunRequest) bool {
        if (req.preprocessed_images.len > 0) return false;
        const main_len = self.longestValidMainPrefixLen();
        if (main_len < GUEST_MIN_MAIN_PREFIX) return false;
        const guest_cap: usize = @min(GUEST_SESSION_MAX_SEQ, self.config.max_context_tokens);
        if (req.prompt.len >= guest_cap) return false;
        if (req.prompt.len > GUEST_MAX_PROMPT_TOKENS) return false;
        if (req.prompt.len * 2 > main_len) return false;
        const match_len = self.bestMainPrefixMatchLen(req.prompt);
        return match_len < GUEST_MAX_SHARED_PREFIX and match_len * 4 < main_len;
    }

    fn activeDFlash2Weights(self: *const Q38pServeEngine) ?*const qwen38.dflash2.DFlash2MetalWeights {
        if (self.dflash2_weights) |*w| return w;
        if (self.loaded.dflash2_weights) |*w| return w;
        return null;
    }

    fn ensureGuestTargetSession(self: *Q38pServeEngine) !qwen38.Qwen38TargetSession {
        const guest_max_seq: usize = @max(
            @as(usize, 32),
            @min(GUEST_SESSION_MAX_SEQ, self.config.max_context_tokens),
        );
        const guest_chunk: usize = @min(@min(self.config.prefill_chunk_tokens, @as(usize, 512)), guest_max_seq);
        const guest_max_verify: usize = switch (self.config.draft_mode) {
            .suffix, .dflash2, .cascade, .mtp => @min(qwen38.Qwen38HybridPhotonSession.MAX_BATCH_VERIFY_M, guest_max_seq),
            else => 1,
        };
        const int8_ptr: ?*const Int8KernelLib = if (self.int8_kernels) |*ik| ik else null;

        switch (self.config.mode) {
            .photon => {
                if (self.guest_hybrid_session == null) {
                    const cw = &(self.loaded.coarse_weights orelse return error.InvalidConfig);
                    self.guest_hybrid_session = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
                        self.allocator,
                        self.device,
                        self.photon_kernels,
                        &self.qwen38_kernels,
                        int8_ptr,
                        &self.loaded.weights,
                        cw,
                        self.loaded.hcfg,
                        guest_max_seq,
                        guest_max_verify,
                        guest_chunk,
                    );
                    self.guest_session_max_seq = guest_max_seq;
                }
                try self.guest_hybrid_session.?.reset();
                return .{ .hybrid = &self.guest_hybrid_session.? };
            },
            .vanilla => {
                if (self.guest_vanilla_session == null) {
                    self.guest_vanilla_session = try qwen38.Qwen38MetalSession.init(
                        self.allocator,
                        self.device,
                        self.photon_kernels,
                        &self.qwen38_kernels,
                        int8_ptr,
                        &self.loaded.weights,
                        .{
                            .max_seq = guest_max_seq,
                            .max_prefill_chunk = guest_chunk,
                            .kv_precision = self.config.kv_precision,
                            .use_wy_prefill = true,
                            .max_verify_tokens = guest_max_verify,
                        },
                    );
                    self.guest_session_max_seq = guest_max_seq;
                }
                self.guest_vanilla_session.?.reset();
                return .{ .vanilla = &self.guest_vanilla_session.? };
            },
        }
    }

    fn ensureGuestDrafter(self: *Q38pServeEngine, guest_chunk: usize) !qwen38.Qwen38Drafter {
        const int8_ptr: ?*const Int8KernelLib = if (self.int8_kernels) |*ik| ik else null;
        switch (self.config.draft_mode) {
            .mtp => {
                if (self.guest_suffix_drafter == null) {
                    self.guest_suffix_drafter = try generation.AdaptiveSuffixDrafter.init(self.allocator, .{ .max_draft = 15 });
                }
                if (self.guest_mtp_session == null) {
                    const mw = &(self.loaded.mtp_weights orelse return .none);
                    const g_max_seq = @max(@as(usize, 32), self.guest_session_max_seq);
                    self.guest_mtp_session = try qwen38.MtpMetalSession.init(
                        self.device,
                        self.photon_kernels,
                        &self.qwen38_kernels,
                        int8_ptr,
                        &self.loaded.weights,
                        mw,
                        g_max_seq,
                        self.config.kv_precision,
                    );
                    if (self.guest_hybrid_session) |*ghs| {
                        try self.guest_mtp_session.?.attachFastKernels(&ghs.fast_kernels);
                    }
                    if (self.mtp_session) |*main_m| {
                        try self.guest_mtp_session.?.shareOptimizedWeightsFrom(main_m);
                    }
                }
                self.guest_mtp_session.?.reset();
                return .{ .mtp = &self.guest_mtp_session.? };
            },
            .suffix => {
                if (self.guest_suffix_drafter == null) {
                    self.guest_suffix_drafter = try generation.AdaptiveSuffixDrafter.init(self.allocator, .{ .max_draft = 15 });
                }
                return .{ .suffix = &self.guest_suffix_drafter.? };
            },
            .dflash2 => {
                if (self.guest_dflash2_session == null) {
                    const df_w = self.activeDFlash2Weights() orelse return .none;
                    const df_k = &(self.dflash2_kernels orelse return .none);
                    self.guest_dflash2_session = try qwen38.dflash2.DFlash2MetalSession.init(
                        self.allocator,
                        self.device,
                        self.photon_kernels,
                        &self.qwen38_kernels,
                        int8_ptr,
                        df_k,
                        df_w,
                        .{
                            .max_ctx_chunk = guest_chunk,
                            .block_size_override = dflash2BlockSizeOverride(df_w.config),
                        },
                    );
                }
                self.guest_dflash2_session.?.reset();
                return .{ .dflash2 = &self.guest_dflash2_session.? };
            },
            .cascade => {
                if (self.guest_suffix_drafter == null) {
                    self.guest_suffix_drafter = try generation.AdaptiveSuffixDrafter.init(self.allocator, .{ .max_draft = 15 });
                }
                if (self.guest_dflash2_session == null) {
                    const df_w = self.activeDFlash2Weights() orelse return .{ .suffix = &self.guest_suffix_drafter.? };
                    const df_k = &(self.dflash2_kernels orelse return .{ .suffix = &self.guest_suffix_drafter.? });
                    self.guest_dflash2_session = try qwen38.dflash2.DFlash2MetalSession.init(
                        self.allocator,
                        self.device,
                        self.photon_kernels,
                        &self.qwen38_kernels,
                        int8_ptr,
                        df_k,
                        df_w,
                        .{
                            .max_ctx_chunk = guest_chunk,
                            .block_size_override = dflash2BlockSizeOverride(df_w.config),
                        },
                    );
                }
                self.guest_dflash2_session.?.reset();
                return .{ .cascade = .{
                    .suffix = &self.guest_suffix_drafter.?,
                    .dflash2 = &self.guest_dflash2_session.?,
                } };
            },
            else => return .none,
        }
    }

    /// Single-token creative GPU decode using Bitonic Split-V Top-K (`K <= 128`) + full-vocab `sum_exp`.
    /// Eliminates ~993 KB/step full-vocab FP32 CPU logit reads on single-token stochastic decode!
    fn tryDecodeSingleStochasticGpu(
        self: *Q38pServeEngine,
        target: qwen38.Qwen38TargetSession,
        token_id: u32,
        model_vocab: usize,
        sampling: generation.SamplingConfig,
        has_penalties: bool,
        penalty_state: *const generation.TokenPenaltyState,
        rng: *generation.SplitMix64,
    ) !?u32 {
        if (comptime !qwen38.Qwen38TargetSession.has_gpu_decode_topk_stats) return null;
        if (target != .hybrid or sampling.mode == .greedy) return null;
        if (!std.math.isFinite(sampling.temperature) or sampling.temperature <= 0.0) return null;

        const Hyb = qwen38.Qwen38HybridPhotonSession;
        const explicit_topk: usize = sampling.top_k orelse 0;
        const gpu_topk_k: usize = if (explicit_topk >= 2 and explicit_topk <= Hyb.TOPK_SPLITV_MAX_K)
            explicit_topk
        else if (sampling.top_k == null and (sampling.top_p < 1.0 or sampling.min_p > 0.0))
            Hyb.TOPK_SPLITV_MAX_K
        else
            return null;

        const gpu_pen_active = has_penalties and hasActivePenaltyEntries(penalty_state, sampling);
        const est_base_pen: usize = (if (sampling.repetition_penalty != 1.0) penalty_state.prompt_seen.count() else 0) +
            penalty_state.generated_counts.count();
        if (gpu_pen_active and est_base_pen > Hyb.MAX_GPU_PENALTY_BASE) return null;

        var base_pen_list: std.ArrayList(Hyb.PenEntry) = .empty;
        defer base_pen_list.deinit(self.allocator);
        var draft_pen_buf: [Hyb.MAX_GPU_PENALTY_DRAFT]Hyb.DraftPenEntry = undefined;
        var draft_pen_len: usize = 0;
        var pen_spec_opt: ?Hyb.VerifyPenaltySpec = null;

        if (has_penalties and gpu_pen_active) {
            const packed_ok = try packQ38VerifyPenalties(
                Hyb,
                self.allocator,
                penalty_state,
                sampling,
                &.{},
                1,
                &base_pen_list,
                &draft_pen_buf,
                &draft_pen_len,
            );
            if (!packed_ok) return null;
            pen_spec_opt = .{
                .base_entries = base_pen_list.items,
                .draft_entries = draft_pen_buf[0..draft_pen_len],
                .rep_penalty = sampling.repetition_penalty,
                .pres_penalty = sampling.presence_penalty,
                .freq_penalty = sampling.frequency_penalty,
            };
        }

        const tks = (try target.decodeTopKWithSumExp(token_id, gpu_topk_k, sampling.temperature, pen_spec_opt)) orelse return null;
        const out_v = try speculative.verifySparseStochasticFromTopKWithSumExp(
            self.allocator,
            &.{},
            null,
            tks.ids,
            tks.vals,
            tks.flags,
            tks.sum_exp,
            tks.top_k,
            tks.logits,
            model_vocab,
            sampling,
            rng,
        );
        return out_v.next_token;
    }

    fn injectThinkClose(
        self: *Q38pServeEngine,
        target: qwen38.Qwen38TargetSession,
        max_ctx: usize,
        req: Q38pRunRequest,
        think_tracker: *ThinkBudgetTracker,
        cur_tok: *u32,
        tokens_emitted: *usize,
        committed_opt: ?*std.ArrayList(u32),
        df_opt: ?*qwen38.dflash2.DFlash2MetalSession,
        suf_opt: ?*generation.AdaptiveSuffixDrafter,
        has_penalties: bool,
        penalty_state: *generation.TokenPenaltyState,
        proc_opt: ?generation.LogitProcessor,
    ) !void {
        think_tracker.forced_closed = true;
        think_tracker.in_think = false;
        if (df_opt) |df| {
            if (df.stashed_tap_count > 0) try df.flushStashedTargetContextGpu();
        }

        for (think_tracker.close_tokens) |ctok| {
            if (tokens_emitted.* >= req.max_new_tokens) break;
            if (target.pos() >= max_ctx) break;
            if (isCancelled(req)) break;

            _ = try target.decodeGreedy(cur_tok.*);
            if (committed_opt) |ct| {
                try ct.append(self.allocator, cur_tok.*);
            }
            if (df_opt) |df| {
                const tap_range = target.tappedHiddenRange(1) orelse return error.InvalidConfig;
                try df.ingestTargetContextGpu(tap_range, 1, false);
            }
            cur_tok.* = ctok;
            try req.emitter.push(ctok, null);
            tokens_emitted.* += 1;
            self.total_tokens_emitted += 1;
            if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, ctok);
            if (proc_opt) |p| p.onToken(ctok);
            if (suf_opt) |s| try s.appendToken(ctok);
        }
    }

    inline fn maskIsUnconstrained(mask: anytype, model_vocab: usize) bool {
        const m = mask orelse return true;
        return m.isUnconstrained() and m.vocab.vocab_size >= model_vocab;
    }

    /// Executes a disjoint short-prompt guest request in a reusable compact session sharing
    /// `&self.loaded.weights` so the active long-context main session and its prefix checkpoints
    /// are never evicted or mutated. If a guest response ever outgrows `guest_session_max_seq`,
    /// seamlessly spills over to the main session without dropping or truncating any tokens.
    fn runGuestRequest(self: *Q38pServeEngine, req: Q38pRunRequest) !Q38pRunOutcome {
        try self.ensureWarmupReady();
        var target = try self.ensureGuestTargetSession();
        var active_max_seq: usize = self.guest_session_max_seq;
        var spilled_to_main = false;

        self.guest_requests_served += 1;

        const model_vocab = target.vocabSize();
        const sample_vocab: usize = if (req.mask) |m|
            @min(model_vocab, m.vocab.vocab_size)
        else
            model_vocab;
        const greedy = (req.sampling.mode == .greedy);
        const has_penalties = req.sampling.hasPenalties();
        const prefill_mask_unconstrained = maskIsUnconstrained(req.mask, model_vocab);
        const can_fast_greedy_base = greedy and !has_penalties and !req.return_logprobs;
        const can_fast_greedy_prefill = can_fast_greedy_base and prefill_mask_unconstrained;
        const proc_opt: ?generation.LogitProcessor = if (req.mask) |m| m.logitProcessor() else null;
        var think_tracker = ThinkBudgetTracker.init(req.think_budget);

        var sampler = try generation.Sampler.init(req.sampling);
        var penalty_state = generation.TokenPenaltyState{};
        defer penalty_state.deinit(self.allocator);
        if (has_penalties) {
            try penalty_state.recordPromptTokens(self.allocator, req.prompt);
        }

        const track_spill = (req.prompt.len + req.max_new_tokens > active_max_seq) and
            (active_max_seq < self.config.max_context_tokens);
        var guest_emitted: std.ArrayList(u32) = .empty;
        defer guest_emitted.deinit(self.allocator);

        const chunk_sz = @max(@as(usize, 1), @min(self.config.prefill_chunk_tokens, target.maxPrefillChunk()));
        const use_guest_spec = (req.mask == null or !has_penalties) and (target.maxVerifyTokens() >= 2) and
            (self.config.draft_mode == .mtp or self.config.draft_mode == .suffix or self.config.draft_mode == .dflash2 or self.config.draft_mode == .cascade);
        var drafter: qwen38.Qwen38Drafter = if (use_guest_spec) try self.ensureGuestDrafter(chunk_sz) else .none;
        var df_opt: ?*qwen38.dflash2.DFlash2MetalSession = switch (drafter) {
            .dflash2 => |d| d,
            .cascade => |c| c.dflash2,
            else => null,
        };
        var suf_opt: ?*generation.AdaptiveSuffixDrafter = switch (drafter) {
            .suffix => |s| s,
            .cascade => |c| c.suffix,
            .mtp => if (self.guest_suffix_drafter) |*s| s else null,
            else => null,
        };
        var mtp_opt: ?*qwen38.MtpMetalSession = switch (drafter) {
            .mtp => |m| m,
            else => null,
        };
        defer if (df_opt != null) {
            target.setHiddenTapLayers(&.{}) catch {};
        };
        const capture_guest_mtp = (mtp_opt != null and target == .hybrid);
        if (capture_guest_mtp) {
            try target.setCaptureMtpHiddens(true);
        }
        defer if (capture_guest_mtp) {
            target.setCaptureMtpHiddens(false) catch {};
        };

        var spec_rng = generation.SplitMix64.init(req.sampling.seed);
        var sparse_single: std.ArrayList(speculative.SparseProb) = .empty;
        defer sparse_single.deinit(self.allocator);
        const pen_row: []f32 = if (use_guest_spec and has_penalties)
            try self.allocator.alloc(f32, model_vocab)
        else
            &.{};
        defer if (pen_row.len > 0) self.allocator.free(pen_row);

        var tap_u16: [qwen38.MAX_TAP_LAYERS]u16 = undefined;
        var tap_count: usize = 0;
        var df_skip_end: usize = 0;
        var taps_enabled = false;
        if (df_opt) |df| {
            const raw_taps = df.weights.config.targetLayers();
            if (raw_taps.len == 0 or raw_taps.len > qwen38.MAX_TAP_LAYERS) return error.InvalidConfig;
            tap_count = raw_taps.len;
            for (raw_taps, 0..) |lid, ti| {
                tap_u16[ti] = std.math.cast(u16, lid) orelse return error.InvalidConfig;
            }
            if (req.prompt.len > df.ring_cap) {
                const need_start = req.prompt.len - df.ring_cap;
                df_skip_end = (need_start / chunk_sz) * chunk_sz;
            }
            if (df_skip_end > 0) {
                try target.setHiddenTapLayers(&.{});
            }
        }

        var cur_tok: u32 = 0;
        var first_lp: ?generation.TokenLogprob = null;
        var offset: usize = 0;
        var last_chunk_offset: usize = 0;
        var last_chunk_take: usize = 0;
        var deferred_prefill_df_n: usize = 0;
        errdefer target.waitInFlightPrefill() catch {};

        while (offset < req.prompt.len) {
            if (isCancelled(req)) {
                target.waitInFlightPrefill() catch {};
                return .{ .stop_reason = .cancelled, .cached_prompt_tokens = 0, .tokens_emitted = 0, .used_guest_scope = true };
            }
            maybeTestDelay(req);
            var take: usize = @min(chunk_sz, req.prompt.len - offset);
            const in_skip = (df_opt != null) and (offset < df_skip_end);
            if (in_skip) {
                take = @min(take, df_skip_end - offset);
            } else if (df_opt != null and !taps_enabled) {
                try target.setHiddenTapLayers(tap_u16[0..tap_count]);
                taps_enabled = true;
            }
            const is_last = (offset + take == req.prompt.len);
            const chunk = req.prompt[offset .. offset + take];

            if (!is_last) {
                if ((!taps_enabled or in_skip) and !capture_guest_mtp) {
                    try target.prefillChunkAsync(chunk);
                } else {
                    try target.prefillNoLogits(chunk);
                }
                if (capture_guest_mtp) {
                    if (mtp_opt) |m| {
                        if (target.mtpPrefillNormedRange(take)) |h_range| {
                            try m.prefillChunkGpu(req.prompt[offset + 1 .. offset + take + 1], h_range, offset);
                        }
                    }
                }
            } else if (can_fast_greedy_prefill) {
                cur_tok = try target.prefillGreedy(chunk);
                if (proc_opt) |p| p.onToken(cur_tok);
            } else {
                const raw_logits = try target.prefill(chunk);
                if (drafter != .none and !greedy and prefill_mask_unconstrained) {
                    const eff_logits = if (has_penalties) blk: {
                        @memcpy(pen_row, raw_logits[0..model_vocab]);
                        penalty_state.applyInPlace(req.sampling, pen_row);
                        break :blk pen_row;
                    } else raw_logits[0..model_vocab];
                    cur_tok = try sampleSingleStochastic(self.allocator, eff_logits, req.sampling, &sparse_single, &spec_rng);
                    if (proc_opt) |p| p.onToken(cur_tok);
                } else {
                    cur_tok = try sampler.sampleFull(self.allocator, raw_logits[0..sample_vocab], &penalty_state, proc_opt);
                    if (proc_opt) |p| p.onToken(cur_tok);
                }
                if (req.return_logprobs) {
                    first_lp = try generation.computeTokenLogprobs(raw_logits[0..model_vocab], cur_tok, req.top_logprobs);
                }
            }
            if (df_opt) |df| {
                if (in_skip) {
                    df.advanceContextLen(take);
                } else if (is_last) {
                    // Defer final prefill chunk DFlash-2 tap ingestion past token-0 push so Step 1
                    // fuses `ingest + draft` into ONE GPU CB and cuts cold TTFT!
                    deferred_prefill_df_n = take;
                } else {
                    const tap_range = target.tappedHiddenRange(take) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, take, false);
                }
            }
            last_chunk_offset = offset;
            last_chunk_take = take;
            offset += take;
        }

        if (req.max_new_tokens == 0) {
            return .{ .stop_reason = .max_tokens, .cached_prompt_tokens = 0, .tokens_emitted = 0, .used_guest_scope = true };
        }
        if (isCancelled(req)) {
            return .{ .stop_reason = .cancelled, .cached_prompt_tokens = 0, .tokens_emitted = 0, .used_guest_scope = true };
        }

        var tokens_emitted: usize = 0;
        try req.emitter.push(cur_tok, first_lp);
        tokens_emitted += 1;
        self.total_tokens_emitted += 1;
        if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
        think_tracker.observeEmitted(cur_tok);

        const guest_suf_cap: usize = if (drafter == .suffix) SUFFIX_PROMPT_SEED_CAP_ONLY else SUFFIX_PROMPT_SEED_CAP_SPEC;
        var guest_suf_seeded = false;
        if (suf_opt) |s| {
            try s.startNewTurn();
            if (drafter == .suffix) {
                try seedSuffixPrompt(s, req.prompt, guest_suf_cap);
                try s.appendToken(cur_tok);
                guest_suf_seeded = true;
            }
        }

        // Prefill final chunk into guest MTP KV cache AFTER emitting token 0 (0 ms cold TTFT!).
        if (capture_guest_mtp and last_chunk_take > 1) {
            if (mtp_opt) |m| {
                if (target.mtpPrefillNormedRange(last_chunk_take)) |h_range| {
                    try m.prefillChunkGpu(req.prompt[last_chunk_offset + 1 .. last_chunk_offset + last_chunk_take], h_range, last_chunk_offset);
                }
            }
        }
        if (req.isStopTokenId(cur_tok, tokens_emitted -| 1)) {
            return .{
                .stop_reason = .eos,
                .cached_prompt_tokens = 0,
                .tokens_emitted = tokens_emitted,
                .used_guest_scope = true,
                .think_budget_forced_close = think_tracker.forced_closed,
            };
        }
        if (think_tracker.shouldForceClose()) {
            if (deferred_prefill_df_n > 0) {
                if (df_opt) |df| {
                    const tap_range = target.tappedHiddenRange(deferred_prefill_df_n) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, deferred_prefill_df_n, false);
                }
                deferred_prefill_df_n = 0;
            }
            try self.injectThinkClose(
                target,
                active_max_seq,
                req,
                &think_tracker,
                &cur_tok,
                &tokens_emitted,
                if (track_spill) &guest_emitted else null,
                df_opt,
                if (guest_suf_seeded) suf_opt else null,
                has_penalties,
                &penalty_state,
                proc_opt,
            );
            if (mtp_opt) |m| m.reset();
        }

        const guest_target_max_k: usize = if (target.maxVerifyTokens() > 1) target.maxVerifyTokens() - 1 else 0;
        const guest_ctrl_base_k: usize = switch (drafter) {
            .dflash2 => |df| @min(df.draftLen(), @max(@as(usize, 1), guest_target_max_k)),
            .cascade => |c| @min(c.dflash2.draftLen(), @max(@as(usize, 1), guest_target_max_k)),
            else => @max(@as(usize, 1), guest_target_max_k),
        };
        var spec_ctrl = switch (drafter) {
            .dflash2, .cascade => AdaptiveSpecController.initFixedBlock(guest_ctrl_base_k),
            else => AdaptiveSpecController.init(guest_ctrl_base_k),
        };
        var df_k_ctrl = Q38DFlash2VerifyKController{};
        var guest_mtp_ctrl = Q38MtpController{};
        var guest_df_specials: [3]u32 = undefined;
        var guest_df_special_n: usize = 0;
        if (req.eos_token_id) |eos| {
            guest_df_specials[guest_df_special_n] = eos;
            guest_df_special_n += 1;
        }
        if (df_opt) |df| {
            guest_df_specials[guest_df_special_n] = df.weights.config.mask_token_id;
            guest_df_special_n += 1;
        }
        var df_vocab_ctrl = qwen38.dflash2.AdaptiveDraftVocabController.init(model_vocab, guest_df_specials[0..guest_df_special_n]);
        df_vocab_ctrl.observePromptTail(req.prompt);
        df_vocab_ctrl.observeToken(cur_tok);
        defer if (df_opt) |df| df.setDraftVocabWindow(.full);
        var draft_toks: [generation.suffix_draft.MAX_SUFFIX_DRAFT]u32 = undefined;
        var verify_batch: [generation.suffix_draft.MAX_SUFFIX_DRAFT + 1]u32 = undefined;
        const target_shared = target.sharedDFlash2Ref();
        var pending_df_ingest_n: usize = deferred_prefill_df_n;
        var guest_seed_hidden_row: usize = 0;
        var guest_seed_from_prefill = true;
        var guest_pending_mtp_refresh: qwen38.drafter.MtpPendingRefresh = .{};

        while (tokens_emitted < req.max_new_tokens) {
            if (isCancelled(req)) {
                return .{
                    .stop_reason = .cancelled,
                    .cached_prompt_tokens = 0,
                    .tokens_emitted = tokens_emitted,
                    .used_guest_scope = !spilled_to_main,
                    .think_budget_forced_close = think_tracker.forced_closed,
                };
            }
            if (target.pos() >= active_max_seq) {
                if (!spilled_to_main and track_spill and active_max_seq < self.config.max_context_tokens) {
                    // Seamless spillover: replay `prompt ++ guest_emitted[0..len-1]` onto main session
                    // so `cur_tok` (last emitted token) steps directly into main decode without truncation.
                    if (df_opt != null) {
                        target.setHiddenTapLayers(&.{}) catch {};
                    }
                    drafter = .none;
                    df_opt = null;
                    suf_opt = null;
                    mtp_opt = null;
                    pending_df_ingest_n = 0;
                    guest_pending_mtp_refresh.count = 0;

                    try self.resetTarget();
                    if (self.dflash2_session) |*df| df.reset();
                    self.committed_tokens.clearRetainingCapacity();
                    self.committed_valid = true;
                    self.committed_dflash2_synced = false;
                    self.invalidateAllPrefixSlots();

                    target = self.targetSession();
                    active_max_seq = self.config.max_context_tokens;
                    spilled_to_main = true;

                    const main_chunk = @max(@as(usize, 1), @min(self.config.prefill_chunk_tokens, target.maxPrefillChunk()));
                    const spill_hist_len = req.prompt.len + guest_emitted.items.len;
                    const spill_buf = try self.allocator.alloc(u32, spill_hist_len);
                    defer self.allocator.free(spill_buf);
                    @memcpy(spill_buf[0..req.prompt.len], req.prompt);
                    if (guest_emitted.items.len > 0) {
                        @memcpy(spill_buf[req.prompt.len..], guest_emitted.items);
                    }
                    var sp_off: usize = 0;
                    while (sp_off < spill_buf.len) {
                        const take = @min(main_chunk, spill_buf.len - sp_off);
                        try target.prefillNoLogits(spill_buf[sp_off .. sp_off + take]);
                        try self.committed_tokens.appendSlice(self.allocator, spill_buf[sp_off .. sp_off + take]);
                        sp_off += take;
                    }
                } else {
                    return .{
                        .stop_reason = .max_tokens,
                        .cached_prompt_tokens = 0,
                        .tokens_emitted = tokens_emitted,
                        .used_guest_scope = !spilled_to_main,
                        .think_budget_forced_close = think_tracker.forced_closed,
                    };
                }
            }
            maybeTestDelay(req);

            const remaining = req.max_new_tokens - tokens_emitted;
            const avail_ctx = active_max_seq - target.pos();
            const rem_think_opt = think_tracker.remainingBeforeClose();
            const force_single_for_think = if (rem_think_opt) |rt| (rt <= 1) else false;
            const step_mask_unconstrained = maskIsUnconstrained(req.mask, model_vocab);
            const can_fast_greedy = can_fast_greedy_base and step_mask_unconstrained;

            if (drafter != .none and step_mask_unconstrained and !spilled_to_main and remaining > 1 and avail_ctx > 1 and guest_target_max_k > 0 and !force_single_for_think) {
                var step_max_k: usize = @min(remaining, @min(guest_target_max_k, avail_ctx - 1));
                if (rem_think_opt) |rt| step_max_k = @min(step_max_k, rt - 1);
                var k: usize = 0;
                var df_eff_dl: usize = 0;
                var guest_mtp_rope_base: usize = 0;
                var step_used_suffix = false;
                var step_used_dflash2 = false;
                var step_used_mtp = false;
                var step_df_res: qwen38.dflash2.DFlash2DraftResult = .{};
                var step_mtp_res: qwen38.drafter.MtpChainDraftResult = .{};
                var step_has_df_sparse = false;
                var step_has_mtp_sparse = false;

                switch (drafter) {
                    .mtp => |m| {
                        const eff_pos = target.effectiveRopePos();
                        guest_mtp_rope_base = if (eff_pos > 0) eff_pos - 1 else 0;
                        const hid_row: usize = if (guest_seed_from_prefill)
                            switch (target) {
                                .vanilla => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                .hybrid => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                            }
                        else
                            guest_seed_hidden_row;
                        const seed_hid = target.lastHiddenSlice(hid_row, m.use_normed_target_hidden);

                        if (guest_suf_seeded) {
                            if (suf_opt) |s| {
                                const suf_cap = @min(step_max_k, s.config.max_draft);
                                const min_suf = guest_mtp_ctrl.adaptiveMtpMinSuffix(s.config.min_draft);
                                const prop = if (suf_cap >= min_suf) s.propose(suf_cap) else generation.SuffixProposal{};
                                if (prop.shouldUse() and prop.len >= min_suf and spec_ctrl.allowSuffixProposal(prop.len)) {
                                    k = prop.len;
                                    @memcpy(draft_toks[0..k], prop.slice());
                                    step_used_suffix = true;
                                }
                            }
                        }

                        var guest_mtp_cur_tok_ingested = false;
                        if (!step_used_suffix and !guest_mtp_ctrl.shouldSkipMtpDraft()) {
                            const max_guest_mtp_k = @min(step_max_k, qwen38.drafter.MAX_MTP_CHAIN_K);
                            const want_k = guest_mtp_ctrl.recommendK(max_guest_mtp_k);
                            const rf_slots = guest_pending_mtp_refresh.count;
                            if (want_k > 0 and m.pos + rf_slots < m.max_seq) {
                                const req_k = @min(want_k, m.max_seq - (m.pos + rf_slots));
                                if (req_k > 0) {
                                    const rf_opt: ?qwen38.drafter.MtpPendingRefresh = if (rf_slots > 0) guest_pending_mtp_refresh else null;
                                    if (try m.draftCoarse2ChainZeroDriftGatedV2(
                                        cur_tok,
                                        seed_hid,
                                        guest_mtp_rope_base,
                                        req_k,
                                        req.sampling,
                                        &spec_rng,
                                        if (greedy) 0.15 else 0.08,
                                        if (greedy) 0.06 else 0.03,
                                        df_vocab_ctrl.currentWindow(),
                                        rf_opt,
                                        mtpGateV2ForContext(guest_mtp_ctrl.ema_mtp_step_acc, target.pos()),
                                    )) |c2_res| {
                                        guest_pending_mtp_refresh.count = 0;
                                        guest_mtp_cur_tok_ingested = true;
                                        step_mtp_res = c2_res;
                                        const k_take = if (greedy)
                                            c2_res.len
                                        else
                                            guest_mtp_ctrl.resolveStochasticVerifyKForContext(&c2_res, c2_res.len, target.pos());
                                        if (k_take > 0) {
                                            k = k_take;
                                            @memcpy(draft_toks[0..k], c2_res.tokens[0..k]);
                                            step_used_mtp = true;
                                            step_has_mtp_sparse = (!greedy);
                                        }
                                    }
                                }
                            }
                        }

                        // Keep guest MTP KV 100% continuous on SAM hits or skipped steps before Target overwrites hiddens!
                        if (!step_used_mtp and !guest_mtp_cur_tok_ingested) {
                            if (guest_pending_mtp_refresh.count > 0) {
                                var batch_toks: [qwen38.drafter.MAX_MTP_REFRESH_TOKENS + 1]u32 = undefined;
                                const rc = guest_pending_mtp_refresh.count;
                                @memcpy(batch_toks[0..rc], guest_pending_mtp_refresh.tokens[0..rc]);
                                batch_toks[rc] = cur_tok;
                                if (m.pos + rc + 1 <= m.max_seq) {
                                    try m.ingestKvOnlyBatchAsync(batch_toks[0 .. rc + 1], guest_pending_mtp_refresh.hiddens, guest_pending_mtp_refresh.base_rope_pos);
                                }
                                guest_pending_mtp_refresh.count = 0;
                            } else if (m.pos < m.max_seq) {
                                try m.stepKvOnlyAsync(cur_tok, seed_hid, guest_mtp_rope_base);
                            }
                        }
                    },
                    .suffix => |s| {
                        const suf_cap = @min(step_max_k, s.config.max_draft);
                        const prop = if (suf_cap >= s.config.min_draft) s.propose(suf_cap) else generation.SuffixProposal{};
                        if (prop.shouldUse() and spec_ctrl.allowSuffixProposal(prop.len)) {
                            k = prop.len;
                            @memcpy(draft_toks[0..k], prop.slice());
                            step_used_suffix = true;
                        }
                    },
                    .dflash2 => |df| {
                        if (!df_k_ctrl.shouldSkipDraft()) {
                            const df_cap = @min(step_max_k, df.draftLen());
                            const eff_dl = df_k_ctrl.draftLimit(df_cap);
                            df_eff_dl = eff_dl;
                            df.setDraftVocabWindow(df_vocab_ctrl.currentWindow());
                            if (pending_df_ingest_n > 0 or df.stashed_tap_count > 0) {
                                const tap_range = if (pending_df_ingest_n > 0)
                                    (target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig)
                                else
                                    metal.BufferSlice.whole(&df.ctx_taps_buf);
                                step_df_res = try df.ingestAndDraftStepWithLimit(
                                    tap_range,
                                    pending_df_ingest_n,
                                    cur_tok,
                                    target_shared,
                                    if (greedy) null else req.sampling,
                                    if (greedy) null else &spec_rng,
                                    eff_dl,
                                );
                                pending_df_ingest_n = 0;
                            } else {
                                step_df_res = try df.draftStepWithLimit(
                                    cur_tok,
                                    target_shared,
                                    if (greedy) null else req.sampling,
                                    if (greedy) null else &spec_rng,
                                    eff_dl,
                                );
                            }
                            const avail_df = @min(step_df_res.len, eff_dl);
                            k = if (greedy)
                                df_k_ctrl.resolveVerifyKForContext(step_df_res.slot_probs[0..avail_df], avail_df, target.pos(), eff_dl)
                            else
                                df_k_ctrl.resolveStochasticVerifyKForContext(&step_df_res, avail_df, target.pos(), eff_dl);
                            if (k > 0) {
                                @memcpy(draft_toks[0..k], step_df_res.slice()[0..k]);
                                step_used_dflash2 = true;
                                step_has_df_sparse = (!greedy and step_df_res.top_k > 0);
                            } else {
                                df_k_ctrl.recordEarlyExit(df_cap);
                            }
                        }
                    },
                    .cascade => |c| {
                        if (guest_suf_seeded) {
                            const suf_cap = @min(step_max_k, c.suffix.config.max_draft);
                            const cascade_min_suf = df_k_ctrl.adaptiveCascadeMinSuffixForContext(c.min_suffix_draft, target.pos(), c.dflash2.ring_cap);
                            const min_suf = @max(cascade_min_suf, c.suffix.config.min_draft);
                            const prop = if (suf_cap >= min_suf) c.suffix.propose(suf_cap) else generation.SuffixProposal{};
                            if (prop.shouldUse() and prop.len >= cascade_min_suf and spec_ctrl.allowSuffixProposal(prop.len)) {
                                k = prop.len;
                                @memcpy(draft_toks[0..k], prop.slice());
                                step_used_suffix = true;
                            }
                        }
                        if (!step_used_suffix and !df_k_ctrl.shouldSkipDraft()) {
                            const df_cap = @min(step_max_k, c.dflash2.draftLen());
                            const eff_dl = df_k_ctrl.draftLimit(df_cap);
                            df_eff_dl = eff_dl;
                            c.dflash2.setDraftVocabWindow(df_vocab_ctrl.currentWindow());
                            if (pending_df_ingest_n > 0 or c.dflash2.stashed_tap_count > 0) {
                                const tap_range = if (pending_df_ingest_n > 0)
                                    (target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig)
                                else
                                    metal.BufferSlice.whole(&c.dflash2.ctx_taps_buf);
                                step_df_res = try c.dflash2.ingestAndDraftStepWithLimit(
                                    tap_range,
                                    pending_df_ingest_n,
                                    cur_tok,
                                    target_shared,
                                    if (greedy) null else req.sampling,
                                    if (greedy) null else &spec_rng,
                                    eff_dl,
                                );
                                pending_df_ingest_n = 0;
                            } else {
                                step_df_res = try c.dflash2.draftStepWithLimit(
                                    cur_tok,
                                    target_shared,
                                    if (greedy) null else req.sampling,
                                    if (greedy) null else &spec_rng,
                                    eff_dl,
                                );
                            }
                            const avail_df = @min(step_df_res.len, eff_dl);
                            k = if (greedy)
                                df_k_ctrl.resolveVerifyKForContext(step_df_res.slot_probs[0..avail_df], avail_df, target.pos(), eff_dl)
                            else
                                df_k_ctrl.resolveStochasticVerifyKForContext(&step_df_res, avail_df, target.pos(), eff_dl);
                            if (k > 0) {
                                @memcpy(draft_toks[0..k], step_df_res.slice()[0..k]);
                                step_used_dflash2 = true;
                                step_has_df_sparse = (!greedy and step_df_res.top_k > 0);
                            } else {
                                df_k_ctrl.recordEarlyExit(df_cap);
                            }
                        }
                    },
                    else => {},
                }

                // Async tap stash on Suffix hit or early-exit/skip (zero CPU sync bubble!).
                if (pending_df_ingest_n > 0) {
                    if (df_opt) |df| {
                        const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                        try df.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                    }
                    pending_df_ingest_n = 0;
                }

                if (k > 0) {
                    verify_batch[0] = cur_tok;
                    @memcpy(verify_batch[1 .. 1 + k], draft_toks[0..k]);
                    try target.snapshotState();
                    var target_logits: []const f32 = &.{};
                    const outcome: speculative.VerifyOutcome = if (can_fast_greedy) blk: {
                        const argmax_toks = try target.verifyDraftTokensGreedy(verify_batch[0 .. 1 + k]);
                        var acc: usize = 0;
                        while (acc < k) : (acc += 1) {
                            if (argmax_toks[acc] == 0xFFFFFFFF) return error.NonFiniteLogits;
                            if (argmax_toks[acc] != draft_toks[acc]) {
                                break :blk .{
                                    .accepted_count = acc,
                                    .next_token = argmax_toks[acc],
                                    .all_accepted = false,
                                };
                            }
                        }
                        if (argmax_toks[k] == 0xFFFFFFFF) return error.NonFiniteLogits;
                        break :blk .{
                            .accepted_count = k,
                            .next_token = argmax_toks[k],
                            .all_accepted = true,
                        };
                    } else if (comptime qwen38.Qwen38TargetSession.has_gpu_topk_verify) gblk: {
                        const Hyb = qwen38.Qwen38HybridPhotonSession;
                        const explicit_tk: usize = if (!greedy and !req.return_logprobs) (req.sampling.top_k orelse 0) else 0;
                        const want_sumexp: bool = !greedy and !req.return_logprobs and req.sampling.top_k == null and
                            (req.sampling.top_p < 1.0 or req.sampling.min_p > 0.0) and
                            std.math.isFinite(req.sampling.temperature) and req.sampling.temperature > 0.0 and
                            qwen38.Qwen38TargetSession.has_gpu_topk_stats_verify;
                        const gpu_topk_k: usize = if (explicit_tk >= 2 and explicit_tk <= Hyb.TOPK_SPLITV_MAX_K)
                            explicit_tk
                        else if (want_sumexp)
                            Hyb.TOPK_SPLITV_MAX_K
                        else
                            0;
                        const gpu_pen_active = has_penalties and hasActivePenaltyEntries(&penalty_state, req.sampling);
                        const est_base_pen: usize = (if (req.sampling.repetition_penalty != 1.0) penalty_state.prompt_seen.count() else 0) +
                            penalty_state.generated_counts.count();
                        var can_gpu_topk = (gpu_topk_k >= 2 and (!gpu_pen_active or est_base_pen <= Hyb.MAX_GPU_PENALTY_BASE));

                        var base_pen_list: std.ArrayList(Hyb.PenEntry) = .empty;
                        defer base_pen_list.deinit(self.allocator);
                        var draft_pen_buf: [Hyb.MAX_GPU_PENALTY_DRAFT]Hyb.DraftPenEntry = undefined;
                        var draft_pen_len: usize = 0;
                        var pen_spec_opt: ?Hyb.VerifyPenaltySpec = null;

                        if (can_gpu_topk and has_penalties) {
                            const packed_ok = try packQ38VerifyPenalties(
                                Hyb,
                                self.allocator,
                                &penalty_state,
                                req.sampling,
                                draft_toks[0..k],
                                1 + k,
                                &base_pen_list,
                                &draft_pen_buf,
                                &draft_pen_len,
                            );
                            if (packed_ok) {
                                pen_spec_opt = .{
                                    .base_entries = base_pen_list.items,
                                    .draft_entries = draft_pen_buf[0..draft_pen_len],
                                    .rep_penalty = req.sampling.repetition_penalty,
                                    .pres_penalty = req.sampling.presence_penalty,
                                    .freq_penalty = req.sampling.frequency_penalty,
                                };
                            } else {
                                can_gpu_topk = false;
                            }
                        }

                        var sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                        const sparse_opt: ?[]const speculative.SparseDraftDist = if (step_has_df_sparse) sblk: {
                            for (0..k) |j| {
                                sparse_dists[j] = .{
                                    .ids = step_df_res.topk_ids[j][0..step_df_res.top_k],
                                    .probs = step_df_res.topk_probs[j][0..step_df_res.top_k],
                                };
                            }
                            break :sblk sparse_dists[0..k];
                        } else if (step_has_mtp_sparse) mblk: {
                            for (0..k) |j| {
                                const n_k = step_mtp_res.topk_lens[j];
                                sparse_dists[j] = .{
                                    .ids = step_mtp_res.topk_ids[j][0..n_k],
                                    .probs = step_mtp_res.topk_probs[j][0..n_k],
                                };
                            }
                            break :mblk sparse_dists[0..k];
                        } else null;

                        if (can_gpu_topk) {
                            const out_v = if (want_sumexp) seblk: {
                                const tks = try target.verifyDraftTokensTopKWithSumExp(verify_batch[0 .. 1 + k], gpu_topk_k, req.sampling.temperature, pen_spec_opt);
                                break :seblk try speculative.verifySparseStochasticFromTopKWithSumExp(
                                    self.allocator,
                                    draft_toks[0..k],
                                    sparse_opt,
                                    tks.ids,
                                    tks.vals,
                                    tks.flags,
                                    tks.sum_exp,
                                    tks.top_k,
                                    tks.logits,
                                    model_vocab,
                                    req.sampling,
                                    &spec_rng,
                                );
                            } else tkblk: {
                                const tk_res = try target.verifyDraftTokensTopK(verify_batch[0 .. 1 + k], gpu_topk_k, pen_spec_opt);
                                break :tkblk try speculative.verifySparseStochasticFromTopK(
                                    self.allocator,
                                    draft_toks[0..k],
                                    sparse_opt,
                                    tk_res.ids,
                                    tk_res.vals,
                                    tk_res.flags,
                                    tk_res.top_k,
                                    tk_res.logits,
                                    model_vocab,
                                    req.sampling,
                                    &spec_rng,
                                );
                            };
                            if (has_penalties) {
                                for (0..out_v.accepted_count) |ai| {
                                    try penalty_state.recordGeneratedToken(self.allocator, draft_toks[ai]);
                                }
                            }
                            break :gblk out_v;
                        }

                        target_logits = try target.verifyDraftTokens(verify_batch[0 .. 1 + k]);
                        if (has_penalties) {
                            if (greedy) {
                                break :gblk try verifyGreedyWithPenalties(self.allocator, draft_toks[0..k], target_logits, model_vocab, req.sampling, &penalty_state, pen_row);
                            } else {
                                break :gblk try verifySparseStochasticWithPenalties(self.allocator, draft_toks[0..k], sparse_opt, target_logits, model_vocab, req.sampling, &penalty_state, pen_row, &spec_rng);
                            }
                        } else if (greedy) {
                            break :gblk try speculative.verifyGreedy(draft_toks[0..k], target_logits, model_vocab);
                        } else {
                            break :gblk try speculative.verifySparseStochastic(self.allocator, draft_toks[0..k], sparse_opt, target_logits, model_vocab, req.sampling, &spec_rng);
                        }
                    } else blk: {
                        target_logits = try target.verifyDraftTokens(verify_batch[0 .. 1 + k]);
                        if (has_penalties) {
                            if (greedy) {
                                break :blk try verifyGreedyWithPenalties(self.allocator, draft_toks[0..k], target_logits, model_vocab, req.sampling, &penalty_state, pen_row);
                            } else if (step_has_df_sparse) {
                                var sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                                for (0..k) |j| {
                                    sparse_dists[j] = .{
                                        .ids = step_df_res.topk_ids[j][0..step_df_res.top_k],
                                        .probs = step_df_res.topk_probs[j][0..step_df_res.top_k],
                                    };
                                }
                                break :blk try verifySparseStochasticWithPenalties(self.allocator, draft_toks[0..k], sparse_dists[0..k], target_logits, model_vocab, req.sampling, &penalty_state, pen_row, &spec_rng);
                            } else {
                                break :blk try verifySparseStochasticWithPenalties(self.allocator, draft_toks[0..k], null, target_logits, model_vocab, req.sampling, &penalty_state, pen_row, &spec_rng);
                            }
                        } else if (greedy) {
                            break :blk try speculative.verifyGreedy(draft_toks[0..k], target_logits, model_vocab);
                        } else if (step_has_df_sparse) {
                            var sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                            for (0..k) |j| {
                                sparse_dists[j] = .{
                                    .ids = step_df_res.topk_ids[j][0..step_df_res.top_k],
                                    .probs = step_df_res.topk_probs[j][0..step_df_res.top_k],
                                };
                            }
                            break :blk try speculative.verifySparseStochastic(self.allocator, draft_toks[0..k], sparse_dists[0..k], target_logits, model_vocab, req.sampling, &spec_rng);
                        } else {
                            break :blk try speculative.verifySparseStochastic(self.allocator, draft_toks[0..k], null, target_logits, model_vocab, req.sampling, &spec_rng);
                        }
                    };

                    self.total_spec_proposed += k;
                    self.total_spec_accepted += outcome.accepted_count;
                    spec_ctrl.recordStep(k, outcome.accepted_count, step_used_suffix);
                    if (step_used_suffix) {
                        if (suf_opt) |s| s.recordOutcome(k, outcome.accepted_count);
                    }
                    if (step_used_dflash2) {
                        const df_cap = @min(step_max_k, df_opt.?.draftLen());
                        df_k_ctrl.recordVerifiedStep(df_eff_dl, k, outcome.accepted_count, df_cap);
                    } else if (step_used_mtp) {
                        guest_mtp_ctrl.recordStep(k, outcome.accepted_count, @min(step_max_k, qwen38.drafter.MAX_MTP_CHAIN_K));
                    }

                    var guest_emitted_drafts: usize = 0;
                    var guest_stop_reason: ?generation.StopReason = null;
                    var guest_hit_mask_constrained = false;
                    for (0..outcome.accepted_count) |i| {
                        const tok = draft_toks[i];
                        const lp: ?generation.TokenLogprob = if (req.return_logprobs)
                            try generation.computeTokenLogprobs(
                                target_logits[i * model_vocab .. (i + 1) * model_vocab],
                                tok,
                                req.top_logprobs,
                            )
                        else
                            null;
                        try req.emitter.push(tok, lp);
                        tokens_emitted += 1;
                        self.total_tokens_emitted += 1;
                        guest_emitted_drafts += 1;
                        df_vocab_ctrl.observeToken(tok);
                        if (proc_opt) |p| p.onToken(tok);
                        if (guest_suf_seeded) {
                            if (suf_opt) |s| try s.appendToken(tok);
                        }
                        think_tracker.observeEmitted(tok);
                        if (req.isStopTokenId(tok, tokens_emitted -| 1)) {
                            guest_stop_reason = .eos;
                            break;
                        }
                        if (tokens_emitted >= req.max_new_tokens) {
                            guest_stop_reason = .max_tokens;
                            break;
                        }
                        if (isCancelled(req)) {
                            guest_stop_reason = .cancelled;
                            break;
                        }
                        if (req.mask) |m| {
                            if (!m.isUnconstrained()) {
                                guest_hit_mask_constrained = true;
                                cur_tok = tok;
                                break;
                            }
                        }
                    }

                    const commit_n = if (guest_hit_mask_constrained) guest_emitted_drafts else guest_emitted_drafts + 1;
                    try target.restoreStateTo(commit_n);
                    const guest_mtp_acc = if (commit_n > 0) commit_n - 1 else 0;
                    if (mtp_opt) |m| {
                        guest_pending_mtp_refresh.count = guest_mtp_acc;
                        if (guest_mtp_acc > 0) {
                            @memcpy(guest_pending_mtp_refresh.tokens[0..guest_mtp_acc], draft_toks[0..guest_mtp_acc]);
                            guest_pending_mtp_refresh.hiddens = target.lastHiddenSlice(0, m.use_normed_target_hidden);
                            guest_pending_mtp_refresh.base_rope_pos = guest_mtp_rope_base + 1;
                        }
                    }
                    guest_seed_hidden_row = guest_mtp_acc;
                    guest_seed_from_prefill = false;
                    if (track_spill) {
                        try guest_emitted.appendSlice(self.allocator, verify_batch[0..commit_n]);
                    }
                    if (df_opt != null) {
                        pending_df_ingest_n = commit_n;
                    }

                    if (guest_stop_reason) |gsr| {
                        return .{
                            .stop_reason = gsr,
                            .cached_prompt_tokens = 0,
                            .tokens_emitted = tokens_emitted,
                            .used_guest_scope = true,
                            .think_budget_forced_close = think_tracker.forced_closed,
                        };
                    }
                    if (guest_hit_mask_constrained) {
                        if (!guest_suf_seeded and tokens_emitted < req.max_new_tokens) {
                            if (suf_opt) |s| {
                                try seedSuffixPrompt(s, req.prompt, guest_suf_cap);
                                try s.appendTokens(verify_batch[0..commit_n]);
                                try s.appendToken(cur_tok);
                                guest_suf_seeded = true;
                            }
                        }
                        continue;
                    }

                    const bonus_lp: ?generation.TokenLogprob = if (req.return_logprobs)
                        try generation.computeTokenLogprobs(
                            target_logits[outcome.accepted_count * model_vocab .. (outcome.accepted_count + 1) * model_vocab],
                            outcome.next_token,
                            req.top_logprobs,
                        )
                    else
                        null;
                    cur_tok = outcome.next_token;
                    try req.emitter.push(cur_tok, bonus_lp);
                    tokens_emitted += 1;
                    self.total_tokens_emitted += 1;
                    df_vocab_ctrl.observeToken(cur_tok);
                    if (proc_opt) |p| p.onToken(cur_tok);
                    if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
                    if (guest_suf_seeded) {
                        if (suf_opt) |s| try s.appendToken(cur_tok);
                    }
                    think_tracker.observeEmitted(cur_tok);
                    if (!guest_suf_seeded and tokens_emitted < req.max_new_tokens) {
                        if (suf_opt) |s| {
                            try seedSuffixPrompt(s, req.prompt, guest_suf_cap);
                            try s.appendTokens(verify_batch[0..commit_n]);
                            try s.appendToken(cur_tok);
                            guest_suf_seeded = true;
                        }
                    }
                    if (req.isStopTokenId(cur_tok, tokens_emitted -| 1)) {
                        return .{
                            .stop_reason = .eos,
                            .cached_prompt_tokens = 0,
                            .tokens_emitted = tokens_emitted,
                            .used_guest_scope = true,
                            .think_budget_forced_close = think_tracker.forced_closed,
                        };
                    }
                    if (think_tracker.shouldForceClose()) {
                        if (pending_df_ingest_n > 0) {
                            if (df_opt) |df| {
                                const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                                try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                            }
                            pending_df_ingest_n = 0;
                        }
                        try self.injectThinkClose(
                            target,
                            active_max_seq,
                            req,
                            &think_tracker,
                            &cur_tok,
                            &tokens_emitted,
                            if (track_spill) &guest_emitted else null,
                            df_opt,
                            if (guest_suf_seeded) suf_opt else null,
                            has_penalties,
                            &penalty_state,
                            proc_opt,
                        );
                        if (mtp_opt) |m| m.reset();
                        guest_pending_mtp_refresh.count = 0;
                    }
                    continue;
                }
            }

            if (pending_df_ingest_n > 0) {
                if (df_opt) |df| {
                    const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                    try df.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                }
                pending_df_ingest_n = 0;
            }

            if (mtp_opt) |m| {
                // Ensure guest MTP KV stays synchronized across M=1 direct decode steps.
                if (guest_pending_mtp_refresh.count > 0) {
                    var batch_toks: [qwen38.drafter.MAX_MTP_REFRESH_TOKENS + 1]u32 = undefined;
                    const rc = guest_pending_mtp_refresh.count;
                    @memcpy(batch_toks[0..rc], guest_pending_mtp_refresh.tokens[0..rc]);
                    batch_toks[rc] = cur_tok;
                    if (m.pos + rc + 1 <= m.max_seq) {
                        try m.ingestKvOnlyBatch(batch_toks[0 .. rc + 1], guest_pending_mtp_refresh.hiddens, guest_pending_mtp_refresh.base_rope_pos);
                    }
                    guest_pending_mtp_refresh.count = 0;
                } else if (m.pos < m.max_seq and target.pos() > 0 and m.pos == target.pos() - 1) {
                    const hid_row: usize = if (guest_seed_from_prefill)
                        switch (target) {
                            .vanilla => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                            .hybrid => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                        }
                    else
                        guest_seed_hidden_row;
                    const seed_hid = target.lastHiddenSlice(hid_row, m.use_normed_target_hidden);
                    const eff_pos = target.effectiveRopePos();
                    try m.stepKvOnlyAsync(cur_tok, seed_hid, if (eff_pos > 0) eff_pos - 1 else 0);
                }
            }
            var next_tok: u32 = undefined;
            var lp: ?generation.TokenLogprob = null;
            if (can_fast_greedy) {
                next_tok = try target.decodeGreedy(cur_tok);
                if (proc_opt) |p| p.onToken(next_tok);
            } else if (!greedy and step_mask_unconstrained and !req.return_logprobs) {
                if (try self.tryDecodeSingleStochasticGpu(target, cur_tok, model_vocab, req.sampling, has_penalties, &penalty_state, &sampler.rng)) |gpu_tok| {
                    next_tok = gpu_tok;
                } else {
                    const raw_logits = try target.decodeStep(cur_tok);
                    next_tok = try sampler.sampleFull(self.allocator, raw_logits[0..sample_vocab], &penalty_state, proc_opt);
                }
                if (proc_opt) |p| p.onToken(next_tok);
            } else {
                const raw_logits = try target.decodeStep(cur_tok);
                next_tok = try sampler.sampleFull(self.allocator, raw_logits[0..sample_vocab], &penalty_state, proc_opt);
                if (proc_opt) |p| p.onToken(next_tok);
                if (req.return_logprobs) {
                    lp = try generation.computeTokenLogprobs(raw_logits[0..model_vocab], next_tok, req.top_logprobs);
                }
            }
            guest_seed_hidden_row = 0;
            guest_seed_from_prefill = false;
            if (spilled_to_main) {
                try self.committed_tokens.append(self.allocator, cur_tok);
            } else if (track_spill) {
                try guest_emitted.append(self.allocator, cur_tok);
            }
            if (df_opt != null) {
                pending_df_ingest_n = 1;
            }
            if (guest_suf_seeded) {
                if (suf_opt) |s| try s.appendToken(next_tok);
            }
            cur_tok = next_tok;
            try req.emitter.push(cur_tok, lp);
            tokens_emitted += 1;
            self.total_tokens_emitted += 1;
            df_vocab_ctrl.observeToken(cur_tok);
            if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
            think_tracker.observeEmitted(cur_tok);
            if (!guest_suf_seeded and tokens_emitted < req.max_new_tokens) {
                if (suf_opt) |s| {
                    try seedSuffixPrompt(s, req.prompt, guest_suf_cap);
                    try s.appendToken(cur_tok);
                    guest_suf_seeded = true;
                }
            }
            if (req.isStopTokenId(cur_tok, tokens_emitted -| 1)) {
                return .{
                    .stop_reason = .eos,
                    .cached_prompt_tokens = 0,
                    .tokens_emitted = tokens_emitted,
                    .used_guest_scope = !spilled_to_main,
                    .think_budget_forced_close = think_tracker.forced_closed,
                };
            }
            if (think_tracker.shouldForceClose()) {
                try self.injectThinkClose(
                    target,
                    active_max_seq,
                    req,
                    &think_tracker,
                    &cur_tok,
                    &tokens_emitted,
                    if (spilled_to_main) &self.committed_tokens else if (track_spill) &guest_emitted else null,
                    df_opt,
                    suf_opt,
                    has_penalties,
                    &penalty_state,
                    proc_opt,
                );
            }
        }

        return .{
            .stop_reason = .max_tokens,
            .cached_prompt_tokens = 0,
            .tokens_emitted = tokens_emitted,
            .used_guest_scope = !spilled_to_main,
            .think_budget_forced_close = think_tracker.forced_closed,
        };
    }

    pub const Q38pBatchHandoverState = struct {
        slot_idx: usize,
        req: Q38pRunRequest,
        sampler: generation.Sampler,
        spec_rng: generation.SplitMix64,
        penalty_state: generation.TokenPenaltyState,
        df_vocab_ctrl: qwen38.dflash2.AdaptiveDraftVocabController,
        df_k_ctrl: Q38DFlash2VerifyKController,
        has_mtp_state: bool = false,
        cached_tokens: usize,
        emitted: usize,
        next_tok: u32,
        think_forced_close: bool,
        in_think: bool,
        think_tokens_emitted: usize,

        pub fn deinit(self: *Q38pBatchHandoverState, allocator: std.mem.Allocator) void {
            self.penalty_state.deinit(allocator);
            self.penalty_state = .{};
        }
    };

    pub const Q38pRunOrHandover = union(enum) {
        completed: Q38pRunOutcome,
        handed_over: Q38pBatchHandoverState,
    };

    /// Executes one full Q38P generation request (chunked cancellable prefill + streaming
    /// speculative or masked single-token decode) on the dedicated GPU worker thread.
    pub fn runRequest(self: *Q38pServeEngine, req: Q38pRunRequest) !Q38pRunOutcome {
        return switch (try self.runRequestWithPeerWatch(req, null)) {
            .completed => |outcome| outcome,
            .handed_over => unreachable,
        };
    }

    /// Executes one Q38P request with optional mid-flight peer watch: when a concurrent text
    /// request arrives in `peer_inbox_len`, seamlessly hands off the live main session + DFlash-2
    /// state into `batch_slots[0]` so both requests decode in parallel with zero head-of-line stall!
    pub fn runRequestWithPeerWatch(
        self: *Q38pServeEngine,
        req: Q38pRunRequest,
        peer_inbox_len: ?*const std.atomic.Value(usize),
    ) !Q38pRunOrHandover {
        if (req.prompt.len == 0) return error.EmptyPrompt;
        try req.sampling.validate();
        try self.ensureWarmupReady();

        const target = self.targetSession();
        const model_vocab = target.vocabSize();
        for (req.prompt) |tid| {
            if (tid >= model_vocab) return error.InvalidTokenId;
        }

        const has_images = req.preprocessed_images.len > 0;
        if (!has_images and req.prompt.len > self.config.max_context_tokens) {
            return error.ContextLengthExceeded;
        }

        if (isCancelled(req)) {
            return .{ .completed = .{ .stop_reason = .cancelled, .cached_prompt_tokens = 0, .tokens_emitted = 0 } };
        }

        // GuestScope guard: run tiny disjoint probes in an ephemeral session sharing loaded weights
        // so a hot long-context main session is never evicted or invalidated.
        if (self.shouldUseGuestScope(req)) {
            return .{ .completed = try self.runGuestRequest(req) };
        }

        // Encode any multimodal images on Metal GPU and expand `<|image_pad|>` placeholders.
        var encoded_imgs: std.ArrayList(qwen38.EncodedImageResult) = .empty;
        defer {
            for (encoded_imgs.items) |*ei| ei.deinit();
            encoded_imgs.deinit(self.allocator);
        }
        var img_spans: std.ArrayList(qwen38.gdn_cpu.MultimodalImageSpan) = .empty;
        defer img_spans.deinit(self.allocator);
        var mm_expanded: ?qwen38.gdn_cpu.ExpandedMultimodalPrompt = null;
        defer if (mm_expanded) |*mm| mm.deinit();

        if (has_images) {
            if (!self.hasVision()) return error.InvalidConfig;
            try encoded_imgs.ensureTotalCapacity(self.allocator, req.preprocessed_images.len);
            try img_spans.ensureTotalCapacity(self.allocator, req.preprocessed_images.len);
            for (req.preprocessed_images, 0..) |*pre, img_i| {
                if (isCancelled(req)) {
                    return .{ .completed = .{ .stop_reason = .cancelled, .cached_prompt_tokens = 0, .tokens_emitted = 0 } };
                }
                if (img_i < req.preencoded_images.len and req.preencoded_images[img_i].embeddings.len > 0) {
                    const cached = &req.preencoded_images[img_i];
                    img_spans.appendAssumeCapacity(.{
                        .embeddings = cached.embeddings,
                        .grid_t = cached.grid_t,
                        .grid_h_merged = cached.grid_h_merged,
                        .grid_w_merged = cached.grid_w_merged,
                    });
                    continue;
                }
                var enc = try qwen38.encodePatchesMetal(
                    self.allocator,
                    self.device,
                    self.photon_kernels,
                    &self.vision_kernels.?,
                    &self.loaded.vision_weights.?,
                    pre,
                );
                errdefer enc.deinit();
                if (req.vision_cache) |vc| {
                    if (req.io) |io_val| {
                        if (img_i < req.image_cache_keys.len) {
                            if (req.image_cache_keys[img_i]) |ck| {
                                vc.insert(io_val, ck, enc.embeddings, enc.num_tokens, enc.out_hidden_size, enc.grid_t, enc.grid_h_merged, enc.grid_w_merged) catch {};
                            }
                        }
                    }
                }
                encoded_imgs.appendAssumeCapacity(enc);
                const stored = &encoded_imgs.items[encoded_imgs.items.len - 1];
                img_spans.appendAssumeCapacity(.{
                    .embeddings = stored.embeddings,
                    .grid_t = stored.grid_t,
                    .grid_h_merged = stored.grid_h_merged,
                    .grid_w_merged = stored.grid_w_merged,
                });
            }
            mm_expanded = try qwen38.gdn_cpu.expandMultimodalTokens(
                self.allocator,
                req.prompt,
                self.loaded.weights.config.image_token_id,
                img_spans.items,
            );
            if (mm_expanded.?.tokens.len > self.config.max_context_tokens) {
                return error.ContextLengthExceeded;
            }
        }

        const eff_prompt: []const u32 = if (mm_expanded) |*mm| mm.tokens else req.prompt;

        errdefer {
            self.committed_valid = false;
            self.invalidateAllPrefixSlots();
        }

        const sample_vocab: usize = if (req.mask) |m|
            @min(model_vocab, m.vocab.vocab_size)
        else
            model_vocab;
        const greedy = (req.sampling.mode == .greedy);
        const has_penalties = req.sampling.hasPenalties();
        const prefill_mask_unconstrained = maskIsUnconstrained(req.mask, model_vocab);
        const use_speculative = (self.config.draft_mode != .none) and
            (req.mask == null or !has_penalties) and
            (target.maxVerifyTokens() >= 2);
        const drafter: qwen38.Qwen38Drafter = if (use_speculative) self.activeDrafter() else .none;
        const df_opt: ?*qwen38.dflash2.DFlash2MetalSession = switch (drafter) {
            .dflash2 => |d| d,
            .cascade => |c| c.dflash2,
            else => null,
        };
        const suf_opt: ?*generation.AdaptiveSuffixDrafter = switch (drafter) {
            .suffix => |s| s,
            .cascade => |c| c.suffix,
            .mtp => if (self.suffix_drafter) |*s| s else null,
            else => null,
        };
        const can_fast_greedy_base = greedy and !has_penalties and !req.return_logprobs;
        const can_fast_greedy = can_fast_greedy_base and prefill_mask_unconstrained;
        const proc_opt: ?generation.LogitProcessor = if (req.mask) |m| m.logitProcessor() else null;
        var think_tracker = ThinkBudgetTracker.init(req.think_budget);

        // Multi-turn prefix reuse:
        // 1. Exact extension of committed session state (prompt + generated tokens).
        // 2. Longest-match prompt-boundary checkpoint reuse across `MAX_PREFIX_SLOTS` (restores
        //    pre-generation GDN + DFlash-2 KV state while keeping the restored slot & shallower
        //    branch roots valid so branching calls like `title-fork` never evict main turns!).
        // Otherwise O(1) zero-reallocation reset. Multimodal requests always reset cleanly so
        // 3D M-RoPE offsets (`mrope_pos_offset`) and visual embeddings never collide with text prefix cache.
        var cached_prefix: usize = 0;
        var restored_slot: ?usize = null;
        var has_exact_cached_logits = false;
        var deferred_exact_restore_slot: ?usize = null;
        var exact_header_tokens: [MAX_PREFIX_HEADER_STEPS]u32 = @splat(0);
        var exact_header_len: usize = 0;
        const can_reuse_base = !has_images and
            self.committed_valid and
            self.committed_tokens.items.len > 0 and
            self.committed_tokens.items.len == target.pos() and
            eff_prompt.len > self.committed_tokens.items.len and
            std.mem.eql(u32, eff_prompt[0..self.committed_tokens.items.len], self.committed_tokens.items);
        const can_reuse_df = if (df_opt) |df|
            (self.committed_dflash2_synced and df.ctx_len == self.committed_tokens.items.len)
        else
            true;
        const can_reuse_committed = can_reuse_base and can_reuse_df;

        var best_slot_opt: ?usize = null;
        var best_slot_len: usize = if (can_reuse_committed) self.committed_tokens.items.len else 0;
        if (!has_images) {
            for (&self.prefix_slots, 0..) |*slot, idx| {
                if (!slot.valid) continue;
                const slen = slot.tokens.items.len;
                if (slen == 0 or slen <= best_slot_len) continue;
                const is_strict = (eff_prompt.len > slen);
                const is_exact = (eff_prompt.len == slen and slot.has_prefill_logits);
                if (!is_strict and !is_exact) continue;
                if (!target.canRestorePrefixCheckpointAt(idx)) continue;
                if (target.prefixCheckpointPosAt(idx) != slen) continue;
                if (!std.mem.eql(u32, eff_prompt[0..slen], slot.tokens.items)) continue;
                const slot_df_ok = if (df_opt) |df| blk: {
                    if (slot.df_valid and df.prefixCheckpointPosAt(idx) == slen) break :blk true;
                    const win_start_after = eff_prompt.len -| df.ring_cap;
                    if (win_start_after >= slen) break :blk true;
                    if (!slot.df_valid or df.ctx_len < slen) break :blk false;
                    const df_oldest_intact = df.ctx_len -| df.ring_cap;
                    break :blk (df_oldest_intact <= win_start_after);
                } else true;
                if (!slot_df_ok) continue;
                best_slot_opt = idx;
                best_slot_len = slen;
            }
        }

        if (best_slot_opt) |best_idx| {
            self.prefix_slots[best_idx].last_used_seq = self.nextPrefixSeq();
            restored_slot = best_idx;
            cached_prefix = best_slot_len;
            self.prefix_reuse_hits += 1;
            self.total_cached_prompt_tokens += cached_prefix;
            if (best_slot_len == eff_prompt.len) {
                std.debug.assert(self.prefix_slots[best_idx].has_prefill_logits);
                has_exact_cached_logits = true;
                if (can_fast_greedy and self.prefix_slots[best_idx].header_len > 0) {
                    exact_header_len = @min(self.prefix_slots[best_idx].header_len, MAX_PREFIX_HEADER_STEPS);
                    @memcpy(exact_header_tokens[0..exact_header_len], self.prefix_slots[best_idx].header_tokens[0..exact_header_len]);
                }
                if (req.max_new_tokens > 0) {
                    // Defer GPU blit restore until AFTER token 0 is emitted (<0.2 ms warm TTFT!).
                    deferred_exact_restore_slot = best_idx;
                } else {
                    try self.restorePrefixSlotPair(target, df_opt, best_idx, best_slot_len);
                    self.invalidateDeeperPrefixSlots(best_slot_len, target);
                    self.committed_tokens.clearRetainingCapacity();
                    try self.committed_tokens.appendSlice(self.allocator, self.prefix_slots[best_idx].tokens.items);
                    self.committed_valid = true;
                }
            } else {
                try self.restorePrefixSlotPair(target, df_opt, best_idx, best_slot_len);
                self.invalidateDeeperPrefixSlots(best_slot_len, target);
                self.committed_tokens.clearRetainingCapacity();
                try self.committed_tokens.appendSlice(self.allocator, self.prefix_slots[best_idx].tokens.items);
                self.committed_valid = true;
            }
        } else if (can_reuse_committed) {
            cached_prefix = self.committed_tokens.items.len;
            self.prefix_reuse_hits += 1;
            self.total_cached_prompt_tokens += cached_prefix;
            if (df_opt == null) {
                self.committed_dflash2_synced = false;
            }
            if (self.mtp_session) |*ms| {
                if (ms.pos != cached_prefix and ms.pos != cached_prefix -| 1) ms.reset();
            }
        } else {
            self.prefix_reuse_misses += 1;
            try self.resetTarget();
            if (self.dflash2_session) |*df| df.reset();
            if (self.mtp_session) |*ms| ms.reset();
            self.committed_tokens.clearRetainingCapacity();
            self.committed_valid = !has_images;
            self.committed_dflash2_synced = (!has_images and df_opt != null);
            self.invalidateAllPrefixSlots();
        }

        defer if (df_opt != null) {
            target.setHiddenTapLayers(&.{}) catch {};
        };
        const prefill_hybrid_mtp = (drafter == .dflash2 or drafter == .cascade) and
            !has_images and target == .hybrid and self.mtp_session != null and self.mtp_session.?.canUseCoarse2LmHead();
        const capture_main_mtp = ((drafter == .mtp) or prefill_hybrid_mtp) and !has_images and target == .hybrid;
        const prefill_mtp_opt: ?*qwen38.MtpMetalSession = if (capture_main_mtp)
            (if (drafter == .mtp) drafter.mtp else &self.mtp_session.?)
        else
            null;
        if (capture_main_mtp) {
            try target.setCaptureMtpHiddens(true);
        }
        defer if (capture_main_mtp) {
            target.setCaptureMtpHiddens(false) catch {};
        };

        // Bridge strict-prefix MTP boundary token `(eff_prompt[cached_prefix], saved_seed_hidden)`
        // so warm multi-turn prompts keep MTP KV 100% continuous across turns!
        if (prefill_mtp_opt) |ms| {
            if (!has_exact_cached_logits and cached_prefix > 0 and eff_prompt.len > cached_prefix and ms.pos == cached_prefix - 1) {
                if (ms.savedSeedHiddenSlice()) |sh| {
                    try ms.stepKvOnlyAsync(eff_prompt[cached_prefix], sh, target.effectiveRopePos() -| 1);
                } else {
                    ms.reset();
                }
            }
        }

        var sampler = try generation.Sampler.init(req.sampling);
        var spec_rng = generation.SplitMix64.init(req.sampling.seed);
        var penalty_state = generation.TokenPenaltyState{};
        defer penalty_state.deinit(self.allocator);
        if (has_penalties) {
            try penalty_state.recordPromptTokens(self.allocator, eff_prompt);
        }

        var sparse_single: std.ArrayList(speculative.SparseProb) = .empty;
        defer sparse_single.deinit(self.allocator);

        const pen_row: []f32 = if (use_speculative and has_penalties)
            try self.allocator.alloc(f32, model_vocab)
        else
            &.{};
        defer if (pen_row.len > 0) self.allocator.free(pen_row);

        // For thinking chat templates (e.g., Qwen3.8 ending with `<|im_start|>assistant\n<think>\n`),
        // checkpoint right BEFORE the trailing `<think>` opener so the next turn reuses the full
        // prompt even when `<think>` is stripped, AND checkpoint `eff_prompt.len` with cached
        // `prefill_logits` so exact repeats hit 0 prefill tokens (~2 ms warm TTFT!).
        // Skip redundant intermediate `pre_think` / `tail` splits on short continuations (`< 512` /
        // `< 1024` uncached tokens) so forked side-branches (e.g. composer predictions) never evict
        // the parent turn's checkpoint from the 4-slot table!
        const uncached_len = eff_prompt.len -| cached_prefix;
        // Never split `<512`-token cold prompts on full 27B into 2x 28.88 GiB passes (~52 ms TTFT win!),
        // while keeping compact synthetic test models (`hidden_size < 1024`) exercising `<think>` splits.
        const min_pre_think_uncached: usize = if (self.loaded.weights.config.hidden_size >= 1024) 512 else 0;
        var pre_think_snap_len: ?usize = null;
        if (!has_images and !has_exact_cached_logits and uncached_len >= min_pre_think_uncached) {
            const think_tid_opt: ?u32 = req.think_open_token_id orelse if (req.think_budget) |tb| tb.think_open_token_id else null;
            if (think_tid_opt) |think_tid| {
                const scan_start = eff_prompt.len -| 8;
                var scan_idx = eff_prompt.len;
                while (scan_idx > scan_start) {
                    scan_idx -= 1;
                    if (eff_prompt[scan_idx] == think_tid) {
                        if (scan_idx > cached_prefix and self.findExactPrefixSlot(eff_prompt[0..scan_idx]) == null) {
                            pre_think_snap_len = scan_idx;
                        } else if (scan_idx == cached_prefix) {
                            if (self.findExactPrefixSlot(eff_prompt[0..scan_idx])) |existing_idx| {
                                self.prefix_slots[existing_idx].last_used_seq = self.nextPrefixSeq();
                            }
                        }
                        break;
                    }
                }
            }
        }
        const snap_target_len: usize = pre_think_snap_len orelse eff_prompt.len;
        const should_save_snap: bool = (pre_think_snap_len != null);
        var pre_think_saved_slot: ?usize = null;
        var prefill_end_slot: ?usize = if (has_exact_cached_logits) restored_slot else null;

        // 1. Chunked cancellable prefill over `eff_prompt[cached_prefix..]`.
        const chunk_sz = @max(@as(usize, 1), @min(self.config.prefill_chunk_tokens, target.maxPrefillChunk()));

        // For long uncached prompts, also save an intermediate semantic-boundary / tight-tail checkpoint
        // so follow-up questions against the same document/system prompt reuse ~99.5% of KV/GDN state.
        var tail_snap_len: ?usize = null;
        if (!has_images and (cached_prefix == 0 or uncached_len >= 1024) and eff_prompt.len > cached_prefix) {
            var stop_buf: [1]u32 = undefined;
            var stop_n: usize = 0;
            if (req.eos_token_id) |eid| {
                stop_buf[stop_n] = eid;
                stop_n += 1;
            }
            if (computeTailSplitOffset(
                eff_prompt[cached_prefix..],
                stop_buf[0..stop_n],
                if (df_opt) |df| df.ring_cap else null,
                chunk_sz,
            )) |rel_split| {
                const abs_split = cached_prefix + rel_split;
                if (abs_split > cached_prefix and abs_split < snap_target_len and self.findExactPrefixSlot(eff_prompt[0..abs_split]) == null) {
                    tail_snap_len = abs_split;
                }
            }
        }
        var tail_saved_slot: ?usize = null;

        var tap_u16: [qwen38.MAX_TAP_LAYERS]u16 = undefined;
        var tap_count: usize = 0;
        var df_skip_end: usize = cached_prefix;
        var taps_enabled = false;

        if (df_opt) |df| {
            const raw_taps = df.weights.config.targetLayers();
            if (raw_taps.len == 0 or raw_taps.len > qwen38.MAX_TAP_LAYERS) {
                return error.InvalidConfig;
            }
            tap_count = raw_taps.len;
            for (raw_taps, 0..) |lid, ti| {
                tap_u16[ti] = std.math.cast(u16, lid) orelse return error.InvalidConfig;
            }
            const base_anchor = if (should_save_snap) @min(eff_prompt.len, snap_target_len) else eff_prompt.len;
            const df_win_anchor = if (tail_snap_len) |ts| @min(base_anchor, ts) else base_anchor;
            if (df_win_anchor > df.ring_cap) {
                const need_start = df_win_anchor - df.ring_cap;
                if (need_start > cached_prefix) {
                    df_skip_end = cached_prefix + ((need_start - cached_prefix) / chunk_sz) * chunk_sz;
                }
            }
            if (df_skip_end > cached_prefix) {
                try target.setHiddenTapLayers(&.{});
            }
        }

        const base_rope_pos = target.effectiveRopePos();
        var cur_tok: u32 = 0;
        var first_lp: ?generation.TokenLogprob = null;
        var offset: usize = cached_prefix;
        var last_chunk_offset: usize = cached_prefix;
        var last_chunk_take: usize = 0;
        var pending_copy_prefill_logits = false;
        var deferred_prefill_df_n: usize = 0;

        if (has_exact_cached_logits) {
            const exact_slot_ref = &self.prefix_slots[restored_slot.?];
            if (can_fast_greedy and exact_slot_ref.has_first_argmax) {
                cur_tok = exact_slot_ref.first_argmax;
                if (proc_opt) |p| p.onToken(cur_tok);
            } else if (can_fast_greedy) {
                cur_tok = try generation.sampleGreedy(exact_slot_ref.prefill_logits[0..sample_vocab]);
                if (proc_opt) |p| p.onToken(cur_tok);
            } else if (use_speculative and !greedy and prefill_mask_unconstrained) {
                const eff_logits = if (has_penalties) blk: {
                    @memcpy(pen_row, exact_slot_ref.prefill_logits[0..model_vocab]);
                    penalty_state.applyInPlace(req.sampling, pen_row);
                    break :blk pen_row;
                } else exact_slot_ref.prefill_logits[0..model_vocab];
                cur_tok = try sampleSingleStochastic(self.allocator, eff_logits, req.sampling, &sparse_single, &spec_rng);
                if (proc_opt) |p| p.onToken(cur_tok);
            } else {
                cur_tok = try sampler.sampleFull(self.allocator, exact_slot_ref.prefill_logits[0..sample_vocab], &penalty_state, proc_opt);
                if (proc_opt) |p| p.onToken(cur_tok);
            }
            if (req.return_logprobs) {
                first_lp = try generation.computeTokenLogprobs(exact_slot_ref.prefill_logits[0..model_vocab], cur_tok, req.top_logprobs);
            }
        }

        errdefer target.waitInFlightPrefill() catch {};
        while (offset < eff_prompt.len) {
            if (isCancelled(req)) {
                target.waitInFlightPrefill() catch {};
                self.committed_valid = false;
                self.invalidateAllPrefixSlots();
                return .{ .completed = .{ .stop_reason = .cancelled, .cached_prompt_tokens = cached_prefix, .tokens_emitted = 0 } };
            }
            maybeTestDelay(req);

            var take: usize = @min(chunk_sz, eff_prompt.len - offset);
            const in_skip = (df_opt != null) and (offset < df_skip_end);
            if (in_skip) {
                take = @min(take, df_skip_end - offset);
            } else if (df_opt != null and !taps_enabled) {
                try target.setHiddenTapLayers(tap_u16[0..tap_count]);
                taps_enabled = true;
            }
            if (tail_snap_len) |ts| {
                if (offset < ts and offset + take > ts) {
                    take = ts - offset;
                }
            }
            if (should_save_snap and offset < snap_target_len and offset + take > snap_target_len) {
                take = snap_target_len - offset;
            }

            const is_last = (offset + take == eff_prompt.len);
            const chunk = eff_prompt[offset .. offset + take];

            if (!is_last) {
                if (mm_expanded) |*mm| {
                    try target.prefillMultimodalRangeNoLogits(mm, img_spans.items, offset, take, base_rope_pos);
                } else {
                    const is_ckpt_boundary = (tail_snap_len != null and offset + take == tail_snap_len.?) or
                        (should_save_snap and offset + take == snap_target_len);
                    const can_async_chunk = (!taps_enabled or in_skip) and prefill_mtp_opt == null and !is_ckpt_boundary;
                    if (can_async_chunk) {
                        try target.prefillChunkAsync(chunk);
                    } else {
                        try target.prefillNoLogits(chunk);
                    }
                    if (prefill_mtp_opt) |m| {
                        if (target.mtpPrefillNormedRange(take)) |h_range| {
                            if (m.pos == offset and m.pos + take <= m.max_seq) {
                                try m.prefillChunkGpu(eff_prompt[offset + 1 .. offset + take + 1], h_range, base_rope_pos + offset);
                            }
                        }
                    }
                }
            } else if (can_fast_greedy) {
                cur_tok = if (mm_expanded) |*mm|
                    try target.prefillMultimodalRangeGreedy(mm, img_spans.items, offset, take, base_rope_pos)
                else
                    try target.prefillGreedy(chunk);
                if (proc_opt) |p| p.onToken(cur_tok);
                if (!has_images) {
                    pending_copy_prefill_logits = true;
                }
            } else {
                const raw_logits = if (mm_expanded) |*mm|
                    try target.prefillMultimodalRangeLogits(mm, img_spans.items, offset, take, base_rope_pos)
                else
                    try target.prefill(chunk);
                if (!has_images) {
                    pending_copy_prefill_logits = true;
                }
                if (use_speculative and !greedy and prefill_mask_unconstrained) {
                    const eff_logits = if (has_penalties) blk: {
                        @memcpy(pen_row, raw_logits[0..model_vocab]);
                        penalty_state.applyInPlace(req.sampling, pen_row);
                        break :blk pen_row;
                    } else raw_logits[0..model_vocab];
                    cur_tok = try sampleSingleStochastic(self.allocator, eff_logits, req.sampling, &sparse_single, &spec_rng);
                    if (proc_opt) |p| p.onToken(cur_tok);
                } else {
                    cur_tok = try sampler.sampleFull(self.allocator, raw_logits[0..sample_vocab], &penalty_state, proc_opt);
                    if (proc_opt) |p| p.onToken(cur_tok);
                }
                if (req.return_logprobs) {
                    first_lp = try generation.computeTokenLogprobs(raw_logits[0..model_vocab], cur_tok, req.top_logprobs);
                }
            }

            if (!has_images) {
                try self.committed_tokens.appendSlice(self.allocator, chunk);
            }

            if (df_opt) |df| {
                if (in_skip) {
                    df.advanceContextLen(take);
                } else if (is_last) {
                    // Defer final prefill chunk DFlash-2 tap ingestion past token-0 push (0 ms cold TTFT!).
                    deferred_prefill_df_n = take;
                } else {
                    const tap_range = target.tappedHiddenRange(take) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, take, false);
                }
            }

            last_chunk_offset = offset;
            last_chunk_take = take;
            offset += take;

            if (tail_snap_len) |ts| {
                if (offset == ts) {
                    const snap_seed: ?metal.BufferSlice = if (prefill_mtp_opt) |m|
                        (if (take > 0) target.lastHiddenSlice(take - 1, m.use_normed_target_hidden) else null)
                    else
                        null;
                    tail_saved_slot = try self.savePrefixSlotWithOptionalLogits(
                        target,
                        df_opt,
                        eff_prompt[0..ts],
                        null,
                        null,
                        snap_seed,
                        restored_slot,
                        null,
                    );
                }
            }

            if (should_save_snap and offset == snap_target_len) {
                const snap_seed: ?metal.BufferSlice = if (prefill_mtp_opt) |m|
                    (if (take > 0) target.lastHiddenSlice(take - 1, m.use_normed_target_hidden) else null)
                else
                    null;
                pre_think_saved_slot = try self.savePrefixSlotWithOptionalLogits(
                    target,
                    df_opt,
                    eff_prompt[0..snap_target_len],
                    null,
                    null,
                    snap_seed,
                    tail_saved_slot orelse restored_slot,
                    restored_slot,
                );
            }
        }

        if (req.max_new_tokens == 0) {
            if (deferred_prefill_df_n > 0) {
                if (df_opt) |df| {
                    const tap_range = target.tappedHiddenRange(deferred_prefill_df_n) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, deferred_prefill_df_n, false);
                }
                deferred_prefill_df_n = 0;
            }
            if (pending_copy_prefill_logits) {
                const last_lg = try target.lastLogitsSlice();
                @memcpy(self.logits_scratch, last_lg[0..model_vocab]);
                pending_copy_prefill_logits = false;
            }
            if (!has_images and !has_exact_cached_logits) {
                const pf_seed: ?metal.BufferSlice = if (prefill_mtp_opt) |m|
                    (if (last_chunk_take > 0) target.lastHiddenSlice(last_chunk_take - 1, m.use_normed_target_hidden) else null)
                else
                    null;
                prefill_end_slot = try self.savePrefixSlotWithOptionalLogits(
                    target,
                    df_opt,
                    eff_prompt,
                    self.logits_scratch,
                    if (can_fast_greedy) cur_tok else null,
                    pf_seed,
                    restored_slot orelse tail_saved_slot,
                    pre_think_saved_slot orelse tail_saved_slot,
                );
            }
            return .{ .completed = .{ .stop_reason = .max_tokens, .cached_prompt_tokens = cached_prefix, .tokens_emitted = 0 } };
        }
        if (isCancelled(req)) {
            return .{ .completed = .{ .stop_reason = .cancelled, .cached_prompt_tokens = cached_prefix, .tokens_emitted = 0 } };
        }

        // Emit token 0 immediately BEFORE exact-hit GPU blit restore, final DFlash-2/MTP KV ingest,
        // logits memcpy, prefill-end checkpoint blit, and suffix automaton indexing!
        var tokens_emitted: usize = 0;
        try req.emitter.push(cur_tok, first_lp);
        tokens_emitted += 1;
        self.total_tokens_emitted += 1;
        if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
        think_tracker.observeEmitted(cur_tok);

        // Complete deferred exact-hit GPU blit restore AFTER token 0 is already streamed!
        if (deferred_exact_restore_slot) |best_idx| {
            try self.restorePrefixSlotPair(target, df_opt, best_idx, eff_prompt.len);
            self.invalidateDeeperPrefixSlots(eff_prompt.len, target);
            self.committed_tokens.clearRetainingCapacity();
            try self.committed_tokens.appendSlice(self.allocator, self.prefix_slots[best_idx].tokens.items);
            self.committed_valid = true;
            if (df_opt != null and !taps_enabled) {
                try target.setHiddenTapLayers(tap_u16[0..tap_count]);
                taps_enabled = true;
            }
        }

        if (pending_copy_prefill_logits) {
            const last_lg = try target.lastLogitsSlice();
            @memcpy(self.logits_scratch, last_lg[0..model_vocab]);
            pending_copy_prefill_logits = false;
        }

        // Prefill final prompt chunk (`take - 1` tokens) into MTP KV cache AFTER emitting token 0.
        if (prefill_mtp_opt) |m| {
            if (!has_exact_cached_logits and last_chunk_take > 1) {
                if (target.mtpPrefillNormedRange(last_chunk_take)) |h_range| {
                    if (m.pos == last_chunk_offset and m.pos + (last_chunk_take - 1) <= m.max_seq) {
                        try m.prefillChunkGpu(
                            eff_prompt[last_chunk_offset + 1 .. last_chunk_offset + last_chunk_take],
                            h_range,
                            base_rope_pos + last_chunk_offset,
                        );
                    }
                }
            }
        }

        // Save full prefill-end checkpoint + logits while `target.pos() == eff_prompt.len` and
        // `logits_scratch` is still intact so exact repeats hit 0 prefill tokens (<0.5 ms TTFT!).
        if (!has_images and !has_exact_cached_logits) {
            if (deferred_prefill_df_n > 0) {
                if (df_opt) |df| {
                    const tap_range = target.tappedHiddenRange(deferred_prefill_df_n) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, deferred_prefill_df_n, false);
                }
                deferred_prefill_df_n = 0;
            }
            const pf_seed: ?metal.BufferSlice = if (prefill_mtp_opt) |m|
                (if (last_chunk_take > 0) target.lastHiddenSlice(last_chunk_take - 1, m.use_normed_target_hidden) else null)
            else
                null;
            prefill_end_slot = try self.savePrefixSlotWithOptionalLogits(
                target,
                df_opt,
                eff_prompt,
                self.logits_scratch,
                if (can_fast_greedy) cur_tok else null,
                pf_seed,
                restored_slot orelse tail_saved_slot,
                pre_think_saved_slot orelse tail_saved_slot,
            );
        }

        // Initialize per-request drafter state after emitting token 0; defer SAM prompt indexing
        // past Step 1 in `cascade`/`mtp` modes (capped at 4096 tokens) so Step 1 starts immediately!
        const main_suf_cap: usize = if (drafter == .suffix) SUFFIX_PROMPT_SEED_CAP_ONLY else SUFFIX_PROMPT_SEED_CAP_SPEC;
        var main_suf_seeded = false;
        switch (drafter) {
            .none => {},
            .mtp => |m| {
                if (!capture_main_mtp) m.reset();
                if (suf_opt) |s| try s.startNewTurn();
            },
            .suffix => |s| {
                try s.startNewTurn();
                try seedSuffixPrompt(s, eff_prompt, main_suf_cap);
                try s.appendToken(cur_tok);
                main_suf_seeded = true;
            },
            .dflash2 => {
                if (!prefill_hybrid_mtp) {
                    if (self.mtp_session) |*m| m.reset();
                }
            },
            .cascade => |c| {
                if (!prefill_hybrid_mtp) {
                    if (self.mtp_session) |*m| m.reset();
                }
                try c.suffix.startNewTurn();
            },
            .external => {},
        }

        if (req.isStopTokenId(cur_tok, tokens_emitted -| 1)) {
            return .{ .completed = .{
                .stop_reason = .eos,
                .cached_prompt_tokens = cached_prefix,
                .tokens_emitted = tokens_emitted,
                .think_budget_forced_close = think_tracker.forced_closed,
            } };
        }
        var did_inject_post_prefill = false;
        if (think_tracker.shouldForceClose()) {
            if (deferred_prefill_df_n > 0) {
                if (df_opt) |df| {
                    const tap_range = target.tappedHiddenRange(deferred_prefill_df_n) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, deferred_prefill_df_n, false);
                }
                deferred_prefill_df_n = 0;
            }
            try self.injectThinkClose(
                target,
                self.config.max_context_tokens,
                req,
                &think_tracker,
                &cur_tok,
                &tokens_emitted,
                if (has_images) null else &self.committed_tokens,
                df_opt,
                if (main_suf_seeded) suf_opt else null,
                has_penalties,
                &penalty_state,
                proc_opt,
            );
            if (drafter == .mtp) drafter.mtp.reset();
            if (self.mtp_session) |*m| m.reset();
            did_inject_post_prefill = true;
        }

        // 2. Non-speculative single-token decode path (also used when constrained JSON mask is active).
        if (drafter == .none) {
            var stop_reason: generation.StopReason = .max_tokens;
            while (tokens_emitted < req.max_new_tokens) {
                if (isCancelled(req)) {
                    stop_reason = .cancelled;
                    break;
                }
                if (target.pos() >= self.config.max_context_tokens) {
                    stop_reason = .max_tokens;
                    break;
                }
                maybeTestDelay(req);

                var next_tok: u32 = undefined;
                var lp: ?generation.TokenLogprob = null;
                const step_mask_unconstrained = maskIsUnconstrained(req.mask, model_vocab);
                if (can_fast_greedy_base and step_mask_unconstrained) {
                    next_tok = try target.decodeGreedy(cur_tok);
                    if (proc_opt) |p| p.onToken(next_tok);
                } else if (!greedy and step_mask_unconstrained and !req.return_logprobs) {
                    if (try self.tryDecodeSingleStochasticGpu(target, cur_tok, model_vocab, req.sampling, has_penalties, &penalty_state, &sampler.rng)) |gpu_tok| {
                        next_tok = gpu_tok;
                    } else {
                        const raw_logits = try target.decodeStep(cur_tok);
                        next_tok = try sampler.sampleFull(self.allocator, raw_logits[0..sample_vocab], &penalty_state, proc_opt);
                    }
                    if (proc_opt) |p| p.onToken(next_tok);
                } else {
                    const raw_logits = try target.decodeStep(cur_tok);
                    next_tok = try sampler.sampleFull(self.allocator, raw_logits[0..sample_vocab], &penalty_state, proc_opt);
                    if (proc_opt) |p| p.onToken(next_tok);
                    if (req.return_logprobs) {
                        lp = try generation.computeTokenLogprobs(raw_logits[0..model_vocab], next_tok, req.top_logprobs);
                    }
                }

                if (!has_images) {
                    try self.committed_tokens.append(self.allocator, cur_tok);
                }
                cur_tok = next_tok;
                try req.emitter.push(cur_tok, lp);
                tokens_emitted += 1;
                self.total_tokens_emitted += 1;
                if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
                think_tracker.observeEmitted(cur_tok);
                if (req.isStopTokenId(cur_tok, tokens_emitted -| 1)) {
                    stop_reason = .eos;
                    break;
                }
                if (think_tracker.shouldForceClose()) {
                    try self.injectThinkClose(
                        target,
                        self.config.max_context_tokens,
                        req,
                        &think_tracker,
                        &cur_tok,
                        &tokens_emitted,
                        if (has_images) null else &self.committed_tokens,
                        null,
                        null,
                        has_penalties,
                        &penalty_state,
                        proc_opt,
                    );
                }
            }
            if (!has_images and stop_reason != .cancelled and self.committed_valid and
                self.committed_tokens.items.len == target.pos() and
                self.committed_tokens.items.len > eff_prompt.len)
            {
                _ = try self.savePrefixSlotWithOptionalLogits(
                    target,
                    null,
                    self.committed_tokens.items,
                    null,
                    null,
                    null,
                    restored_slot orelse prefill_end_slot,
                    prefill_end_slot orelse (pre_think_saved_slot orelse tail_saved_slot),
                );
            }
            return .{ .completed = .{
                .stop_reason = stop_reason,
                .cached_prompt_tokens = cached_prefix,
                .tokens_emitted = tokens_emitted,
                .think_budget_forced_close = think_tracker.forced_closed,
            } };
        }

        // 3. Lossless speculative decode path (`mtp` / `suffix` / `dflash2` / `cascade` + hybrid MTP-1)
        //    streaming accepted bursts with ex-ante K*, adaptive runtime B (8 vs 16), async tap stash,
        //    and optional GPU Split-V Top-K verification.
        const target_max_k: usize = if (target.maxVerifyTokens() > 1) target.maxVerifyTokens() - 1 else 0;
        const max_mtp_k: usize = if (drafter == .mtp)
            @max(@as(usize, 1), @min(qwen38.drafter.MAX_MTP_CHAIN_K, @max(@as(usize, 1), target_max_k)))
        else
            @max(@as(usize, 1), @min(self.config.draft_k, @min(@as(usize, 7), @max(@as(usize, 1), target_max_k))));
        const ctrl_base_k: usize = switch (drafter) {
            .mtp => max_mtp_k,
            .dflash2 => |df| @min(df.draftLen(), @max(@as(usize, 1), target_max_k)),
            .cascade => |c| @min(c.dflash2.draftLen(), @max(@as(usize, 1), target_max_k)),
            else => @max(@as(usize, 1), target_max_k),
        };
        var spec_ctrl = switch (drafter) {
            .dflash2, .cascade => AdaptiveSpecController.initFixedBlock(ctrl_base_k),
            else => AdaptiveSpecController.init(ctrl_base_k),
        };
        var df_k_ctrl = Q38DFlash2VerifyKController{};
        var main_mtp_ctrl = Q38MtpController{};
        var pending_mtp_refresh: qwen38.drafter.MtpPendingRefresh = .{};
        var main_df_specials: [3]u32 = undefined;
        var main_df_special_n: usize = 0;
        if (req.eos_token_id) |eos| {
            main_df_specials[main_df_special_n] = eos;
            main_df_special_n += 1;
        }
        if (df_opt) |df| {
            main_df_specials[main_df_special_n] = df.weights.config.mask_token_id;
            main_df_special_n += 1;
        }
        var df_vocab_ctrl = qwen38.dflash2.AdaptiveDraftVocabController.init(model_vocab, main_df_specials[0..main_df_special_n]);
        df_vocab_ctrl.observePromptTail(eff_prompt);
        df_vocab_ctrl.observeToken(cur_tok);
        defer if (df_opt) |df| df.setDraftVocabWindow(.full);
        const hybrid_mtp_opt: ?*qwen38.MtpMetalSession = switch (drafter) {
            .dflash2, .cascade => if (self.mtp_session != null) &self.mtp_session.? else null,
            else => null,
        };
        var draft_toks: [generation.suffix_draft.MAX_SUFFIX_DRAFT]u32 = undefined;
        var verify_batch: [generation.suffix_draft.MAX_SUFFIX_DRAFT + 1]u32 = undefined;
        const max_dense_draft_k: usize = if (drafter == .mtp and !drafter.mtp.canUseCoarse2LmHead())
            max_mtp_k
        else if (hybrid_mtp_opt != null and !hybrid_mtp_opt.?.canUseCoarse2LmHead())
            @min(@as(usize, 3), @max(@as(usize, 1), target_max_k))
        else
            0;
        const alloc_dense_draft_logits = (!greedy and max_dense_draft_k > 0);
        const draft_logits_opt: ?[]f32 = if (alloc_dense_draft_logits)
            try self.allocator.alloc(f32, max_dense_draft_k * model_vocab)
        else
            null;
        defer if (draft_logits_opt) |b| self.allocator.free(b);
        if (alloc_dense_draft_logits) {
            try self.ensureStochScratch(model_vocab);
        }

        const target_shared = target.sharedDFlash2Ref();
        var seed_hidden_row: usize = 0;
        var seed_from_prefill = !did_inject_post_prefill;
        var use_saved_mtp_seed: bool = has_exact_cached_logits and !did_inject_post_prefill and
            (self.mtp_session != null and self.mtp_session.?.savedSeedHiddenSlice() != null);
        var have_mtp_seed_hidden = !has_exact_cached_logits or did_inject_post_prefill or use_saved_mtp_seed;
        var hybrid_mtp_synced = prefill_hybrid_mtp and !did_inject_post_prefill and
            (hybrid_mtp_opt != null and
                (hybrid_mtp_opt.?.pos == eff_prompt.len -| 1 or hybrid_mtp_opt.?.pos == eff_prompt.len));
        var last_step_used_mtp = false;
        var step_idx: usize = 0;

        // Defer post-verify DFlash-2 context ingestion so the next DFlash-2 draft fuses
        // `ingest(commit_n)` + `draftStepWithLimit()` into ONE GPU command buffer. Declared AFTER
        // `defer target.setHiddenTapLayers(&.{})` so LIFO flushes taps before clearing them!
        var pending_df_ingest_n: usize = deferred_prefill_df_n;
        defer if (df_opt) |df| {
            if (df.stashed_tap_count > 0) {
                df.flushStashedTargetContextGpu() catch {
                    self.committed_dflash2_synced = false;
                };
            }
            if (pending_df_ingest_n > 0) {
                if (target.tappedHiddenRange(pending_df_ingest_n)) |tap_range| {
                    df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false) catch {
                        self.committed_dflash2_synced = false;
                    };
                } else {
                    self.committed_dflash2_synced = false;
                }
                pending_df_ingest_n = 0;
            }
        };

        var stop_reason: generation.StopReason = .max_tokens;
        while (tokens_emitted < req.max_new_tokens) {
            if (isCancelled(req)) {
                stop_reason = .cancelled;
                break;
            }
            const cur_pos = target.pos();
            if (cur_pos >= self.config.max_context_tokens) {
                stop_reason = .max_tokens;
                break;
            }
            maybeTestDelay(req);

            // Mid-flight B=1 -> B=2..8 handover when a concurrent peer arrives!
            if (peer_inbox_len) |pi| {
                if (!has_images and req.mask == null and self.supportsContinuousBatching() and
                    pi.load(.acquire) > 0 and tokens_emitted < req.max_new_tokens and cur_pos + 1 < self.config.max_context_tokens)
                {
                    if (df_opt) |df| {
                        if (df.stashed_tap_count > 0) try df.flushStashedTargetContextGpu();
                        if (pending_df_ingest_n > 0) {
                            const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                            try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                            pending_df_ingest_n = 0;
                        }
                    }
                    var handed_mtp = false;
                    var handed_mtp_seed: ?metal.BufferSlice = null;
                    if (self.config.draft_mode == .mtp and have_mtp_seed_hidden) {
                        if (self.mtp_session) |*ms| {
                            if (pending_mtp_refresh.count > 0) {
                                try ms.ingestKvOnlyBatch(
                                    pending_mtp_refresh.tokens[0..pending_mtp_refresh.count],
                                    pending_mtp_refresh.hiddens,
                                    pending_mtp_refresh.base_rope_pos,
                                );
                                pending_mtp_refresh.count = 0;
                            }
                            const seed_h: metal.BufferSlice = if (use_saved_mtp_seed)
                                ms.savedSeedHiddenSlice().?
                            else blk: {
                                const hid_row: usize = if (seed_from_prefill)
                                    switch (target) {
                                        .vanilla => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                        .hybrid => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                    }
                                else
                                    seed_hidden_row;
                                break :blk target.lastHiddenSlice(hid_row, ms.use_normed_target_hidden);
                            };
                            handed_mtp_seed = seed_h;
                            handed_mtp = true;
                        }
                    }
                    const Hyb = qwen38.Qwen38HybridPhotonSession;
                    const DfS = qwen38.dflash2.DFlash2MetalSession;
                    if (comptime @hasDecl(Hyb, "encodeHandoverMainToBatchSlot") and @hasDecl(DfS, "encodeHandoverMainToBatchSlot")) {
                        var cmd = try self.device.beginCommandBuffer();
                        defer cmd.deinit();
                        var blit = try cmd.beginBlitEncoder();
                        errdefer blit.end();
                        try self.hybrid_session.?.encodeHandoverMainToBatchSlot(0, &blit);
                        if (df_opt) |df| try df.encodeHandoverMainToBatchSlot(0, &blit);
                        if (handed_mtp) {
                            try self.mtp_session.?.encodeHandoverMainToBatchSlot(0, handed_mtp_seed.?, &blit);
                        }
                        blit.end();
                        _ = try cmd.commitAndWait(null, "q38p_handover_to_batch_fused");
                        self.hybrid_session.?.finishHandoverMainToBatchSlot(0);
                        if (df_opt) |df| df.finishHandoverMainToBatchSlot(0);
                        if (handed_mtp) self.mtp_session.?.finishHandoverMainToBatchSlot(0);
                    } else {
                        if (df_opt) |df| try df.handoverMainToBatchSlot(0);
                        if (handed_mtp) {
                            try self.mtp_session.?.handoverMainToBatchSlot(0, handed_mtp_seed.?);
                        }
                        try self.hybrid_session.?.handoverMainToBatchSlot(0);
                    }
                    const handed_pen = penalty_state;
                    penalty_state = .{};
                    return .{ .handed_over = .{
                        .slot_idx = 0,
                        .req = req,
                        .sampler = sampler,
                        .spec_rng = spec_rng,
                        .penalty_state = handed_pen,
                        .df_vocab_ctrl = df_vocab_ctrl,
                        .df_k_ctrl = df_k_ctrl,
                        .has_mtp_state = handed_mtp,
                        .cached_tokens = cached_prefix,
                        .emitted = tokens_emitted,
                        .next_tok = cur_tok,
                        .think_forced_close = think_tracker.forced_closed,
                        .in_think = think_tracker.in_think,
                        .think_tokens_emitted = think_tracker.think_tokens,
                    } };
                }
            }

            const remaining = req.max_new_tokens - tokens_emitted;
            const avail_ctx = self.config.max_context_tokens - cur_pos;
            const rem_think_opt = think_tracker.remainingBeforeClose();
            const force_single_for_think = if (rem_think_opt) |rt| (rt <= 1) else false;
            const step_mask_unconstrained = maskIsUnconstrained(req.mask, model_vocab);
            const step_fast_greedy = can_fast_greedy_base and step_mask_unconstrained;

            if (remaining == 1 or avail_ctx == 1 or target_max_k == 0 or force_single_for_think or !step_mask_unconstrained) {
                const single_mtp_opt: ?*qwen38.MtpMetalSession = if (drafter == .mtp)
                    drafter.mtp
                else if (hybrid_mtp_synced)
                    hybrid_mtp_opt
                else
                    null;
                if (single_mtp_opt) |m| {
                    if (have_mtp_seed_hidden) {
                        const eff_pos = target.effectiveRopePos();
                        const rope_cur = if (eff_pos > 0) eff_pos - 1 else 0;
                        const rc = pending_mtp_refresh.count;
                        if (m.pos + rc + 1 <= m.max_seq) {
                            if (rc > 0 and !use_saved_mtp_seed and !seed_from_prefill) {
                                var batch_toks: [qwen38.drafter.MAX_MTP_REFRESH_TOKENS + 1]u32 = undefined;
                                @memcpy(batch_toks[0..rc], pending_mtp_refresh.tokens[0..rc]);
                                batch_toks[rc] = cur_tok;
                                try m.ingestKvOnlyBatchAsync(batch_toks[0 .. rc + 1], pending_mtp_refresh.hiddens, pending_mtp_refresh.base_rope_pos);
                            } else {
                                if (rc > 0) {
                                    try m.ingestKvOnlyBatchAsync(pending_mtp_refresh.tokens[0..rc], pending_mtp_refresh.hiddens, pending_mtp_refresh.base_rope_pos);
                                }
                                const seed_h: metal.BufferSlice = if (use_saved_mtp_seed)
                                    m.savedSeedHiddenSlice().?
                                else blk: {
                                    const hid_row: usize = if (seed_from_prefill)
                                        switch (target) {
                                            .vanilla => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                            .hybrid => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                        }
                                    else
                                        seed_hidden_row;
                                    break :blk target.lastHiddenSlice(hid_row, m.use_normed_target_hidden);
                                };
                                try m.stepKvOnlyAsync(cur_tok, seed_h, rope_cur);
                            }
                        } else if (drafter != .mtp) {
                            hybrid_mtp_synced = false;
                        }
                    }
                    pending_mtp_refresh.count = 0;
                } else {
                    pending_mtp_refresh.count = 0;
                }
                if (pending_df_ingest_n > 0) {
                    if (df_opt) |df| {
                        const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                        try df.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                    }
                    pending_df_ingest_n = 0;
                }
                var next_tok: u32 = undefined;
                var lp: ?generation.TokenLogprob = null;
                if (!step_mask_unconstrained) {
                    const raw_logits = try target.decodeStep(cur_tok);
                    next_tok = try sampler.sampleFull(self.allocator, raw_logits[0..sample_vocab], &penalty_state, proc_opt);
                    if (proc_opt) |p| p.onToken(next_tok);
                    if (req.return_logprobs) {
                        lp = try generation.computeTokenLogprobs(raw_logits[0..model_vocab], next_tok, req.top_logprobs);
                    }
                } else if (step_fast_greedy) {
                    next_tok = try target.decodeGreedy(cur_tok);
                    if (proc_opt) |p| p.onToken(next_tok);
                } else if (!greedy and !req.return_logprobs) {
                    if (try self.tryDecodeSingleStochasticGpu(target, cur_tok, model_vocab, req.sampling, has_penalties, &penalty_state, &spec_rng)) |gpu_tok| {
                        next_tok = gpu_tok;
                    } else {
                        const raw_logits = try target.decodeStep(cur_tok);
                        const eff_logits = if (has_penalties) blk: {
                            @memcpy(pen_row, raw_logits[0..model_vocab]);
                            penalty_state.applyInPlace(req.sampling, pen_row);
                            break :blk pen_row;
                        } else raw_logits[0..model_vocab];
                        next_tok = try sampleSingleStochastic(self.allocator, eff_logits, req.sampling, &sparse_single, &spec_rng);
                    }
                    if (proc_opt) |p| p.onToken(next_tok);
                } else {
                    const raw_logits = try target.decodeStep(cur_tok);
                    const eff_logits = if (has_penalties) blk: {
                        @memcpy(pen_row, raw_logits[0..model_vocab]);
                        penalty_state.applyInPlace(req.sampling, pen_row);
                        break :blk pen_row;
                    } else raw_logits[0..model_vocab];
                    if (greedy) {
                        next_tok = try generation.sampleGreedy(eff_logits);
                    } else {
                        next_tok = try sampleSingleStochastic(self.allocator, eff_logits, req.sampling, &sparse_single, &spec_rng);
                    }
                    if (proc_opt) |p| p.onToken(next_tok);
                    if (req.return_logprobs) {
                        lp = try generation.computeTokenLogprobs(raw_logits[0..model_vocab], next_tok, req.top_logprobs);
                    }
                }
                if (!has_images) {
                    try self.committed_tokens.append(self.allocator, cur_tok);
                }
                if (df_opt != null) {
                    pending_df_ingest_n = 1;
                }
                if (main_suf_seeded) {
                    if (suf_opt) |s| try s.appendToken(next_tok);
                }
                cur_tok = next_tok;
                try req.emitter.push(cur_tok, lp);
                tokens_emitted += 1;
                self.total_tokens_emitted += 1;
                df_vocab_ctrl.observeToken(cur_tok);
                if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
                think_tracker.observeEmitted(cur_tok);
                seed_hidden_row = 0;
                seed_from_prefill = false;
                use_saved_mtp_seed = false;
                have_mtp_seed_hidden = true;
                last_step_used_mtp = false;
                step_idx += 1;
                if (!main_suf_seeded and tokens_emitted < req.max_new_tokens) {
                    if (suf_opt) |s| {
                        try seedSuffixPrompt(s, eff_prompt, main_suf_cap);
                        try s.appendToken(cur_tok);
                        main_suf_seeded = true;
                    }
                }
                if (req.isStopTokenId(cur_tok, tokens_emitted -| 1)) {
                    stop_reason = .eos;
                    break;
                }
                if (think_tracker.shouldForceClose()) {
                    if (pending_df_ingest_n > 0) {
                        if (df_opt) |df| {
                            if (df.stashed_tap_count > 0) try df.flushStashedTargetContextGpu();
                            const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                            try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                        }
                        pending_df_ingest_n = 0;
                    }
                    try self.injectThinkClose(
                        target,
                        self.config.max_context_tokens,
                        req,
                        &think_tracker,
                        &cur_tok,
                        &tokens_emitted,
                        if (has_images) null else &self.committed_tokens,
                        df_opt,
                        if (main_suf_seeded) suf_opt else null,
                        has_penalties,
                        &penalty_state,
                        proc_opt,
                    );
                    if (drafter == .mtp) drafter.mtp.reset();
                    if (hybrid_mtp_opt) |hm| hm.reset();
                    hybrid_mtp_synced = false;
                    pending_mtp_refresh.count = 0;
                }
                continue;
            }

            var step_max_k: usize = @min(remaining, @min(target_max_k, avail_ctx - 1));
            if (rem_think_opt) |rt| {
                step_max_k = @min(step_max_k, rt - 1);
            }
            var k: usize = 0;
            var df_eff_dl: usize = 0;
            var mtp_saved_pos: usize = 0;
            var mtp_rope_base: usize = 0;
            var step_used_suffix = false;
            var step_used_header_cache = false;
            var step_used_dflash2 = false;
            var step_used_mtp = false;
            var step_used_mtp_zero_drift = false;
            var step_mtp_ptr: ?*qwen38.MtpMetalSession = null;
            var step_df_res: qwen38.dflash2.DFlash2DraftResult = .{};
            var step_mtp_res: qwen38.drafter.MtpChainDraftResult = .{};
            var step_has_df_sparse = false;
            var step_has_mtp_sparse = false;

            // Tier-0 Cached `<think>\n` Header Replay on exact greedy repeats (0.00 ms GPU draft!).
            if (step_idx == 0 and step_fast_greedy and exact_header_len > 0 and step_max_k > 0) {
                k = @min(exact_header_len, step_max_k);
                @memcpy(draft_toks[0..k], exact_header_tokens[0..k]);
                step_used_header_cache = true;
            }

            switch (drafter) {
                .none, .external => unreachable,
                .mtp => |m| {
                    const eff_pos = target.effectiveRopePos();
                    mtp_rope_base = if (eff_pos > 0) eff_pos - 1 else 0;
                    const seed_hid_opt: ?metal.BufferSlice = if (!have_mtp_seed_hidden)
                        null
                    else if (use_saved_mtp_seed)
                        m.savedSeedHiddenSlice()
                    else blk: {
                        const hid_row: usize = if (seed_from_prefill)
                            switch (target) {
                                .vanilla => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                .hybrid => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                            }
                        else
                            seed_hidden_row;
                        break :blk target.lastHiddenSlice(hid_row, m.use_normed_target_hidden);
                    };

                    if (!step_used_header_cache and main_suf_seeded) {
                        if (suf_opt) |s| {
                            const suf_cap = @min(step_max_k, s.config.max_draft);
                            const min_suf = main_mtp_ctrl.adaptiveMtpMinSuffix(s.config.min_draft);
                            const prop = if (suf_cap >= min_suf) s.propose(suf_cap) else generation.SuffixProposal{};
                            if (prop.shouldUse() and prop.len >= min_suf and spec_ctrl.allowSuffixProposal(prop.len)) {
                                k = prop.len;
                                @memcpy(draft_toks[0..k], prop.slice());
                                step_used_suffix = true;
                            }
                        }
                    }

                    var mtp_cur_tok_ingested = false;
                    if (!step_used_header_cache and !step_used_suffix and !main_mtp_ctrl.shouldSkipMtpDraft()) {
                        const mtp_cap = main_mtp_ctrl.recommendK(@min(max_mtp_k, step_max_k));
                        const rf_slots = pending_mtp_refresh.count;
                        if (mtp_cap > 0 and m.pos + rf_slots < m.max_seq) {
                            if (seed_hid_opt) |seed_hid| {
                                const req_k = @min(mtp_cap, m.max_seq - (m.pos + rf_slots));
                                if (req_k > 0) {
                                    const rf_opt: ?qwen38.drafter.MtpPendingRefresh = if (rf_slots > 0) pending_mtp_refresh else null;
                                    if (try m.draftCoarse2ChainZeroDriftGatedV2(
                                        cur_tok,
                                        seed_hid,
                                        mtp_rope_base,
                                        @min(req_k, qwen38.drafter.MAX_MTP_CHAIN_K),
                                        req.sampling,
                                        &spec_rng,
                                        if (greedy) 0.15 else 0.08,
                                        if (greedy) 0.06 else 0.03,
                                        df_vocab_ctrl.currentWindow(),
                                        rf_opt,
                                        mtpGateV2ForContext(main_mtp_ctrl.ema_mtp_step_acc, cur_pos),
                                    )) |c2_res| {
                                        pending_mtp_refresh.count = 0;
                                        mtp_cur_tok_ingested = true;
                                        step_mtp_res = c2_res;
                                        mtp_saved_pos = c2_res.saved_pos;
                                        const k_take = if (greedy)
                                            c2_res.len
                                        else
                                            main_mtp_ctrl.resolveStochasticVerifyKForContext(&c2_res, c2_res.len, cur_pos);
                                        if (k_take > 0) {
                                            k = k_take;
                                            @memcpy(draft_toks[0..k], c2_res.tokens[0..k]);
                                            step_used_mtp = true;
                                            step_used_mtp_zero_drift = true;
                                            step_mtp_ptr = m;
                                            step_has_mtp_sparse = (!greedy);
                                        }
                                    } else {
                                        if (rf_slots > 0) {
                                            try m.ingestKvOnlyBatch(
                                                pending_mtp_refresh.tokens[0..rf_slots],
                                                pending_mtp_refresh.hiddens,
                                                pending_mtp_refresh.base_rope_pos,
                                            );
                                            pending_mtp_refresh.count = 0;
                                        }
                                        k = req_k;
                                        mtp_saved_pos = try m.draftKWithScratch(
                                            self.allocator,
                                            cur_tok,
                                            seed_hid,
                                            mtp_rope_base,
                                            k,
                                            req.sampling,
                                            &spec_rng,
                                            draft_toks[0..k],
                                            draft_logits_opt,
                                            self.stoch_p_draft,
                                        );
                                        step_used_mtp = true;
                                        step_mtp_ptr = m;
                                    }
                                }
                            }
                        }
                    }

                    // Keep MTP KV 100% synced on Tier-0 header, Tier-1 SAM, or skipped MTP steps (zero CPU stall!).
                    // Never re-ingest `cur_tok` when `draftCoarse2ChainZeroDriftGatedV2` already advanced `m.pos`!
                    if (!step_used_mtp and !mtp_cur_tok_ingested and m.canUseCoarse2LmHead()) {
                        if (seed_hid_opt) |seed_hid| {
                            const rc = pending_mtp_refresh.count;
                            if (m.pos + rc + 1 <= m.max_seq) {
                                if (rc > 0 and !use_saved_mtp_seed and !seed_from_prefill) {
                                    var batch_toks: [qwen38.drafter.MAX_MTP_REFRESH_TOKENS + 1]u32 = undefined;
                                    @memcpy(batch_toks[0..rc], pending_mtp_refresh.tokens[0..rc]);
                                    batch_toks[rc] = cur_tok;
                                    try m.ingestKvOnlyBatchAsync(batch_toks[0 .. rc + 1], pending_mtp_refresh.hiddens, pending_mtp_refresh.base_rope_pos);
                                } else {
                                    if (rc > 0) {
                                        try m.ingestKvOnlyBatchAsync(pending_mtp_refresh.tokens[0..rc], pending_mtp_refresh.hiddens, pending_mtp_refresh.base_rope_pos);
                                    }
                                    try m.stepKvOnlyAsync(cur_tok, seed_hid, mtp_rope_base);
                                }
                                step_used_mtp_zero_drift = true;
                                step_mtp_ptr = m;
                            }
                            pending_mtp_refresh.count = 0;
                        }
                    }
                },
                .suffix => |s| {
                    if (!step_used_header_cache) {
                        const suf_cap = @min(step_max_k, s.config.max_draft);
                        const prop = if (suf_cap >= s.config.min_draft)
                            s.propose(suf_cap)
                        else
                            generation.SuffixProposal{};
                        if (prop.shouldUse() and spec_ctrl.allowSuffixProposal(prop.len)) {
                            k = prop.len;
                            @memcpy(draft_toks[0..k], prop.slice());
                            step_used_suffix = true;
                        }
                    }
                },
                .dflash2 => |df| {
                    if (!step_used_header_cache) {
                        const can_hybrid_mtp = hybrid_mtp_opt != null and have_mtp_seed_hidden and
                            hybrid_mtp_opt.?.pos + pending_mtp_refresh.count < hybrid_mtp_opt.?.max_seq;
                        if (df_k_ctrl.shouldUseMtpWithPrefill(can_hybrid_mtp, cur_pos, hybrid_mtp_synced)) {
                            const hm = hybrid_mtp_opt.?;
                            if (!last_step_used_mtp and !hybrid_mtp_synced) {
                                hm.reset();
                                pending_mtp_refresh.count = 0;
                            }
                            hm.draft_vocab_window = df_vocab_ctrl.currentWindow().prefix_len;
                            const rf_slots = pending_mtp_refresh.count;
                            const mtp_k = @min(df_k_ctrl.recommendMtpK(step_max_k), hm.max_seq - (hm.pos + rf_slots));
                            if (mtp_k > 0) {
                                const seed_hid: metal.BufferSlice = if (use_saved_mtp_seed)
                                    hm.savedSeedHiddenSlice().?
                                else blk: {
                                    const hid_row: usize = if (seed_from_prefill)
                                        switch (target) {
                                            .vanilla => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                            .hybrid => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                        }
                                    else
                                        seed_hidden_row;
                                    break :blk target.lastHiddenSlice(hid_row, hm.use_normed_target_hidden);
                                };
                                const eff_pos = target.effectiveRopePos();
                                mtp_rope_base = if (eff_pos > 0) eff_pos - 1 else 0;
                                const rf_opt: ?qwen38.drafter.MtpPendingRefresh = if ((hybrid_mtp_synced or last_step_used_mtp) and rf_slots > 0) pending_mtp_refresh else null;
                                if (try hm.draftCoarse2ChainZeroDriftGatedV2(
                                    cur_tok,
                                    seed_hid,
                                    mtp_rope_base,
                                    @min(mtp_k, qwen38.drafter.MAX_MTP_CHAIN_K),
                                    req.sampling,
                                    &spec_rng,
                                    if (greedy) 0.15 else 0.08,
                                    if (greedy) 0.06 else 0.03,
                                    df_vocab_ctrl.currentWindow(),
                                    rf_opt,
                                    mtpGateV2ForContext(df_k_ctrl.ema_mtp_step_acc, cur_pos),
                                )) |c2_res| {
                                    pending_mtp_refresh.count = 0;
                                    step_mtp_res = c2_res;
                                    k = c2_res.len;
                                    mtp_saved_pos = c2_res.saved_pos;
                                    @memcpy(draft_toks[0..k], c2_res.tokens[0..k]);
                                    step_used_mtp = true;
                                    step_used_mtp_zero_drift = true;
                                    step_mtp_ptr = hm;
                                    step_has_mtp_sparse = (!greedy);
                                } else {
                                    pending_mtp_refresh.count = 0;
                                    mtp_saved_pos = try hm.draftKWithScratch(
                                        self.allocator,
                                        cur_tok,
                                        seed_hid,
                                        mtp_rope_base,
                                        mtp_k,
                                        req.sampling,
                                        &spec_rng,
                                        draft_toks[0..mtp_k],
                                        draft_logits_opt,
                                        self.stoch_p_draft,
                                    );
                                    k = mtp_k;
                                    step_used_mtp = true;
                                    step_mtp_ptr = hm;
                                }
                            }
                        } else if (can_hybrid_mtp or !df_k_ctrl.shouldSkipDraft()) {
                            const df_cap = @min(step_max_k, df.draftLen());
                            const eff_dl = df_k_ctrl.draftLimit(df_cap);
                            df_eff_dl = eff_dl;
                            df.setDraftVocabWindow(df_vocab_ctrl.currentWindow());
                            if (pending_df_ingest_n > 0 or df.stashed_tap_count > 0) {
                                const tap_range = if (pending_df_ingest_n > 0)
                                    (target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig)
                                else
                                    metal.BufferSlice.whole(&df.ctx_taps_buf);
                                const df_ctx_before = df.ctx_len;
                                errdefer if (df.ctx_len != df_ctx_before) {
                                    pending_df_ingest_n = 0;
                                };
                                step_df_res = try df.ingestAndDraftStepWithLimit(
                                    tap_range,
                                    pending_df_ingest_n,
                                    cur_tok,
                                    target_shared,
                                    if (greedy) null else req.sampling,
                                    if (greedy) null else &spec_rng,
                                    eff_dl,
                                );
                                pending_df_ingest_n = 0;
                            } else {
                                step_df_res = try df.draftStepWithLimit(
                                    cur_tok,
                                    target_shared,
                                    if (greedy) null else req.sampling,
                                    if (greedy) null else &spec_rng,
                                    eff_dl,
                                );
                            }
                            const avail_df = @min(step_df_res.len, eff_dl);
                            k = if (greedy)
                                df_k_ctrl.resolveVerifyKForContext(step_df_res.slot_probs[0..avail_df], avail_df, cur_pos, eff_dl)
                            else
                                df_k_ctrl.resolveStochasticVerifyKForContext(&step_df_res, avail_df, cur_pos, eff_dl);
                            if (k > 0) {
                                @memcpy(draft_toks[0..k], step_df_res.slice()[0..k]);
                                step_used_dflash2 = true;
                                step_has_df_sparse = (!greedy and step_df_res.top_k > 0);
                            } else {
                                df_k_ctrl.recordEarlyExit(df_cap);
                            }
                        }
                    }
                },
                .cascade => |c| {
                    if (!step_used_header_cache and main_suf_seeded) {
                        const suf_cap = @min(step_max_k, c.suffix.config.max_draft);
                        const cascade_min_suf = df_k_ctrl.adaptiveCascadeMinSuffixForContext(c.min_suffix_draft, cur_pos, c.dflash2.ring_cap);
                        const min_suf = @max(cascade_min_suf, c.suffix.config.min_draft);
                        const prop = if (suf_cap >= min_suf)
                            c.suffix.propose(suf_cap)
                        else
                            generation.SuffixProposal{};
                        if (prop.shouldUse() and prop.len >= cascade_min_suf and spec_ctrl.allowSuffixProposal(prop.len)) {
                            k = prop.len;
                            @memcpy(draft_toks[0..k], prop.slice());
                            step_used_suffix = true;
                        }
                    }
                    if (!step_used_header_cache and !step_used_suffix) {
                        const can_hybrid_mtp = hybrid_mtp_opt != null and have_mtp_seed_hidden and
                            hybrid_mtp_opt.?.pos + pending_mtp_refresh.count < hybrid_mtp_opt.?.max_seq;
                        if (df_k_ctrl.shouldUseMtpWithPrefill(can_hybrid_mtp, cur_pos, hybrid_mtp_synced)) {
                            const hm = hybrid_mtp_opt.?;
                            if (!last_step_used_mtp and !hybrid_mtp_synced) {
                                hm.reset();
                                pending_mtp_refresh.count = 0;
                            }
                            hm.draft_vocab_window = df_vocab_ctrl.currentWindow().prefix_len;
                            const rf_slots = pending_mtp_refresh.count;
                            const mtp_k = @min(df_k_ctrl.recommendMtpK(step_max_k), hm.max_seq - (hm.pos + rf_slots));
                            if (mtp_k > 0) {
                                const seed_hid: metal.BufferSlice = if (use_saved_mtp_seed)
                                    hm.savedSeedHiddenSlice().?
                                else blk: {
                                    const hid_row: usize = if (seed_from_prefill)
                                        switch (target) {
                                            .vanilla => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                            .hybrid => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                        }
                                    else
                                        seed_hidden_row;
                                    break :blk target.lastHiddenSlice(hid_row, hm.use_normed_target_hidden);
                                };
                                const eff_pos = target.effectiveRopePos();
                                mtp_rope_base = if (eff_pos > 0) eff_pos - 1 else 0;
                                const rf_opt: ?qwen38.drafter.MtpPendingRefresh = if ((hybrid_mtp_synced or last_step_used_mtp) and rf_slots > 0) pending_mtp_refresh else null;
                                if (try hm.draftCoarse2ChainZeroDriftGatedV2(
                                    cur_tok,
                                    seed_hid,
                                    mtp_rope_base,
                                    @min(mtp_k, qwen38.drafter.MAX_MTP_CHAIN_K),
                                    req.sampling,
                                    &spec_rng,
                                    if (greedy) 0.15 else 0.08,
                                    if (greedy) 0.06 else 0.03,
                                    df_vocab_ctrl.currentWindow(),
                                    rf_opt,
                                    mtpGateV2ForContext(df_k_ctrl.ema_mtp_step_acc, cur_pos),
                                )) |c2_res| {
                                    pending_mtp_refresh.count = 0;
                                    step_mtp_res = c2_res;
                                    k = c2_res.len;
                                    mtp_saved_pos = c2_res.saved_pos;
                                    @memcpy(draft_toks[0..k], c2_res.tokens[0..k]);
                                    step_used_mtp = true;
                                    step_used_mtp_zero_drift = true;
                                    step_mtp_ptr = hm;
                                    step_has_mtp_sparse = (!greedy);
                                } else {
                                    pending_mtp_refresh.count = 0;
                                    mtp_saved_pos = try hm.draftKWithScratch(
                                        self.allocator,
                                        cur_tok,
                                        seed_hid,
                                        mtp_rope_base,
                                        mtp_k,
                                        req.sampling,
                                        &spec_rng,
                                        draft_toks[0..mtp_k],
                                        draft_logits_opt,
                                        self.stoch_p_draft,
                                    );
                                    k = mtp_k;
                                    step_used_mtp = true;
                                    step_mtp_ptr = hm;
                                }
                            }
                        } else if (can_hybrid_mtp or !df_k_ctrl.shouldSkipDraft()) {
                            const df_cap = @min(step_max_k, c.dflash2.draftLen());
                            const eff_dl = df_k_ctrl.draftLimit(df_cap);
                            df_eff_dl = eff_dl;
                            c.dflash2.setDraftVocabWindow(df_vocab_ctrl.currentWindow());
                            if (pending_df_ingest_n > 0 or c.dflash2.stashed_tap_count > 0) {
                                const tap_range = if (pending_df_ingest_n > 0)
                                    (target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig)
                                else
                                    metal.BufferSlice.whole(&c.dflash2.ctx_taps_buf);
                                const df_ctx_before = c.dflash2.ctx_len;
                                errdefer if (c.dflash2.ctx_len != df_ctx_before) {
                                    pending_df_ingest_n = 0;
                                };
                                step_df_res = try c.dflash2.ingestAndDraftStepWithLimit(
                                    tap_range,
                                    pending_df_ingest_n,
                                    cur_tok,
                                    target_shared,
                                    if (greedy) null else req.sampling,
                                    if (greedy) null else &spec_rng,
                                    eff_dl,
                                );
                                pending_df_ingest_n = 0;
                            } else {
                                step_df_res = try c.dflash2.draftStepWithLimit(
                                    cur_tok,
                                    target_shared,
                                    if (greedy) null else req.sampling,
                                    if (greedy) null else &spec_rng,
                                    eff_dl,
                                );
                            }
                            const avail_df = @min(step_df_res.len, eff_dl);
                            k = if (greedy)
                                df_k_ctrl.resolveVerifyKForContext(step_df_res.slot_probs[0..avail_df], avail_df, cur_pos, eff_dl)
                            else
                                df_k_ctrl.resolveStochasticVerifyKForContext(&step_df_res, avail_df, cur_pos, eff_dl);
                            if (k > 0) {
                                @memcpy(draft_toks[0..k], step_df_res.slice()[0..k]);
                                step_used_dflash2 = true;
                                step_has_df_sparse = (!greedy and step_df_res.top_k > 0);
                            } else {
                                df_k_ctrl.recordEarlyExit(df_cap);
                            }
                        }
                    }
                },
            }

            // Keep hybrid MTP KV 100% continuously synced across SAM / DFlash-2 / header / M=1 steps
            // via non-blocking async KV-only batch (`0.06 ms` GPU, `0.00 ms` CPU sync!) so `cascade`
            // switches instantaneously to full-context Zero-Drift MTP-N on novel or >2K passages!
            if (hybrid_mtp_synced and !step_used_mtp and have_mtp_seed_hidden) {
                if (hybrid_mtp_opt) |hm| {
                    const eff_pos = target.effectiveRopePos();
                    mtp_rope_base = if (eff_pos > 0) eff_pos - 1 else 0;
                    const rc = pending_mtp_refresh.count;
                    if (hm.pos + rc + 1 <= hm.max_seq) {
                        if (rc > 0 and !use_saved_mtp_seed and !seed_from_prefill) {
                            var batch_toks: [qwen38.drafter.MAX_MTP_REFRESH_TOKENS + 1]u32 = undefined;
                            @memcpy(batch_toks[0..rc], pending_mtp_refresh.tokens[0..rc]);
                            batch_toks[rc] = cur_tok;
                            try hm.ingestKvOnlyBatchAsync(batch_toks[0 .. rc + 1], pending_mtp_refresh.hiddens, pending_mtp_refresh.base_rope_pos);
                        } else {
                            if (rc > 0) {
                                try hm.ingestKvOnlyBatchAsync(pending_mtp_refresh.tokens[0..rc], pending_mtp_refresh.hiddens, pending_mtp_refresh.base_rope_pos);
                            }
                            const seed_hid: metal.BufferSlice = if (use_saved_mtp_seed)
                                hm.savedSeedHiddenSlice().?
                            else blk: {
                                const hid_row: usize = if (seed_from_prefill)
                                    switch (target) {
                                        .vanilla => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                        .hybrid => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                    }
                                else
                                    seed_hidden_row;
                                break :blk target.lastHiddenSlice(hid_row, hm.use_normed_target_hidden);
                            };
                            try hm.stepKvOnlyAsync(cur_tok, seed_hid, mtp_rope_base);
                        }
                        pending_mtp_refresh.count = 0;
                        step_used_mtp_zero_drift = true;
                        step_mtp_ptr = hm;
                    } else {
                        hybrid_mtp_synced = false;
                        pending_mtp_refresh.count = 0;
                    }
                }
            }

            // Async tap stash on Suffix hit, MTP-1 fallback, or skipped/early-exit M=1 step (zero CPU sync!).
            if (pending_df_ingest_n > 0) {
                if (df_opt) |df| {
                    const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                    try df.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                }
                pending_df_ingest_n = 0;
            }

            // Drafter deferred: step target 1 token directly and defer 1-token tap stash to next step.
            if (k == 0) {
                pending_mtp_refresh.count = 0;
                var next_tok: u32 = undefined;
                var lp: ?generation.TokenLogprob = null;
                if (step_fast_greedy) {
                    next_tok = try target.decodeGreedy(cur_tok);
                    if (proc_opt) |p| p.onToken(next_tok);
                } else if (!greedy and !req.return_logprobs) {
                    if (try self.tryDecodeSingleStochasticGpu(target, cur_tok, model_vocab, req.sampling, has_penalties, &penalty_state, &spec_rng)) |gpu_tok| {
                        next_tok = gpu_tok;
                    } else {
                        const raw_logits = try target.decodeStep(cur_tok);
                        const eff_logits = if (has_penalties) blk: {
                            @memcpy(pen_row, raw_logits[0..model_vocab]);
                            penalty_state.applyInPlace(req.sampling, pen_row);
                            break :blk pen_row;
                        } else raw_logits[0..model_vocab];
                        next_tok = try sampleSingleStochastic(self.allocator, eff_logits, req.sampling, &sparse_single, &spec_rng);
                    }
                    if (proc_opt) |p| p.onToken(next_tok);
                } else {
                    const raw_logits = try target.decodeStep(cur_tok);
                    const eff_logits = if (has_penalties) blk: {
                        @memcpy(pen_row, raw_logits[0..model_vocab]);
                        penalty_state.applyInPlace(req.sampling, pen_row);
                        break :blk pen_row;
                    } else raw_logits[0..model_vocab];
                    if (greedy) {
                        next_tok = try generation.sampleGreedy(eff_logits);
                    } else {
                        next_tok = try sampleSingleStochastic(self.allocator, eff_logits, req.sampling, &sparse_single, &spec_rng);
                    }
                    if (proc_opt) |p| p.onToken(next_tok);
                    if (req.return_logprobs) {
                        lp = try generation.computeTokenLogprobs(raw_logits[0..model_vocab], next_tok, req.top_logprobs);
                    }
                }
                if (!has_images) {
                    try self.committed_tokens.append(self.allocator, cur_tok);
                }
                if (df_opt != null) {
                    pending_df_ingest_n = 1;
                }
                if (main_suf_seeded) {
                    if (suf_opt) |s| try s.appendToken(next_tok);
                }
                cur_tok = next_tok;
                try req.emitter.push(cur_tok, lp);
                tokens_emitted += 1;
                self.total_tokens_emitted += 1;
                df_vocab_ctrl.observeToken(cur_tok);
                if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
                think_tracker.observeEmitted(cur_tok);
                seed_hidden_row = 0;
                seed_from_prefill = false;
                use_saved_mtp_seed = false;
                have_mtp_seed_hidden = true;
                last_step_used_mtp = false;
                step_idx += 1;
                if (!main_suf_seeded and tokens_emitted < req.max_new_tokens) {
                    if (suf_opt) |s| {
                        try seedSuffixPrompt(s, eff_prompt, main_suf_cap);
                        try s.appendToken(cur_tok);
                        main_suf_seeded = true;
                    }
                }
                if (req.isStopTokenId(cur_tok, tokens_emitted -| 1)) {
                    stop_reason = .eos;
                    break;
                }
                if (think_tracker.shouldForceClose()) {
                    if (pending_df_ingest_n > 0) {
                        if (df_opt) |df| {
                            if (df.stashed_tap_count > 0) try df.flushStashedTargetContextGpu();
                            const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                            try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                        }
                        pending_df_ingest_n = 0;
                    }
                    try self.injectThinkClose(
                        target,
                        self.config.max_context_tokens,
                        req,
                        &think_tracker,
                        &cur_tok,
                        &tokens_emitted,
                        if (has_images) null else &self.committed_tokens,
                        df_opt,
                        if (main_suf_seeded) suf_opt else null,
                        has_penalties,
                        &penalty_state,
                        proc_opt,
                    );
                    if (drafter == .mtp) drafter.mtp.reset();
                    if (hybrid_mtp_opt) |hm| hm.reset();
                    hybrid_mtp_synced = false;
                }
                continue;
            }

            // Batched target verification of `[cur_tok, d_0, ..., d_{k-1}]`.
            verify_batch[0] = cur_tok;
            @memcpy(verify_batch[1 .. 1 + k], draft_toks[0..k]);
            const step_needs_dense_draft = (!greedy and step_used_mtp and !step_has_mtp_sparse);

            var step_sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
            const step_sparse_opt: ?[]const speculative.SparseDraftDist = if (step_has_df_sparse) sblk: {
                for (0..k) |j| {
                    step_sparse_dists[j] = .{
                        .ids = step_df_res.topk_ids[j][0..step_df_res.top_k],
                        .probs = step_df_res.topk_probs[j][0..step_df_res.top_k],
                    };
                }
                break :sblk step_sparse_dists[0..k];
            } else if (step_has_mtp_sparse) mblk: {
                for (0..k) |j| {
                    const n_k = step_mtp_res.topk_lens[j];
                    step_sparse_dists[j] = .{
                        .ids = step_mtp_res.topk_ids[j][0..n_k],
                        .probs = step_mtp_res.topk_probs[j][0..n_k],
                    };
                }
                break :mblk step_sparse_dists[0..k];
            } else null;

            try target.snapshotState();
            var target_logits: []const f32 = &.{};
            const outcome: speculative.VerifyOutcome = if (step_fast_greedy) blk: {
                const argmax_toks = try target.verifyDraftTokensGreedy(verify_batch[0 .. 1 + k]);
                var acc: usize = 0;
                while (acc < k) : (acc += 1) {
                    if (argmax_toks[acc] == 0xFFFFFFFF) return error.NonFiniteLogits;
                    if (argmax_toks[acc] != draft_toks[acc]) {
                        break :blk .{
                            .accepted_count = acc,
                            .next_token = argmax_toks[acc],
                            .all_accepted = false,
                        };
                    }
                }
                if (argmax_toks[k] == 0xFFFFFFFF) return error.NonFiniteLogits;
                break :blk .{
                    .accepted_count = k,
                    .next_token = argmax_toks[k],
                    .all_accepted = true,
                };
            } else if (comptime qwen38.Qwen38TargetSession.has_gpu_topk_verify) gblk: {
                const Hyb = qwen38.Qwen38HybridPhotonSession;
                const explicit_topk: usize = if (!greedy and !step_needs_dense_draft and !req.return_logprobs)
                    (req.sampling.top_k orelse 0)
                else
                    0;
                const want_sumexp: bool = !greedy and !step_needs_dense_draft and !req.return_logprobs and
                    req.sampling.top_k == null and (req.sampling.top_p < 1.0 or req.sampling.min_p > 0.0) and
                    std.math.isFinite(req.sampling.temperature) and req.sampling.temperature > 0.0 and
                    qwen38.Qwen38TargetSession.has_gpu_topk_stats_verify;
                const gpu_topk_k: usize = if (explicit_topk >= 2 and explicit_topk <= Hyb.TOPK_SPLITV_MAX_K)
                    explicit_topk
                else if (want_sumexp)
                    Hyb.TOPK_SPLITV_MAX_K
                else
                    0;
                const gpu_pen_active = has_penalties and hasActivePenaltyEntries(&penalty_state, req.sampling);
                const est_base_pen: usize = (if (req.sampling.repetition_penalty != 1.0) penalty_state.prompt_seen.count() else 0) +
                    penalty_state.generated_counts.count();
                var can_gpu_topk = (gpu_topk_k >= 2 and
                    (!gpu_pen_active or est_base_pen <= Hyb.MAX_GPU_PENALTY_BASE));

                var base_pen_list: std.ArrayList(Hyb.PenEntry) = .empty;
                defer base_pen_list.deinit(self.allocator);
                var draft_pen_buf: [Hyb.MAX_GPU_PENALTY_DRAFT]Hyb.DraftPenEntry = undefined;
                var draft_pen_len: usize = 0;
                var pen_spec_opt: ?Hyb.VerifyPenaltySpec = null;

                if (can_gpu_topk and has_penalties) {
                    const packed_ok = try packQ38VerifyPenalties(
                        Hyb,
                        self.allocator,
                        &penalty_state,
                        req.sampling,
                        draft_toks[0..k],
                        1 + k,
                        &base_pen_list,
                        &draft_pen_buf,
                        &draft_pen_len,
                    );
                    if (packed_ok) {
                        pen_spec_opt = .{
                            .base_entries = base_pen_list.items,
                            .draft_entries = draft_pen_buf[0..draft_pen_len],
                            .rep_penalty = req.sampling.repetition_penalty,
                            .pres_penalty = req.sampling.presence_penalty,
                            .freq_penalty = req.sampling.frequency_penalty,
                        };
                    } else {
                        can_gpu_topk = false;
                    }
                }

                if (can_gpu_topk) {
                    const out_v = if (want_sumexp) seblk: {
                        const tks = try target.verifyDraftTokensTopKWithSumExp(verify_batch[0 .. 1 + k], gpu_topk_k, req.sampling.temperature, pen_spec_opt);
                        break :seblk try speculative.verifySparseStochasticFromTopKWithSumExp(
                            self.allocator,
                            draft_toks[0..k],
                            step_sparse_opt,
                            tks.ids,
                            tks.vals,
                            tks.flags,
                            tks.sum_exp,
                            tks.top_k,
                            tks.logits,
                            model_vocab,
                            req.sampling,
                            &spec_rng,
                        );
                    } else tkblk: {
                        const tk_res = try target.verifyDraftTokensTopK(verify_batch[0 .. 1 + k], gpu_topk_k, pen_spec_opt);
                        break :tkblk try speculative.verifySparseStochasticFromTopK(
                            self.allocator,
                            draft_toks[0..k],
                            step_sparse_opt,
                            tk_res.ids,
                            tk_res.vals,
                            tk_res.flags,
                            tk_res.top_k,
                            tk_res.logits,
                            model_vocab,
                            req.sampling,
                            &spec_rng,
                        );
                    };
                    if (has_penalties) {
                        for (0..out_v.accepted_count) |ai| {
                            try penalty_state.recordGeneratedToken(self.allocator, draft_toks[ai]);
                        }
                    }
                    break :gblk out_v;
                }

                target_logits = try target.verifyDraftTokens(verify_batch[0 .. 1 + k]);
                break :gblk try self.verifyOnCpuLogits(
                    draft_toks[0..k],
                    target_logits,
                    model_vocab,
                    req.sampling,
                    greedy,
                    has_penalties,
                    step_needs_dense_draft,
                    draft_logits_opt,
                    step_sparse_opt,
                    &penalty_state,
                    pen_row,
                    &spec_rng,
                );
            } else blk: {
                target_logits = try target.verifyDraftTokens(verify_batch[0 .. 1 + k]);
                break :blk try self.verifyOnCpuLogits(
                    draft_toks[0..k],
                    target_logits,
                    model_vocab,
                    req.sampling,
                    greedy,
                    has_penalties,
                    step_needs_dense_draft,
                    draft_logits_opt,
                    step_sparse_opt,
                    &penalty_state,
                    pen_row,
                    &spec_rng,
                );
            };

            self.total_spec_proposed += k;
            self.total_spec_accepted += outcome.accepted_count;
            spec_ctrl.recordStep(k, outcome.accepted_count, step_used_suffix);
            if (step_used_suffix) {
                if (suf_opt) |s| s.recordOutcome(k, outcome.accepted_count);
            } else if (step_used_dflash2) {
                const df_cap = @min(step_max_k, df_opt.?.draftLen());
                df_k_ctrl.recordVerifiedStep(df_eff_dl, k, outcome.accepted_count, df_cap);
            } else if (step_used_mtp and drafter != .mtp) {
                df_k_ctrl.recordMtpStep(k, outcome.accepted_count);
            } else if (step_used_mtp) {
                main_mtp_ctrl.recordStep(k, outcome.accepted_count, @min(max_mtp_k, step_max_k));
            }

            // Determine exact emitted drafts before rollback so we never commit post-EOS tokens.
            var burst_toks: [generation.suffix_draft.MAX_SUFFIX_DRAFT + 1]u32 = undefined;
            var burst_lps: [generation.suffix_draft.MAX_SUFFIX_DRAFT + 1]generation.TokenLogprob = undefined;
            var burst_len: usize = 0;
            var stop_in_drafts = false;
            var hit_mask_constrained = false;
            var stop_reason_step: ?generation.StopReason = null;
            var emitted_drafts: usize = 0;

            for (0..outcome.accepted_count) |i| {
                const tok = draft_toks[i];
                burst_toks[burst_len] = tok;
                if (req.return_logprobs) {
                    burst_lps[burst_len] = try generation.computeTokenLogprobs(
                        target_logits[i * model_vocab .. (i + 1) * model_vocab],
                        tok,
                        req.top_logprobs,
                    );
                }
                burst_len += 1;
                emitted_drafts += 1;
                df_vocab_ctrl.observeToken(tok);
                if (proc_opt) |p| p.onToken(tok);
                if (main_suf_seeded) {
                    if (suf_opt) |s| try s.appendToken(tok);
                }
                think_tracker.observeEmitted(tok);
                if (req.isStopTokenId(tok, tokens_emitted + burst_len - 1)) {
                    stop_in_drafts = true;
                    stop_reason_step = .eos;
                    break;
                }
                if (tokens_emitted + burst_len >= req.max_new_tokens) {
                    stop_in_drafts = true;
                    stop_reason_step = .max_tokens;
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

            // Roll back target & sync drafter state to exact committed `commit_n`.
            const commit_n = if (hit_mask_constrained) emitted_drafts else 1 + emitted_drafts;
            try target.restoreStateTo(commit_n);
            if (!has_images) {
                try self.committed_tokens.appendSlice(self.allocator, verify_batch[0..commit_n]);
            }

            const mtp_acc = if (commit_n > 0) commit_n - 1 else 0;
            if (step_mtp_ptr) |m| {
                if (step_used_mtp_zero_drift) {
                    pending_mtp_refresh.count = mtp_acc;
                    if (mtp_acc > 0) {
                        @memcpy(pending_mtp_refresh.tokens[0..mtp_acc], draft_toks[0..mtp_acc]);
                        pending_mtp_refresh.hiddens = target.lastHiddenSlice(0, m.use_normed_target_hidden);
                        pending_mtp_refresh.base_rope_pos = mtp_rope_base + 1;
                    }
                } else if (outcome.all_accepted and !stop_in_drafts) {
                    var will_stop = (tokens_emitted + commit_n) >= req.max_new_tokens or (m.pos >= m.max_seq);
                    if (!will_stop and req.isStopTokenId(outcome.next_token, tokens_emitted + commit_n - 1)) {
                        will_stop = true;
                    }
                    if (!will_stop) {
                        try m.stepKvOnlyFromGpuHidden(draft_toks[k - 1], target.lastHiddenSlice(k - 1, m.use_normed_target_hidden), mtp_rope_base + k);
                    }
                    pending_mtp_refresh.count = 0;
                } else {
                    pending_mtp_refresh.count = 0;
                    m.rollbackTo(mtp_saved_pos + commit_n);
                }
            } else {
                pending_mtp_refresh.count = 0;
            }
            if (df_opt != null) {
                pending_df_ingest_n = commit_n;
            }
            last_step_used_mtp = step_used_mtp;

            if (!stop_in_drafts) {
                const bonus_tok = outcome.next_token;
                burst_toks[burst_len] = bonus_tok;
                if (req.return_logprobs) {
                    burst_lps[burst_len] = try generation.computeTokenLogprobs(
                        target_logits[outcome.accepted_count * model_vocab .. (outcome.accepted_count + 1) * model_vocab],
                        bonus_tok,
                        req.top_logprobs,
                    );
                }
                burst_len += 1;
                cur_tok = bonus_tok;
                df_vocab_ctrl.observeToken(cur_tok);
                if (proc_opt) |p| p.onToken(cur_tok);
                if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
                if (main_suf_seeded) {
                    if (suf_opt) |s| try s.appendToken(cur_tok);
                }
                think_tracker.observeEmitted(cur_tok);
                seed_hidden_row = outcome.accepted_count;
                seed_from_prefill = false;
                use_saved_mtp_seed = false;
                have_mtp_seed_hidden = true;
                if (req.isStopTokenId(cur_tok, tokens_emitted + burst_len - 1)) {
                    stop_reason_step = .eos;
                }
            } else if (hit_mask_constrained and emitted_drafts > 0) {
                cur_tok = draft_toks[emitted_drafts - 1];
                seed_hidden_row = mtp_acc;
                seed_from_prefill = false;
                use_saved_mtp_seed = false;
                have_mtp_seed_hidden = true;
            }

            // Record Step-1 greedy header burst (`<think>\n` + opening tokens) onto `prefill_end_slot`
            // so warm exact repeats replay those tokens as a 0.00 ms Tier-0 header draft!
            if (step_idx == 0 and step_fast_greedy and req.mask == null and !has_exact_cached_logits and burst_len > 0) {
                if (prefill_end_slot) |pes| {
                    const pslot = &self.prefix_slots[pes];
                    if (pslot.valid) {
                        const h_len = @min(burst_len, MAX_PREFIX_HEADER_STEPS);
                        @memcpy(pslot.header_tokens[0..h_len], burst_toks[0..h_len]);
                        pslot.header_len = h_len;
                    }
                }
            }

            // Emit entire accepted burst + bonus token in ONE coalesced batch push!
            try req.emitter.pushBatch(
                burst_toks[0..burst_len],
                if (req.return_logprobs) burst_lps[0..burst_len] else null,
            );
            tokens_emitted += burst_len;
            self.total_tokens_emitted += burst_len;
            step_idx += 1;

            if (!main_suf_seeded and stop_reason_step == null and tokens_emitted < req.max_new_tokens) {
                if (suf_opt) |s| {
                    try seedSuffixPrompt(s, eff_prompt, main_suf_cap);
                    try s.appendTokens(verify_batch[0..commit_n]);
                    if (!stop_in_drafts) try s.appendToken(cur_tok);
                    main_suf_seeded = true;
                }
            }

            if (stop_reason_step) |sr| {
                stop_reason = sr;
                break;
            }
            if (tokens_emitted >= req.max_new_tokens) {
                stop_reason = .max_tokens;
                break;
            }
            if (isCancelled(req)) {
                stop_reason = .cancelled;
                break;
            }

            if (think_tracker.shouldForceClose()) {
                if (df_opt) |df| {
                    if (df.stashed_tap_count > 0) try df.flushStashedTargetContextGpu();
                    if (pending_df_ingest_n > 0) {
                        const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                        try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                        pending_df_ingest_n = 0;
                    }
                }
                try self.injectThinkClose(
                    target,
                    self.config.max_context_tokens,
                    req,
                    &think_tracker,
                    &cur_tok,
                    &tokens_emitted,
                    if (has_images) null else &self.committed_tokens,
                    df_opt,
                    if (main_suf_seeded) suf_opt else null,
                    has_penalties,
                    &penalty_state,
                    proc_opt,
                );
                if (drafter == .mtp) drafter.mtp.reset();
                if (hybrid_mtp_opt) |hm| hm.reset();
                hybrid_mtp_synced = false;
                pending_mtp_refresh.count = 0;
                seed_hidden_row = 0;
                seed_from_prefill = false;
                use_saved_mtp_seed = false;
                have_mtp_seed_hidden = true;
                last_step_used_mtp = false;
            }
        }

        // Explicitly flush stashed + pending DFlash-2 taps & pending MTP exact KV refresh before
        // saving the decode-end checkpoint so next-turn warm TTFT reuses turn-1 with zero drift!
        if (df_opt) |df| {
            if (df.stashed_tap_count > 0) {
                try df.flushStashedTargetContextGpu();
            }
            if (pending_df_ingest_n > 0) {
                const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                pending_df_ingest_n = 0;
            }
        }
        if (pending_mtp_refresh.count > 0) {
            if (self.mtp_session) |*ms| {
                if (ms.pos + pending_mtp_refresh.count <= ms.max_seq) {
                    ms.ingestKvOnlyBatch(
                        pending_mtp_refresh.tokens[0..pending_mtp_refresh.count],
                        pending_mtp_refresh.hiddens,
                        pending_mtp_refresh.base_rope_pos,
                    ) catch {};
                }
            }
            pending_mtp_refresh.count = 0;
        }
        if (!has_images and stop_reason != .cancelled and self.committed_valid and
            self.committed_tokens.items.len == target.pos() and
            self.committed_tokens.items.len > eff_prompt.len)
        {
            const prot_a = restored_slot orelse prefill_end_slot;
            var prot_b = if (tail_saved_slot != null and tail_saved_slot != prot_a)
                tail_saved_slot
            else if (prefill_end_slot != null and prefill_end_slot != prot_a)
                prefill_end_slot
            else
                pre_think_saved_slot;
            if (prot_b == null or prot_b == prot_a) {
                // Preserve the shallowest shared document/system prefix checkpoint (`tail_snap_len`)
                // across creative warm repeats so follow-up questions hit ~99.5% prefix cache.
                var best_shared: ?usize = null;
                var best_shared_len: usize = std.math.maxInt(usize);
                for (&self.prefix_slots, 0..) |*slot, idx| {
                    if (!slot.valid or (prot_a != null and idx == prot_a.?)) continue;
                    const slen = slot.tokens.items.len;
                    if (slen >= 256 and slen < eff_prompt.len and slen < best_shared_len and std.mem.eql(u32, eff_prompt[0..slen], slot.tokens.items)) {
                        best_shared = idx;
                        best_shared_len = slen;
                    }
                }
                if (best_shared) |bs| prot_b = bs;
            }
            const end_mtp_seed: ?metal.BufferSlice = if (self.mtp_session) |*ms|
                (if (have_mtp_seed_hidden and !use_saved_mtp_seed)
                    target.lastHiddenSlice(seed_hidden_row, ms.use_normed_target_hidden)
                else
                    ms.savedSeedHiddenSlice())
            else
                null;
            _ = try self.savePrefixSlotWithOptionalLogits(
                target,
                df_opt,
                self.committed_tokens.items,
                null,
                null,
                end_mtp_seed,
                prot_a,
                prot_b,
            );
        }

        return .{ .completed = .{
            .stop_reason = stop_reason,
            .cached_prompt_tokens = cached_prefix,
            .tokens_emitted = tokens_emitted,
            .think_budget_forced_close = think_tracker.forced_closed,
        } };
    }

    fn verifyOnCpuLogits(
        self: *Q38pServeEngine,
        draft_tokens: []const u32,
        target_logits: []const f32,
        model_vocab: usize,
        sampling: generation.SamplingConfig,
        greedy: bool,
        has_penalties: bool,
        step_needs_dense_draft: bool,
        draft_logits_opt: ?[]f32,
        sparse_opt: ?[]const speculative.SparseDraftDist,
        penalty_state: *generation.TokenPenaltyState,
        pen_row: []f32,
        spec_rng: *generation.SplitMix64,
    ) !speculative.VerifyOutcome {
        const k = draft_tokens.len;
        if (has_penalties) {
            if (greedy) {
                return verifyGreedyWithPenalties(
                    self.allocator,
                    draft_tokens,
                    target_logits,
                    model_vocab,
                    sampling,
                    penalty_state,
                    pen_row,
                );
            } else if (step_needs_dense_draft) {
                try self.ensureStochScratch(model_vocab);
                return verifyStochasticWithPenalties(
                    self.allocator,
                    draft_tokens,
                    draft_logits_opt.?[0 .. k * model_vocab],
                    target_logits,
                    model_vocab,
                    sampling,
                    penalty_state,
                    pen_row,
                    self.stoch_p_draft,
                    self.stoch_p_target,
                    self.stoch_residual,
                    spec_rng,
                );
            } else {
                return verifySparseStochasticWithPenalties(
                    self.allocator,
                    draft_tokens,
                    sparse_opt,
                    target_logits,
                    model_vocab,
                    sampling,
                    penalty_state,
                    pen_row,
                    spec_rng,
                );
            }
        } else if (greedy) {
            return speculative.verifyGreedy(draft_tokens, target_logits, model_vocab);
        } else if (step_needs_dense_draft) {
            try self.ensureStochScratch(model_vocab);
            return speculative.verifyStochasticWithScratch(
                self.allocator,
                draft_tokens,
                draft_logits_opt.?[0 .. k * model_vocab],
                target_logits,
                model_vocab,
                sampling,
                self.stoch_p_draft,
                self.stoch_p_target,
                self.stoch_residual,
                spec_rng,
            );
        } else {
            return speculative.verifySparseStochastic(
                self.allocator,
                draft_tokens,
                sparse_opt,
                target_logits,
                model_vocab,
                sampling,
                spec_rng,
            );
        }
    }
};

fn packQ38VerifyPenalties(
    comptime Hyb: type,
    allocator: std.mem.Allocator,
    penalty_state: *const generation.TokenPenaltyState,
    cfg: generation.SamplingConfig,
    draft_tokens: []const u32,
    m: usize,
    base_out: *std.ArrayList(Hyb.PenEntry),
    draft_out: *[Hyb.MAX_GPU_PENALTY_DRAFT]Hyb.DraftPenEntry,
    draft_len_out: *usize,
) !bool {
    const do_rep = cfg.repetition_penalty != 1.0;
    const do_pres = cfg.presence_penalty != 0.0;
    const do_freq = cfg.frequency_penalty != 0.0;
    draft_len_out.* = 0;
    if (!do_rep and !do_pres and !do_freq) return true;

    var uniq_draft: [generation.suffix_draft.MAX_SUFFIX_DRAFT]u32 = undefined;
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
            uniq_draft[n_ud] = dt;
            n_ud += 1;
        }
    }

    if (do_rep) {
        var pit = penalty_state.prompt_seen.keyIterator();
        while (pit.next()) |tok_ptr| {
            const tok = tok_ptr.*;
            if (penalty_state.generated_counts.contains(tok)) continue;
            var in_d = false;
            for (uniq_draft[0..n_ud]) |u| {
                if (u == tok) {
                    in_d = true;
                    break;
                }
            }
            if (in_d) continue;
            if (base_out.items.len >= Hyb.MAX_GPU_PENALTY_BASE) return false;
            try base_out.append(allocator, .{ .token_id = tok, .count_and_prompt = 0x8000_0000 });
        }
    }

    var git = penalty_state.generated_counts.iterator();
    while (git.next()) |entry| {
        const tok = entry.key_ptr.*;
        const cnt = entry.value_ptr.*;
        if (cnt == 0) continue;
        var in_d = false;
        for (uniq_draft[0..n_ud]) |u| {
            if (u == tok) {
                in_d = true;
                break;
            }
        }
        if (in_d) continue;
        if (base_out.items.len >= Hyb.MAX_GPU_PENALTY_BASE) return false;
        const in_p: u32 = if (do_rep and penalty_state.prompt_seen.contains(tok)) 0x8000_0000 else 0;
        try base_out.append(allocator, .{
            .token_id = tok,
            .count_and_prompt = in_p | @min(cnt, 0x7fff_ffff),
        });
    }

    for (uniq_draft[0..n_ud]) |dtok| {
        var cnt: u32 = penalty_state.generated_counts.get(dtok) orelse 0;
        const in_p: u32 = if (do_rep and penalty_state.prompt_seen.contains(dtok)) 0x8000_0000 else 0;
        for (0..m) |row| {
            if (row > 0 and draft_tokens[row - 1] == dtok) {
                cnt +|= 1;
            }
            if (cnt > 0 or in_p != 0) {
                if (draft_len_out.* >= draft_out.len) return false;
                draft_out[draft_len_out.*] = .{
                    .row = @intCast(row),
                    .token_id = dtok,
                    .count_and_prompt = in_p | @min(cnt, 0x7fff_ffff),
                };
                draft_len_out.* += 1;
            }
        }
    }
    return true;
}

/// Exact greedy speculative verification with per-position incremental `TokenPenaltyState`.
/// Only records accepted draft tokens into `penalty_state` (so rejected tokens leave zero residue)
/// and never mutates `target_logits`, producing 100% bit-identical output to single-token decode.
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
        @memcpy(pen_row, row);
        penalty_state.applyInPlace(sampling_cfg, pen_row);
        const target_tok = try generation.sampleGreedy(pen_row);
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
    @memcpy(pen_row, bonus_row);
    penalty_state.applyInPlace(sampling_cfg, pen_row);
    const bonus_tok = try generation.sampleGreedy(pen_row);
    return .{
        .accepted_count = k,
        .next_token = bonus_tok,
        .all_accepted = true,
    };
}

/// Lossless Leviathan stochastic speculative verification with exact per-position `TokenPenaltyState`
/// using caller-owned reusable `f64` scratch buffers (eliminating 3 x 1.98 MB per-step allocations).
fn verifyStochasticWithPenalties(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits: []const f32,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: generation.SamplingConfig,
    penalty_state: *generation.TokenPenaltyState,
    pen_row: []f32,
    p_draft: []f64,
    p_target: []f64,
    residual: []f64,
    rng: *generation.SplitMix64,
) speculative.SpeculativeError!speculative.VerifyOutcome {
    const k = draft_tokens.len;
    if (vocab_size == 0) return error.EmptyLogits;
    if (draft_logits.len != k * vocab_size or target_logits.len != (k + 1) * vocab_size or
        pen_row.len != vocab_size or p_draft.len != vocab_size or
        p_target.len != vocab_size or residual.len != vocab_size)
    {
        return error.LogitsShapeMismatch;
    }

    for (0..k) |i| {
        const x = draft_tokens[i];
        if (x >= vocab_size) return error.TokenOutOfRange;

        const d_row = draft_logits[i * vocab_size .. (i + 1) * vocab_size];
        const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
        @memcpy(pen_row, t_row);
        penalty_state.applyInPlace(sampling_cfg, pen_row);

        try speculative.computeFilteredProbs(allocator, d_row, sampling_cfg, p_draft);
        try speculative.computeFilteredProbs(allocator, pen_row, sampling_cfg, p_target);

        const pd = p_draft[x];
        const pt = p_target[x];
        const accept_p: f64 = if (pd <= 0.0)
            (if (pt > 0.0) 1.0 else 0.0)
        else
            @min(1.0, pt / pd);

        if (rng.nextUnitF64() < accept_p) {
            try penalty_state.recordGeneratedToken(allocator, x);
            continue;
        }

        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| {
            const diff = @max(0.0, p_target[v] - p_draft[v]);
            residual[v] = diff;
            res_sum += diff;
        }
        const u_res = rng.nextUnitF64();
        const next_tok: u32 = if (res_sum > 1e-15) blk: {
            for (residual) |*rv| rv.* /= res_sum;
            break :blk sampleFromProbsLocal(residual, u_res);
        } else sampleFromProbsLocal(p_target, u_res);

        return .{
            .accepted_count = i,
            .next_token = next_tok,
            .all_accepted = false,
        };
    }

    const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
    @memcpy(pen_row, bonus_row);
    penalty_state.applyInPlace(sampling_cfg, pen_row);
    try speculative.computeFilteredProbs(allocator, pen_row, sampling_cfg, p_target);
    const bonus_tok = sampleFromProbsLocal(p_target, rng.nextUnitF64());
    return .{
        .accepted_count = k,
        .next_token = bonus_tok,
        .all_accepted = true,
    };
}

fn sampleSingleStochastic(
    allocator: std.mem.Allocator,
    logits: []const f32,
    cfg: generation.SamplingConfig,
    sparse_scratch: *std.ArrayList(speculative.SparseProb),
    rng: *generation.SplitMix64,
) speculative.SpeculativeError!u32 {
    const needs_filter = cfg.top_k != null or cfg.top_p < 1.0 or cfg.min_p > 0.0;
    if (needs_filter) {
        try speculative.extractFilteredSupport(allocator, logits, cfg, sparse_scratch);
        return speculative.sampleFromSparse(sparse_scratch.items, rng.nextUnitF64());
    }
    const inv_temp: f64 = 1.0 / @as(f64, @floatCast(cfg.temperature));
    return speculative.sampleDenseSoftmax(logits, inv_temp, rng.nextUnitF64());
}

fn hasActivePenaltyEntries(
    penalty_state: *const generation.TokenPenaltyState,
    cfg: generation.SamplingConfig,
) bool {
    if (cfg.repetition_penalty != 1.0 and
        (penalty_state.prompt_seen.count() > 0 or penalty_state.generated_counts.count() > 0))
    {
        return true;
    }
    if ((cfg.presence_penalty != 0.0 or cfg.frequency_penalty != 0.0) and
        penalty_state.generated_counts.count() > 0)
    {
        return true;
    }
    return false;
}

/// Lossless sparse/deterministic Leviathan speculative verification with exact per-position `TokenPenaltyState`.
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

fn sampleFromProbsLocal(probs: []const f64, u: f64) u32 {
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

fn argmaxSliceF32(row: []const f32) u32 {
    var best_idx: usize = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (row, 0..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return @intCast(best_idx);
}

fn nextBalancedChunkLen(remaining: usize, cap: usize) usize {
    if (remaining <= cap) return remaining;
    const n_chunks = (remaining + cap - 1) / cap;
    return (remaining + n_chunks - 1) / n_chunks;
}

fn mergeVocabWindow(a: qwen38.dflash2.DFlash2DraftVocabWindow, b: qwen38.dflash2.DFlash2DraftVocabWindow) qwen38.dflash2.DFlash2DraftVocabWindow {
    if (a.prefix_len == 0 or b.prefix_len == 0) return .full;
    const prefix = @max(a.prefix_len, b.prefix_len);
    const tail = @min(a.tail_start, b.tail_start);
    return .{ .prefix_len = prefix, .tail_start = tail };
}

/// True continuous batched speculative engine for dense `Qwen3.8-27B` (`.q38p`):
/// - Packs multi-slot prefill (`stepPrefillBatch`) across all admitted prompts into ONE dense pass.
/// - Runs Tier-1 per-slot SuffixDecoding + Tier-2 **Batched DFlash-2** (`draftBatchStep`) +
///   **Batched Continuous Speculative Verification** (`verifyBatchSlots*` with zero-blit ping-pong
///   GDN state swap & deferred in-place replay rollback) reading all 28.88 GiB dense weights ONCE
///   across all `B in 1..MAX_BATCH_SLOTS` streams!
/// - Operates exclusively on `Qwen38HybridPhotonSession`'s lazy `batch_slots` and `DFlash2MetalSession`'s
///   lazy `batch_slots`, keeping the single-stream main session & 4-slot prefix cache untouched!
pub const Q38pContinuousBatch = struct {
    const Phase = enum {
        empty,
        prefilling,
        decoding,
    };

    const Slot = struct {
        phase: Phase = .empty,
        user_ctx: ?*anyopaque = null,
        req: Q38pRunRequest = undefined,
        sampler: generation.Sampler = undefined,
        spec_rng: generation.SplitMix64 = generation.SplitMix64.init(0x9E3779B97F4A7C15),
        penalty_state: generation.TokenPenaltyState = .{},
        committed_tokens: std.ArrayList(u32) = .empty,
        suffix: ?generation.AdaptiveSuffixDrafter = null,
        df_vocab_ctrl: qwen38.dflash2.AdaptiveDraftVocabController = undefined,
        df_k_ctrl: Q38DFlash2VerifyKController = .{},
        mtp_ctrl: Q38MtpController = .{},
        has_df_state: bool = false,
        has_mtp_state: bool = false,
        mtp_deferred_seed_row: ?usize = null,
        mtp_deferred_refresh: qwen38.drafter.MtpBatchPendingRefresh = .{},
        mtp_needs_boundary_bridge: bool = false,
        exact_hit_slot: ?usize = null,
        cached_tokens: usize = 0,
        prefill_off: usize = 0,
        emitted: usize = 0,
        next_tok: u32 = 0,
        think_forced_close: bool = false,
        in_think: bool = false,
        think_tokens_emitted: usize = 0,
    };

    engine: *Q38pServeEngine,
    slots: [MAX_BATCH_SLOTS]Slot = @splat(.{}),
    active_count: usize = 0,
    taps_configured: bool = false,
    mtp_capture_configured: bool = false,
    pending_ing_slots: [MAX_BATCH_SLOTS]usize = @splat(0),
    pending_ing_row_offs: [MAX_BATCH_SLOTS]usize = @splat(0),
    pending_ing_counts: [MAX_BATCH_SLOTS]usize = @splat(0),
    pending_ing_n: usize = 0,

    pub fn init(engine: *Q38pServeEngine) !Q38pContinuousBatch {
        if (!engine.supportsContinuousBatching()) return error.InvalidConfig;
        try engine.ensureWarmupReady();
        var batch = Q38pContinuousBatch{ .engine = engine };
        if (batch.activeDFlash2()) |df| {
            const raw_taps = df.weights.config.targetLayers();
            if (raw_taps.len == 0 or raw_taps.len > qwen38.MAX_TAP_LAYERS) return error.InvalidConfig;
            var tap_u16: [qwen38.MAX_TAP_LAYERS]u16 = undefined;
            for (raw_taps, 0..) |lid, ti| {
                tap_u16[ti] = std.math.cast(u16, lid) orelse return error.InvalidConfig;
            }
            const sess = &engine.hybrid_session.?;
            try sess.setHiddenTapLayers(tap_u16[0..raw_taps.len]);
            batch.taps_configured = true;
        }
        if (batch.activeMtp() != null) {
            const sess = &engine.hybrid_session.?;
            try sess.setCaptureMtpHiddens(true);
            batch.mtp_capture_configured = true;
        }
        return batch;
    }

    pub fn deinit(self: *Q38pContinuousBatch) void {
        self.pending_ing_n = 0;
        for (0..MAX_BATCH_SLOTS) |si| {
            if (self.slots[si].phase != .empty) {
                self.releaseSlot(si);
            }
        }
        if (self.taps_configured) {
            if (self.engine.hybrid_session) |*sess| {
                sess.setHiddenTapLayers(&.{}) catch {};
            }
            self.taps_configured = false;
        }
        if (self.mtp_capture_configured) {
            if (self.engine.hybrid_session) |*sess| {
                sess.setCaptureMtpHiddens(false) catch {};
            }
            self.mtp_capture_configured = false;
        }
    }

    pub fn hasFreeSlot(self: *const Q38pContinuousBatch) bool {
        return self.active_count < MAX_BATCH_SLOTS;
    }

    pub fn hasDecodingSlots(self: *const Q38pContinuousBatch) bool {
        for (self.slots) |sl| {
            if (sl.phase == .decoding) return true;
        }
        return false;
    }

    pub fn nextPrefillingSlot(self: *const Q38pContinuousBatch) ?usize {
        for (self.slots, 0..) |sl, si| {
            if (sl.phase == .prefilling) return si;
        }
        return null;
    }

    pub fn hasShortPrefillOnly(self: *const Q38pContinuousBatch) bool {
        var found = false;
        for (self.slots) |sl| {
            if (sl.phase != .prefilling) continue;
            found = true;
            if (sl.req.prompt.len -| sl.cached_tokens > BATCH_SHORT_PREFILL_FAST_CAP) return false;
        }
        return found;
    }

    fn activeDFlash2(self: *Q38pContinuousBatch) ?*qwen38.dflash2.DFlash2MetalSession {
        return switch (self.engine.config.draft_mode) {
            .dflash2, .cascade => if (self.engine.dflash2_session != null) &self.engine.dflash2_session.? else null,
            else => null,
        };
    }

    fn activeMtp(self: *Q38pContinuousBatch) ?*qwen38.MtpMetalSession {
        return if (self.engine.config.draft_mode == .mtp and self.engine.mtp_session != null)
            &self.engine.mtp_session.?
        else
            null;
    }

    fn useSuffix(self: *const Q38pContinuousBatch) bool {
        return self.engine.config.draft_mode == .suffix or
            self.engine.config.draft_mode == .cascade or
            self.engine.config.draft_mode == .mtp;
    }

    fn releaseSlot(self: *Q38pContinuousBatch, slot_idx: usize) void {
        const sl = &self.slots[slot_idx];
        if (sl.phase == .empty) return;
        sl.penalty_state.deinit(self.engine.allocator);
        sl.penalty_state = .{};
        sl.committed_tokens.deinit(self.engine.allocator);
        sl.committed_tokens = .empty;
        if (sl.suffix) |*suf| suf.deinit();
        sl.suffix = null;
        sl.mtp_deferred_seed_row = null;
        sl.mtp_deferred_refresh.count = 0;
        sl.mtp_needs_boundary_bridge = false;
        sl.has_mtp_state = false;
        sl.phase = .empty;
        sl.user_ctx = null;
        if (self.activeDFlash2()) |df| df.releaseBatchSlot(slot_idx);
        if (self.activeMtp()) |m| m.releaseBatchSlot(slot_idx);
        self.engine.hybrid_session.?.releaseBatchSlot(slot_idx);
        self.active_count -= 1;
    }

    pub fn failSlot(self: *Q38pContinuousBatch, slot_idx: usize) ?*anyopaque {
        if (slot_idx >= MAX_BATCH_SLOTS or self.slots[slot_idx].phase == .empty) return null;
        const ctx = self.slots[slot_idx].user_ctx;
        self.releaseSlot(slot_idx);
        return ctx;
    }

    pub fn failAllActive(self: *Q38pContinuousBatch, out_ctxs: *[MAX_BATCH_SLOTS]*anyopaque) usize {
        var n: usize = 0;
        for (0..MAX_BATCH_SLOTS) |si| {
            if (self.failSlot(si)) |ctx| {
                out_ctxs[n] = ctx;
                n += 1;
            }
        }
        return n;
    }

    fn isStopToken(req: Q38pRunRequest, tok: u32, emitted_before_this: usize) bool {
        return req.isStopTokenId(tok, emitted_before_this);
    }

    fn flushPendingBatchIngest(self: *Q38pContinuousBatch) !void {
        if (self.pending_ing_n == 0) return;
        const n = self.pending_ing_n;
        self.pending_ing_n = 0;
        const df = self.activeDFlash2() orelse return;
        const sess = &self.engine.hybrid_session.?;
        if (sess.tap_hidden_buf) |*tb| {
            try df.ingestBatchTargetContextGpu(
                self.pending_ing_slots[0..n],
                tb,
                self.pending_ing_row_offs[0..n],
                self.pending_ing_counts[0..n],
            );
        }
    }

    fn flushPendingMtpBatch(self: *Q38pContinuousBatch) !void {
        const ms = self.activeMtp() orelse return;
        const sess = &self.engine.hybrid_session.?;
        var f_slots: [MAX_BATCH_SLOTS]usize = undefined;
        var f_seeds: [MAX_BATCH_SLOTS]?usize = undefined;
        var f_refs: [MAX_BATCH_SLOTS]qwen38.drafter.MtpBatchPendingRefresh = undefined;
        var f_extra_toks: [MAX_BATCH_SLOTS]?u32 = @splat(null);
        var f_extra_ropes: [MAX_BATCH_SLOTS]usize = @splat(0);
        var n_f: usize = 0;
        for (0..MAX_BATCH_SLOTS) |si| {
            const sl = &self.slots[si];
            if (sl.phase == .empty or !sl.has_mtp_state) continue;
            if (sl.mtp_deferred_seed_row == null and sl.mtp_deferred_refresh.count == 0) continue;
            f_slots[n_f] = si;
            f_seeds[n_f] = sl.mtp_deferred_seed_row;
            f_refs[n_f] = sl.mtp_deferred_refresh;
            n_f += 1;
        }
        if (n_f == 0) return;
        try ms.flushBatchSlotDeferredRefreshAndSeeds(
            sess.batchVerifyNormedBuffer(),
            f_slots[0..n_f],
            f_seeds[0..n_f],
            f_refs[0..n_f],
            f_extra_toks[0..n_f],
            f_extra_ropes[0..n_f],
        );
        for (0..n_f) |i| {
            const sl = &self.slots[f_slots[i]];
            sl.mtp_deferred_seed_row = null;
            sl.mtp_deferred_refresh.count = 0;
        }
    }

    /// Adopts a single-stream request handed over mid-decode into `handover.slot_idx`.
    pub fn adoptHandover(
        self: *Q38pContinuousBatch,
        handover: *Q38pServeEngine.Q38pBatchHandoverState,
        user_ctx: *anyopaque,
    ) !usize {
        const si = handover.slot_idx;
        if (si >= MAX_BATCH_SLOTS or self.slots[si].phase != .empty) return error.InvalidConfig;

        var suf_opt: ?generation.AdaptiveSuffixDrafter = null;
        errdefer if (suf_opt) |*s| s.deinit();
        if (self.useSuffix()) {
            var suf = try generation.AdaptiveSuffixDrafter.init(self.engine.allocator, .{ .max_draft = 15 });
            errdefer suf.deinit();
            const suf_cap: usize = if (self.engine.config.draft_mode == .suffix) SUFFIX_PROMPT_SEED_CAP_ONLY else SUFFIX_PROMPT_SEED_CAP_SPEC;
            try seedSuffixPrompt(&suf, handover.req.prompt, suf_cap);
            try suf.appendToken(handover.next_tok);
            suf_opt = suf;
        }

        var committed: std.ArrayList(u32) = .empty;
        errdefer committed.deinit(self.engine.allocator);
        const sess = &self.engine.hybrid_session.?;
        if (self.engine.committed_valid and self.engine.committed_tokens.items.len == sess.batchSlotPos(si)) {
            try committed.appendSlice(self.engine.allocator, self.engine.committed_tokens.items);
        }

        self.slots[si] = .{
            .phase = .decoding,
            .user_ctx = user_ctx,
            .req = handover.req,
            .sampler = handover.sampler,
            .spec_rng = handover.spec_rng,
            .penalty_state = handover.penalty_state,
            .committed_tokens = committed,
            .suffix = suf_opt,
            .df_vocab_ctrl = handover.df_vocab_ctrl,
            .df_k_ctrl = handover.df_k_ctrl,
            .has_df_state = (self.activeDFlash2() != null),
            .has_mtp_state = handover.has_mtp_state and (self.activeMtp() != null),
            .mtp_deferred_seed_row = null,
            .mtp_deferred_refresh = .{},
            .mtp_needs_boundary_bridge = false,
            .exact_hit_slot = null,
            .cached_tokens = handover.cached_tokens,
            .prefill_off = handover.req.prompt.len,
            .emitted = handover.emitted,
            .next_tok = handover.next_tok,
            .think_forced_close = handover.think_forced_close,
            .in_think = handover.in_think,
            .think_tokens_emitted = handover.think_tokens_emitted,
        };
        handover.penalty_state = .{};
        self.active_count += 1;
        return si;
    }

    /// Validates and admits a text-only request into the first free batch slot (phase = `.prefilling`),
    /// restoring any matching self-contained prefix checkpoint (`GDN + Full-Attn KV + DFlash-2 + MTP`) via O(1) GPU blit!
    pub fn admitRequest(self: *Q38pContinuousBatch, req: Q38pRunRequest, user_ctx: *anyopaque) !usize {
        if (req.prompt.len == 0) return error.EmptyPrompt;
        if (req.preprocessed_images.len > 0) return error.InvalidConfig;
        const vocab_size = self.engine.loaded.weights.config.vocab_size;
        for (req.prompt) |tok| {
            if (tok >= vocab_size) return error.InvalidTokenId;
        }
        if (req.prompt.len >= self.engine.config.max_context_tokens) return error.ContextLengthExceeded;

        var free_si: ?usize = null;
        for (self.slots, 0..) |sl, si| {
            if (sl.phase == .empty) {
                free_si = si;
                break;
            }
        }
        const si = free_si orelse return error.InvalidConfig;

        const sampler = try generation.Sampler.init(req.sampling);
        var pen_state = generation.TokenPenaltyState{};
        errdefer pen_state.deinit(self.engine.allocator);
        if (req.sampling.hasPenalties()) {
            try pen_state.recordPromptTokens(self.engine.allocator, req.prompt);
        }

        var suf_opt: ?generation.AdaptiveSuffixDrafter = null;
        errdefer if (suf_opt) |*s| s.deinit();
        if (self.useSuffix()) {
            var suf = try generation.AdaptiveSuffixDrafter.init(self.engine.allocator, .{ .max_draft = 15 });
            errdefer suf.deinit();
            const suf_cap: usize = if (self.engine.config.draft_mode == .suffix) SUFFIX_PROMPT_SEED_CAP_ONLY else SUFFIX_PROMPT_SEED_CAP_SPEC;
            try seedSuffixPrompt(&suf, req.prompt, suf_cap);
            suf_opt = suf;
        }

        var specials: [3]u32 = undefined;
        var n_spec: usize = 0;
        if (req.eos_token_id) |eos| {
            specials[n_spec] = eos;
            n_spec += 1;
        }
        if (req.think_open_token_id) |oid| {
            specials[n_spec] = oid;
            n_spec += 1;
        }
        if (req.think_budget) |tb| {
            if (tb.think_close_token_id) |cid| {
                specials[n_spec] = cid;
                n_spec += 1;
            }
        }
        var df_vctrl = qwen38.dflash2.AdaptiveDraftVocabController.init(vocab_size, specials[0..n_spec]);
        df_vctrl.observePromptTail(req.prompt);

        const sess = &self.engine.hybrid_session.?;
        const df_opt = self.activeDFlash2();

        var best_ck: ?usize = null;
        var best_len: usize = 0;
        var best_exact = false;
        for (&self.engine.prefix_slots, 0..) |*psl, ci| {
            if (!psl.valid or psl.tokens.items.len == 0 or !sess.prefixCheckpointHasFullKv(ci)) continue;
            if (sess.prefixCheckpointPosAt(ci) != psl.tokens.items.len) continue;
            const lcp = commonPrefixLen(psl.tokens.items, req.prompt);
            const is_strict = (lcp == psl.tokens.items.len and lcp < req.prompt.len);
            const is_exact = (lcp == psl.tokens.items.len and lcp == req.prompt.len and psl.has_prefill_logits);
            if ((is_strict or is_exact) and lcp > best_len) {
                best_len = lcp;
                best_ck = ci;
                best_exact = is_exact;
            }
        }

        var committed: std.ArrayList(u32) = .empty;
        errdefer committed.deinit(self.engine.allocator);
        var cached_toks: usize = 0;
        var exact_slot: ?usize = null;
        var has_df_state = (df_opt != null);
        const mtp_opt = self.activeMtp();
        var has_mtp_state = false;
        var mtp_needs_bridge = false;

        if (best_ck) |ci| {
            const want_df_restore = if (df_opt) |df| (df.prefixCheckpointPosAt(ci) == best_len) else false;
            const want_mtp_restore = if (mtp_opt) |ms| blk: {
                if (ms.prefixCheckpointPosAt(ci)) |mp| {
                    break :blk (mp == best_len -| 1 or mp == best_len);
                }
                break :blk false;
            } else false;

            const Hyb = qwen38.Qwen38HybridPhotonSession;
            const DfS = qwen38.dflash2.DFlash2MetalSession;
            var restored_m = false;
            if (comptime @hasDecl(Hyb, "encodeRestorePrefixCheckpointToBatchSlot") and @hasDecl(DfS, "encodeRestorePrefixCheckpointToBatchSlot")) {
                var cmd = try self.engine.device.beginCommandBuffer();
                defer cmd.deinit();
                var blit = try cmd.beginBlitEncoder();
                errdefer blit.end();
                try sess.encodeRestorePrefixCheckpointToBatchSlot(si, ci, &blit);
                var df_enc_ok = false;
                if (want_df_restore) {
                    df_enc_ok = df_opt.?.encodeRestorePrefixCheckpointToBatchSlot(ci, si, &blit) catch false;
                }
                if (want_mtp_restore) {
                    restored_m = mtp_opt.?.encodeRestorePrefixCheckpointToBatchSlot(ci, si, &blit) catch false;
                }
                blit.end();
                _ = try cmd.commitAndWait(null, "q38p_admit_restore_fused");
                sess.finishRestorePrefixCheckpointToBatchSlot(si, ci);
                if (df_enc_ok) {
                    df_opt.?.finishRestorePrefixCheckpointToBatchSlot(ci, si);
                } else if (df_opt) |df| {
                    if (req.prompt.len - best_len >= df.ring_cap) {
                        try df.resetBatchSlot(si);
                        try df.advanceBatchSlotContextLen(si, best_len);
                    } else {
                        try df.resetBatchSlot(si);
                        has_df_state = false;
                    }
                }
                if (restored_m) {
                    mtp_opt.?.finishRestorePrefixCheckpointToBatchSlot(ci, si);
                }
            } else {
                try sess.restorePrefixCheckpointToBatchSlot(si, ci);
                if (df_opt) |df| {
                    if (want_df_restore) {
                        df.restorePrefixCheckpointToBatchSlot(ci, si) catch {
                            try df.resetBatchSlot(si);
                            has_df_state = false;
                        };
                    } else if (req.prompt.len - best_len >= df.ring_cap) {
                        try df.resetBatchSlot(si);
                        try df.advanceBatchSlotContextLen(si, best_len);
                    } else {
                        try df.resetBatchSlot(si);
                        has_df_state = false;
                    }
                }
                if (mtp_opt) |ms| {
                    restored_m = if (want_mtp_restore)
                        (ms.restorePrefixCheckpointToBatchSlot(ci, si) catch false)
                    else
                        false;
                }
            }
            errdefer sess.releaseBatchSlot(si);

            try committed.appendSlice(self.engine.allocator, req.prompt[0..best_len]);
            self.engine.prefix_slots[ci].last_used_seq = self.engine.nextPrefixSeq();
            cached_toks = best_len;
            if (best_exact) exact_slot = ci;
            self.engine.prefix_reuse_hits += 1;
            self.engine.total_cached_prompt_tokens += cached_toks;

            if (mtp_opt) |ms| {
                if (restored_m) {
                    const has_seed = ms.prefixCheckpointHasSeedAt(ci);
                    if (best_exact) {
                        has_mtp_state = has_seed;
                    } else if (ms.batchSlotPos(si) == best_len -| 1) {
                        if (has_seed) {
                            has_mtp_state = true;
                            mtp_needs_bridge = true;
                        } else {
                            try ms.resetBatchSlot(si);
                            has_mtp_state = false;
                        }
                    } else {
                        has_mtp_state = true;
                    }
                } else {
                    try ms.resetBatchSlot(si);
                    has_mtp_state = false;
                }
            }
        } else {
            try sess.resetBatchSlot(si);
            errdefer sess.releaseBatchSlot(si);
            self.engine.prefix_reuse_misses += 1;
            if (df_opt) |df| {
                try df.resetBatchSlot(si);
            }
            if (mtp_opt) |ms| {
                try ms.resetBatchSlot(si);
                has_mtp_state = false;
            }
        }

        const seed_val: u64 = req.sampling.seed ^ (@as(u64, @intCast(si + 1)) * 0xBF58476D1CE4E5B9);
        self.slots[si] = .{
            .phase = .prefilling,
            .user_ctx = user_ctx,
            .req = req,
            .sampler = sampler,
            .spec_rng = generation.SplitMix64.init(seed_val),
            .penalty_state = pen_state,
            .committed_tokens = committed,
            .suffix = suf_opt,
            .df_vocab_ctrl = df_vctrl,
            .has_df_state = has_df_state,
            .has_mtp_state = has_mtp_state,
            .mtp_deferred_seed_row = null,
            .mtp_deferred_refresh = .{},
            .mtp_needs_boundary_bridge = mtp_needs_bridge,
            .exact_hit_slot = exact_slot,
            .cached_tokens = cached_toks,
            .prefill_off = cached_toks,
            .emitted = 0,
            .next_tok = 0,
            .think_forced_close = false,
            .in_think = if (req.think_budget) |tb| tb.prompt_opened_think else false,
            .think_tokens_emitted = 0,
        };
        self.active_count += 1;
        return si;
    }

    fn saveBatchSlotPrefixCheckpoint(
        self: *Q38pContinuousBatch,
        slot_idx: usize,
        logits_opt: ?[]const f32,
    ) !void {
        const sl = &self.slots[slot_idx];
        const sess = &self.engine.hybrid_session.?;
        const toks = sl.committed_tokens.items;
        if (toks.len == 0 or toks.len != sess.batchSlotPos(slot_idx)) return;

        if (sl.mtp_deferred_seed_row != null or sl.mtp_deferred_refresh.count > 0) {
            if (self.activeMtp()) |ms| {
                const extra_t = [_]?u32{null};
                const extra_r = [_]usize{0};
                ms.flushBatchSlotDeferredRefreshAndSeeds(
                    sess.batchVerifyNormedBuffer(),
                    &.{slot_idx},
                    &.{sl.mtp_deferred_seed_row},
                    &.{sl.mtp_deferred_refresh},
                    &extra_t,
                    &extra_r,
                ) catch {};
                sl.mtp_deferred_seed_row = null;
                sl.mtp_deferred_refresh.count = 0;
            }
        }

        if (self.engine.findExactPrefixSlot(toks)) |existing_idx| {
            const pslot = &self.engine.prefix_slots[existing_idx];
            if (logits_opt) |lg| {
                if (pslot.prefill_logits.len != lg.len) {
                    if (pslot.prefill_logits.len > 0) self.engine.allocator.free(pslot.prefill_logits);
                    pslot.prefill_logits = try self.engine.allocator.alloc(f32, lg.len);
                }
                @memcpy(pslot.prefill_logits, lg);
                pslot.has_prefill_logits = true;
            }
            pslot.last_used_seq = self.engine.nextPrefixSeq();
            return;
        }

        // Protect the longest existing checkpoint so short background requests (e.g. 500-tok titles)
        // never evict a hot multi-turn 12K+ conversation checkpoint!
        var longest_idx: ?usize = null;
        var longest_len: usize = 0;
        var all_valid_longer = true;
        for (&self.engine.prefix_slots, 0..) |*psl, ci| {
            if (!psl.valid or psl.tokens.items.len == 0) {
                all_valid_longer = false;
                continue;
            }
            if (psl.tokens.items.len > longest_len) {
                longest_len = psl.tokens.items.len;
                longest_idx = ci;
            }
            if (psl.tokens.items.len <= toks.len) {
                all_valid_longer = false;
            }
        }
        if (all_valid_longer) return;

        const protect_idx: ?usize = if (longest_idx != null and toks.len < longest_len) longest_idx else null;
        const dst_slot = self.engine.pickSavePrefixSlot2(protect_idx, null);
        const Hyb = qwen38.Qwen38HybridPhotonSession;
        const DfS = qwen38.dflash2.DFlash2MetalSession;
        var saved_ok = false;
        var df_saved = false;
        if (comptime @hasDecl(Hyb, "encodeSavePrefixCheckpointFromBatchSlot") and @hasDecl(DfS, "encodeSavePrefixCheckpointFromBatchSlot")) {
            var cmd = try self.engine.device.beginCommandBuffer();
            defer cmd.deinit();
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            saved_ok = try sess.encodeSavePrefixCheckpointFromBatchSlot(slot_idx, dst_slot, &blit);
            var mtp_saved = false;
            if (saved_ok) {
                if (self.activeDFlash2()) |df| {
                    if (sl.has_df_state and df.batchSlotCtxLen(slot_idx) == toks.len) {
                        df_saved = df.encodeSavePrefixCheckpointFromBatchSlot(slot_idx, dst_slot, &blit) catch false;
                    }
                }
                if (self.activeMtp()) |ms| {
                    if (ms.batchSlotPos(slot_idx) > 0 and ms.batchSlotPos(slot_idx) <= toks.len) {
                        mtp_saved = ms.encodeSavePrefixCheckpointFromBatchSlot(slot_idx, dst_slot, &blit, sl.has_mtp_state) catch false;
                    }
                }
            }
            blit.end();
            if (saved_ok) {
                _ = try cmd.commitAndWait(null, "q38p_save_batch_ckpt_fused");
                sess.finishSavePrefixCheckpointFromBatchSlot(dst_slot);
                if (df_saved) self.activeDFlash2().?.finishSavePrefixCheckpointFromBatchSlot(dst_slot);
                if (mtp_saved) self.activeMtp().?.finishSavePrefixCheckpointFromBatchSlot(dst_slot);
            }
        } else {
            saved_ok = try sess.savePrefixCheckpointFromBatchSlot(slot_idx, dst_slot);
            if (saved_ok) {
                if (self.activeDFlash2()) |df| {
                    if (sl.has_df_state and df.batchSlotCtxLen(slot_idx) == toks.len) {
                        df_saved = df.savePrefixCheckpointFromBatchSlot(slot_idx, dst_slot) catch false;
                    }
                }
                if (self.activeMtp()) |ms| {
                    if (ms.batchSlotPos(slot_idx) > 0 and ms.batchSlotPos(slot_idx) <= toks.len) {
                        _ = ms.savePrefixCheckpointFromBatchSlot(slot_idx, dst_slot) catch false;
                    }
                }
            }
        }
        if (!saved_ok) return;

        const pslot = &self.engine.prefix_slots[dst_slot];
        pslot.tokens.clearRetainingCapacity();
        try pslot.tokens.appendSlice(self.engine.allocator, toks);
        if (logits_opt) |lg| {
            if (pslot.prefill_logits.len != lg.len) {
                if (pslot.prefill_logits.len > 0) self.engine.allocator.free(pslot.prefill_logits);
                pslot.prefill_logits = try self.engine.allocator.alloc(f32, lg.len);
            }
            @memcpy(pslot.prefill_logits, lg);
            pslot.has_prefill_logits = true;
            pslot.first_argmax = argmaxSliceF32(lg);
            pslot.has_first_argmax = true;
        } else {
            pslot.has_prefill_logits = false;
            pslot.has_first_argmax = false;
        }
        pslot.header_len = 0;
        pslot.valid = true;
        pslot.df_valid = df_saved;
        pslot.last_used_seq = self.engine.nextPrefixSeq();
    }

    fn sampleSlotFromLogits(
        self: *Q38pContinuousBatch,
        sl: *Slot,
        logits: []const f32,
    ) !struct { tok: u32, lp: ?generation.TokenLogprob } {
        const proc_opt: ?generation.LogitProcessor = if (sl.req.mask) |m| m.logitProcessor() else null;
        const tok = try sl.sampler.sampleFull(self.engine.allocator, logits, &sl.penalty_state, proc_opt);
        const lp: ?generation.TokenLogprob = if (sl.req.return_logprobs)
            try generation.computeTokenLogprobs(logits, tok, sl.req.top_logprobs)
        else
            null;
        return .{ .tok = tok, .lp = lp };
    }

    fn finishSlot(self: *Q38pContinuousBatch, slot_idx: usize, stop_reason: generation.StopReason) BatchStepFinished {
        const sl = self.slots[slot_idx];
        const ctx = sl.user_ctx.?;
        const out = Q38pRunOutcome{
            .stop_reason = stop_reason,
            .cached_prompt_tokens = sl.cached_tokens,
            .tokens_emitted = sl.emitted,
            .think_budget_forced_close = sl.think_forced_close,
        };
        self.releaseSlot(slot_idx);
        return .{
            .slot_idx = slot_idx,
            .user_ctx = ctx,
            .outcome = out,
        };
    }

    fn observeEmittedToken(self: *Q38pContinuousBatch, sl: *Slot, tok: u32, record_pen: bool) !void {
        if (record_pen and sl.req.sampling.hasPenalties()) {
            try sl.penalty_state.recordGeneratedToken(self.engine.allocator, tok);
        }
        if (sl.req.mask) |m| m.advanceToken(tok);
        if (sl.suffix) |*suf| try suf.appendToken(tok);
        sl.df_vocab_ctrl.observeToken(tok);
        sl.next_tok = tok;
        if (sl.req.think_budget) |tb| {
            if (tb.think_open_token_id) |oid| {
                if (tok == oid) sl.in_think = true;
            }
            if (tb.think_close_token_id) |cid| {
                if (tok == cid) sl.in_think = false;
            }
            if (sl.in_think) sl.think_tokens_emitted += 1;
        }
    }

    fn recordEmittedToken(self: *Q38pContinuousBatch, sl: *Slot, tok: u32, lp: ?generation.TokenLogprob) !void {
        try sl.req.emitter.push(tok, lp);
        sl.emitted += 1;
        self.engine.total_tokens_emitted += 1;
        try self.observeEmittedToken(sl, tok, true);
    }

    fn completePrefillSlotWithLogits(
        self: *Q38pContinuousBatch,
        si: usize,
        row_lg: []const f32,
        finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished,
        fin_count: *usize,
    ) !void {
        const sess = &self.engine.hybrid_session.?;
        const sl = &self.slots[si];
        const was_exact = (sl.exact_hit_slot != null);
        sl.exact_hit_slot = null;

        if (sl.req.max_new_tokens == 0) {
            if (!was_exact and sl.req.prompt.len >= 512) {
                self.saveBatchSlotPrefixCheckpoint(si, row_lg) catch {};
            }
            finished_out[fin_count.*] = self.finishSlot(si, .max_tokens);
            fin_count.* += 1;
            return;
        }
        if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
            finished_out[fin_count.*] = self.finishSlot(si, .cancelled);
            fin_count.* += 1;
            return;
        }

        const first = try self.sampleSlotFromLogits(sl, row_lg);
        try self.recordEmittedToken(sl, first.tok, first.lp);
        if (!was_exact and sl.req.prompt.len >= 512) {
            self.saveBatchSlotPrefixCheckpoint(si, row_lg) catch {};
        }
        if (isStopToken(sl.req, first.tok, sl.emitted -| 1)) {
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
    }

    /// Packed multi-slot prefill step: resolves exact prefix-cache hits with 0 GPU prefill tokens,
    /// concatenates all remaining `.prefilling` slots up to `total_budget` into ONE `prefillBatchSlots`
    /// pass (reading 28.88 GiB dense weights ONCE across all prompts!), skips out-of-window DFlash-2 taps,
    /// saves prefill-end checkpoints for long prompts, and emits token 0 for every prompt that finishes!
    pub fn stepPrefillBatch(
        self: *Q38pContinuousBatch,
        total_budget: usize,
        finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished,
    ) !usize {
        const vocab_size = self.engine.loaded.weights.config.vocab_size;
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
                if (pslot.valid and pslot.has_prefill_logits and pslot.prefill_logits.len == vocab_size) {
                    try self.completePrefillSlotWithLogits(si, pslot.prefill_logits, finished_out, &fin_count);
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
        try self.flushPendingBatchIngest();
        try self.flushPendingMtpBatch();

        const sess = &self.engine.hybrid_session.?;
        const df_opt = self.activeDFlash2();
        const budget = @max(n_pref, @min(total_budget, sess.max_batch_chunk));

        if (sum_rem > budget and n_pref > 1) {
            // Shortest-remaining-first so short prompts complete and emit token 0 on wave 1.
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

        var tok_slices: [MAX_BATCH_SLOTS][]const u32 = undefined;
        var comp_lg: [MAX_BATCH_SLOTS]bool = undefined;
        var row_offs: [MAX_BATCH_SLOTS]usize = undefined;
        var counts: [MAX_BATCH_SLOTS]usize = undefined;
        var start_offs: [MAX_BATCH_SLOTS]usize = undefined;
        var used_m: usize = 0;
        var any_needs_taps = false;

        for (0..n_pref) |bi| {
            const si = slot_ids[bi];
            const sl = &self.slots[si];
            const rem = sl.req.prompt.len - sl.prefill_off;
            const take: usize = if (n_pref == 1)
                nextBalancedChunkLen(rem, budget)
            else if (sum_rem <= budget)
                rem
            else blk: {
                const slots_left = n_pref - bi - 1;
                const max_here = budget - used_m - slots_left;
                break :blk @min(rem, max_here);
            };
            start_offs[bi] = sl.prefill_off;
            row_offs[bi] = used_m;
            counts[bi] = take;
            tok_slices[bi] = sl.req.prompt[sl.prefill_off .. sl.prefill_off + take];
            comp_lg[bi] = (sl.prefill_off + take == sl.req.prompt.len);
            used_m += take;
            if (df_opt) |df| {
                if (sl.has_df_state) {
                    const keep_from = sl.req.prompt.len -| df.ring_cap;
                    if (sl.prefill_off + take > keep_from) any_needs_taps = true;
                }
            }
        }

        const saved_taps = sess.num_tap_layers;
        defer sess.num_tap_layers = saved_taps;
        if (!any_needs_taps) sess.num_tap_layers = 0;
        const all_logits = try sess.prefillBatchSlots(slot_ids[0..n_pref], tok_slices[0..n_pref], comp_lg[0..n_pref]);
        sess.num_tap_layers = saved_taps;

        for (0..n_pref) |bi| {
            const si = slot_ids[bi];
            try self.slots[si].committed_tokens.appendSlice(self.engine.allocator, tok_slices[bi]);
            self.slots[si].prefill_off += tok_slices[bi].len;
        }

        // Stream only in-window tapped prompt hidden states into each slot's DFlash-2 KV ring
        if (df_opt) |df| {
            var ing_slots: [MAX_BATCH_SLOTS]usize = undefined;
            var ing_row_offs: [MAX_BATCH_SLOTS]usize = undefined;
            var ing_counts: [MAX_BATCH_SLOTS]usize = undefined;
            var n_ing: usize = 0;
            for (0..n_pref) |bi| {
                const si = slot_ids[bi];
                const sl = &self.slots[si];
                if (!sl.has_df_state) continue;
                const keep_from = sl.req.prompt.len -| df.ring_cap;
                const st_off = start_offs[bi];
                const take = counts[bi];
                if (st_off + take <= keep_from) {
                    try df.advanceBatchSlotContextLen(si, take);
                } else {
                    const skip = keep_from -| st_off;
                    if (skip > 0) try df.advanceBatchSlotContextLen(si, skip);
                    ing_slots[n_ing] = si;
                    ing_row_offs[n_ing] = row_offs[bi] + skip;
                    ing_counts[n_ing] = take - skip;
                    n_ing += 1;
                }
            }
            if (n_ing > 0) {
                if (sess.tap_hidden_buf) |*tb| {
                    try df.ingestBatchTargetContextGpu(ing_slots[0..n_ing], tb, ing_row_offs[0..n_ing], ing_counts[0..n_ing]);
                }
            }
        }

        // Packed KV-only MTP prompt prefill + final seed hidden capture (0 extra target passes!)
        if (self.activeMtp()) |ms| {
            // Bridge any strict-prefix restored slots' boundary token `(prompt[st_off], sl.seed_hidden)`
            // so `ms.batchSlotPos(si) == st_off` before running `prefillBatchSlotsKv`!
            var br_sids: [MAX_BATCH_SLOTS]usize = undefined;
            var br_seeds: [MAX_BATCH_SLOTS]?usize = @splat(null);
            var br_refs: [MAX_BATCH_SLOTS]qwen38.drafter.MtpBatchPendingRefresh = @splat(.{});
            var br_etoks: [MAX_BATCH_SLOTS]?u32 = @splat(null);
            var br_eropes: [MAX_BATCH_SLOTS]usize = @splat(0);
            var n_br: usize = 0;
            for (0..n_pref) |bi| {
                const si = slot_ids[bi];
                const sl = &self.slots[si];
                if (sl.mtp_needs_boundary_bridge and start_offs[bi] > 0 and ms.batchSlotPos(si) == start_offs[bi] - 1) {
                    br_sids[n_br] = si;
                    br_etoks[n_br] = sl.req.prompt[start_offs[bi]];
                    br_eropes[n_br] = start_offs[bi] - 1;
                    n_br += 1;
                    sl.mtp_needs_boundary_bridge = false;
                }
            }
            if (n_br > 0) {
                try ms.flushBatchSlotDeferredRefreshAndSeeds(
                    null,
                    br_sids[0..n_br],
                    br_seeds[0..n_br],
                    br_refs[0..n_br],
                    br_etoks[0..n_br],
                    br_eropes[0..n_br],
                );
            }

            if (sess.mtp_prefill_normed_buf) |*h_buf| {
                if (sess.mtp_prefill_rows >= used_m) {
                    var mtp_sids: [MAX_BATCH_SLOTS]usize = undefined;
                    var mtp_stoks: [MAX_BATCH_SLOTS][]const u32 = undefined;
                    var mtp_srows: [MAX_BATCH_SLOTS]usize = undefined;
                    var mtp_sropes: [MAX_BATCH_SLOTS]usize = undefined;
                    var n_mtp_pf: usize = 0;

                    var seed_sids: [MAX_BATCH_SLOTS]usize = undefined;
                    var seed_srows: [MAX_BATCH_SLOTS]usize = undefined;
                    var n_seed_save: usize = 0;

                    for (0..n_pref) |bi| {
                        const si = slot_ids[bi];
                        const sl = &self.slots[si];
                        const st_off = start_offs[bi];
                        const take = counts[bi];
                        if (comp_lg[bi]) {
                            seed_sids[n_seed_save] = si;
                            seed_srows[n_seed_save] = row_offs[bi] + take - 1;
                            n_seed_save += 1;
                            sl.has_mtp_state = true;
                            sl.mtp_deferred_seed_row = null;
                            sl.mtp_deferred_refresh.count = 0;
                        }
                        if (ms.batchSlotPos(si) == st_off) {
                            if (!comp_lg[bi]) {
                                mtp_sids[n_mtp_pf] = si;
                                mtp_stoks[n_mtp_pf] = sl.req.prompt[st_off + 1 .. st_off + take + 1];
                                mtp_srows[n_mtp_pf] = row_offs[bi];
                                mtp_sropes[n_mtp_pf] = st_off;
                                n_mtp_pf += 1;
                            } else if (take > 1) {
                                mtp_sids[n_mtp_pf] = si;
                                mtp_stoks[n_mtp_pf] = sl.req.prompt[st_off + 1 .. st_off + take];
                                mtp_srows[n_mtp_pf] = row_offs[bi];
                                mtp_sropes[n_mtp_pf] = st_off;
                                n_mtp_pf += 1;
                            }
                        }
                    }
                    if (n_mtp_pf > 0 or n_seed_save > 0) {
                        try ms.prefillBatchSlotsKv(
                            mtp_sids[0..n_mtp_pf],
                            mtp_stoks[0..n_mtp_pf],
                            h_buf,
                            mtp_srows[0..n_mtp_pf],
                            mtp_sropes[0..n_mtp_pf],
                            seed_sids[0..n_seed_save],
                            seed_srows[0..n_seed_save],
                        );
                    }
                }
            }
        }

        var lg_idx: usize = 0;
        for (0..n_pref) |bi| {
            const si = slot_ids[bi];
            if (!comp_lg[bi]) continue;
            const row_lg = all_logits[lg_idx * vocab_size ..][0..vocab_size];
            lg_idx += 1;
            try self.completePrefillSlotWithLogits(si, row_lg, finished_out, &fin_count);
        }
        return fin_count;
    }

    /// Executes ONE Batched Continuous Speculative Verification step across all active `.decoding` slots:
    /// 1. Per-slot Tier-1 SuffixDecoding (0.01 ms CPU) + Tier-2 Batched DFlash-2 (`draftBatchStep` in ONE GPU CB).
    /// 2. Batched 64-layer target verify (`verifyBatchSlotsGreedy` / `verifyBatchSlots`) reading all 28.88 GiB
    ///    dense weights ONCE across all `B` slots (`M = sum(1 + k_b)`).
    /// 3. Per-slot exact greedy or lossless stochastic verification, coalesced `emitter.pushBatch`, zero-blit
    ///    ping-pong GDN swap/replay commit, and batched DFlash-2 tap ingestion for surviving slots!
    pub fn stepDecode(self: *Q38pContinuousBatch, finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished) !usize {
        const sess = &self.engine.hybrid_session.?;
        const vocab_size = self.engine.loaded.weights.config.vocab_size;
        const df_opt = self.activeDFlash2();
        const mtp_opt = self.activeMtp();

        var fin_count: usize = 0;
        var slot_ids: [MAX_BATCH_SLOTS]usize = undefined;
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
            if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.max_seq) {
                finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                fin_count += 1;
                continue;
            }

            // Handle opt-in think-budget force-close cleanly before packing the batch
            if (sl.req.think_budget) |tb| {
                if (sl.in_think and sl.think_tokens_emitted >= tb.max_thinking_tokens and tb.close_tokens.len > 0) {
                    try self.flushPendingBatchIngest();
                    try self.flushPendingMtpBatch();
                    sl.in_think = false;
                    sl.think_forced_close = true;
                    sl.mtp_deferred_seed_row = null;
                    sl.mtp_deferred_refresh.count = 0;
                    sl.has_mtp_state = false;
                    if (self.activeMtp()) |ms| ms.resetBatchSlot(si) catch {};
                    _ = try sess.prefillSlotChunk(si, &.{sl.next_tok}, false);
                    try sl.committed_tokens.append(self.engine.allocator, sl.next_tok);
                    if (df_opt) |df| {
                        if (sl.has_df_state) {
                            if (sess.tap_hidden_buf) |*tb_buf| {
                                try df.ingestBatchTargetContextGpu(&.{si}, tb_buf, &.{0}, &.{1});
                            }
                        }
                    }
                    var hit_limit = false;
                    for (tb.close_tokens, 0..) |ct, ci| {
                        if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.max_seq) {
                            hit_limit = true;
                            break;
                        }
                        try self.recordEmittedToken(sl, ct, null);
                        const is_last_close = (ci + 1 == tb.close_tokens.len);
                        const lg_opt = try sess.prefillSlotChunk(si, &.{ct}, is_last_close);
                        try sl.committed_tokens.append(self.engine.allocator, ct);
                        if (df_opt) |df| {
                            if (sl.has_df_state) {
                                if (sess.tap_hidden_buf) |*tb_buf| {
                                    try df.ingestBatchTargetContextGpu(&.{si}, tb_buf, &.{0}, &.{1});
                                }
                            }
                        }
                        if (is_last_close) {
                            @memcpy(self.engine.logits_scratch, lg_opt.?);
                        }
                    }
                    if (hit_limit or sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.max_seq) {
                        finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                        fin_count += 1;
                        continue;
                    }
                    const post = try self.sampleSlotFromLogits(sl, self.engine.logits_scratch);
                    try self.recordEmittedToken(sl, post.tok, post.lp);
                    if (isStopToken(sl.req, post.tok, sl.emitted -| 1)) {
                        finished_out[fin_count] = self.finishSlot(si, .eos);
                        fin_count += 1;
                        continue;
                    }
                    if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.max_seq) {
                        finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                        fin_count += 1;
                    }
                    continue;
                }
            }

            if (sl.req.sampling.mode != .greedy or sl.req.sampling.hasPenalties() or sl.req.return_logprobs or !Q38pServeEngine.maskIsUnconstrained(sl.req.mask, vocab_size)) {
                all_fast_greedy = false;
            }
            slot_ids[b_len] = si;
            b_len += 1;
        }

        if (b_len == 0) return fin_count;

        // 1. Per-slot draft planning with dynamic 64-row NAX verify budget allocation
        //    proportional to each slot's empirical acceptance EMA (`ema_df_accepted` / `ema_mtp_accepted`).
        const per_slot_hard_k: usize = qwen38.Qwen38HybridPhotonSession.MAX_BATCH_VERIFY_M - 1;
        const total_draft_budget: usize = @as(usize, 64) -| b_len;

        var verify_bufs: [MAX_BATCH_SLOTS][qwen38.Qwen38HybridPhotonSession.MAX_BATCH_VERIFY_M]u32 = undefined;
        var slot_k: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_want_k: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_alloc_k: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_weight: [MAX_BATCH_SLOTS]f32 = @splat(1.0);
        var slot_want_suffix: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_want_df: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_want_mtp: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_df_cap: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_df_eff_dl: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_used_df: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_df_res: [MAX_BATCH_SLOTS]qwen38.dflash2.DFlash2DraftResult = undefined;
        var slot_used_mtp: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_mtp_cap: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_mtp_rope_base: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_mtp_res: [MAX_BATCH_SLOTS]qwen38.drafter.MtpChainDraftResult = undefined;

        const mtp_depth_cap: usize = if (b_len == 1)
            @as(usize, 8)
        else if (b_len <= 4)
            @as(usize, 6)
        else
            @as(usize, 5);

        var sum_want_k: usize = 0;
        var sum_weight: f32 = 0.0;
        for (0..b_len) |bi| {
            const si = slot_ids[bi];
            const sl = &self.slots[si];
            verify_bufs[bi][0] = sl.next_tok;
            slot_mtp_rope_base[bi] = sess.batchSlotPos(si) -| 1;

            const can_spec = Q38pServeEngine.maskIsUnconstrained(sl.req.mask, vocab_size) and (sl.req.mask == null or !sl.req.sampling.hasPenalties()) and !sl.req.return_logprobs and
                (self.engine.config.draft_mode == .mtp or self.engine.config.draft_mode == .suffix or self.engine.config.draft_mode == .dflash2 or self.engine.config.draft_mode == .cascade);
            if (!can_spec) continue;

            const rem_gen = sl.req.max_new_tokens - sl.emitted;
            const rem_ctx = (sess.max_seq - 1) -| sess.batchSlotPos(si);
            var cap = @min(per_slot_hard_k, @min(rem_gen, rem_ctx) -| 1);
            if (sl.req.think_budget) |tb| {
                if (sl.in_think) {
                    const rem_think = tb.max_thinking_tokens -| sl.think_tokens_emitted;
                    cap = @min(cap, rem_think);
                }
            }
            if (cap == 0) continue;

            // Tier 1: SuffixDecoding (zero GPU cost)
            var got_suffix = false;
            if (sl.suffix) |*suf| {
                const min_suf: usize = if (df_opt != null and sl.has_df_state)
                    sl.df_k_ctrl.adaptiveCascadeMinSuffixForContext(3, sess.batchSlotPos(si), df_opt.?.ring_cap)
                else if (mtp_opt != null and sl.has_mtp_state)
                    sl.mtp_ctrl.adaptiveMtpMinSuffix(3)
                else
                    1;
                const prop = if (cap >= min_suf) suf.propose(cap) else generation.SuffixProposal{};
                if (prop.len >= min_suf) {
                    @memcpy(verify_bufs[bi][1 .. 1 + prop.len], prop.slice());
                    slot_want_k[bi] = prop.len;
                    slot_want_suffix[bi] = true;
                    slot_weight[bi] = @max(@as(f32, 2.0), @as(f32, @floatFromInt(prop.len)));
                    got_suffix = true;
                }
            }

            // Tier 2a: Per-slot adaptive MTP controller (respected for ALL B = 1..8!)
            if (!got_suffix and mtp_opt != null and sl.has_mtp_state) {
                if (!sl.mtp_ctrl.shouldSkipMtpDraft()) {
                    const ms = mtp_opt.?;
                    const rf_extra = sl.mtp_deferred_refresh.count;
                    const rem_mtp = ms.max_seq -| (ms.batchSlotPos(si) + rf_extra);
                    const slot_cap = @min(@min(cap, mtp_depth_cap), @min(qwen38.drafter.MAX_MTP_CHAIN_K, rem_mtp));
                    if (slot_cap > 0) {
                        const want_k = sl.mtp_ctrl.recommendK(slot_cap);
                        if (want_k > 0) {
                            slot_mtp_cap[bi] = slot_cap;
                            slot_want_k[bi] = want_k;
                            slot_want_mtp[bi] = true;
                            slot_weight[bi] = @max(@as(f32, 0.5), sl.mtp_ctrl.ema_mtp_accepted);
                        }
                    }
                }
            }

            // Tier 2b: Per-slot adaptive DFlash-2 controller
            if (!got_suffix and sl.has_df_state) {
                if (df_opt) |df| {
                    if (!sl.df_k_ctrl.shouldSkipDraft()) {
                        const df_cap = @min(cap, df.draftLen());
                        const eff_dl = sl.df_k_ctrl.draftLimit(df_cap);
                        if (eff_dl > 0) {
                            slot_df_cap[bi] = df_cap;
                            slot_want_k[bi] = eff_dl;
                            slot_want_df[bi] = true;
                            slot_weight[bi] = @max(@as(f32, 0.5), sl.df_k_ctrl.ema_df_accepted);
                        }
                    }
                }
            }

            if (slot_want_k[bi] > 0) {
                sum_want_k += slot_want_k[bi];
                sum_weight += slot_weight[bi];
            }
        }

        // Dynamically allocate `total_draft_budget = 64 - b_len` rows across active slots
        // proportional to `slot_weight` (so high-acceptance slots aren't starved by novel slots!).
        if (sum_want_k <= total_draft_budget) {
            @memcpy(slot_alloc_k[0..b_len], slot_want_k[0..b_len]);
        } else if (total_draft_budget > 0 and sum_weight > 0.0) {
            var used_budget: usize = 0;
            for (0..b_len) |bi| {
                if (slot_want_k[bi] == 0) continue;
                const share_f = (@as(f32, @floatFromInt(total_draft_budget)) * slot_weight[bi]) / sum_weight;
                const share = std.math.clamp(@as(usize, @intFromFloat(@floor(share_f))), @as(usize, 1), slot_want_k[bi]);
                const take = @min(share, total_draft_budget -| used_budget);
                slot_alloc_k[bi] = take;
                used_budget += take;
            }
            // Water-fill leftover budget rows to highest-weight slots that still have headroom.
            while (used_budget < total_draft_budget) {
                var best_bi: ?usize = null;
                var best_w: f32 = -1.0;
                for (0..b_len) |bi| {
                    if (slot_alloc_k[bi] < slot_want_k[bi] and slot_weight[bi] > best_w) {
                        best_w = slot_weight[bi];
                        best_bi = bi;
                    }
                }
                const target_bi = best_bi orelse break;
                slot_alloc_k[target_bi] += 1;
                used_budget += 1;
            }
        }

        var df_req_slots: [MAX_BATCH_SLOTS]usize = undefined;
        var df_req_bi: [MAX_BATCH_SLOTS]usize = undefined;
        var df_req_anchors: [MAX_BATCH_SLOTS]u32 = undefined;
        var df_req_samplings: [MAX_BATCH_SLOTS]?generation.SamplingConfig = undefined;
        var df_req_rngs: [MAX_BATCH_SLOTS]?*generation.SplitMix64 = undefined;
        var n_df_req: usize = 0;
        var df_batch_max_k: usize = 0;
        var merged_win: ?qwen38.dflash2.DFlash2DraftVocabWindow = null;

        var mtp_req_slots: [MAX_BATCH_SLOTS]usize = undefined;
        var mtp_req_bi: [MAX_BATCH_SLOTS]usize = undefined;
        var mtp_req_anchors: [MAX_BATCH_SLOTS]u32 = undefined;
        var mtp_req_ropes: [MAX_BATCH_SLOTS]usize = undefined;
        var mtp_req_samplings: [MAX_BATCH_SLOTS]generation.SamplingConfig = undefined;
        var mtp_req_rngs: [MAX_BATCH_SLOTS]*generation.SplitMix64 = undefined;
        var mtp_req_seed_rows: [MAX_BATCH_SLOTS]?usize = undefined;
        var mtp_req_refreshes: [MAX_BATCH_SLOTS]qwen38.drafter.MtpBatchPendingRefresh = undefined;
        var n_mtp_req: usize = 0;
        var mtp_batch_k: usize = 0;
        var mtp_merged_win: ?qwen38.dflash2.DFlash2DraftVocabWindow = null;

        var mtp_non_draft_slots: [MAX_BATCH_SLOTS]usize = undefined;
        var mtp_non_draft_seeds: [MAX_BATCH_SLOTS]?usize = undefined;
        var mtp_non_draft_refs: [MAX_BATCH_SLOTS]qwen38.drafter.MtpBatchPendingRefresh = undefined;
        var mtp_non_draft_etoks: [MAX_BATCH_SLOTS]?u32 = undefined;
        var mtp_non_draft_eropes: [MAX_BATCH_SLOTS]usize = undefined;
        var n_mtp_non_draft: usize = 0;

        for (0..b_len) |bi| {
            const si = slot_ids[bi];
            const sl = &self.slots[si];
            const ak = slot_alloc_k[bi];
            if (slot_want_suffix[bi] and ak > 0) {
                slot_k[bi] = ak;
                if (mtp_opt != null and sl.has_mtp_state) {
                    mtp_non_draft_slots[n_mtp_non_draft] = si;
                    mtp_non_draft_seeds[n_mtp_non_draft] = sl.mtp_deferred_seed_row;
                    mtp_non_draft_refs[n_mtp_non_draft] = sl.mtp_deferred_refresh;
                    mtp_non_draft_etoks[n_mtp_non_draft] = sl.next_tok;
                    mtp_non_draft_eropes[n_mtp_non_draft] = slot_mtp_rope_base[bi];
                    n_mtp_non_draft += 1;
                }
            } else if (slot_want_mtp[bi] and ak > 0) {
                slot_mtp_cap[bi] = @min(slot_mtp_cap[bi], ak);
                mtp_req_slots[n_mtp_req] = si;
                mtp_req_bi[n_mtp_req] = bi;
                mtp_req_anchors[n_mtp_req] = sl.next_tok;
                mtp_req_ropes[n_mtp_req] = slot_mtp_rope_base[bi];
                mtp_req_samplings[n_mtp_req] = sl.req.sampling;
                mtp_req_rngs[n_mtp_req] = &sl.spec_rng;
                mtp_req_seed_rows[n_mtp_req] = sl.mtp_deferred_seed_row;
                mtp_req_refreshes[n_mtp_req] = sl.mtp_deferred_refresh;
                if (ak > mtp_batch_k) mtp_batch_k = ak;
                const w = sl.df_vocab_ctrl.currentWindow();
                mtp_merged_win = if (mtp_merged_win) |mw| mergeVocabWindow(mw, w) else w;
                n_mtp_req += 1;
            } else if (slot_want_df[bi] and ak > 0) {
                slot_df_eff_dl[bi] = ak;
                df_req_slots[n_df_req] = si;
                df_req_bi[n_df_req] = bi;
                df_req_anchors[n_df_req] = sl.next_tok;
                const is_g = (sl.req.sampling.mode == .greedy);
                df_req_samplings[n_df_req] = if (is_g) null else sl.req.sampling;
                df_req_rngs[n_df_req] = if (is_g) null else &sl.spec_rng;
                if (ak > df_batch_max_k) df_batch_max_k = ak;
                const w = sl.df_vocab_ctrl.currentWindow();
                merged_win = if (merged_win) |mw| mergeVocabWindow(mw, w) else w;
                n_df_req += 1;
            } else if (mtp_opt != null and sl.has_mtp_state) {
                // Skipped or M=1 slot: keep its MTP KV 100% continuous before target overwrites hiddens!
                mtp_non_draft_slots[n_mtp_non_draft] = si;
                mtp_non_draft_seeds[n_mtp_non_draft] = sl.mtp_deferred_seed_row;
                mtp_non_draft_refs[n_mtp_non_draft] = sl.mtp_deferred_refresh;
                mtp_non_draft_etoks[n_mtp_non_draft] = sl.next_tok;
                mtp_non_draft_eropes[n_mtp_non_draft] = slot_mtp_rope_base[bi];
                n_mtp_non_draft += 1;
            }
        }

        if (n_df_req > 0) {
            const df = df_opt.?;
            df.setDraftVocabWindow(merged_win orelse .full);
            var df_out: [MAX_BATCH_SLOTS]qwen38.dflash2.DFlash2DraftResult = undefined;
            const target_shared = (qwen38.Qwen38TargetSession{ .hybrid = sess }).sharedDFlash2Ref();
            if (self.pending_ing_n > 0 and sess.tap_hidden_buf != null) {
                const n_ing_prev = self.pending_ing_n;
                self.pending_ing_n = 0;
                try df.ingestAndDraftBatchStep(
                    self.pending_ing_slots[0..n_ing_prev],
                    &sess.tap_hidden_buf.?,
                    self.pending_ing_row_offs[0..n_ing_prev],
                    self.pending_ing_counts[0..n_ing_prev],
                    df_req_slots[0..n_df_req],
                    df_req_anchors[0..n_df_req],
                    df_batch_max_k,
                    target_shared,
                    df_req_samplings[0..n_df_req],
                    df_req_rngs[0..n_df_req],
                    df_out[0..n_df_req],
                );
            } else {
                try df.draftBatchStep(
                    df_req_slots[0..n_df_req],
                    df_req_anchors[0..n_df_req],
                    df_batch_max_k,
                    target_shared,
                    df_req_samplings[0..n_df_req],
                    df_req_rngs[0..n_df_req],
                    df_out[0..n_df_req],
                );
            }
            for (0..n_df_req) |di| {
                const bi = df_req_bi[di];
                const si = df_req_slots[di];
                const sl = &self.slots[si];
                const avail = @min(df_out[di].len, slot_df_eff_dl[bi]);
                const k_take = if (avail == 0)
                    0
                else if (sl.req.sampling.mode == .greedy)
                    sl.df_k_ctrl.resolveVerifyKForContext(
                        df_out[di].slot_probs[0..avail],
                        avail,
                        sess.batchSlotPos(si),
                        slot_df_eff_dl[bi],
                    )
                else
                    sl.df_k_ctrl.resolveStochasticVerifyKForContext(
                        &df_out[di],
                        avail,
                        sess.batchSlotPos(si),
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
        } else {
            try self.flushPendingBatchIngest();
        }

        if (n_mtp_non_draft > 0) {
            const ms = mtp_opt.?;
            try ms.flushBatchSlotDeferredRefreshAndSeeds(
                sess.batchVerifyNormedBuffer(),
                mtp_non_draft_slots[0..n_mtp_non_draft],
                mtp_non_draft_seeds[0..n_mtp_non_draft],
                mtp_non_draft_refs[0..n_mtp_non_draft],
                mtp_non_draft_etoks[0..n_mtp_non_draft],
                mtp_non_draft_eropes[0..n_mtp_non_draft],
            );
            for (0..n_mtp_non_draft) |i| {
                const sl = &self.slots[mtp_non_draft_slots[i]];
                sl.mtp_deferred_seed_row = null;
                sl.mtp_deferred_refresh.count = 0;
            }
        }

        if (n_mtp_req > 0 and mtp_batch_k > 0) {
            const ms = mtp_opt.?;
            var mtp_out: [MAX_BATCH_SLOTS]qwen38.drafter.MtpChainDraftResult = undefined;
            const ok = try ms.draftBatchChainZeroDrift(
                mtp_req_slots[0..n_mtp_req],
                mtp_req_anchors[0..n_mtp_req],
                mtp_req_ropes[0..n_mtp_req],
                mtp_batch_k,
                mtp_req_samplings[0..n_mtp_req],
                mtp_req_rngs[0..n_mtp_req],
                mtp_merged_win orelse .full,
                sess.batchVerifyNormedBuffer(),
                mtp_req_seed_rows[0..n_mtp_req],
                mtp_req_refreshes[0..n_mtp_req],
                mtp_out[0..n_mtp_req],
            );
            if (ok) {
                for (0..n_mtp_req) |mi| {
                    const bi = mtp_req_bi[mi];
                    const si = mtp_req_slots[mi];
                    const sl = &self.slots[si];
                    sl.mtp_deferred_seed_row = null;
                    sl.mtp_deferred_refresh.count = 0;
                    const max_take = @min(mtp_out[mi].len, slot_mtp_cap[bi]);
                    const is_g = (sl.req.sampling.mode == .greedy);
                    const k_take: usize = if (is_g) gblk: {
                        const min_p1: f32 = 0.15;
                        const min_cum: f32 = 0.06;
                        var cum_p: f32 = 1.0;
                        var kt: usize = 0;
                        for (0..max_take) |step| {
                            const p1 = mtp_out[mi].top1_probs[step];
                            if (step > 0 and (p1 < min_p1 or cum_p * p1 < min_cum)) break;
                            cum_p *= p1;
                            kt += 1;
                        }
                        break :gblk kt;
                    } else sl.mtp_ctrl.resolveStochasticVerifyKForContext(&mtp_out[mi], max_take, sess.batchSlotPos(si));
                    if (k_take > 0) {
                        @memcpy(verify_bufs[bi][1 .. 1 + k_take], mtp_out[mi].tokens[0..k_take]);
                        slot_k[bi] = k_take;
                        slot_used_mtp[bi] = true;
                        slot_mtp_res[bi] = mtp_out[mi];
                        slot_mtp_res[bi].len = k_take;
                    }
                }
            }
        }

        // 2. Pack verification slices and run ONE 64-layer batched target pass!
        var tok_slices: [MAX_BATCH_SLOTS][]const u32 = undefined;
        var row_offs: [MAX_BATCH_SLOTS]usize = undefined;
        var total_m: usize = 0;
        for (0..b_len) |bi| {
            row_offs[bi] = total_m;
            const m_b = 1 + slot_k[bi];
            tok_slices[bi] = verify_bufs[bi][0..m_b];
            total_m += m_b;
            self.engine.total_spec_proposed += slot_k[bi];
        }

        // Detect uniform GPU-eligible stochastic verify across all active batch slots
        // (eliminates up to 63.6 MB/step CPU FP32 logit scanning on concurrent creative/top_p batches!).
        var batch_gpu_mode: enum { greedy, topk, topk_stats, logits } = if (all_fast_greedy) .greedy else .logits;
        var batch_gpu_topk_k: usize = 0;
        var batch_gpu_temp: f32 = 1.0;
        if (!all_fast_greedy) {
            const Hyb = qwen38.Qwen38HybridPhotonSession;
            var all_topk_ok = true;
            var all_stats_ok = true;
            var first_temp: ?f32 = null;
            var max_explicit_k: usize = 0;
            for (0..b_len) |bi| {
                const sl = &self.slots[slot_ids[bi]];
                const sc = sl.req.sampling;
                if (sl.req.return_logprobs or !Q38pServeEngine.maskIsUnconstrained(sl.req.mask, vocab_size) or sc.mode == .greedy or sc.hasPenalties()) {
                    all_topk_ok = false;
                    all_stats_ok = false;
                    break;
                }
                const ek = sc.top_k orelse 0;
                if (ek >= 2 and ek <= Hyb.TOPK_SPLITV_MAX_K) {
                    if (ek > max_explicit_k) max_explicit_k = ek;
                    all_stats_ok = false;
                } else if (sc.top_k == null and (sc.top_p < 1.0 or sc.min_p > 0.0) and std.math.isFinite(sc.temperature) and sc.temperature > 0.0) {
                    all_topk_ok = false;
                    if (first_temp) |ft| {
                        if (ft != sc.temperature) all_stats_ok = false;
                    } else {
                        first_temp = sc.temperature;
                    }
                } else {
                    all_topk_ok = false;
                    all_stats_ok = false;
                    break;
                }
            }
            if (all_topk_ok and max_explicit_k >= 2) {
                batch_gpu_mode = .topk;
                batch_gpu_topk_k = max_explicit_k;
            } else if (all_stats_ok and first_temp != null) {
                batch_gpu_mode = .topk_stats;
                batch_gpu_topk_k = Hyb.TOPK_SPLITV_MAX_K;
                batch_gpu_temp = first_temp.?;
            }
        }

        var argmax_all: []const u32 = &.{};
        var logits_all: []const f32 = &.{};
        var topk_res_opt: ?qwen38.Qwen38HybridPhotonSession.VerifyTopKResult = null;
        var topk_stats_opt: ?qwen38.Qwen38HybridPhotonSession.VerifyTopKStatsResult = null;
        switch (batch_gpu_mode) {
            .greedy => {
                argmax_all = try sess.verifyBatchSlotsGreedy(slot_ids[0..b_len], tok_slices[0..b_len]);
            },
            .topk => {
                topk_res_opt = try sess.verifyBatchSlotsTopK(slot_ids[0..b_len], tok_slices[0..b_len], batch_gpu_topk_k);
            },
            .topk_stats => {
                topk_stats_opt = try sess.verifyBatchSlotsTopKWithSumExp(slot_ids[0..b_len], tok_slices[0..b_len], batch_gpu_topk_k, batch_gpu_temp);
            },
            .logits => {
                logits_all = try sess.verifyBatchSlots(slot_ids[0..b_len], tok_slices[0..b_len]);
            },
        }

        // 3. Per-slot verification, coalesced token emission, target rollback commit, and deferred tap/MTP tracking
        var ing_slots: [MAX_BATCH_SLOTS]usize = undefined;
        var ing_row_offs: [MAX_BATCH_SLOTS]usize = undefined;
        var ing_counts: [MAX_BATCH_SLOTS]usize = undefined;
        var n_ing: usize = 0;
        var fin_stops: [MAX_BATCH_SLOTS]?generation.StopReason = @splat(null);
        var fin_commits: [MAX_BATCH_SLOTS]usize = @splat(0);

        for (0..b_len) |bi| {
            const si = slot_ids[bi];
            const sl = &self.slots[si];
            const k_b = slot_k[bi];
            const ro = row_offs[bi];
            const m_b = 1 + k_b;

            var accepted: usize = 0;
            var bonus_tok: u32 = 0;
            var bonus_lp: ?generation.TokenLogprob = null;
            var penalties_already_recorded_drafts = false;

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
                } else if (k_b > 0 and slot_used_mtp[bi]) mblk: {
                    for (0..k_b) |j| {
                        const nl = slot_mtp_res[bi].topk_lens[j];
                        sparse_dists[j] = .{
                            .ids = slot_mtp_res[bi].topk_ids[j][0..nl],
                            .probs = slot_mtp_res[bi].topk_probs[j][0..nl],
                        };
                    }
                    break :mblk sparse_dists[0..k_b];
                } else null;
                const out = try speculative.verifySparseStochasticFromTopKWithSumExp(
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
                    sl.req.sampling,
                    if (k_b == 0) &sl.sampler.rng else &sl.spec_rng,
                );
                accepted = out.accepted_count;
                bonus_tok = out.next_token;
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
                } else if (k_b > 0 and slot_used_mtp[bi]) mblk: {
                    for (0..k_b) |j| {
                        const nl = slot_mtp_res[bi].topk_lens[j];
                        sparse_dists[j] = .{
                            .ids = slot_mtp_res[bi].topk_ids[j][0..nl],
                            .probs = slot_mtp_res[bi].topk_probs[j][0..nl],
                        };
                    }
                    break :mblk sparse_dists[0..k_b];
                } else null;
                const out = try speculative.verifySparseStochasticFromTopK(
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
                accepted = out.accepted_count;
                bonus_tok = out.next_token;
            } else {
                const slot_logits = logits_all[ro * vocab_size .. (ro + m_b) * vocab_size];
                if (k_b == 0) {
                    const sampled = try self.sampleSlotFromLogits(sl, slot_logits[0..vocab_size]);
                    bonus_tok = sampled.tok;
                    bonus_lp = sampled.lp;
                } else {
                    const is_g = (sl.req.sampling.mode == .greedy);
                    const has_pen = sl.req.sampling.hasPenalties();
                    if (is_g and !has_pen) {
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
                        } else if (slot_used_mtp[bi]) mblk: {
                            for (0..k_b) |j| {
                                const nl = slot_mtp_res[bi].topk_lens[j];
                                sparse_dists[j] = .{
                                    .ids = slot_mtp_res[bi].topk_ids[j][0..nl],
                                    .probs = slot_mtp_res[bi].topk_probs[j][0..nl],
                                };
                            }
                            break :mblk sparse_dists[0..k_b];
                        } else null;
                        const out = try self.engine.verifyOnCpuLogits(
                            verify_bufs[bi][1 .. 1 + k_b],
                            slot_logits,
                            vocab_size,
                            sl.req.sampling,
                            is_g,
                            has_pen,
                            false,
                            null,
                            sparse_opt,
                            &sl.penalty_state,
                            self.engine.logits_scratch,
                            &sl.spec_rng,
                        );
                        accepted = out.accepted_count;
                        bonus_tok = out.next_token;
                        penalties_already_recorded_drafts = has_pen;
                    }
                }
            }

            self.engine.total_spec_accepted += accepted;
            if (sl.suffix) |*suf| {
                if (k_b > 0 and !slot_used_df[bi] and !slot_used_mtp[bi]) {
                    suf.recordOutcome(k_b, accepted);
                }
            }
            if (slot_used_df[bi]) {
                sl.df_k_ctrl.recordVerifiedStep(slot_df_eff_dl[bi], k_b, accepted, slot_df_cap[bi]);
            }
            if (slot_used_mtp[bi]) {
                sl.mtp_ctrl.recordStep(k_b, accepted, slot_mtp_cap[bi]);
            }

            // Build coalesced emission burst (accepted drafts + bonus token, stopping early on EOS / limits)
            var burst_toks: [qwen38.Qwen38HybridPhotonSession.MAX_BATCH_VERIFY_M]u32 = undefined;
            var burst_lps: [qwen38.Qwen38HybridPhotonSession.MAX_BATCH_VERIFY_M]generation.TokenLogprob = undefined;
            var burst_len: usize = 0;
            var emitted_drafts: usize = 0;
            var stop_reason_opt: ?generation.StopReason = null;
            var hit_mask_constrained = false;

            for (0..accepted) |j| {
                const tok = verify_bufs[bi][1 + j];
                burst_toks[burst_len] = tok;
                burst_len += 1;
                emitted_drafts += 1;
                try self.observeEmittedToken(sl, tok, !penalties_already_recorded_drafts);
                if (isStopToken(sl.req, tok, sl.emitted + burst_len - 1)) {
                    stop_reason_opt = .eos;
                    break;
                }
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
            try sess.commitBatchSlotVerify(si, commit_n);
            try sl.committed_tokens.appendSlice(self.engine.allocator, verify_bufs[bi][0..commit_n]);

            if (stop_reason_opt == null and !hit_mask_constrained) {
                burst_toks[burst_len] = bonus_tok;
                if (bonus_lp) |lp| burst_lps[burst_len] = lp;
                burst_len += 1;
                try self.observeEmittedToken(sl, bonus_tok, true);
                if (isStopToken(sl.req, bonus_tok, sl.emitted + burst_len - 1)) {
                    stop_reason_opt = .eos;
                } else if (sl.emitted + burst_len >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.max_seq) {
                    stop_reason_opt = .max_tokens;
                }
            }

            try sl.req.emitter.pushBatch(
                burst_toks[0..burst_len],
                if (sl.req.return_logprobs and k_b == 0) burst_lps[0..burst_len] else null,
            );
            sl.emitted += burst_len;
            self.engine.total_tokens_emitted += burst_len;

            const mtp_acc = if (commit_n > 0) commit_n - 1 else 0;
            if (stop_reason_opt) |sr| {
                fin_stops[bi] = sr;
                fin_commits[bi] = commit_n;
                if (mtp_opt != null and sl.has_mtp_state) {
                    sl.mtp_deferred_seed_row = ro + mtp_acc;
                    sl.mtp_deferred_refresh.count = mtp_acc;
                    if (mtp_acc > 0) {
                        @memcpy(sl.mtp_deferred_refresh.tokens[0..mtp_acc], verify_bufs[bi][1 .. 1 + mtp_acc]);
                        sl.mtp_deferred_refresh.src_row_off = ro;
                        sl.mtp_deferred_refresh.base_rope_pos = slot_mtp_rope_base[bi] + 1;
                    }
                }
            } else {
                if (sl.has_df_state) {
                    ing_slots[n_ing] = si;
                    ing_row_offs[n_ing] = ro;
                    ing_counts[n_ing] = commit_n;
                    n_ing += 1;
                }
                if (mtp_opt != null) {
                    // Fold seed hidden + exact accepted KV refresh directly into next step's
                    // `draftBatchChainZeroDrift` CB -> eliminates the 3rd post-verify Blit CB!
                    sl.has_mtp_state = true;
                    sl.mtp_deferred_seed_row = ro + mtp_acc;
                    sl.mtp_deferred_refresh.count = mtp_acc;
                    if (mtp_acc > 0) {
                        @memcpy(sl.mtp_deferred_refresh.tokens[0..mtp_acc], verify_bufs[bi][1 .. 1 + mtp_acc]);
                        sl.mtp_deferred_refresh.src_row_off = ro;
                        sl.mtp_deferred_refresh.base_rope_pos = slot_mtp_rope_base[bi] + 1;
                    }
                }
            }
        }

        // Save decode-end prefix checkpoints for completed long batch slots BEFORE releasing them
        // so follow-up turns immediately reuse the entire prompt + response with 0 wasted re-prefill!
        for (0..b_len) |bi| {
            const sr = fin_stops[bi] orelse continue;
            const si = slot_ids[bi];
            const sl = &self.slots[si];
            if (sr != .cancelled and sl.committed_tokens.items.len >= 256) {
                if (df_opt) |df| {
                    if (sl.has_df_state and fin_commits[bi] > 0) {
                        if (sess.tap_hidden_buf) |*tb| {
                            df.ingestBatchTargetContextGpu(&.{si}, tb, &.{row_offs[bi]}, &.{fin_commits[bi]}) catch {};
                        }
                    }
                }
                self.saveBatchSlotPrefixCheckpoint(si, null) catch {};
            }
            finished_out[fin_count] = self.finishSlot(si, sr);
            fin_count += 1;
        }

        // 4. Defer committed target tap rows so the next step fuses ingest + draft into ONE GPU sync!
        if (df_opt != null and n_ing > 0) {
            @memcpy(self.pending_ing_slots[0..n_ing], ing_slots[0..n_ing]);
            @memcpy(self.pending_ing_row_offs[0..n_ing], ing_row_offs[0..n_ing]);
            @memcpy(self.pending_ing_counts[0..n_ing], ing_counts[0..n_ing]);
            self.pending_ing_n = n_ing;
        } else {
            self.pending_ing_n = 0;
        }

        return fin_count;
    }
};
