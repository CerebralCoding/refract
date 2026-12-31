const std = @import("std");
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");
const hint8_mod = @import("hint8.zig");
const weights_mod = @import("weights.zig");
const kernels_mod = @import("metal_kernels.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const ComputeEncoder = metal.ComputeEncoder;
const BytesBinding = metal.BytesBinding;
const Inkling2Config = config_mod.Inkling2Config;
const DSparkConfig = config_mod.DSparkConfig;
const Inkling2MetalWeights = weights_mod.Inkling2MetalWeights;
const DSparkWeights = weights_mod.DSparkWeights;
const Inkling2KernelLib = kernels_mod.Inkling2KernelLib;

const dspark_module = @This();

pub const MAX_DRAFT_TOKENS: usize = 15;
pub const MAX_DSPARK_SLOTS: usize = 4;

pub const BatchDraftSlotReq = struct {
    slot: usize,
    anchor_tok: u32,
    k: usize,
    // Optional fused deferred tap ingest from packed multi-slot verify `taps_buf` (ingest_m == 0 skips):
    ingest_row_off: usize = 0,
    ingest_m: usize = 0,
    ingest_start_pos: usize = 0,
};

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.UPTIME_RAW, &ts) != 0) return 0;
    const sec: u64 = if (ts.sec > 0) @intCast(ts.sec) else 0;
    const nsec: u64 = if (ts.nsec > 0) @intCast(ts.nsec) else 0;
    return sec * 1_000_000_000 + nsec;
}

/// Online cost-aware adaptive draft-length controller for single-CB GPU-resident DSpark.
/// Uses exact unbiased geometric MLE (`p_hat = ema_acc / ema_trials`) combined with per-position
/// discounted sufficient statistics (`ema_pos_acc[0..6] / ema_pos_trials[0..6]`, Empirical Bayes
/// shrunk toward `ema_p`) to evaluate exact expected emitted tokens
/// `1 + sum_{i=0}^{K-1} prod_{j=0}^{i} p_j` for every `K in 1..max_k` (including `K = 1`),
/// alongside per-`K` measured verify timings (`ema_verify_ns_by_k[1..7]`) and live
/// `(t_plain, t_block, t_markov_step, t_ingest)`.
pub const DSparkAdaptiveController = struct {
    const PendingKind = enum { none, plain, dspark };
    pub const MAX_TRACKED_K: usize = 7;
    pub const INITIAL_COOLOFF_PERIOD: usize = 2;
    pub const MAX_COOLOFF_PERIOD: usize = 6;
    const POS_PRIOR_WEIGHT: f64 = 2.0;
    const TAIL_POS_PRIOR_WEIGHT: f64 = 2.5;
    /// Linear SDPA scaling slope for `m=1` plain decode (`~64–70 ns` per context token on M5 Max).
    const PLAIN_NS_PER_CTX_TOK: f64 = 70.0;

    ema_plain_ns: f64 = 0.0,
    has_plain: bool = false,
    plain_is_inferred: bool = false,
    /// Last real (non-inferred) `m=1` plain decode timing & its context length, preserved across
    /// unrelated requests so warm requests skip the forced Step-2 `K=0` plain calibration step.
    prior_plain_ns: f64 = 0.0,
    prior_plain_ctx_len: usize = 0,
    current_ctx_len: usize = 0,
    ema_block_ns: f64 = 0.0,
    ema_markov_ns: f64 = 0.0,
    ema_ingest_ns: f64 = 0.0,
    ema_verify_ns: f64 = 0.0,
    ema_verify_m: f64 = 0.0,
    ema_verify_ns_by_k: [MAX_TRACKED_K + 1]f64 = @splat(0.0),
    has_verify_by_k: [MAX_TRACKED_K + 1]bool = @splat(false),
    /// Dimensionless hardware+kernel verify latency ratios `verify_ns(K) / plain_ns`, preserved
    /// across unrelated contexts as an accurate kernel-calibrated prior (overridden immediately
    /// once `has_verify_by_k[k]` is measured in the current context).
    ema_verify_ratio_by_k: [MAX_TRACKED_K + 1]f64 = @splat(0.0),
    has_verify_ratio_by_k: [MAX_TRACKED_K + 1]bool = @splat(false),
    has_dspark_sample: bool = false,
    last_draft_k: usize = 0,
    last_draft_ns: f64 = 0.0,
    last_draft_clean: bool = false,
    ema_acc: f64 = 1.65,
    ema_trials: f64 = 3.0,
    ema_p: f64 = 0.55,
    ema_pos_acc: [MAX_TRACKED_K]f64 = @splat(0.0),
    ema_pos_trials: [MAX_TRACKED_K]f64 = @splat(0.0),
    consecutive_full_hits: usize = 0,
    consecutive_zero_accepts: usize = 0,
    last_proposed_k: usize = 0,
    cooloff_remaining: usize = 0,
    cooloff_period: usize = INITIAL_COOLOFF_PERIOD,
    plain_steps_since_dspark: usize = 0,
    in_probe: bool = false,

    pending: PendingKind = .none,
    pending_k: usize = 0,
    pending_t0_ns: u64 = 0,
    /// When true (DFlash2 parallel block drafter), draft cost is nearly flat in K (~2.85 ms block
    /// + ~0.06 ms/tok marginal) rather than DSpark's linear Markov slope (~1.22 ms + 0.48 ms/tok).
    parallel_draft: bool = false,
    /// When true (target trunk is HINT8-PC), calibrate default verify ratios and draft priors to
    /// M5 Max HINT8-PC latencies (`plain ~10.5 ms`, `m=4 ~15.5 ms`, `m=8 ~18.8 ms`).
    target_is_hint8: bool = false,
    /// Active sampling timing profile (`false` = greedy argmax, `true` = stochastic topk_sumexp).
    /// Switching modes swaps `alt_timings` so greedy and creative maintain independent, clean calibrations.
    stochastic_mode: bool = false,
    alt_timings: SavedTimingProfile = .{},

    const SavedTimingProfile = struct {
        ema_plain_ns: f64 = 0.0,
        has_plain: bool = false,
        plain_is_inferred: bool = false,
        prior_plain_ns: f64 = 0.0,
        prior_plain_ctx_len: usize = 0,
        ema_verify_ns: f64 = 0.0,
        ema_verify_m: f64 = 0.0,
        ema_verify_ns_by_k: [MAX_TRACKED_K + 1]f64 = @splat(0.0),
        has_verify_by_k: [MAX_TRACKED_K + 1]bool = @splat(false),
        ema_verify_ratio_by_k: [MAX_TRACKED_K + 1]f64 = @splat(0.0),
        has_verify_ratio_by_k: [MAX_TRACKED_K + 1]bool = @splat(false),
        has_dspark_sample: bool = false,
    };

    pub fn setSamplingMode(self: *DSparkAdaptiveController, is_stochastic: bool) void {
        if (self.stochastic_mode == is_stochastic) return;
        const cur = SavedTimingProfile{
            .ema_plain_ns = self.ema_plain_ns,
            .has_plain = self.has_plain,
            .plain_is_inferred = self.plain_is_inferred,
            .prior_plain_ns = self.prior_plain_ns,
            .prior_plain_ctx_len = self.prior_plain_ctx_len,
            .ema_verify_ns = self.ema_verify_ns,
            .ema_verify_m = self.ema_verify_m,
            .ema_verify_ns_by_k = self.ema_verify_ns_by_k,
            .has_verify_by_k = self.has_verify_by_k,
            .ema_verify_ratio_by_k = self.ema_verify_ratio_by_k,
            .has_verify_ratio_by_k = self.has_verify_ratio_by_k,
            .has_dspark_sample = self.has_dspark_sample,
        };
        const next = self.alt_timings;
        self.alt_timings = cur;
        self.ema_plain_ns = next.ema_plain_ns;
        self.has_plain = next.has_plain;
        self.plain_is_inferred = next.plain_is_inferred;
        self.prior_plain_ns = next.prior_plain_ns;
        self.prior_plain_ctx_len = next.prior_plain_ctx_len;
        self.ema_verify_ns = next.ema_verify_ns;
        self.ema_verify_m = next.ema_verify_m;
        self.ema_verify_ns_by_k = next.ema_verify_ns_by_k;
        self.has_verify_by_k = next.has_verify_by_k;
        self.ema_verify_ratio_by_k = next.ema_verify_ratio_by_k;
        self.has_verify_ratio_by_k = next.has_verify_ratio_by_k;
        self.has_dspark_sample = next.has_dspark_sample;
        self.stochastic_mode = is_stochastic;
    }

    pub fn reset(self: *DSparkAdaptiveController) void {
        const par = self.parallel_draft;
        const h8 = self.target_is_hint8;
        self.* = .{ .parallel_draft = par, .target_is_hint8 = h8 };
    }

    /// Resets prompt-specific acceptance & cooloff state for a new prefix-cached turn while
    /// preserving live calibrated GPU timing measurements (`ema_plain_ns`, `ema_block_ns`,
    /// `ema_markov_ns`, `ema_verify_ns_by_k`, `ema_ingest_ns`).
    pub fn resetAcceptanceKeepTimings(self: *DSparkAdaptiveController) void {
        self.ema_acc = 1.65;
        self.ema_trials = 3.0;
        self.ema_p = 0.55;
        self.ema_pos_acc = @splat(0.0);
        self.ema_pos_trials = @splat(0.0);
        self.consecutive_full_hits = 0;
        self.consecutive_zero_accepts = 0;
        self.last_proposed_k = 0;
        self.cooloff_remaining = 0;
        self.cooloff_period = INITIAL_COOLOFF_PERIOD;
        self.plain_steps_since_dspark = 0;
        self.in_probe = false;
        self.pending = .none;
        self.pending_k = 0;
    }

    /// Resets context-dependent verify/plain/block timings and acceptance for an unrelated new
    /// request while preserving truly hardware-constant calibrations (`ema_markov_ns`, `ema_ingest_ns`,
    /// dimensionless `ema_verify_ratio_by_k`, and `(prior_plain_ns, prior_plain_ctx_len)` for
    /// linear SDPA plain-decode scaling on warm requests). Clearing `ema_block_ns` / `last_draft_k` /
    /// `last_draft_ns` prevents cross-context `dspark_sdpa` latency from corrupting the 2-point
    /// draft secant when switching between long (~10k) and short (~250) prompts.
    pub fn resetForNewContextKeepDraftTimings(self: *DSparkAdaptiveController) void {
        const mkv = self.ema_markov_ns;
        const ing = self.ema_ingest_ns;
        const ratios = self.ema_verify_ratio_by_k;
        const has_ratios = self.has_verify_ratio_by_k;
        const p_plain = if (self.has_plain and !self.plain_is_inferred and self.ema_plain_ns > 0.0)
            self.ema_plain_ns
        else
            self.prior_plain_ns;
        const p_ctx = if (self.has_plain and !self.plain_is_inferred and self.ema_plain_ns > 0.0)
            self.current_ctx_len
        else
            self.prior_plain_ctx_len;
        const par = self.parallel_draft;
        const h8 = self.target_is_hint8;
        const stoch = self.stochastic_mode;
        var alt = self.alt_timings;
        // Clear context-specific fields in saved alternate profile while keeping its hardware priors.
        if (alt.has_plain and !alt.plain_is_inferred and alt.ema_plain_ns > 0.0) {
            alt.prior_plain_ns = alt.ema_plain_ns;
            alt.prior_plain_ctx_len = self.current_ctx_len;
        }
        alt.ema_plain_ns = 0.0;
        alt.has_plain = false;
        alt.plain_is_inferred = false;
        alt.ema_verify_ns = 0.0;
        alt.ema_verify_m = 0.0;
        alt.ema_verify_ns_by_k = @splat(0.0);
        alt.has_verify_by_k = @splat(false);
        alt.has_dspark_sample = false;
        self.* = .{
            .prior_plain_ns = p_plain,
            .prior_plain_ctx_len = p_ctx,
            .ema_markov_ns = mkv,
            .ema_ingest_ns = ing,
            .ema_verify_ratio_by_k = ratios,
            .has_verify_ratio_by_k = has_ratios,
            .parallel_draft = par,
            .target_is_hint8 = h8,
            .stochastic_mode = stoch,
            .alt_timings = alt,
        };
    }

    fn expectedAcceptedForP(p_in: f64, k: usize) f64 {
        if (k == 0) return 0.0;
        const p = std.math.clamp(p_in, 0.01, 0.995);
        return p * (1.0 - std.math.pow(f64, p, @floatFromInt(k))) / (1.0 - p);
    }

    /// Empirical Bayes continuation probability `P(accept j | accept 0..j-1)` pooled across
    /// observed continuation slots `j >= 1`.
    fn continuationPrior(self: *const DSparkAdaptiveController) f64 {
        const base_p = std.math.clamp(self.ema_p, 0.02, 0.995);
        var acc_sum: f64 = 0.0;
        var tri_sum: f64 = 0.0;
        for (1..MAX_TRACKED_K) |j| {
            acc_sum += self.ema_pos_acc[j];
            tri_sum += self.ema_pos_trials[j];
        }
        if (tri_sum <= 0.0) return base_p;
        return std.math.clamp((acc_sum + 2.5 * base_p) / (tri_sum + 2.5), 0.02, 0.995);
    }

    /// Hierarchical deep-tail continuation prior pooled over `j = 2..6` only (shrunk toward
    /// `continuationPrior()`). Lifts `p2..p6` cleanly to true real-text rates (`74–89%` on `499t`,
    /// `2.0k`, `4.1k`) without letting 1–2 normal boundary rejections at `pos = 2` (`tri_sum < 4.0`)
    /// poison unobserved slots `3..6` below `continuationPrior()`.
    fn tailPrior(self: *const DSparkAdaptiveController) f64 {
        const cont_p = self.continuationPrior();
        var acc_sum: f64 = 0.0;
        var tri_sum: f64 = 0.0;
        for (2..MAX_TRACKED_K) |j| {
            acc_sum += self.ema_pos_acc[j];
            tri_sum += self.ema_pos_trials[j];
        }
        if (tri_sum <= 0.0) return cont_p;
        const raw = std.math.clamp((acc_sum + 3.0 * cont_p) / (tri_sum + 3.0), 0.02, 0.995);
        if (raw < cont_p and tri_sum < 4.0) return cont_p;
        return raw;
    }

    fn tailTrialsTotal(self: *const DSparkAdaptiveController) f64 {
        var tri_sum: f64 = 0.0;
        for (2..MAX_TRACKED_K) |j| {
            tri_sum += self.ema_pos_trials[j];
        }
        return tri_sum;
    }

    /// Conditional acceptance probability `P(accept slot pos | slots 0..pos-1 accepted)` using
    /// hierarchical Empirical Bayes shrinkage: slot 0 -> `ema_p`, slot 1 -> `continuationPrior()`,
    /// and deep tail slots `2..6` -> `tailPrior()`.
    pub fn posAcceptProb(self: *const DSparkAdaptiveController, pos: usize) f64 {
        const prior = if (pos == 0)
            std.math.clamp(self.ema_p, 0.02, 0.995)
        else if (pos == 1)
            self.continuationPrior()
        else
            self.tailPrior();
        if (pos >= MAX_TRACKED_K) return prior;
        const t = self.ema_pos_trials[pos];
        if (t <= 0.0) return prior;
        const w: f64 = if (pos == 0)
            @max(0.5, POS_PRIOR_WEIGHT - 0.35 * t)
        else if (pos == 1)
            POS_PRIOR_WEIGHT
        else if (t < 2.0)
            4.0
        else
            TAIL_POS_PRIOR_WEIGHT;
        return std.math.clamp((self.ema_pos_acc[pos] + w * prior) / (t + w), 0.02, 0.995);
    }

    /// Exact expected accepted draft tokens `sum_{i=0}^{k-1} prod_{j=0}^{i} p_j`.
    pub fn expectedAccepted(self: *const DSparkAdaptiveController, k: usize) f64 {
        if (k == 0) return 0.0;
        var sum: f64 = 0.0;
        var survival: f64 = 1.0;
        for (0..k) |j| {
            survival *= self.posAcceptProb(j);
            sum += survival;
        }
        return sum;
    }

    /// Optimistic expected accepted draft tokens for right-censored `K` selection: adds a
    /// bounded bootstrap bonus to tail slots (`j >= 2`) ONLY while total deep-tail evidence is
    /// censored (`tailTrialsTotal() < 3.0`), `p_0 >= 0.48`, and continuation `min(ema_p, p_1) > 0.50`.
    /// Stays strictly zero on falling/low `novel` (`p_1 < 0.50` or `p_0 < 0.48`) and vanishes
    /// cleanly to `0.0` once real deep-tail data accumulates.
    fn expectedAcceptedForSearch(self: *const DSparkAdaptiveController, k: usize) f64 {
        if (k == 0) return 0.0;
        const p0 = self.posAcceptProb(0);
        const p1 = self.posAcceptProb(1);
        const p_cont = @min(self.ema_p, p1);
        const ucb_gate = if (p0 >= 0.48)
            std.math.clamp((p_cont - 0.50) / 0.12, 0.0, 1.0)
        else
            0.0;
        const tail_tri = self.tailTrialsTotal();
        const tail_win: f64 = if (self.parallel_draft) 3.5 else 2.5;
        const censored_frac = 1.0 - std.math.clamp(tail_tri / tail_win, 0.0, 1.0);

        var sum: f64 = 0.0;
        var survival: f64 = 1.0;
        for (0..k) |j| {
            var pj = self.posAcceptProb(j);
            if (j >= 2 and ucb_gate > 0.0 and censored_frac > 0.0) {
                pj = @min(0.92, pj + ucb_gate * 0.12 * censored_frac);
            }
            survival *= pj;
            sum += survival;
        }
        return sum;
    }

    fn estimateDraftNs(self: *const DSparkAdaptiveController, k: usize) f64 {
        if (k == 0) return 0.0;
        const kf: f64 = @floatFromInt(k);
        if (self.parallel_draft) {
            const def_blk: f64 = if (self.target_is_hint8) 1_650_000.0 else 2_850_000.0;
            const def_mkv: f64 = if (self.target_is_hint8) 35_000.0 else 60_000.0;
            if (self.ema_block_ns > 0.0 or self.ema_markov_ns > 0.0) {
                const blk = if (self.ema_block_ns > 0.0) self.ema_block_ns else def_blk;
                const mkv = if (self.ema_markov_ns > 0.0) self.ema_markov_ns else def_mkv;
                return blk + kf * mkv;
            }
            return def_blk + kf * def_mkv;
        }
        const def_blk: f64 = if (self.target_is_hint8) 1_050_000.0 else 1_220_000.0;
        const def_mkv: f64 = if (self.target_is_hint8) 750_000.0 else 480_000.0;
        if (self.ema_block_ns > 0.0 or self.ema_markov_ns > 0.0) {
            const blk = if (self.ema_block_ns > 0.0) self.ema_block_ns else def_blk;
            const mkv = if (self.ema_markov_ns > 0.0) self.ema_markov_ns else def_mkv;
            return blk + kf * mkv;
        }
        return def_blk + kf * def_mkv;
    }

    /// Sublinear active-expert scaling for 128-expert top-8 MoE at `m = 1 + k`, calibrated to
    /// M5 Max BF16 verify timings (`plain=13.86 ms`, `m=2: 16.16`, `m=3: 17.69`, `m=4: 19.26`,
    /// `m=5: 21.04`, `m=6: 24.07`, `m=8: 26.50 ms`), keeping `K=1..4` accurate without false cooloffs.
    fn moeExtraUniqueFrac(k: usize) f64 {
        return 1.0 - std.math.pow(f64, 0.90, @floatFromInt(k));
    }

    /// M5 Max calibrated default `verify_ns(k) / plain_ns` prior before per-`K` measurements exist.
    fn defaultVerifyRatio(k: usize) f64 {
        if (k == 0) return 1.0;
        const u_max = moeExtraUniqueFrac(MAX_TRACKED_K);
        const u_k = moeExtraUniqueFrac(k);
        return 1.0 + 0.94 * (u_k / u_max);
    }

    fn defaultVerifyRatioFor(self: *const DSparkAdaptiveController, k: usize) f64 {
        if (k == 0) return 1.0;
        const u_max = moeExtraUniqueFrac(MAX_TRACKED_K);
        const u_k = moeExtraUniqueFrac(k);
        const max_extra: f64 = if (self.target_is_hint8) 0.72 else 0.94;
        return 1.0 + max_extra * (u_k / u_max);
    }

    /// Physical hardware lower bound on `verify_ns(k) / plain_ns`; an observed verify timing below
    /// `ctx_plain * minPlausibleVerifyRatio(k)` proves `prior_plain_ns` is stale/poisoned (e.g.
    /// from an earlier stochastic conformance burst or cold CB compile).
    fn minPlausibleVerifyRatio(k: usize) f64 {
        if (k == 0) return 1.0;
        return 1.03 + 0.04 * @as(f64, @floatFromInt(@min(k, MAX_TRACKED_K)));
    }

    fn expectedPlainNsForCurrentCtx(self: *const DSparkAdaptiveController) ?f64 {
        if (self.prior_plain_ns <= 0.0) return null;
        const d_ctx: f64 = @as(f64, @floatFromInt(self.current_ctx_len)) -
            @as(f64, @floatFromInt(self.prior_plain_ctx_len));
        return std.math.clamp(
            self.prior_plain_ns + d_ctx * PLAIN_NS_PER_CTX_TOK,
            self.prior_plain_ns * 0.70,
            self.prior_plain_ns * 1.50,
        );
    }

    /// Updates dimensionless cross-request verify ratio for `k` while maintaining isotonic
    /// (monotonically non-decreasing) consistency across `1..MAX_TRACKED_K` so a single transient
    /// contention spike at `k` never permanently bans `k` in subsequent requests.
    fn updateVerifyRatio(self: *DSparkAdaptiveController, k: usize, raw_ratio: f64, alpha: f64) void {
        if (k == 0 or k > MAX_TRACKED_K) return;
        const r = std.math.clamp(raw_ratio, 1.02, 2.80);
        if (self.has_verify_ratio_by_k[k]) {
            const old = self.ema_verify_ratio_by_k[k];
            const clamped = std.math.clamp(r, old * 0.70, old * 1.35);
            // Fast downward self-correction if stale ratio was inflated above true fast greedy ratio.
            const eff_alpha: f64 = if (clamped < old * 0.88) @max(alpha, 0.25) else alpha;
            self.ema_verify_ratio_by_k[k] = (1.0 - eff_alpha) * old + eff_alpha * clamped;
        } else {
            self.ema_verify_ratio_by_k[k] = r;
            self.has_verify_ratio_by_k[k] = true;
        }
        // Clamp `ratio[k]` against any known larger `j > k` and pull down any stale smaller `j < k`.
        var hi_bound: f64 = std.math.inf(f64);
        if (k < MAX_TRACKED_K) {
            for (k + 1..MAX_TRACKED_K + 1) |j| {
                if (self.has_verify_ratio_by_k[j]) {
                    hi_bound = @min(hi_bound, self.ema_verify_ratio_by_k[j]);
                }
            }
        }
        if (self.ema_verify_ratio_by_k[k] > hi_bound) {
            self.ema_verify_ratio_by_k[k] = hi_bound;
        }
        var j: usize = k;
        while (j > 1) {
            j -= 1;
            if (self.has_verify_ratio_by_k[j] and self.ema_verify_ratio_by_k[j] > self.ema_verify_ratio_by_k[k]) {
                self.ema_verify_ratio_by_k[j] = self.ema_verify_ratio_by_k[k];
            }
        }
    }

    pub fn estimateVerifyNs(self: *const DSparkAdaptiveController, k: usize) f64 {
        if (k == 0) return self.ema_plain_ns;
        if (k <= MAX_TRACKED_K and self.has_verify_by_k[k]) {
            return self.ema_verify_ns_by_k[k];
        }

        // 1. Prefer CURRENT-CONTEXT bracketed measurements (`has_verify_by_k[k_lo]` and
        //    `has_verify_by_k[k_hi]`) over stale cross-request `ema_verify_ratio_by_k`!
        //    Prevents cross-context ratio kinks (e.g. `rat[3]=1.40` from 10k ctx vs stale
        //    `rat[4]=1.66` from 265 ctx) from creating a fake brick wall at `K=4..5`!
        var cur_lo: usize = 0;
        var cur_y_lo: f64 = self.ema_plain_ns;
        if (k > 1) {
            var i: usize = @min(k - 1, MAX_TRACKED_K);
            while (i >= 1) : (i -= 1) {
                if (self.has_verify_by_k[i]) {
                    cur_lo = i;
                    cur_y_lo = self.ema_verify_ns_by_k[i];
                    break;
                }
            }
        }
        var cur_hi: usize = 0;
        var cur_y_hi: f64 = std.math.inf(f64);
        if (k < MAX_TRACKED_K) {
            for (k + 1..MAX_TRACKED_K + 1) |j| {
                if (self.has_verify_by_k[j] and self.ema_verify_ns_by_k[j] < cur_y_hi) {
                    cur_hi = j;
                    cur_y_hi = self.ema_verify_ns_by_k[j];
                }
            }
        }
        if (cur_lo > 0 and cur_hi > 0) {
            if (cur_y_hi <= cur_y_lo) return cur_y_lo;
            const u_lo = moeExtraUniqueFrac(cur_lo);
            const u_hi = moeExtraUniqueFrac(cur_hi);
            const u_k = moeExtraUniqueFrac(k);
            const frac: f64 = if (u_hi > u_lo)
                (u_k - u_lo) / (u_hi - u_lo)
            else
                @as(f64, @floatFromInt(k - cur_lo)) / @as(f64, @floatFromInt(cur_hi - cur_lo));
            return cur_y_lo + frac * (cur_y_hi - cur_y_lo);
        }

        // 2. When `k` is bracketed between `(0, ema_plain_ns)` and a current-context upper anchor
        //    `cur_hi` (e.g. Step-1 `K=7`), interpolate smoothly using `moeExtraUniqueFrac` (blending
        //    shape-normalized cross-request ratios only when they don't introduce non-concave cliffs).
        if (cur_lo == 0 and cur_hi > 0 and self.ema_plain_ns > 0.0) {
            if (cur_y_hi <= self.ema_plain_ns) return self.ema_plain_ns;
            const u_hi = moeExtraUniqueFrac(cur_hi);
            const u_k = moeExtraUniqueFrac(k);
            const frac_moe = if (u_hi > 0.0) u_k / u_hi else @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(cur_hi));
            var frac = frac_moe;
            if (k <= MAX_TRACKED_K and self.has_verify_ratio_by_k[k] and self.has_verify_ratio_by_k[cur_hi]) {
                const r_hi = self.ema_verify_ratio_by_k[cur_hi] - 1.0;
                const r_k = self.ema_verify_ratio_by_k[k] - 1.0;
                if (r_hi > 0.15 and r_k > 0.0 and r_k <= r_hi) {
                    const frac_rat = std.math.clamp(r_k / r_hi, frac_moe * 0.80, @min(1.0, frac_moe * 1.20));
                    frac = 0.50 * frac_moe + 0.50 * frac_rat;
                }
            }
            return self.ema_plain_ns + frac * (cur_y_hi - self.ema_plain_ns);
        }

        // 3. Fallback to cross-request dimensionless ratio when no current-context upper anchor exists.
        if (k <= MAX_TRACKED_K and self.has_verify_ratio_by_k[k] and self.ema_plain_ns > 0.0) {
            var est = self.ema_plain_ns * self.ema_verify_ratio_by_k[k];
            if (cur_lo > 0 and est < cur_y_lo) est = cur_y_lo;
            return est;
        }

        // Find nearest known lower bound `(k_lo < k)` anchored at `(0, ema_plain_ns)`,
        // using current-context measurements first and calibrated dimensionless ratios as fallback.
        var k_lo: usize = cur_lo;
        var y_lo: f64 = cur_y_lo;
        if (k_lo == 0 and k > 1) {
            var i: usize = @min(k - 1, MAX_TRACKED_K);
            while (i >= 1) : (i -= 1) {
                if (self.has_verify_ratio_by_k[i] and self.ema_plain_ns > 0.0) {
                    k_lo = i;
                    y_lo = self.ema_plain_ns * self.ema_verify_ratio_by_k[i];
                    break;
                }
            }
        }

        var k_hi: usize = 0;
        var y_hi: f64 = std.math.inf(f64);
        if (k < MAX_TRACKED_K) {
            for (k + 1..MAX_TRACKED_K + 1) |j| {
                if (self.has_verify_ratio_by_k[j] and self.ema_plain_ns > 0.0) {
                    const yj = self.ema_plain_ns * self.ema_verify_ratio_by_k[j];
                    if (yj < y_hi) {
                        k_hi = j;
                        y_hi = yj;
                    }
                }
            }
        }

        if (k_hi > 0) {
            if (y_hi <= y_lo) return y_lo;
            const u_lo = if (k_lo == 0) 0.0 else moeExtraUniqueFrac(k_lo);
            const u_hi = moeExtraUniqueFrac(k_hi);
            const u_k = moeExtraUniqueFrac(k);
            const frac: f64 = if (u_hi > u_lo)
                (u_k - u_lo) / (u_hi - u_lo)
            else
                @as(f64, @floatFromInt(k - k_lo)) / @as(f64, @floatFromInt(k_hi - k_lo));
            return y_lo + frac * (y_hi - y_lo);
        }

        // Extrapolate upward from `(0, ema_plain_ns)` through `(k_lo, y_lo)` using sublinear MoE scaling.
        if (k_lo > 0 and self.ema_plain_ns > 0.0) {
            const delta_lo = @max(0.0, y_lo - self.ema_plain_ns);
            const u_lo = moeExtraUniqueFrac(k_lo);
            const u_k = moeExtraUniqueFrac(k);
            return self.ema_plain_ns + delta_lo * (u_k / u_lo);
        }

        // Wave 11 calibrated hardware prior scaled to `ema_plain_ns`
        // (`plain=11.2 ms` -> `m=2: 14.06, m=4: 18.18, m=8: 22.51 ms`).
        return self.ema_plain_ns * self.defaultVerifyRatioFor(k);
    }

    fn computeOptimalKForScalarP(self: *const DSparkAdaptiveController, max_k: usize, p_eval: f64, require_beat_plain: bool) usize {
        if (max_k == 0 or self.ema_plain_ns <= 0.0) return 0;

        var best_k: usize = 0;
        var best_ns_per_tok: f64 = if (require_beat_plain)
            self.ema_plain_ns
        else
            std.math.inf(f64);

        for (1..max_k + 1) |k| {
            const emitted = 1.0 + expectedAcceptedForP(p_eval, k);
            const verify_est = self.estimateVerifyNs(k);
            const draft_est = self.estimateDraftNs(k);
            const step_ns = draft_est + verify_est + self.ema_ingest_ns;
            const ns_per_tok = step_ns / emitted;
            if (ns_per_tok < best_ns_per_tok) {
                best_ns_per_tok = ns_per_tok;
                best_k = k;
            }
        }
        return best_k;
    }

    fn computeOptimalK(self: *const DSparkAdaptiveController, max_k: usize) usize {
        if (max_k == 0 or self.ema_plain_ns <= 0.0) return 0;

        var best_k: usize = 0;
        // `ema_plain_ns` already includes fused `encodeIngestTaps`; keep a tight 2% hysteresis
        // so deeply low-`p_0` `novel` (`< 0.37`) drops swiftly to Wave 11's fast `~89 tok/s` `m=1`
        // while preventing binomial dips on `real_novel` (`p_0 ~ 0.53`) / `short` from over-cooling.
        var best_ns_per_tok: f64 = self.ema_plain_ns * 1.02;

        for (1..max_k + 1) |k| {
            const emitted = 1.0 + self.expectedAcceptedForSearch(k);
            const verify_est = self.estimateVerifyNs(k);
            const draft_est = self.estimateDraftNs(k);
            const step_ns = draft_est + verify_est + self.ema_ingest_ns;
            const ns_per_tok = step_ns / emitted;
            // On parallel DFlash2 (flat draft cost), when a larger K with censored tail evidence
            // (`ema_pos_trials[k - 1] < 2.0`) is within 1.5% predicted cost, prefer uncensoring it
            // so high-accept streams (`~500 / 4K` greedy) capture full K=6..7 runs!
            const parallel_uncensor_tie = self.parallel_draft and best_k >= 2 and k > best_k and
                (k - 1 < MAX_TRACKED_K and self.ema_pos_trials[k - 1] < 2.0) and
                self.ema_p >= 0.56 and self.posAcceptProb(0) >= 0.54 and
                ns_per_tok <= best_ns_per_tok * 1.015;
            if (ns_per_tok < best_ns_per_tok or parallel_uncensor_tie) {
                if (ns_per_tok < best_ns_per_tok) best_ns_per_tok = ns_per_tok;
                best_k = k;
            }
        }

        // Escape censored-tail K=1..5 stickiness when the next slot `best_k` has stale/censored
        // evidence (`ema_pos_trials[best_k] < thresh`): avoids spamming wasted high-K probes on
        // low-accept prompts while immediately breaking out of genuine censoring on DFlash2/DSpark.
        const censor_thresh: f64 = if (self.parallel_draft) 2.2 else 1.5;
        const next_slot_censored = (best_k < MAX_TRACKED_K and
            (self.ema_pos_trials[best_k] < censor_thresh or (self.parallel_draft and self.consecutive_full_hits >= 2)));
        const need_hits: usize = if (best_k <= 2 and self.ema_p >= 0.58 and self.posAcceptProb(0) >= 0.54)
            1
        else if (self.parallel_draft and best_k <= 5 and self.ema_p >= 0.58 and self.posAcceptProb(0) >= 0.54)
            1
        else
            2;
        if (best_k > 0 and best_k <= self.last_proposed_k and best_k < max_k and
            next_slot_censored and
            self.consecutive_full_hits >= need_hits and self.ema_p >= 0.45)
        {
            const start_k: usize = if (best_k == 1 and max_k >= 3 and self.ema_p >= 0.60 and self.posAcceptProb(1) >= 0.55)
                3
            else if (best_k == 2 and max_k >= 4 and self.ema_p >= 0.68)
                4
            else if (self.parallel_draft and best_k >= 3 and self.ema_p >= 0.64)
                @min(max_k, best_k + 2)
            else
                best_k + 1;
            const search_hi: usize = if (!self.parallel_draft and best_k >= 3 and self.ema_p < 0.72 and
                !(self.has_verify_by_k[max_k] and self.has_verify_by_k[start_k] and self.ema_verify_ns_by_k[max_k] < self.ema_verify_ns_by_k[start_k]))
                @min(max_k, best_k + 2)
            else
                max_k;
            var exp_best_k: usize = start_k;
            var exp_best_ns: f64 = std.math.inf(f64);
            for (start_k..search_hi + 1) |k| {
                const emitted = 1.0 + self.expectedAcceptedForSearch(k);
                const step_ns = self.estimateDraftNs(k) + self.estimateVerifyNs(k) + self.ema_ingest_ns;
                const ns_per_tok = step_ns / emitted;
                if (ns_per_tok < exp_best_ns) {
                    exp_best_ns = ns_per_tok;
                    exp_best_k = k;
                }
            }
            best_k = exp_best_k;
        }
        return best_k;
    }

    /// Cost-aware per-slot draft-length recommendation for `B = 2..4` batched speculative decode.
    /// Amortizes the shared batched verify cost across `batch_size` concurrent streams and models
    /// each slot's marginal draft + verify row cost so high-acceptance streams draft `K=4..5` on
    /// `B=2` (and `K=2..3` on `B=3..4`) while low-acceptance streams stay tight at `K=1..2`.
    pub fn recommendedBatchDraftLen(self: *const DSparkAdaptiveController, max_k: usize, batch_size: usize) usize {
        if (max_k == 0) return 0;
        if (batch_size <= 1) return self.recommendedDraftLen(max_k);
        if (self.parallel_draft) {
            if (!self.has_dspark_sample) {
                return switch (batch_size) {
                    2 => @min(max_k, 7),
                    3 => @min(max_k, 4),
                    4 => @min(max_k, 3),
                    else => @min(max_k, 2),
                };
            }
            const b_f: f64 = @floatFromInt(batch_size);
            const blk_ns: f64 = if (self.ema_block_ns > 0.0) self.ema_block_ns else 2_000_000.0;
            // Shared-weight batched DFlash2 amortizes BOTH 379 MB DFlash2 body + verify across all B slots;
            // marginal cost per extra draft row is near-zero in DFlash2 (~0.04 ms) + ~0.85 ms verify.
            const base_ns: f64 = (blk_ns + 18_500_000.0 + 2_200_000.0 * b_f) / b_f;
            const marg_ns: f64 = 880_000.0;

            var best_k: usize = 1;
            var best_ns_per_tok: f64 = std.math.inf(f64);
            for (1..max_k + 1) |k| {
                const emitted = 1.0 + self.expectedAcceptedForSearch(k);
                const step_ns = base_ns + @as(f64, @floatFromInt(k)) * marg_ns;
                const ns_per_tok = step_ns / emitted;
                if (ns_per_tok < best_ns_per_tok) {
                    best_ns_per_tok = ns_per_tok;
                    best_k = k;
                }
            }
            if (best_k <= self.last_proposed_k and best_k < max_k and
                self.consecutive_full_hits >= 1 and self.ema_p >= 0.45)
            {
                best_k = @min(max_k, best_k + 1);
            }
            return best_k;
        }
        if (!self.has_dspark_sample) {
            return if (batch_size == 2) @min(max_k, 4) else @min(max_k, 3);
        }

        const b_f: f64 = @floatFromInt(batch_size);
        const mkv_ns: f64 = if (self.ema_markov_ns > 0.0) self.ema_markov_ns else 480_000.0;
        const blk_ns: f64 = if (self.ema_block_ns > 0.0) self.ema_block_ns else 1_220_000.0;
        // Amortized per-slot verify base (Wave 11 split MoE) + per-slot DSpark block cost,
        // plus marginal Markov + batched verify row cost (~1.05 ms/extra draft row).
        const base_ns: f64 = blk_ns + (20_000_000.0 + 3_200_000.0 * b_f) / b_f;
        const marg_ns: f64 = mkv_ns + 1_050_000.0;

        var best_k: usize = 1;
        var best_ns_per_tok: f64 = std.math.inf(f64);
        for (1..max_k + 1) |k| {
            const emitted = 1.0 + self.expectedAccepted(k);
            const step_ns = base_ns + @as(f64, @floatFromInt(k)) * marg_ns;
            const ns_per_tok = step_ns / emitted;
            if (ns_per_tok < best_ns_per_tok) {
                best_ns_per_tok = ns_per_tok;
                best_k = k;
            }
        }
        if (best_k <= self.last_proposed_k and best_k < max_k and
            self.consecutive_full_hits >= 2 and self.ema_p >= 0.45)
        {
            best_k = @min(max_k, best_k + 1);
        }
        return best_k;
    }

    /// Selects the lowest-cost speculative `K` for probing out of cooloff using a modest
    /// recovery prior (`max(ema_p, 0.42)`), keeping probes ultra-cheap (`K=1` on current verify,
    /// scaling to `K=2` when verify curves flatten further).
    fn chooseProbeK(self: *const DSparkAdaptiveController, max_k: usize) usize {
        if (max_k == 0) return 0;
        if (!self.has_plain or self.ema_plain_ns <= 0.0) return @min(max_k, 7);
        const k = self.computeOptimalKForScalarP(max_k, @max(self.ema_p, 0.42), false);
        return if (k > 0) k else 1;
    }

    /// Pure read-only recommendation of optimal draft length `K in [0..max_k]`.
    /// Drives initial calibration (`K=min(max_k, 7)`, then 1 plain step) and lowest-cost probes
    /// out of cooloff via `plain_steps_since_dspark` (incremented by `recordPlainDecodeNs`).
    pub fn recommendedDraftLen(self: *const DSparkAdaptiveController, max_k: usize) usize {
        if (max_k == 0) return 0;
        if (!self.has_dspark_sample) return @min(max_k, 7);
        if (!self.has_plain) return 0;

        const best_k = self.computeOptimalK(max_k);
        if (best_k > 0) return best_k;

        if (self.plain_steps_since_dspark >= self.cooloff_period) {
            return self.chooseProbeK(max_k);
        }
        return 0;
    }

    /// Mutating draft-length selector handling initial calibration & bounded cooloff probes.
    pub fn chooseDraftLen(self: *DSparkAdaptiveController, max_k: usize) usize {
        if (max_k == 0) return 0;
        if (!self.has_dspark_sample) return @min(max_k, 7);
        if (!self.has_plain) return 0;

        if (self.cooloff_remaining > 0) {
            self.cooloff_remaining -= 1;
            if (self.cooloff_remaining == 0) {
                self.in_probe = true;
                return self.chooseProbeK(max_k);
            }
            return 0;
        }

        const k = self.computeOptimalK(max_k);
        if (k > 0) {
            self.cooloff_period = INITIAL_COOLOFF_PERIOD;
            self.in_probe = false;
            return k;
        }

        self.in_probe = false;
        self.cooloff_remaining = self.cooloff_period;
        self.cooloff_period = @min(self.cooloff_period + 2, MAX_COOLOFF_PERIOD);
        return 0;
    }

    pub fn recordDraftTimings(self: *DSparkAdaptiveController, k: usize, block_ns: u64, markov_total_ns: u64) void {
        if (k == 0) return;
        const b_f: f64 = @floatFromInt(block_ns);
        const m_f: f64 = @as(f64, @floatFromInt(markov_total_ns)) / @as(f64, @floatFromInt(k));
        if (!self.has_dspark_sample and self.ema_block_ns == 0.0 and self.ema_markov_ns == 0.0) {
            self.ema_block_ns = b_f;
            self.ema_markov_ns = m_f;
        } else {
            self.ema_block_ns = 0.70 * self.ema_block_ns + 0.30 * b_f;
            self.ema_markov_ns = 0.70 * self.ema_markov_ns + 0.30 * m_f;
        }
    }

    /// Updates `(ema_block_ns, ema_markov_ns)` from a single-CB combined `draftBlockFixed` duration.
    /// Guards both 2-point secant and proportional updates against transient contention spikes so
    /// `ema_markov_ns` never explodes across requests.
    pub fn recordSingleCbDraftNs(self: *DSparkAdaptiveController, k: usize, total_draft_ns: u64) void {
        if (k == 0 or total_draft_ns == 0) return;
        const kf: f64 = @floatFromInt(k);
        const tf: f64 = @floatFromInt(total_draft_ns);
        var sample_clean = true;

        if (self.parallel_draft) {
            if (self.ema_block_ns == 0.0 and self.ema_markov_ns == 0.0) {
                // Parallel DFlash2 block: ~92% fixed 5-layer block + ~8% Top-K/selector scaling with K.
                self.ema_block_ns = tf * 0.92;
                self.ema_markov_ns = (tf * 0.08) / kf;
            } else if (self.ema_block_ns == 0.0 and self.ema_markov_ns > 0.0) {
                const markov_part = kf * self.ema_markov_ns;
                if (markov_part <= tf * 0.35) {
                    self.ema_block_ns = tf - markov_part;
                } else {
                    self.ema_block_ns = tf * 0.92;
                    self.ema_markov_ns = (tf * 0.08) / kf;
                }
            } else {
                const pred = self.ema_block_ns + kf * self.ema_markov_ns;
                if (pred > 0.0 and tf > pred * 1.80) {
                    self.last_draft_clean = false;
                    return;
                }
                const tf_clean = if (pred > 0.0) std.math.clamp(tf, pred * 0.65, pred * 1.40) else tf;
                sample_clean = (tf == tf_clean);
                if (pred > 0.0) {
                    const ratio = std.math.clamp(tf_clean / pred, 0.70, 1.35);
                    const scale = 0.75 + 0.25 * ratio;
                    self.ema_block_ns *= scale;
                    self.ema_markov_ns *= scale;
                }
            }
            self.last_draft_k = k;
            self.last_draft_ns = tf;
            self.last_draft_clean = sample_clean;
            return;
        }

        if (self.ema_block_ns == 0.0 and self.ema_markov_ns == 0.0) {
            // Single-CB Q8_0 block prior: ~1.35 ms 3-layer B=8 block + ~0.49 ms/step Markov+Q4 unembed.
            const block_frac = 2.75 / (2.75 + kf);
            self.ema_block_ns = tf * block_frac;
            self.ema_markov_ns = (tf * (1.0 - block_frac)) / kf;
        } else if (self.ema_block_ns == 0.0 and self.ema_markov_ns > 0.0) {
            // Warm server on a new context: derive this context's exact `ema_block_ns` using
            // hardware-constant `ema_markov_ns`, or re-seed proportionally if `ema_markov_ns` is out of scale.
            const markov_part = kf * self.ema_markov_ns;
            if (markov_part >= tf * 0.15 and markov_part <= tf * 0.85) {
                self.ema_block_ns = tf - markov_part;
            } else {
                const block_frac = 2.75 / (2.75 + kf);
                self.ema_block_ns = tf * block_frac;
                self.ema_markov_ns = (tf * (1.0 - block_frac)) / kf;
            }
        } else {
            const pred = self.ema_block_ns + kf * self.ema_markov_ns;
            if (pred > 0.0 and tf > pred * 1.80) {
                // Reject obvious CB-compile / contention spikes so draft timings never drift upward.
                self.last_draft_clean = false;
                return;
            }
            const tf_clean = if (pred > 0.0) std.math.clamp(tf, pred * 0.65, pred * 1.40) else tf;
            sample_clean = (tf == tf_clean);

            if (sample_clean and self.last_draft_clean and self.last_draft_k > 0 and self.last_draft_ns > 0.0 and
                (@max(k, self.last_draft_k) - @min(k, self.last_draft_k)) >= 2)
            {
                const dk: f64 = kf - @as(f64, @floatFromInt(self.last_draft_k));
                const raw_slope = (tf_clean - self.last_draft_ns) / dk;
                const mean_per_tok = tf_clean / kf;
                const lo_s = @max(mean_per_tok * 0.25, self.ema_markov_ns * 0.70);
                const hi_s = @min(mean_per_tok * 0.85, self.ema_markov_ns * 1.35);
                const slope = if (lo_s <= hi_s)
                    std.math.clamp(raw_slope, lo_s, hi_s)
                else
                    std.math.clamp(raw_slope, mean_per_tok * 0.25, mean_per_tok * 0.85);
                const blk = @max(tf_clean * 0.15, tf_clean - slope * kf);
                self.ema_block_ns = 0.75 * self.ema_block_ns + 0.25 * blk;
                self.ema_markov_ns = 0.75 * self.ema_markov_ns + 0.25 * slope;
            } else if (pred > 0.0) {
                const ratio = std.math.clamp(tf_clean / pred, 0.70, 1.35);
                const scale = 0.75 + 0.25 * ratio;
                self.ema_block_ns *= scale;
                self.ema_markov_ns *= scale;
            }
        }
        self.last_draft_k = k;
        self.last_draft_ns = tf;
        self.last_draft_clean = sample_clean;
    }

    pub fn recordIngestNs(self: *DSparkAdaptiveController, ingest_ns: u64) void {
        const f: f64 = @floatFromInt(ingest_ns);
        if (self.ema_ingest_ns == 0.0) {
            self.ema_ingest_ns = f;
        } else {
            self.ema_ingest_ns = 0.80 * self.ema_ingest_ns + 0.20 * f;
        }
    }

    pub fn recordPlainDecodeNs(self: *DSparkAdaptiveController, plain_ns: u64) void {
        if (plain_ns == 0) {
            if (self.has_dspark_sample) {
                self.plain_steps_since_dspark += 1;
            }
            return;
        }
        const f: f64 = @floatFromInt(plain_ns);
        const ref_plain: f64 = if (self.has_plain and !self.plain_is_inferred and self.ema_plain_ns > 0.0)
            self.ema_plain_ns
        else if (self.expectedPlainNsForCurrentCtx()) |exp_p|
            exp_p
        else
            0.0;

        // Reject obvious outlier spikes (> 1.65x baseline: e.g. stochastic full-logits unembed or
        // first-step CB compilation) so conformance bursts never poison greedy `prior_plain_ns`.
        if (ref_plain > 0.0 and f > ref_plain * 1.65) {
            if (!self.has_plain) {
                self.ema_plain_ns = ref_plain;
                self.has_plain = true;
                self.plain_is_inferred = true;
            }
            if (self.has_dspark_sample) {
                self.plain_steps_since_dspark += 1;
            }
            return;
        }

        const was_inferred = self.plain_is_inferred;
        const was_first = !self.has_plain or was_inferred;
        if (was_first) {
            self.ema_plain_ns = f;
            self.has_plain = true;
            self.plain_is_inferred = false;
            self.prior_plain_ns = f;
            self.prior_plain_ctx_len = self.current_ctx_len;
            // Backfill dimensionless verify ratios for any clean K already measured on this context.
            if (f > 0.0) {
                for (1..MAX_TRACKED_K + 1) |k| {
                    if (self.has_verify_by_k[k]) {
                        const r = self.ema_verify_ns_by_k[k] / f;
                        if (r <= 2.85) {
                            self.updateVerifyRatio(k, r, 0.25);
                        }
                    }
                }
            }
            if (was_inferred and self.has_dspark_sample) {
                self.plain_steps_since_dspark += 1;
            }
        } else {
            // Asymmetric update: faster timings snap downward quickly (clearing any stale elevated
            // prior), while slower timings stay softly bounded.
            if (f < self.ema_plain_ns * 0.80) {
                self.ema_plain_ns = 0.35 * self.ema_plain_ns + 0.65 * f;
            } else {
                const clamped = std.math.clamp(f, self.ema_plain_ns * 0.5, self.ema_plain_ns * 1.5);
                self.ema_plain_ns = 0.75 * self.ema_plain_ns + 0.25 * clamped;
            }
            self.prior_plain_ns = self.ema_plain_ns;
            self.prior_plain_ctx_len = self.current_ctx_len;
            if (self.has_dspark_sample) {
                self.plain_steps_since_dspark += 1;
            }
        }
    }

    fn updatePerPositionStats(self: *DSparkAdaptiveController, trials: usize, acc: usize, decay: f64, stale_decay: f64, full_hit: bool) void {
        const observed = @min(trials, MAX_TRACKED_K);
        const prior = self.continuationPrior();
        for (0..observed) |j| {
            const hit: f64 = if (j < acc) 1.0 else 0.0;
            // Slot 0 is observed on 100% of speculative steps: in steady state (`decay >= 0.92`),
            // use a smoother 25-step window (`0.96`) to cut binomial variance without slowing
            // probe recovery or genuine phase-change adaptation.
            const j_obs_decay: f64 = if (j == 0 and decay >= 0.92 and self.consecutive_zero_accepts < 3) 0.96 else decay;
            self.ema_pos_acc[j] = j_obs_decay * self.ema_pos_acc[j] + hit;
            self.ema_pos_trials[j] = j_obs_decay * self.ema_pos_trials[j] + 1.0;
        }
        for (observed..MAX_TRACKED_K) |j| {
            // On a full-block ceiling hit, only flush stale BELOW-prior negative observations at
            // `j >= observed`; preserve known-good high tail acceptance (`acc/trials >= prior`).
            const j_decay: f64 = if (full_hit and self.ema_pos_trials[j] > 0.0 and
                self.ema_pos_acc[j] >= self.ema_pos_trials[j] * prior)
                decay
            else
                stale_decay;
            self.ema_pos_acc[j] *= j_decay;
            self.ema_pos_trials[j] *= j_decay;
        }
    }

    fn inferWarmPlainNs(self: *DSparkAdaptiveController, proposed: usize, v_f: f64) ?f64 {
        const opt_ctx_plain = self.expectedPlainNsForCurrentCtx();
        if (v_f <= 0.0) {
            return opt_ctx_plain;
        }
        const min_ratio = minPlausibleVerifyRatio(proposed);

        if (opt_ctx_plain) |ctx_plain| {
            // If observed greedy verify latency is below `ctx_plain * min_ratio` (e.g., cold-start
            // stochastic conformance set `prior_plain_ns = 25 ms` while greedy `verify(7) = 22.5 ms`),
            // invalidate the poisoned prior & ratios so Step 2 takes one clean `K=0` calibration step.
            if (v_f < ctx_plain * min_ratio) {
                self.prior_plain_ns = 0.0;
                self.prior_plain_ctx_len = 0;
                self.has_verify_ratio_by_k = @splat(false);
                self.ema_verify_ratio_by_k = @splat(0.0);
                return null;
            }
            // Anchor on real context-scaled `prior_plain_ns` so stale `ema_verify_ratio_by_k`
            // can never drag `ema_plain_ns` downward into a runaway K-starvation loop.
            return ctx_plain;
        }

        const has_ratio_prior = (proposed <= MAX_TRACKED_K and
            self.has_verify_ratio_by_k[proposed] and
            self.ema_verify_ratio_by_k[proposed] >= min_ratio);
        if (has_ratio_prior) {
            return v_f / self.ema_verify_ratio_by_k[proposed];
        }
        return null;
    }

    /// Updates global unbiased geometric MLE (`ema_acc / ema_trials`), per-position conditional
    /// acceptance statistics (`ema_pos_acc[0..6] / ema_pos_trials[0..6]`), and per-`K` verify timing model.
    pub fn recordOutcome(
        self: *DSparkAdaptiveController,
        proposed: usize,
        accepted: usize,
        draft_ns: u64,
        verify_ns: u64,
    ) void {
        if (proposed == 0) return;
        const acc = @min(accepted, proposed);
        const trials: usize = @min(acc + 1, proposed);
        const acc_f: f64 = @floatFromInt(acc);
        const trials_f: f64 = @floatFromInt(trials);
        const v_f: f64 = @floatFromInt(verify_ns);
        const m_f: f64 = @floatFromInt(1 + proposed);
        const full_hit = (acc == proposed);

        if (full_hit and proposed < MAX_TRACKED_K) {
            self.consecutive_full_hits += 1;
        } else {
            self.consecutive_full_hits = 0;
        }
        if (acc == 0) {
            self.consecutive_zero_accepts += 1;
        } else {
            self.consecutive_zero_accepts = 0;
        }
        self.last_proposed_k = proposed;

        const was_probe = self.in_probe or (self.plain_steps_since_dspark >= self.cooloff_period);
        self.plain_steps_since_dspark = 0;
        self.in_probe = false;

        if (draft_ns > 0) {
            self.recordSingleCbDraftNs(proposed, draft_ns);
        }

        // On Step 1 of a warm request, resolve/validate `ema_plain_ns` before updating verify ratios
        // so stale conformance priors are invalidated immediately and healthy warm requests begin
        // self-correcting `ema_verify_ratio_by_k` from Step 1.
        const is_first_sample = !self.has_dspark_sample;
        if (is_first_sample and !self.has_plain) {
            if (self.inferWarmPlainNs(proposed, v_f)) |inferred_plain| {
                self.ema_plain_ns = inferred_plain;
                self.has_plain = true;
                self.plain_is_inferred = true;
            }
        }

        var is_verify_outlier = false;
        if (verify_ns > 0 and proposed <= MAX_TRACKED_K) {
            const ref_v: f64 = if (self.has_verify_by_k[proposed])
                self.ema_verify_ns_by_k[proposed]
            else if (self.has_plain and self.ema_plain_ns > 0.0)
                self.estimateVerifyNs(proposed)
            else
                0.0;
            // Reject obvious stochastic-unembed / cold-CB-compile verify spikes (> 1.60x baseline).
            if (ref_v > 0.0 and v_f > ref_v * 1.60) {
                is_verify_outlier = true;
            } else {
                if (!self.has_verify_by_k[proposed]) {
                    self.ema_verify_ns_by_k[proposed] = v_f;
                    self.has_verify_by_k[proposed] = true;
                } else {
                    const old_v = self.ema_verify_ns_by_k[proposed];
                    if (v_f < old_v * 0.80) {
                        self.ema_verify_ns_by_k[proposed] = 0.40 * old_v + 0.60 * v_f;
                    } else {
                        const v_clamped_k = std.math.clamp(v_f, old_v * 0.6, old_v * 1.45);
                        self.ema_verify_ns_by_k[proposed] = 0.70 * old_v + 0.30 * v_clamped_k;
                    }
                }
                if (self.has_plain and self.ema_plain_ns > 0.0) {
                    const obs_ratio = self.ema_verify_ns_by_k[proposed] / self.ema_plain_ns;
                    if (!self.plain_is_inferred) {
                        self.updateVerifyRatio(proposed, obs_ratio, 0.25);
                    } else if (self.prior_plain_ns > 0.0) {
                        // Continuously self-correct cross-request verify ratios with gentle bounded
                        // updates when `ema_plain_ns` is anchored to real `prior_plain_ns`!
                        self.updateVerifyRatio(proposed, obs_ratio, 0.15);
                    } else if (self.has_verify_ratio_by_k[proposed] and self.ema_verify_ratio_by_k[proposed] > 1.0) {
                        // Only adjust inferred `ema_plain_ns` from ratio when no real `prior_plain_ns` anchor exists.
                        const inf_plain = self.ema_verify_ns_by_k[proposed] / self.ema_verify_ratio_by_k[proposed];
                        const clamped_p = std.math.clamp(inf_plain, self.ema_plain_ns * 0.75, self.ema_plain_ns * 1.35);
                        self.ema_plain_ns = 0.80 * self.ema_plain_ns + 0.20 * clamped_p;
                    }
                }
            }
        }

        if (is_first_sample) {
            // Keep full 3-trial prior at 0.55 on Step 1 so a single 0/7 draw does not crash
            // `ema_p` + `posAcceptProb(0)` straight into multi-step K=0 cooloff on healthy prompts.
            self.ema_acc = self.ema_acc + acc_f;
            self.ema_trials = self.ema_trials + trials_f;
            self.ema_p = std.math.clamp(self.ema_acc / self.ema_trials, 0.02, 0.995);
            self.updatePerPositionStats(trials, acc, 0.85, 0.85, full_hit);
            if (verify_ns > 0 and !is_verify_outlier) {
                self.ema_verify_ns = v_f;
                self.ema_verify_m = m_f;
            }
            self.has_dspark_sample = true;
        } else {
            const d_f: f64 = if (draft_ns > 0)
                @floatFromInt(draft_ns)
            else
                self.estimateDraftNs(proposed);
            const v_eval: f64 = if (verify_ns > 0 and !is_verify_outlier)
                v_f
            else
                self.estimateVerifyNs(proposed);
            const actual_ns_per_tok = (d_f + v_eval + self.ema_ingest_ns) / @as(f64, @floatFromInt(1 + acc));
            const beat_plain = (self.has_plain and self.ema_plain_ns > 0.0 and actual_ns_per_tok < self.ema_plain_ns);

            const decay: f64 = if (was_probe and beat_plain) blk: {
                // Fast recovery when a cooloff probe genuinely beats plain decode; keep single-trial
                // K=1 probes steadier (0.68) only when deeply low (`ema_p < 0.40`, e.g. `novel_low`)
                // so early `0/7` dips on `short`/`~499` (`ema_p ~ 0.41`) recover swiftly past `K=1`.
                self.cooloff_period = INITIAL_COOLOFF_PERIOD;
                break :blk if (proposed == 1 and self.ema_p < 0.40)
                    0.68
                else if (proposed <= 2 and self.ema_p < 0.48)
                    0.55
                else
                    0.35;
            } else if (was_probe and !beat_plain) blk: {
                // Probe lost to plain decode: gentle linear backoff (`2 -> 4 -> 6`).
                self.cooloff_period = @min(self.cooloff_period + 2, MAX_COOLOFF_PERIOD);
                break :blk 0.82;
            } else if (full_hit and (proposed >= 3 or self.consecutive_full_hits >= 2)) blk: {
                // Consecutive full-block acceptance: ramp K upward faster.
                self.cooloff_period = INITIAL_COOLOFF_PERIOD;
                break :blk 0.84;
            } else blk: {
                if (beat_plain) self.cooloff_period = INITIAL_COOLOFF_PERIOD;
                // Smooth 16.7-step EMA cuts binomial ping-ponging across K=0..7 on steady prompts.
                break :blk 0.94;
            };

            self.ema_acc = decay * self.ema_acc + acc_f;
            self.ema_trials = decay * self.ema_trials + trials_f;
            self.ema_p = std.math.clamp(self.ema_acc / self.ema_trials, 0.02, 0.995);
            // Release stale tail slots aggressively on probe wins, full-block ceiling hits (below-prior),
            // or genuine phase drops (`consecutive_zero_accepts >= 3`), while preserving tail knowledge
            // across normal isolated `acc == 0` draws!
            const stale_decay: f64 = if (was_probe and beat_plain)
                0.40
            else if (full_hit and (proposed >= 2 or self.consecutive_full_hits >= 2))
                0.55
            else if (self.consecutive_zero_accepts >= 3)
                0.60
            else
                decay;
            self.updatePerPositionStats(trials, acc, decay, stale_decay, full_hit);

            if (verify_ns > 0 and !is_verify_outlier) {
                const v_clamped = if (self.ema_verify_ns > 0.0)
                    std.math.clamp(v_f, self.ema_verify_ns * 0.5, self.ema_verify_ns * 1.6)
                else
                    v_f;
                self.ema_verify_ns = 0.70 * self.ema_verify_ns + 0.30 * v_clamped;
                self.ema_verify_m = 0.70 * self.ema_verify_m + 0.30 * m_f;
            }
        }
    }

    /// Updates ONLY per-slot acceptance statistics (`ema_p`, `ema_pos_acc`, `consecutive_full_hits`)
    /// from a `B = 2..4` batched speculative step without polluting single-stream `ema_verify_ns_by_k`
    /// or `ema_block_ns` timings when a slot transitions back to `B = 1`.
    pub fn recordBatchAcceptanceOnly(self: *DSparkAdaptiveController, proposed: usize, accepted: usize) void {
        if (proposed == 0) return;
        const acc = @min(accepted, proposed);
        const trials: usize = @min(acc + 1, proposed);
        const acc_f: f64 = @floatFromInt(acc);
        const trials_f: f64 = @floatFromInt(trials);
        const full_hit = (acc == proposed);

        if (full_hit and proposed < MAX_TRACKED_K) {
            self.consecutive_full_hits += 1;
        } else {
            self.consecutive_full_hits = 0;
        }
        if (acc == 0) {
            self.consecutive_zero_accepts += 1;
        } else {
            self.consecutive_zero_accepts = 0;
        }
        self.last_proposed_k = proposed;

        if (!self.has_dspark_sample) {
            self.ema_acc = 0.75 * self.ema_acc + acc_f;
            self.ema_trials = 0.75 * self.ema_trials + trials_f;
            self.ema_p = std.math.clamp(self.ema_acc / self.ema_trials, 0.02, 0.995);
            self.updatePerPositionStats(trials, acc, 0.85, 0.85, full_hit);
            self.has_dspark_sample = true;
        } else {
            const decay: f64 = if (full_hit and (proposed >= 3 or self.consecutive_full_hits >= 2))
                0.70
            else
                0.85;
            self.ema_acc = decay * self.ema_acc + acc_f;
            self.ema_trials = decay * self.ema_trials + trials_f;
            self.ema_p = std.math.clamp(self.ema_acc / self.ema_trials, 0.02, 0.995);
            const stale_decay: f64 = if (full_hit)
                0.55
            else if (self.consecutive_zero_accepts >= 3)
                0.50
            else
                decay;
            self.updatePerPositionStats(trials, acc, decay, stale_decay, full_hit);
        }
    }
};

pub const DSparkSession = struct {
    pub const MAX_DSPARK_SLOTS = dspark_module.MAX_DSPARK_SLOTS;
    pub const BatchDraftSlotReq = dspark_module.BatchDraftSlotReq;

    const ExtraSlotState = struct {
        k_caches: []Buffer,
        v_caches: []Buffer,
        newest_buf: Buffer,
        ctx_len: usize = 0,
        adaptive: DSparkAdaptiveController = .{},
    };

    const SlotBuffers = struct {
        k_caches: []const Buffer,
        v_caches: []const Buffer,
        newest_buf: *const Buffer,
    };

    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const Inkling2KernelLib,
    weights: *const Inkling2MetalWeights,
    dw: *const DSparkWeights,
    cfg: DSparkConfig,
    max_seq: usize,
    max_sliding_kv_cap: usize,
    sliding_kv_cap: usize,
    global_kv_cap: usize,
    ctx_len: usize = 0,

    // Context KV caches per DSpark layer for slot 0: `[cap, kv_heads, head_dim]` BF16
    k_caches: []Buffer,
    v_caches: []Buffer,
    // Lazily allocated lightweight per-slot KV/newest state for slots `1..MAX_DSPARK_SLOTS-1`
    // (shares all Q8_0/Q4_0 quantized weights and scratch buffers with slot 0).
    extra_slots: [dspark_module.MAX_DSPARK_SLOTS - 1]?ExtraSlotState = @splat(null),

    // GPU-only scratch buffers (`.private`, long-lived in residency set)
    mixed_ctx_buf: Buffer, // [max_ingest, H] F32
    newest_buf: Buffer, // [H] F32
    k_ctx_tmp: Buffer, // [max_ingest, KV] F32
    v_ctx_tmp: Buffer, // [max_ingest, KV] F32

    // Block forward scratch (`block_size` tokens, typically 8; `blk_h`/`blk_o` ping-ponged)
    blk_h: Buffer, // [B, H] F32
    blk_norm: Buffer, // [B, H] F32
    blk_q: Buffer, // [B, Q] F32
    blk_k: Buffer, // [B, KV] F32
    blk_v: Buffer, // [B, KV] F32
    blk_attn: Buffer, // [B, Q] F32
    blk_o: Buffer, // [B, H] F32
    blk_gate: Buffer, // [B, I] F32
    blk_up: Buffer, // [B, I] F32
    blk_rows: Buffer, // [B, H] F32 (post-norm)

    // GPU-resident Markov RNN + 2-stage Unembed Argmax scratch (zero 800KB logits downloads!)
    markov_state: Buffer, // .private [R] F32 (reset on GPU on step 0)
    markov_fed: Buffer, // .private [2*R + 2*H] F32
    markov_p: Buffer, // .private [3*R] F32
    markov_latent: Buffer, // .private [R] F32
    markov_final_h: Buffer, // .private [H] F32
    argmax_p_vals: Buffer, // .private [num_tgs] F32
    argmax_p_ids: Buffer, // .private [num_tgs] u32
    argmax_p_flags: Buffer, // .private [num_tgs] u32
    draft_toks_buf: Buffer, // .shared [B] u32 (slot 0 = anchor_tok, slots 1..B-1 = drafted IDs)
    draft_vals_buf: Buffer, // .private [B] F32
    draft_flags_buf: Buffer, // .shared [B] u32

    // Draft-only group-32 Q4_0 unembed (~259 MB vs 926 MB BF16 -> ~0.43 ms/tok; target verify stays BF16!)
    // Lazily allocated on first draft call so idle serve & `--draft-mode none` pay 0 bytes.
    want_unembed_q4: bool = false,
    unembed_q4_packed: ?Buffer = null, // .private [V_unpad, H/2] u8
    unembed_q4_scales: ?Buffer = null, // .private [V_unpad, H/32] f16/u16
    unembed_q4_ready: bool = false,

    // Draft-only group-32 Q8_0 (or Q4_0) 3-layer DSpark block weights (`q/k/v/o/gate/up/down`,
    // ~251 MB Q8_0 vs 495 MB BF16 -> ~0.75-0.9 ms; 100% lossless since target verify stays exact BF16!).
    // When pre-quantized in `dw.blk_q8_*`, `blk_q_packed/scales` stay null and `dw`'s buffers are used directly.
    blk_q_fmt: BlkQuantFmt = .none,
    blk_q_packed: ?Buffer = null,
    blk_q_scales: ?Buffer = null,
    blk_q_layers: []const BlkQuantLayerOffsets = &.{},
    owns_blk_q_layers: bool = false,
    blk_q_ready: bool = false,

    // Tiny transient HINT8-PC activation scratch (~2.4 MB) when DSpark block or target unembed uses HINT8-PC:
    // slice 0 = block/markov activations (`max(16*I*2, H*4)`), slices 1..NL = per-layer context ingest activations.
    hint8_act_buf: ?Buffer = null,
    hint8_act_scales: ?Buffer = null,
    hint8_ctx_act_stride: u64 = 0,
    hint8_ctx_scale_stride: u64 = 0,

    last_draft_included_q4_init: bool = false,

    max_ingest: usize,
    adaptive: DSparkAdaptiveController = .{},

    const BlkQuantFmt = enum { none, q8_0, q4_0 };
    const BlkQuantLayerOffsets = weights_mod.DSparkBlkQuantLayerOffsets;

    inline fn alignUp64(v: u64) u64 {
        return (v + 63) & ~@as(u64, 63);
    }

    inline fn blkQPackedBuf(self: *const DSparkSession) *const Buffer {
        if (self.blk_q_packed) |*b| return b;
        return &self.dw.blk_q8_packed.?;
    }

    inline fn blkQScalesBuf(self: *const DSparkSession) *const Buffer {
        if (self.blk_q_scales) |*b| return b;
        return &self.dw.blk_q8_scales.?;
    }

    pub inline fn layerCacheCap(self: *const DSparkSession, li: usize) usize {
        return if (self.cfg.is_sliding[li]) self.sliding_kv_cap else self.global_kv_cap;
    }

    fn nextPow2Cap(v: usize) usize {
        if (v <= 1) return 1;
        return std.math.ceilPowerOfTwo(usize, v) catch v;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        kernels: *const Inkling2KernelLib,
        weights: *const Inkling2MetalWeights,
        max_seq: usize,
        max_ingest: usize,
    ) !DSparkSession {
        const dw = &(weights.dspark orelse return error.MissingWeight);
        const dc = weights.config.dspark;
        const NL = dc.num_hidden_layers;
        const H = dc.hidden_size;
        const Q = dc.qDim();
        const KV = dc.kvDim();
        const I = dc.intermediate_size;
        const B = dc.block_size;
        const R = dc.markov_rank;
        const V_unpad = weights.config.unpadded_vocab_size;
        const num_tgs: usize = (V_unpad + 63) / 64;

        const sliding_mult: usize = if (device.info.recommended_max_working_set_size >= 24 * 1024 * 1024 * 1024) 4 else 2;
        const max_sliding_kv_cap = @min(max_seq, dc.sliding_window_size * sliding_mult);
        const init_kv_cap = @min(max_seq, @as(usize, 1024));
        const sliding_kv_cap = @min(init_kv_cap, max_sliding_kv_cap);
        const global_kv_cap = init_kv_cap;

        const k_caches = try allocator.alloc(Buffer, NL);
        errdefer allocator.free(k_caches);
        const v_caches = try allocator.alloc(Buffer, NL);
        errdefer allocator.free(v_caches);

        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                k_caches[i].deinit();
                v_caches[i].deinit();
            }
        }
        for (0..NL) |i| {
            const cap = if (dc.is_sliding[i]) sliding_kv_cap else global_kv_cap;
            k_caches[i] = try Buffer.initWithTier(device, cap * KV * 2, .private, .long_lived);
            errdefer k_caches[i].deinit();
            v_caches[i] = try Buffer.initWithTier(device, cap * KV * 2, .private, .long_lived);
            built += 1;
        }

        // Cap per-subchunk ingest scratch at 256 tokens while allocating `NL` layer slices so
        // `encodeIngestTaps` runs all 3 DSpark layers concurrently in only 2 barriers (and safely
        // sub-chunks if `m > cap_in`). Scratch buffers use `.transient` residency tier.
        const cap_in = @min(@max(max_ingest, B), 256);

        var mixed_ctx_buf = try Buffer.initWithTier(device, NL * cap_in * H * 4, .private, .transient);
        errdefer mixed_ctx_buf.deinit();
        var newest_buf = try Buffer.initWithTier(device, H * 4, .private, .long_lived);
        errdefer newest_buf.deinit();
        var k_ctx_tmp = try Buffer.initWithTier(device, NL * cap_in * KV * 4, .private, .transient);
        errdefer k_ctx_tmp.deinit();
        var v_ctx_tmp = try Buffer.initWithTier(device, NL * cap_in * KV * 4, .private, .transient);
        errdefer v_ctx_tmp.deinit();

        var blk_h = try Buffer.initWithTier(device, B * H * 4, .private, .transient);
        errdefer blk_h.deinit();
        var blk_norm = try Buffer.initWithTier(device, B * H * 4, .private, .transient);
        errdefer blk_norm.deinit();
        var blk_q = try Buffer.initWithTier(device, B * Q * 4, .private, .transient);
        errdefer blk_q.deinit();
        var blk_k = try Buffer.initWithTier(device, B * KV * 4, .private, .transient);
        errdefer blk_k.deinit();
        var blk_v = try Buffer.initWithTier(device, B * KV * 4, .private, .transient);
        errdefer blk_v.deinit();
        var blk_attn = try Buffer.initWithTier(device, B * Q * 4, .private, .transient);
        errdefer blk_attn.deinit();
        var blk_o = try Buffer.initWithTier(device, B * H * 4, .private, .transient);
        errdefer blk_o.deinit();
        var blk_gate = try Buffer.initWithTier(device, B * I * 4, .private, .transient);
        errdefer blk_gate.deinit();
        var blk_up = try Buffer.initWithTier(device, B * I * 4, .private, .transient);
        errdefer blk_up.deinit();
        var blk_rows = try Buffer.initWithTier(device, B * H * 4, .private, .transient);
        errdefer blk_rows.deinit();

        var markov_state = try Buffer.initWithTier(device, R * 4, .private, .transient);
        errdefer markov_state.deinit();
        var markov_fed = try Buffer.initWithTier(device, (2 * R + 2 * H) * 4, .private, .transient);
        errdefer markov_fed.deinit();
        var markov_p = try Buffer.initWithTier(device, 3 * R * 4, .private, .transient);
        errdefer markov_p.deinit();
        var markov_latent = try Buffer.initWithTier(device, R * 4, .private, .transient);
        errdefer markov_latent.deinit();
        var markov_final_h = try Buffer.initWithTier(device, H * 4, .private, .transient);
        errdefer markov_final_h.deinit();

        var argmax_p_vals = try Buffer.initWithTier(device, @max(num_tgs * 4, 64), .private, .transient);
        errdefer argmax_p_vals.deinit();
        var argmax_p_ids = try Buffer.initWithTier(device, @max(num_tgs * 4, 64), .private, .transient);
        errdefer argmax_p_ids.deinit();
        var argmax_p_flags = try Buffer.initWithTier(device, @max(num_tgs * 4, 64), .private, .transient);
        errdefer argmax_p_flags.deinit();
        var draft_toks_buf = try Buffer.initWithTier(device, @max(dspark_module.MAX_DSPARK_SLOTS * B * 4, 64), .shared, .transient);
        errdefer draft_toks_buf.deinit();
        var draft_vals_buf = try Buffer.initWithTier(device, @max(dspark_module.MAX_DSPARK_SLOTS * B * 4, 64), .private, .transient);
        errdefer draft_vals_buf.deinit();
        var draft_flags_buf = try Buffer.initWithTier(device, @max(dspark_module.MAX_DSPARK_SLOTS * B * 4, 64), .shared, .transient);
        errdefer draft_flags_buf.deinit();

        const use_h8_blk = (dw.hint8 != null and kernels.hint8 != null);
        const use_h8_unembed = (weights.hint8 != null and kernels.hint8 != null);
        // When target uses HINT8-PC, reuse target's HINT8-PC unembed directly (0 extra VRAM, eliminates 259 MB Q4_0!).
        const want_unembed_q4 = (!use_h8_unembed) and (H % 32 == 0) and kernels.quantize_bf16_to_q4_0 != null and kernels.q4_0_unembed_argmax_stage1 != null;

        var hint8_act_buf: ?Buffer = null;
        var hint8_act_scales: ?Buffer = null;
        var hint8_ctx_act_stride: u64 = 0;
        var hint8_ctx_scale_stride: u64 = 0;
        errdefer {
            if (hint8_act_buf) |*b| b.deinit();
            if (hint8_act_scales) |*b| b.deinit();
        }
        if (use_h8_blk or use_h8_unembed) {
            const max_blk_k = @max(@max(I, Q), H);
            const supports_nax = kernels.hint8.?.supports_nax;
            const blk_act_bytes = alignUp64(hint8_mod.activationBytesPerColumn(B, supports_nax) * max_blk_k);
            hint8_ctx_act_stride = alignUp64(hint8_mod.activationBytesPerColumn(cap_in, supports_nax) * H);
            hint8_ctx_scale_stride = alignUp64(@max(@as(u64, cap_in) * 4, 256));
            const total_act_bytes: u64 = blk_act_bytes + @as(u64, NL) * hint8_ctx_act_stride;
            const total_scale_bytes: u64 = @as(u64, NL + 1) * hint8_ctx_scale_stride;
            hint8_act_buf = try Buffer.initWithTier(device, @intCast(total_act_bytes), .private, .transient);
            hint8_act_scales = try Buffer.initWithTier(device, @intCast(total_scale_bytes), .private, .transient);
        }

        // Reuse pre-quantized HINT8-PC or Q8_0 block weights from `DSparkWeights` with zero duplicate allocation
        // when available; otherwise fall back to lazy GPU quantization from BF16 block weights.
        const dims_ok = (B <= 8) and (H % 32 == 0) and (Q % 32 == 0) and (KV % 32 == 0) and (I % 32 == 0);
        const has_q8_gemm = if (comptime @hasField(Inkling2KernelLib, "q8_0_gemm_8x32_f32"))
            (kernels.q8_0_gemm_8x32_f32 != null)
        else
            false;
        var blk_q_fmt: BlkQuantFmt = .none;
        var blk_q_packed: ?Buffer = null;
        var blk_q_scales: ?Buffer = null;
        var blk_q_layers: []const BlkQuantLayerOffsets = &.{};
        var owns_blk_q_layers = false;
        var blk_q_ready = false;
        errdefer {
            if (blk_q_packed) |*b| b.deinit();
            if (blk_q_scales) |*b| b.deinit();
            if (owns_blk_q_layers and blk_q_layers.len > 0) allocator.free(blk_q_layers);
        }

        if (use_h8_blk) {
            blk_q_fmt = .none;
            blk_q_ready = true;
        } else if (dw.blk_q8_packed != null and dw.blk_q8_scales != null and dw.blk_q8_layers.len == NL and has_q8_gemm) {
            blk_q_fmt = .q8_0;
            blk_q_layers = dw.blk_q8_layers;
            owns_blk_q_layers = false;
            blk_q_ready = true;
        } else {
            if (!dw.has_bf16_blk_weights) return error.UnsupportedQuantization;
            if (dims_ok) {
                if (comptime @hasField(Inkling2KernelLib, "quantize_bf16_to_q8_0") and @hasField(Inkling2KernelLib, "q8_0_gemm_8x32_f32")) {
                    if (kernels.quantize_bf16_to_q8_0 != null and kernels.q8_0_gemm_8x32_f32 != null) {
                        blk_q_fmt = .q8_0;
                    }
                }
                if (blk_q_fmt == .none) {
                    if (comptime @hasField(Inkling2KernelLib, "q4_0_gemm_8x32_f32")) {
                        if (kernels.quantize_bf16_to_q4_0 != null and kernels.q4_0_gemm_8x32_f32 != null) {
                            blk_q_fmt = .q4_0;
                        }
                    }
                }
            }
            if (blk_q_fmt != .none) {
                const owned_layers = try allocator.alloc(BlkQuantLayerOffsets, NL);
                blk_q_layers = owned_layers;
                owns_blk_q_layers = true;
                var p_off: u64 = 0;
                var s_off: u64 = 0;
                const allocPair = struct {
                    fn next(fmt: BlkQuantFmt, p_cur: *u64, s_cur: *u64, rows: usize, cols: usize) struct { p: u64, s: u64 } {
                        const po = alignUp64(p_cur.*);
                        const so = alignUp64(s_cur.*);
                        const p_bytes: u64 = if (fmt == .q8_0) @as(u64, rows) * @as(u64, cols) else @as(u64, rows) * (@as(u64, cols) / 2);
                        const s_bytes: u64 = @as(u64, rows) * (@as(u64, cols) / 32) * 2;
                        p_cur.* = po + p_bytes;
                        s_cur.* = so + s_bytes;
                        return .{ .p = po, .s = so };
                    }
                }.next;

                for (0..NL) |li| {
                    const q_pair = allocPair(blk_q_fmt, &p_off, &s_off, Q, H);
                    const k_pair = allocPair(blk_q_fmt, &p_off, &s_off, KV, H);
                    const v_pair = allocPair(blk_q_fmt, &p_off, &s_off, KV, H);
                    const kc_pair = allocPair(blk_q_fmt, &p_off, &s_off, KV, H);
                    const vc_pair = allocPair(blk_q_fmt, &p_off, &s_off, KV, H);
                    const o_pair = allocPair(blk_q_fmt, &p_off, &s_off, H, Q);
                    const g_pair = allocPair(blk_q_fmt, &p_off, &s_off, I, H);
                    const u_pair = allocPair(blk_q_fmt, &p_off, &s_off, I, H);
                    const d_pair = allocPair(blk_q_fmt, &p_off, &s_off, H, I);
                    owned_layers[li] = .{
                        .q_p = q_pair.p,
                        .q_s = q_pair.s,
                        .k_p = k_pair.p,
                        .k_s = k_pair.s,
                        .v_p = v_pair.p,
                        .v_s = v_pair.s,
                        .k_ctx_p = kc_pair.p,
                        .k_ctx_s = kc_pair.s,
                        .v_ctx_p = vc_pair.p,
                        .v_ctx_s = vc_pair.s,
                        .o_p = o_pair.p,
                        .o_s = o_pair.s,
                        .gate_p = g_pair.p,
                        .gate_s = g_pair.s,
                        .up_p = u_pair.p,
                        .up_s = u_pair.s,
                        .down_p = d_pair.p,
                        .down_s = d_pair.s,
                    };
                }
                blk_q_packed = try Buffer.initWithTier(device, @max(p_off, 64), .private, .long_lived);
                blk_q_scales = try Buffer.initWithTier(device, @max(s_off, 64), .private, .long_lived);
            }
        }

        return .{
            .allocator = allocator,
            .device = device,
            .kernels = kernels,
            .weights = weights,
            .dw = dw,
            .cfg = dc,
            .max_seq = max_seq,
            .max_sliding_kv_cap = max_sliding_kv_cap,
            .sliding_kv_cap = sliding_kv_cap,
            .global_kv_cap = global_kv_cap,
            .k_caches = k_caches,
            .v_caches = v_caches,
            .mixed_ctx_buf = mixed_ctx_buf,
            .newest_buf = newest_buf,
            .k_ctx_tmp = k_ctx_tmp,
            .v_ctx_tmp = v_ctx_tmp,
            .blk_h = blk_h,
            .blk_norm = blk_norm,
            .blk_q = blk_q,
            .blk_k = blk_k,
            .blk_v = blk_v,
            .blk_attn = blk_attn,
            .blk_o = blk_o,
            .blk_gate = blk_gate,
            .blk_up = blk_up,
            .blk_rows = blk_rows,
            .markov_state = markov_state,
            .markov_fed = markov_fed,
            .markov_p = markov_p,
            .markov_latent = markov_latent,
            .markov_final_h = markov_final_h,
            .argmax_p_vals = argmax_p_vals,
            .argmax_p_ids = argmax_p_ids,
            .argmax_p_flags = argmax_p_flags,
            .draft_toks_buf = draft_toks_buf,
            .draft_vals_buf = draft_vals_buf,
            .draft_flags_buf = draft_flags_buf,
            .want_unembed_q4 = want_unembed_q4,
            .unembed_q4_packed = null,
            .unembed_q4_scales = null,
            .unembed_q4_ready = false,
            .blk_q_fmt = blk_q_fmt,
            .blk_q_packed = blk_q_packed,
            .blk_q_scales = blk_q_scales,
            .blk_q_layers = blk_q_layers,
            .owns_blk_q_layers = owns_blk_q_layers,
            .blk_q_ready = blk_q_ready,
            .hint8_act_buf = hint8_act_buf,
            .hint8_act_scales = hint8_act_scales,
            .hint8_ctx_act_stride = hint8_ctx_act_stride,
            .hint8_ctx_scale_stride = hint8_ctx_scale_stride,
            .max_ingest = cap_in,
            .adaptive = .{ .target_is_hint8 = (weights.hint8 != null) },
        };
    }

    pub fn deinit(self: *DSparkSession) void {
        if (self.hint8_act_scales) |*b| b.deinit();
        if (self.hint8_act_buf) |*b| b.deinit();
        for (&self.extra_slots) |*opt_slot| {
            if (opt_slot.*) |*s| {
                for (s.k_caches) |*b| b.deinit();
                for (s.v_caches) |*b| b.deinit();
                self.allocator.free(s.k_caches);
                self.allocator.free(s.v_caches);
                s.newest_buf.deinit();
                opt_slot.* = null;
            }
        }
        if (self.blk_q_packed) |*b| b.deinit();
        if (self.blk_q_scales) |*b| b.deinit();
        if (self.owns_blk_q_layers and self.blk_q_layers.len > 0) self.allocator.free(self.blk_q_layers);
        if (self.unembed_q4_packed) |*b| b.deinit();
        if (self.unembed_q4_scales) |*b| b.deinit();
        for (self.k_caches) |*b| b.deinit();
        for (self.v_caches) |*b| b.deinit();
        self.allocator.free(self.k_caches);
        self.allocator.free(self.v_caches);
        self.mixed_ctx_buf.deinit();
        self.newest_buf.deinit();
        self.k_ctx_tmp.deinit();
        self.v_ctx_tmp.deinit();
        self.blk_h.deinit();
        self.blk_norm.deinit();
        self.blk_q.deinit();
        self.blk_k.deinit();
        self.blk_v.deinit();
        self.blk_attn.deinit();
        self.blk_o.deinit();
        self.blk_gate.deinit();
        self.blk_up.deinit();
        self.blk_rows.deinit();
        self.markov_state.deinit();
        self.markov_fed.deinit();
        self.markov_p.deinit();
        self.markov_latent.deinit();
        self.markov_final_h.deinit();
        self.argmax_p_vals.deinit();
        self.argmax_p_ids.deinit();
        self.argmax_p_flags.deinit();
        self.draft_toks_buf.deinit();
        self.draft_vals_buf.deinit();
        self.draft_flags_buf.deinit();
    }

    pub fn reset(self: *DSparkSession) void {
        self.ctx_len = 0;
        self.last_draft_included_q4_init = false;
        self.adaptive.resetForNewContextKeepDraftTimings();
    }

    /// Lazily initializes lightweight per-slot KV caches & `newest_buf` for `slot in 0..MAX_DSPARK_SLOTS-1`
    /// while sharing all quantized weights and scratch buffers with slot 0.
    pub fn ensureSlot(self: *DSparkSession, slot: usize) !void {
        if (slot >= dspark_module.MAX_DSPARK_SLOTS) return error.InvalidConfig;
        if (slot == 0) return;
        if (self.extra_slots[slot - 1] != null) return;

        const dc = self.cfg;
        const NL = dc.num_hidden_layers;
        const H = dc.hidden_size;
        const KV = dc.kvDim();

        const k_caches = try self.allocator.alloc(Buffer, NL);
        errdefer self.allocator.free(k_caches);
        const v_caches = try self.allocator.alloc(Buffer, NL);
        errdefer self.allocator.free(v_caches);

        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                k_caches[i].deinit();
                v_caches[i].deinit();
            }
        }
        for (0..NL) |i| {
            const cap = self.layerCacheCap(i);
            k_caches[i] = try Buffer.initWithTier(self.device, cap * KV * 2, .private, .long_lived);
            errdefer k_caches[i].deinit();
            v_caches[i] = try Buffer.initWithTier(self.device, cap * KV * 2, .private, .long_lived);
            built += 1;
        }
        const newest_buf = try Buffer.initWithTier(self.device, H * 4, .private, .long_lived);
        errdefer newest_buf.deinit();
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);

        self.extra_slots[slot - 1] = .{
            .k_caches = k_caches,
            .v_caches = v_caches,
            .newest_buf = newest_buf,
            .adaptive = .{ .target_is_hint8 = (self.weights.hint8 != null) },
        };
    }

    /// Dynamically grows DSpark KV cache layers on demand (`sliding`: `1024 -> 2048 -> max_sliding_kv_cap`,
    /// `global`: `1024 -> 2048 -> ... -> max_seq`) while preserving all live tokens across active slots.
    pub fn ensureKvCap(self: *DSparkSession, needed_tokens: usize) !void {
        const want = @max(needed_tokens, nextPow2Cap(@max(needed_tokens, 1)));
        const target_global = @min(self.max_seq, want);
        const target_sliding = @min(self.max_sliding_kv_cap, want);
        const grow_global = (target_global > self.global_kv_cap);
        const grow_sliding = (target_sliding > self.sliding_kv_cap);
        if (!grow_global and !grow_sliding) return;

        const new_global_cap = @max(self.global_kv_cap, target_global);
        const new_sliding_cap = @max(self.sliding_kv_cap, target_sliding);
        const dc = self.cfg;
        const NL = dc.num_hidden_layers;
        const KV = dc.kvDim();

        var new_k0: [config_mod.MAX_DSPARK_LAYERS]?Buffer = @splat(null);
        var new_v0: [config_mod.MAX_DSPARK_LAYERS]?Buffer = @splat(null);
        var new_ke: [dspark_module.MAX_DSPARK_SLOTS - 1][config_mod.MAX_DSPARK_LAYERS]?Buffer = @splat(@splat(null));
        var new_ve: [dspark_module.MAX_DSPARK_SLOTS - 1][config_mod.MAX_DSPARK_LAYERS]?Buffer = @splat(@splat(null));
        errdefer {
            for (0..NL) |li| {
                if (new_k0[li]) |*b| b.deinit();
                if (new_v0[li]) |*b| b.deinit();
                for (0..dspark_module.MAX_DSPARK_SLOTS - 1) |si| {
                    if (new_ke[si][li]) |*b| b.deinit();
                    if (new_ve[si][li]) |*b| b.deinit();
                }
            }
        }

        var any_grown = false;
        for (0..NL) |li| {
            const is_sl = dc.is_sliding[li];
            if (is_sl and !grow_sliding) continue;
            if (!is_sl and !grow_global) continue;
            any_grown = true;
            const new_bytes = (if (is_sl) new_sliding_cap else new_global_cap) * KV * 2;
            new_k0[li] = try Buffer.initWithTier(self.device, new_bytes, .private, .long_lived);
            new_v0[li] = try Buffer.initWithTier(self.device, new_bytes, .private, .long_lived);
            for (self.extra_slots, 0..) |opt_s, si| {
                if (opt_s != null) {
                    new_ke[si][li] = try Buffer.initWithTier(self.device, new_bytes, .private, .long_lived);
                    new_ve[si][li] = try Buffer.initWithTier(self.device, new_bytes, .private, .long_lived);
                }
            }
        }
        if (!any_grown) {
            self.global_kv_cap = new_global_cap;
            self.sliding_kv_cap = new_sliding_cap;
            return;
        }
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);

        var need_copy = (self.ctx_len > 0);
        for (self.extra_slots) |opt_s| {
            if (opt_s) |s| {
                if (s.ctx_len > 0) need_copy = true;
            }
        }

        if (need_copy) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            for (0..NL) |li| {
                if (new_k0[li] == null) continue;
                const old_cap = self.layerCacheCap(li);
                if (self.ctx_len > 0) {
                    const copy_bytes: u64 = @min(self.ctx_len, old_cap) * KV * 2;
                    enc.copyBuffer(&self.k_caches[li], 0, &new_k0[li].?, 0, copy_bytes);
                    enc.copyBuffer(&self.v_caches[li], 0, &new_v0[li].?, 0, copy_bytes);
                }
                for (self.extra_slots, 0..) |opt_s, si| {
                    if (opt_s) |s| {
                        if (s.ctx_len > 0) {
                            const copy_bytes: u64 = @min(s.ctx_len, old_cap) * KV * 2;
                            enc.copyBuffer(&s.k_caches[li], 0, &new_ke[si][li].?, 0, copy_bytes);
                            enc.copyBuffer(&s.v_caches[li], 0, &new_ve[si][li].?, 0, copy_bytes);
                        }
                    }
                }
            }
            enc.blitBarrier();
            enc.end();
            _ = try cmd.commitAndWait(null, "dspark_kv_grow");
        }

        for (0..NL) |li| {
            if (new_k0[li] == null) continue;
            self.k_caches[li].deinit();
            self.v_caches[li].deinit();
            self.k_caches[li] = new_k0[li].?;
            self.v_caches[li] = new_v0[li].?;
            for (&self.extra_slots, 0..) |*opt_s, si| {
                if (opt_s.*) |*s| {
                    s.k_caches[li].deinit();
                    s.v_caches[li].deinit();
                    s.k_caches[li] = new_ke[si][li].?;
                    s.v_caches[li] = new_ve[si][li].?;
                }
            }
        }
        self.global_kv_cap = new_global_cap;
        self.sliding_kv_cap = new_sliding_cap;
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
    }

    fn ensureUnembedQ4Allocated(self: *DSparkSession) !void {
        if (!self.want_unembed_q4 or self.unembed_q4_packed != null) return;
        const H = self.cfg.hidden_size;
        const V_unpad = self.weights.config.unpadded_vocab_size;
        var packed_buf = try Buffer.initWithTier(self.device, V_unpad * (H / 2), .private, .long_lived);
        errdefer packed_buf.deinit();
        const scales_buf = try Buffer.initWithTier(self.device, V_unpad * (H / 32) * 2, .private, .long_lived);
        self.unembed_q4_packed = packed_buf;
        self.unembed_q4_scales = scales_buf;
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
    }

    pub fn resetSlot(self: *DSparkSession, slot: usize) void {
        if (slot == 0) {
            self.reset();
            return;
        }
        if (slot < dspark_module.MAX_DSPARK_SLOTS) {
            if (self.extra_slots[slot - 1]) |*s| {
                s.ctx_len = 0;
                s.adaptive.resetForNewContextKeepDraftTimings();
            }
        }
    }

    pub fn slotCtxLen(self: *const DSparkSession, slot: usize) usize {
        if (slot == 0) return self.ctx_len;
        if (slot < dspark_module.MAX_DSPARK_SLOTS) {
            if (self.extra_slots[slot - 1]) |s| return s.ctx_len;
        }
        return 0;
    }

    pub fn setSlotCtxLen(self: *DSparkSession, slot: usize, len: usize) void {
        if (slot == 0) {
            self.ctx_len = len;
            return;
        }
        if (slot < dspark_module.MAX_DSPARK_SLOTS) {
            if (self.extra_slots[slot - 1]) |*s| s.ctx_len = len;
        }
    }

    fn slotBuffers(self: *const DSparkSession, slot: usize) !SlotBuffers {
        if (slot == 0) {
            return .{
                .k_caches = self.k_caches,
                .v_caches = self.v_caches,
                .newest_buf = &self.newest_buf,
            };
        }
        if (slot < dspark_module.MAX_DSPARK_SLOTS) {
            if (self.extra_slots[slot - 1]) |*s| {
                return .{
                    .k_caches = s.k_caches,
                    .v_caches = s.v_caches,
                    .newest_buf = &s.newest_buf,
                };
            }
        }
        return error.InvalidConfig;
    }

    pub fn rollbackTo(self: *DSparkSession, new_ctx_len: usize) void {
        if (new_ctx_len < self.ctx_len) self.ctx_len = new_ctx_len;
        self.last_draft_included_q4_init = false;
        self.adaptive.resetAcceptanceKeepTimings();
    }

    pub fn recommendedDraftLen(self: *const DSparkSession, max_k: usize) usize {
        return self.adaptive.recommendedDraftLen(@min(max_k, self.cfg.block_size - 1));
    }

    fn slotController(self: *DSparkSession, slot: usize) ?*DSparkAdaptiveController {
        if (slot == 0) return &self.adaptive;
        if (slot < dspark_module.MAX_DSPARK_SLOTS) {
            if (self.extra_slots[slot - 1]) |*s| return &s.adaptive;
        }
        return null;
    }

    fn slotControllerConst(self: *const DSparkSession, slot: usize) ?*const DSparkAdaptiveController {
        if (slot == 0) return &self.adaptive;
        if (slot < dspark_module.MAX_DSPARK_SLOTS) {
            if (self.extra_slots[slot - 1]) |*s| return &s.adaptive;
        }
        return null;
    }

    /// Single-stream adaptive draft-length recommendation for `slot in 0..MAX_DSPARK_SLOTS-1`.
    /// For slots `1..3` without a standalone plain-step calibration, borrows slot 0's `ema_plain_ns`
    /// and dimensionless verify ratios (or a `13.7 ms` prior) so tail slots never stall at `K=0`.
    pub fn recommendedDraftLenForSlot(self: *const DSparkSession, slot: usize, max_k: usize) usize {
        const cap = @min(max_k, self.cfg.block_size - 1);
        if (cap == 0) return 0;
        if (slot == 0) return self.adaptive.recommendedDraftLen(cap);
        const ctrl = self.slotControllerConst(slot) orelse return @min(cap, 4);
        if (ctrl.has_plain) return ctrl.recommendedDraftLen(cap);
        var tmp = ctrl.*;
        tmp.ema_plain_ns = if (self.adaptive.has_plain and self.adaptive.ema_plain_ns > 0.0)
            self.adaptive.ema_plain_ns
        else if (self.adaptive.prior_plain_ns > 0.0)
            self.adaptive.prior_plain_ns
        else
            11_200_000.0;
        tmp.has_plain = true;
        if (tmp.ema_markov_ns == 0.0) tmp.ema_markov_ns = self.adaptive.ema_markov_ns;
        for (1..DSparkAdaptiveController.MAX_TRACKED_K + 1) |k| {
            if (!tmp.has_verify_ratio_by_k[k] and self.adaptive.has_verify_ratio_by_k[k]) {
                tmp.ema_verify_ratio_by_k[k] = self.adaptive.ema_verify_ratio_by_k[k];
                tmp.has_verify_ratio_by_k[k] = true;
            }
        }
        return tmp.recommendedDraftLen(cap);
    }

    /// Batch-aware per-slot adaptive draft-length recommendation for `B = 2..4` concurrent streams.
    pub fn recommendedBatchDraftLenForSlot(
        self: *const DSparkSession,
        slot: usize,
        max_k: usize,
        batch_size: usize,
    ) usize {
        const cap = @min(max_k, self.cfg.block_size - 1);
        if (cap == 0) return 0;
        if (batch_size <= 1) return self.recommendedDraftLenForSlot(slot, cap);
        const ctrl = self.slotControllerConst(slot) orelse {
            return if (batch_size == 2) @min(cap, 4) else @min(cap, 3);
        };
        return ctrl.recommendedBatchDraftLen(cap, batch_size);
    }

    /// Per-slot expected accepted draft tokens for cascade gating (`AdaptiveSuffixDrafter.proposeForCascade`).
    pub fn expectedAcceptedForSlot(self: *const DSparkSession, slot: usize, k: usize) f64 {
        if (k == 0) return 0.0;
        const cap = @min(k, self.cfg.block_size - 1);
        if (self.slotControllerConst(slot)) |ctrl| {
            return ctrl.expectedAccepted(cap);
        }
        return DSparkAdaptiveController.expectedAcceptedForP(0.55, cap);
    }

    pub fn recordOutcome(self: *DSparkSession, proposed: usize, accepted: usize, draft_ns: u64, verify_ns: u64) void {
        // Ignore the one-shot lazy Q4_0 unembed quantization latency on the very first draft call
        // so it does not inflate `(ema_block_ns, ema_markov_ns)` during early steps.
        const clean_draft_ns: u64 = if (self.last_draft_included_q4_init) 0 else draft_ns;
        self.last_draft_included_q4_init = false;
        self.adaptive.current_ctx_len = self.ctx_len;
        self.adaptive.recordOutcome(proposed, accepted, clean_draft_ns, verify_ns);
    }

    /// Records a single-stream speculative outcome for `slot in 0..MAX_DSPARK_SLOTS-1`.
    pub fn recordOutcomeForSlot(
        self: *DSparkSession,
        slot: usize,
        proposed: usize,
        accepted: usize,
        draft_ns: u64,
        verify_ns: u64,
    ) void {
        if (slot == 0) {
            self.recordOutcome(proposed, accepted, draft_ns, verify_ns);
            return;
        }
        const clean_draft_ns: u64 = if (self.last_draft_included_q4_init) 0 else draft_ns;
        self.last_draft_included_q4_init = false;
        const ctx_len = self.slotCtxLen(slot);
        if (self.slotController(slot)) |ctrl| {
            ctrl.current_ctx_len = ctx_len;
            ctrl.recordOutcome(proposed, accepted, clean_draft_ns, verify_ns);
        }
    }

    /// Records a `B = 2..4` batched speculative outcome for `slot` without polluting single-stream
    /// `ema_verify_ns_by_k` or `ema_block_ns` timings when slot 0 transitions back to `B = 1`.
    pub fn recordBatchOutcomeForSlot(
        self: *DSparkSession,
        slot: usize,
        proposed: usize,
        accepted: usize,
        draft_ns: u64,
        batch_verify_ns: u64,
        batch_size: usize,
    ) void {
        _ = draft_ns;
        _ = batch_verify_ns;
        _ = batch_size;
        self.last_draft_included_q4_init = false;
        if (self.slotController(slot)) |ctrl| {
            ctrl.recordBatchAcceptanceOnly(proposed, accepted);
        }
    }

    pub fn setSamplingMode(self: *DSparkSession, is_stochastic: bool) void {
        self.adaptive.setSamplingMode(is_stochastic);
    }

    pub fn recordPlainStepNs(self: *DSparkSession, plain_ns: u64) void {
        self.adaptive.current_ctx_len = self.ctx_len;
        self.adaptive.recordPlainDecodeNs(plain_ns);
    }

    pub fn recordPlainStepNsForSlot(self: *DSparkSession, slot: usize, plain_ns: u64) void {
        const ctx_len = self.slotCtxLen(slot);
        if (self.slotController(slot)) |ctrl| {
            ctrl.current_ctx_len = ctx_len;
            ctrl.recordPlainDecodeNs(plain_ns);
        }
    }

    /// Fuses 2 or 3 BF16 DSpark projections sharing input `x` into a single dispatch via
    /// `encodeLinearFused4` (automatically picking Wave 6 `bf16_gemv_fused4_multi_f32` for `m=2..8`,
    /// `bf16_gemm_fused4_8x32_f32` for `m=9..16`, or `bf16_gemm_fused4_f32` / concurrent fallback).
    fn encodeLinearFused2Or3(
        self: *const DSparkSession,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        w0_off: u64,
        w1_off: u64,
        w2_off: u64,
        out0_buf: *const Buffer,
        out0_off: u64,
        out1_buf: *const Buffer,
        out1_off: u64,
        out2_buf: *const Buffer,
        out2_off: u64,
        m: u32,
        k: u32,
        n0: u32,
        n1: u32,
        n2: u32,
    ) !void {
        self.kernels.encodeLinearFused4(
            enc,
            x_buf,
            x_off,
            &self.dw.buf,
            w0_off,
            &self.dw.buf,
            w1_off,
            &self.dw.buf,
            if (n2 > 0) w2_off else w0_off,
            &self.dw.buf,
            w0_off,
            out0_buf,
            out0_off,
            out1_buf,
            out1_off,
            out2_buf,
            out2_off,
            out0_buf,
            out0_off,
            m,
            k,
            n0,
            n1,
            n2,
            0,
        );
    }

    /// Encodes DSpark context tap ingestion for slot 0 into an existing Metal 4 compute encoder.
    pub fn encodeIngestTaps(
        self: *const DSparkSession,
        enc: *ComputeEncoder,
        taps_buf: *const Buffer,
        tap_m_stride: usize,
        m: usize,
        start_pos: usize,
    ) !void {
        try self.encodeIngestTapsForSlot(enc, 0, taps_buf, tap_m_stride, 0, m, start_pos);
    }

    /// Encodes DSpark context tap ingestion for `slot in 0..MAX_DSPARK_SLOTS-1` starting at
    /// row `tap_row_offset` inside `taps_buf` (`[tap_count, tap_m_stride, H]` F32).
    /// Runs all `NL` DSpark layers + Markov `newest` concurrently in only 2 barriers per sub-chunk.
    pub fn encodeIngestTapsForSlot(
        self: *const DSparkSession,
        enc: *ComputeEncoder,
        slot: usize,
        taps_buf: *const Buffer,
        tap_m_stride: usize,
        tap_row_offset: usize,
        m: usize,
        start_pos: usize,
    ) !void {
        if (m == 0) return;
        const sb = try self.slotBuffers(slot);
        const dc = self.cfg;
        const H = dc.hidden_size;
        const KV = dc.kvDim();
        const NL = dc.num_hidden_layers;
        const T = dc.tap_count;
        const mixed_layer_bytes: u64 = self.max_ingest * H * 4;
        const kv_layer_bytes: u64 = self.max_ingest * KV * 4;

        var sub_off: usize = 0;
        while (sub_off < m) {
            const sub_m = @min(self.max_ingest, m - sub_off);
            const is_last_sub = (sub_off + sub_m == m);
            const tap_sub_off: u64 = (tap_row_offset + sub_off) * H * 4;

            if (sub_off > 0) enc.memoryBarrier();

            // Stage 1: Mix taps for all `NL` layers (+ Markov `newest` on final sub-chunk) concurrently!
            const mix_p = kernels_mod.DSparkMixParams{
                .m = @intCast(sub_m),
                .dim = @intCast(H),
                .tap_count = @intCast(T),
                .tap_stride_elems = @intCast(tap_m_stride * H),
                .eps = dc.rms_norm_eps,
            };
            for (0..NL) |li| {
                const L = self.dw.layers[li];
                enc.dispatchThreadgroupsFast(
                    &self.kernels.dspark_mix_taps,
                    .{ sub_m, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = taps_buf, .offset = tap_sub_off, .index = 0 },
                        .{ .buffer = &self.dw.buf, .offset = self.dw.alpha_off + li * T * 4, .index = 1 },
                        .{ .buffer = &self.dw.buf, .offset = L.dflare_norm_off, .index = 2 },
                        .{ .buffer = &self.mixed_ctx_buf, .offset = li * mixed_layer_bytes, .index = 3 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.DSparkMixParams, &mix_p, 4)},
                );
            }
            if (is_last_sub) {
                const mix_newest = kernels_mod.DSparkMixParams{
                    .m = 1,
                    .dim = @intCast(H),
                    .tap_count = @intCast(T),
                    .tap_stride_elems = @intCast(tap_m_stride * H),
                    .eps = dc.rms_norm_eps,
                };
                enc.dispatchThreadgroupsFast(
                    &self.kernels.dspark_mix_taps,
                    .{ 1, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = taps_buf, .offset = (tap_row_offset + m - 1) * H * 4, .index = 0 },
                        .{ .buffer = &self.dw.buf, .offset = self.dw.alpha_off + NL * T * 4, .index = 1 },
                        .{ .buffer = &self.dw.buf, .offset = self.dw.markov_dflare_norm_off, .index = 2 },
                        .{ .buffer = sb.newest_buf, .index = 3 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.DSparkMixParams, &mix_newest, 4)},
                );
            }
            enc.memoryBarrier();

            // Stage 2: All `NL` context K/V projections run concurrently (fused `k_ctx + v_ctx` per layer)!
            const use_h8_ctx = (self.dw.hint8 != null and self.kernels.hint8 != null);
            const use_q_ctx = (!use_h8_ctx and self.blk_q_fmt != .none and self.blk_q_ready and sub_m <= 8);
            if (use_h8_ctx) {
                const h8 = &self.dw.hint8.?;
                const hk = &self.kernels.hint8.?;
                const max_blk_k = @max(@max(dc.intermediate_size, dc.qDim()), H);
                const blk_act_bytes = alignUp64(hint8_mod.activationBytesPerColumn(dc.block_size, hk.supports_nax) * max_blk_k);
                for (0..NL) |li| {
                    const m_off = li * mixed_layer_bytes;
                    const act_off = blk_act_bytes + @as(u64, li) * self.hint8_ctx_act_stride;
                    const sc_off = @as(u64, li + 1) * self.hint8_ctx_scale_stride;
                    hk.encodePrepActAuto(enc, &self.mixed_ctx_buf, m_off, false, &self.hint8_act_buf.?, act_off, &self.hint8_act_scales.?, sc_off, @intCast(sub_m), @intCast(H), true, h8.seed);
                }
                enc.memoryBarrier();
                for (0..NL) |li| {
                    const kv_off = li * kv_layer_bytes;
                    const act_off = blk_act_bytes + @as(u64, li) * self.hint8_ctx_act_stride;
                    const sc_off = @as(u64, li + 1) * self.hint8_ctx_scale_stride;
                    hk.encodeHint8Stacked(
                        enc,
                        &self.hint8_act_buf.?,
                        act_off,
                        &self.hint8_act_scales.?,
                        sc_off,
                        h8.bankView(h8.layers[li].kv_ctx_bank),
                        .{
                            .{ .buf = &self.k_ctx_tmp, .offset = kv_off },
                            .{ .buf = &self.v_ctx_tmp, .offset = kv_off },
                            .{ .buf = &self.k_ctx_tmp, .offset = kv_off },
                            .{ .buf = &self.k_ctx_tmp, .offset = kv_off },
                        },
                        false,
                        @intCast(sub_m),
                        true,
                        false,
                    );
                }
            } else {
                for (0..NL) |li| {
                    const L = self.dw.layers[li];
                    const m_off = li * mixed_layer_bytes;
                    const kv_off = li * kv_layer_bytes;
                    if (use_q_ctx) {
                        const QL = self.blk_q_layers[li];
                        self.encodeBlkQuantFused2Or3(
                            enc,
                            &self.mixed_ctx_buf,
                            m_off,
                            QL.k_ctx_p,
                            QL.k_ctx_s,
                            QL.v_ctx_p,
                            QL.v_ctx_s,
                            QL.k_ctx_p,
                            QL.k_ctx_s,
                            &self.k_ctx_tmp,
                            kv_off,
                            &self.v_ctx_tmp,
                            kv_off,
                            &self.k_ctx_tmp,
                            kv_off,
                            @intCast(sub_m),
                            @intCast(H),
                            @intCast(KV),
                            @intCast(KV),
                            0,
                        );
                    } else {
                        try self.encodeLinearFused2Or3(
                            enc,
                            &self.mixed_ctx_buf,
                            m_off,
                            L.k_proj_ctx_off,
                            L.v_proj_ctx_off,
                            L.k_proj_ctx_off,
                            &self.k_ctx_tmp,
                            kv_off,
                            &self.v_ctx_tmp,
                            kv_off,
                            &self.k_ctx_tmp,
                            kv_off,
                            @intCast(sub_m),
                            @intCast(H),
                            @intCast(KV),
                            @intCast(KV),
                            0,
                        );
                    }
                }
            }
            enc.memoryBarrier();

            // Stage 3: All `NL` context head-norm + RoPE + KV cache appends run concurrently!
            for (0..NL) |li| {
                const L = self.dw.layers[li];
                const kv_off = li * kv_layer_bytes;
                const rope_p = kernels_mod.DSparkRopeParams{
                    .m = @intCast(sub_m),
                    .num_heads = @intCast(dc.num_key_value_heads),
                    .head_dim = @intCast(dc.head_dim),
                    .start_pos = @intCast(start_pos + sub_off),
                    .cache_cap = @intCast(self.layerCacheCap(li)),
                    .write_to_cache = 1,
                    .rope_theta = dc.rope_theta,
                    .eps = dc.rms_norm_eps,
                };
                enc.dispatchThreadgroupsFast(
                    &self.kernels.dspark_head_norm_rope,
                    .{ dc.num_key_value_heads, sub_m, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = &self.k_ctx_tmp, .offset = kv_off, .index = 0 },
                        .{ .buffer = &self.dw.buf, .offset = L.k_norm_ctx_off, .index = 1 },
                        .{ .buffer = &self.v_ctx_tmp, .offset = kv_off, .index = 2 },
                        .{ .buffer = &sb.k_caches[li], .index = 3 },
                        .{ .buffer = &sb.v_caches[li], .index = 4 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.DSparkRopeParams, &rope_p, 5)},
                );
            }

            sub_off += sub_m;
        }
    }

    /// Ingests `m` newly committed target-model tokens' tapped hidden states into DSpark's context KV cache
    /// and updates `newest_buf` from token `m - 1`.
    /// `taps_buf` has layout `[tap_count, tap_m_stride, H]` F32.
    pub fn ingestTaps(
        self: *DSparkSession,
        taps_buf: *const Buffer,
        tap_m_stride: usize,
        m: usize,
        start_pos: usize,
    ) !void {
        if (m == 0) return;

        // Observe completed verify / plain decode latency when managed by `draftBlock()`.
        const t_enter = monotonicNs();
        switch (self.adaptive.pending) {
            .dspark => {
                if (start_pos == self.ctx_len and self.adaptive.pending_k > 0) {
                    const verify_ns = t_enter -| self.adaptive.pending_t0_ns;
                    const accepted = m -| 1;
                    self.adaptive.recordOutcome(self.adaptive.pending_k, accepted, 0, verify_ns);
                }
                self.adaptive.pending = .none;
            },
            .plain => {
                if (start_pos == self.ctx_len and m == 1) {
                    const plain_ns = t_enter -| self.adaptive.pending_t0_ns;
                    self.adaptive.recordPlainDecodeNs(plain_ns);
                }
                self.adaptive.pending = .none;
            },
            .none => {},
        }

        try self.ensureKvCap(start_pos + m);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        try self.encodeIngestTaps(&enc, taps_buf, tap_m_stride, m, start_pos);

        enc.end();
        _ = try cmd.commitAndWait(null, "dspark");
        const t_done = monotonicNs();
        if (m <= self.cfg.block_size) {
            self.adaptive.recordIngestNs(t_done -| t_enter);
        }
        self.ctx_len = start_pos + m;
    }

    /// Drafts up to `out_tokens.len` (`<= block_size - 1`) candidate tokens starting after `anchor_tok`,
    /// using online cost-aware adaptive `K` selection (returning `0` during cooloff when plain decode wins).
    pub fn draftBlock(
        self: *DSparkSession,
        anchor_tok: u32,
        out_tokens: []u32,
    ) !usize {
        const dc = self.cfg;
        const max_draft = dc.block_size - 1;
        const req_k = @min(out_tokens.len, max_draft);
        if (req_k == 0 or self.ctx_len == 0) return 0;

        const n_draft = self.adaptive.chooseDraftLen(req_k);
        if (n_draft == 0) {
            self.adaptive.pending = .plain;
            self.adaptive.pending_k = 0;
            self.adaptive.pending_t0_ns = monotonicNs();
            return 0;
        }

        const t0 = monotonicNs();
        const got = try self.draftBlockFixed(anchor_tok, out_tokens[0..n_draft]);
        const t1 = monotonicNs();
        if (got > 0) {
            self.adaptive.recordSingleCbDraftNs(got, t1 -| t0);
            self.adaptive.pending = .dspark;
            self.adaptive.pending_k = got;
            self.adaptive.pending_t0_ns = t1;
        }
        return got;
    }

    fn encodeQuantizeBlkWeight(
        self: *const DSparkSession,
        enc: *ComputeEncoder,
        w_off: u64,
        q_off: u64,
        s_off: u64,
        rows: u32,
        k: u32,
    ) void {
        switch (self.blk_q_fmt) {
            .q8_0 => {
                if (comptime @hasField(Inkling2KernelLib, "quantize_bf16_to_q8_0")) {
                    if (self.kernels.quantize_bf16_to_q8_0) |*pipe| {
                        const params = kernels_mod.QuantQ4Params{ .rows = rows, .k = k };
                        enc.dispatchThreadgroupsFast(
                            pipe,
                            .{ (rows + 3) / 4, 1, 1 },
                            .{ 128, 1, 1 },
                            &.{
                                .{ .buffer = &self.dw.buf, .offset = w_off, .index = 0 },
                                .{ .buffer = &self.blk_q_packed.?, .offset = q_off, .index = 1 },
                                .{ .buffer = &self.blk_q_scales.?, .offset = s_off, .index = 2 },
                            },
                            &.{BytesBinding.fromValue(kernels_mod.QuantQ4Params, &params, 3)},
                        );
                    }
                }
            },
            .q4_0 => {
                self.kernels.encodeQuantizeBf16ToQ4_0(
                    enc,
                    &self.dw.buf,
                    w_off,
                    &self.blk_q_packed.?,
                    q_off,
                    &self.blk_q_scales.?,
                    s_off,
                    rows,
                    k,
                );
            },
            .none => {},
        }
    }

    fn encodeBlkQuantLinear(
        self: *const DSparkSession,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        q_off: u64,
        s_off: u64,
        res_buf: ?*const Buffer,
        res_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        m: u32,
        n: u32,
        k: u32,
    ) void {
        const params = kernels_mod.LinearParams{
            .m = m,
            .n = n,
            .k = k,
            .has_bias = 0,
            .add_residual = if (res_buf != null) 1 else 0,
            .softcap = 0.0,
        };
        const r_buf = res_buf orelse out_buf;
        const r_off = if (res_buf != null) res_off else 0;
        const bufs = [_]metal.BufferBinding{
            .{ .buffer = x_buf, .offset = x_off, .index = 0 },
            .{ .buffer = self.blkQPackedBuf(), .offset = q_off, .index = 1 },
            .{ .buffer = self.blkQScalesBuf(), .offset = s_off, .index = 2 },
            .{ .buffer = r_buf, .offset = r_off, .index = 3 },
            .{ .buffer = out_buf, .offset = out_off, .index = 4 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(kernels_mod.LinearParams, &params, 5)};
        switch (self.blk_q_fmt) {
            .q8_0 => {
                if (comptime @hasField(Inkling2KernelLib, "q8_0_gemm_8x32_f32")) {
                    if (self.kernels.q8_0_gemm_8x32_f32) |*pipe| {
                        enc.dispatchThreadgroupsFast(pipe, .{ (n + 31) / 32, 1, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
                    }
                }
            },
            .q4_0 => {
                if (comptime @hasField(Inkling2KernelLib, "q4_0_gemm_8x32_f32")) {
                    if (self.kernels.q4_0_gemm_8x32_f32) |*pipe| {
                        enc.dispatchThreadgroupsFast(pipe, .{ (n + 31) / 32, 1, 1 }, .{ 128, 1, 1 }, &bufs, &bytes);
                    }
                }
            },
            .none => {},
        }
    }

    fn encodeBlkQuantFused2Or3(
        self: *const DSparkSession,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        q0_off: u64,
        s0_off: u64,
        q1_off: u64,
        s1_off: u64,
        q2_off: u64,
        s2_off: u64,
        out0_buf: *const Buffer,
        out0_off: u64,
        out1_buf: *const Buffer,
        out1_off: u64,
        out2_buf: *const Buffer,
        out2_off: u64,
        m: u32,
        k: u32,
        n0: u32,
        n1: u32,
        n2: u32,
    ) void {
        if (self.blk_q_fmt == .q8_0) {
            if (comptime @hasField(Inkling2KernelLib, "q8_0_gemm_fused3_8x32_f32")) {
                if (self.kernels.q8_0_gemm_fused3_8x32_f32) |*pipe| {
                    const t0: u32 = if (n0 > 0) (n0 + 31) / 32 else 0;
                    const t1: u32 = if (n1 > 0) (n1 + 31) / 32 else 0;
                    const t2: u32 = if (n2 > 0) (n2 + 31) / 32 else 0;
                    const params = kernels_mod.LinearFused4Params{
                        .m = m,
                        .k = k,
                        .n0 = n0,
                        .n1 = n1,
                        .n2 = n2,
                        .n3 = 0,
                    };
                    enc.dispatchThreadgroupsFast(
                        pipe,
                        .{ t0 + t1 + t2, 1, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = x_buf, .offset = x_off, .index = 0 },
                            .{ .buffer = self.blkQPackedBuf(), .offset = q0_off, .index = 1 },
                            .{ .buffer = self.blkQScalesBuf(), .offset = s0_off, .index = 2 },
                            .{ .buffer = self.blkQPackedBuf(), .offset = q1_off, .index = 3 },
                            .{ .buffer = self.blkQScalesBuf(), .offset = s1_off, .index = 4 },
                            .{ .buffer = self.blkQPackedBuf(), .offset = if (n2 > 0) q2_off else q0_off, .index = 5 },
                            .{ .buffer = self.blkQScalesBuf(), .offset = if (n2 > 0) s2_off else s0_off, .index = 6 },
                            .{ .buffer = out0_buf, .offset = out0_off, .index = 7 },
                            .{ .buffer = out1_buf, .offset = out1_off, .index = 8 },
                            .{ .buffer = out2_buf, .offset = out2_off, .index = 9 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.LinearFused4Params, &params, 10)},
                    );
                    return;
                }
            }
        }
        if (n0 > 0) self.encodeBlkQuantLinear(enc, x_buf, x_off, q0_off, s0_off, null, 0, out0_buf, out0_off, m, n0, k);
        if (n1 > 0) self.encodeBlkQuantLinear(enc, x_buf, x_off, q1_off, s1_off, null, 0, out1_buf, out1_off, m, n1, k);
        if (n2 > 0) self.encodeBlkQuantLinear(enc, x_buf, x_off, q2_off, s2_off, null, 0, out2_buf, out2_off, m, n2, k);
    }

    /// Drafts `min(out_tokens.len, block_size - 1)` candidate tokens in ONE single concurrent
    /// Metal 4 command buffer (0 intermediate CPU-GPU syncs, 0 logits downloads):
    /// 3-layer B=8 DSpark block (Q8_0/Q4_0 double-buffered `8x32` NAX when loaded, else BF16)
    /// + all `n_draft` autoregressive Markov RNN steps (`encodeDSparkMarkovPackDev` + `encodeQ4_0UnembedArgmax`).
    pub fn draftBlockFixed(
        self: *DSparkSession,
        anchor_tok: u32,
        out_tokens: []u32,
    ) !usize {
        return self.draftBlockFixedInternal(anchor_tok, out_tokens, null, 0, 0, 0);
    }

    /// Same as `draftBlockFixed`, but fuses deferred target-model tap ingestion (`ingest_m` tokens
    /// starting at `ingest_start_pos`) at the start of the SAME command buffer — eliminating the
    /// standalone `ingestTaps` CB commit/wait round-trip every speculative step.
    pub fn draftBlockFixedWithIngest(
        self: *DSparkSession,
        anchor_tok: u32,
        out_tokens: []u32,
        taps_buf: *const Buffer,
        tap_m_stride: usize,
        ingest_m: usize,
        ingest_start_pos: usize,
    ) !usize {
        return self.draftBlockFixedInternal(anchor_tok, out_tokens, taps_buf, tap_m_stride, ingest_m, ingest_start_pos);
    }

    const LazyQuantFlags = struct {
        unembed: bool,
        blk: bool,
    };

    fn encodeLazyQuantIfNeeded(self: *const DSparkSession, enc: *ComputeEncoder) LazyQuantFlags {
        const dc = self.cfg;
        const H = dc.hidden_size;
        const Q = dc.qDim();
        const KV = dc.kvDim();
        const I = dc.intermediate_size;
        const V_unpad = self.weights.config.unpadded_vocab_size;

        const quantize_unembed_now = (self.unembed_q4_packed != null and !self.unembed_q4_ready);
        if (quantize_unembed_now) {
            if (!self.weights.has_bf16_unembed) {
                if (self.weights.hint8) |*h8| {
                    if (self.kernels.hint8) |*hk| {
                        const u_view = h8.matrixView(h8.unembed, &self.weights.trunk_buf, self.weights.shard_bufs);
                        hk.encodeConvertHint8ToQ4_0(
                            enc,
                            u_view,
                            &self.unembed_q4_packed.?,
                            0,
                            &self.unembed_q4_scales.?,
                            0,
                        );
                    }
                }
            } else {
                self.kernels.encodeQuantizeBf16ToQ4_0(
                    enc,
                    &self.weights.trunk_buf,
                    self.weights.unembed_off,
                    &self.unembed_q4_packed.?,
                    0,
                    &self.unembed_q4_scales.?,
                    0,
                    @intCast(V_unpad),
                    @intCast(H),
                );
            }
        }

        const quantize_blk_now = (self.blk_q_fmt != .none and !self.blk_q_ready);
        if (quantize_blk_now) {
            for (0..dc.num_hidden_layers) |li| {
                const L = self.dw.layers[li];
                const QL = self.blk_q_layers[li];
                self.encodeQuantizeBlkWeight(enc, L.q_proj_off, QL.q_p, QL.q_s, @intCast(Q), @intCast(H));
                self.encodeQuantizeBlkWeight(enc, L.k_proj_off, QL.k_p, QL.k_s, @intCast(KV), @intCast(H));
                self.encodeQuantizeBlkWeight(enc, L.v_proj_off, QL.v_p, QL.v_s, @intCast(KV), @intCast(H));
                self.encodeQuantizeBlkWeight(enc, L.k_proj_ctx_off, QL.k_ctx_p, QL.k_ctx_s, @intCast(KV), @intCast(H));
                self.encodeQuantizeBlkWeight(enc, L.v_proj_ctx_off, QL.v_ctx_p, QL.v_ctx_s, @intCast(KV), @intCast(H));
                self.encodeQuantizeBlkWeight(enc, L.o_proj_off, QL.o_p, QL.o_s, @intCast(H), @intCast(Q));
                self.encodeQuantizeBlkWeight(enc, L.gate_proj_off, QL.gate_p, QL.gate_s, @intCast(I), @intCast(H));
                self.encodeQuantizeBlkWeight(enc, L.up_proj_off, QL.up_p, QL.up_s, @intCast(I), @intCast(H));
                self.encodeQuantizeBlkWeight(enc, L.down_proj_off, QL.down_p, QL.down_s, @intCast(H), @intCast(I));
            }
        }
        return .{ .unembed = quantize_unembed_now, .blk = quantize_blk_now };
    }

    /// Eagerly runs any pending one-time GPU weight quantizations for DSpark when it is the active drafter.
    pub fn prewarmLazyQuant(self: *DSparkSession) !void {
        try self.ensureUnembedQ4Allocated();
        const need_u4 = (self.unembed_q4_packed != null and !self.unembed_q4_ready);
        const need_blk = (self.blk_q_fmt != .none and !self.blk_q_ready);
        if (!need_u4 and !need_blk) return;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        const qf = self.encodeLazyQuantIfNeeded(&enc);
        enc.end();
        _ = try cmd.commitAndWait(null, "dspark_prewarm_quant");

        if (qf.unembed) self.unembed_q4_ready = true;
        if (qf.blk) self.blk_q_ready = true;
    }

    fn encodeInitBlock(
        self: *const DSparkSession,
        enc: *ComputeEncoder,
        init_p: kernels_mod.DSparkBlockInitParams,
    ) void {
        const H = self.cfg.hidden_size;
        const B = self.cfg.block_size;
        if (self.weights.embed_is_a8g64) {
            enc.dispatchThreadsFast(
                &self.kernels.dspark_init_block_a8g64,
                .{ H, B, 1 },
                .{ @min(@as(u64, 256), H), 1, 1 },
                &.{
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_off, .index = 0 },
                    .{ .buffer = &self.dw.buf, .offset = self.dw.mask_embed_off, .index = 1 },
                    .{ .buffer = &self.blk_h, .index = 2 },
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_scales_off, .index = 4 },
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_biases_off, .index = 5 },
                },
                &.{BytesBinding.fromValue(kernels_mod.DSparkBlockInitParams, &init_p, 3)},
            );
        } else {
            enc.dispatchThreadsFast(
                &self.kernels.dspark_init_block,
                .{ H, B, 1 },
                .{ @min(@as(u64, 256), H), 1, 1 },
                &.{
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_off, .index = 0 },
                    .{ .buffer = &self.dw.buf, .offset = self.dw.mask_embed_off, .index = 1 },
                    .{ .buffer = &self.blk_h, .index = 2 },
                },
                &.{BytesBinding.fromValue(kernels_mod.DSparkBlockInitParams, &init_p, 3)},
            );
        }
    }

    fn encodeDraftSlotInCb(
        self: *const DSparkSession,
        enc: *ComputeEncoder,
        slot: usize,
        anchor_tok: u32,
        n_draft: usize,
        eff_ctx_len: usize,
        tok_buf_off: u64,
        taps_buf: ?*const Buffer,
        tap_m_stride: usize,
        ingest_row_off: usize,
        ingest_m: usize,
        ingest_start_pos: usize,
    ) !void {
        const sb = try self.slotBuffers(slot);
        const dc = self.cfg;
        const B = dc.block_size;
        const H = dc.hidden_size;
        const Q = dc.qDim();
        const KV = dc.kvDim();
        const I = dc.intermediate_size;
        const R = dc.markov_rank;
        const V_unpad = self.weights.config.unpadded_vocab_size;
        const rnn_in = 2 * R + 2 * H;
        const has_ingest = (taps_buf != null and ingest_m > 0);

        // 1. Seed B-token DSpark block (`blk_h`), anchor `embed_norm`, and Layer 0 `in_norm`.
        //    When deferred tap ingestion fits in a single sub-chunk (`ingest_m <= max_ingest`,
        //    100% of speculative steps), overlap all 3 ingest stages with `dspark_init_block`,
        //    `embed_norm(blk_h[0])`, and Layer 0 `in_norm(blk_h -> blk_norm)` — eliminating
        //    2 full GPU memory barriers and 2 serial small-grid dispatches every step!
        const init_p = kernels_mod.DSparkBlockInitParams{
            .block_size = @intCast(B),
            .hidden = @intCast(H),
            .anchor_tok = anchor_tok,
        };
        const NL = dc.num_hidden_layers;
        const mixed_layer_bytes: u64 = self.max_ingest * H * 4;
        const kv_layer_bytes: u64 = self.max_ingest * KV * 4;
        const use_h8_blk = (self.dw.hint8 != null and self.kernels.hint8 != null);
        const fuse_ingest_l0 = has_ingest and ingest_m <= self.max_ingest and !use_h8_blk;
        const use_q_ctx_ingest = (!use_h8_blk and self.blk_q_fmt != .none and ingest_m <= 8);
        const defer_ctx_tail_layers = fuse_ingest_l0 and NL > 1;
        const ctx_rope_p0 = kernels_mod.DSparkRopeParams{
            .m = @intCast(ingest_m),
            .num_heads = @intCast(dc.num_key_value_heads),
            .head_dim = @intCast(dc.head_dim),
            .start_pos = @intCast(ingest_start_pos),
            .cache_cap = @intCast(self.layerCacheCap(0)),
            .write_to_cache = 1,
            .rope_theta = dc.rope_theta,
            .eps = dc.rms_norm_eps,
        };
        if (fuse_ingest_l0) {
            const T = dc.tap_count;
            const tap_sub_off: u64 = ingest_row_off * H * 4;

            // Stage 1: `dspark_init_block` || `dspark_mix_taps` (all NL layers + Markov `newest`).
            self.encodeInitBlock(enc, init_p);
            const mix_p = kernels_mod.DSparkMixParams{
                .m = @intCast(ingest_m),
                .dim = @intCast(H),
                .tap_count = @intCast(T),
                .tap_stride_elems = @intCast(tap_m_stride * H),
                .eps = dc.rms_norm_eps,
            };
            for (0..NL) |li| {
                const L = self.dw.layers[li];
                enc.dispatchThreadgroupsFast(
                    &self.kernels.dspark_mix_taps,
                    .{ ingest_m, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = taps_buf.?, .offset = tap_sub_off, .index = 0 },
                        .{ .buffer = &self.dw.buf, .offset = self.dw.alpha_off + li * T * 4, .index = 1 },
                        .{ .buffer = &self.dw.buf, .offset = L.dflare_norm_off, .index = 2 },
                        .{ .buffer = &self.mixed_ctx_buf, .offset = li * mixed_layer_bytes, .index = 3 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.DSparkMixParams, &mix_p, 4)},
                );
            }
            const mix_newest = kernels_mod.DSparkMixParams{
                .m = 1,
                .dim = @intCast(H),
                .tap_count = @intCast(T),
                .tap_stride_elems = @intCast(tap_m_stride * H),
                .eps = dc.rms_norm_eps,
            };
            enc.dispatchThreadgroupsFast(
                &self.kernels.dspark_mix_taps,
                .{ 1, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = taps_buf.?, .offset = (ingest_row_off + ingest_m - 1) * H * 4, .index = 0 },
                    .{ .buffer = &self.dw.buf, .offset = self.dw.alpha_off + NL * T * 4, .index = 1 },
                    .{ .buffer = &self.dw.buf, .offset = self.dw.markov_dflare_norm_off, .index = 2 },
                    .{ .buffer = sb.newest_buf, .index = 3 },
                },
                &.{BytesBinding.fromValue(kernels_mod.DSparkMixParams, &mix_newest, 4)},
            );
            enc.memoryBarrier();

            // Stage 2: anchor `embed_norm` (row 0 of `blk_h`) || Layer 0 context K/V projection only
            // (layers `1..NL-1` overlap with Layer 0 QKV & RoPE so they add zero critical-path cost!).
            try self.kernels.encodeRmsNorm(
                enc,
                &self.blk_h,
                0,
                &self.weights.trunk_buf,
                self.weights.embed_norm_off,
                &self.blk_h,
                0,
                1,
                @intCast(H),
                self.weights.config.rms_norm_eps,
            );
            {
                const L0 = self.dw.layers[0];
                if (use_q_ctx_ingest) {
                    const QL0 = self.blk_q_layers[0];
                    self.encodeBlkQuantFused2Or3(
                        enc,
                        &self.mixed_ctx_buf,
                        0,
                        QL0.k_ctx_p,
                        QL0.k_ctx_s,
                        QL0.v_ctx_p,
                        QL0.v_ctx_s,
                        QL0.k_ctx_p,
                        QL0.k_ctx_s,
                        &self.k_ctx_tmp,
                        0,
                        &self.v_ctx_tmp,
                        0,
                        &self.k_ctx_tmp,
                        0,
                        @intCast(ingest_m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(KV),
                        0,
                    );
                } else {
                    try self.encodeLinearFused2Or3(
                        enc,
                        &self.mixed_ctx_buf,
                        0,
                        L0.k_proj_ctx_off,
                        L0.v_proj_ctx_off,
                        L0.k_proj_ctx_off,
                        &self.k_ctx_tmp,
                        0,
                        &self.v_ctx_tmp,
                        0,
                        &self.k_ctx_tmp,
                        0,
                        @intCast(ingest_m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(KV),
                        0,
                    );
                }
            }
            enc.memoryBarrier();

            // Stage 3: Layer 0 `in_norm` (`blk_h -> blk_norm`) || Layer 0 context head_norm + RoPE + KV cache append.
            try self.kernels.encodeRmsNorm(enc, &self.blk_h, 0, &self.dw.buf, self.dw.layers[0].in_norm_off, &self.blk_norm, 0, @intCast(B), @intCast(H), dc.rms_norm_eps);
            enc.dispatchThreadgroupsFast(
                &self.kernels.dspark_head_norm_rope,
                .{ dc.num_key_value_heads, ingest_m, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = &self.k_ctx_tmp, .offset = 0, .index = 0 },
                    .{ .buffer = &self.dw.buf, .offset = self.dw.layers[0].k_norm_ctx_off, .index = 1 },
                    .{ .buffer = &self.v_ctx_tmp, .offset = 0, .index = 2 },
                    .{ .buffer = &sb.k_caches[0], .index = 3 },
                    .{ .buffer = &sb.v_caches[0], .index = 4 },
                },
                &.{BytesBinding.fromValue(kernels_mod.DSparkRopeParams, &ctx_rope_p0, 5)},
            );
            enc.memoryBarrier();
        } else {
            self.encodeInitBlock(enc, init_p);
            if (has_ingest) {
                try self.encodeIngestTapsForSlot(enc, slot, taps_buf.?, tap_m_stride, ingest_row_off, ingest_m, ingest_start_pos);
            }
            enc.memoryBarrier();

            // Apply embed_norm to anchor slot 0 only so it matches target trunk scale.
            try self.kernels.encodeRmsNorm(
                enc,
                &self.blk_h,
                0,
                &self.weights.trunk_buf,
                self.weights.embed_norm_off,
                &self.blk_h,
                0,
                1,
                @intCast(H),
                self.weights.config.rms_norm_eps,
            );
            enc.memoryBarrier();
        }

        var cur_h: *const Buffer = &self.blk_h;
        var alt_h: *const Buffer = &self.blk_o;

        for (0..dc.num_hidden_layers) |li| {
            const L = self.dw.layers[li];
            if (!(fuse_ingest_l0 and li == 0)) {
                try self.kernels.encodeRmsNorm(enc, cur_h, 0, &self.dw.buf, L.in_norm_off, &self.blk_norm, 0, @intCast(B), @intCast(H), dc.rms_norm_eps);
                enc.memoryBarrier();
            }

            // Q, K, V projections: HINT8-PC Dual-FP16 NAX, or Q8_0/Q4_0 `8x32` NAX, else BF16 fused4.
            if (use_h8_blk) {
                const h8 = &self.dw.hint8.?;
                const hk = &self.kernels.hint8.?;
                hk.encodePrepActAuto(enc, &self.blk_norm, 0, false, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, @intCast(B), @intCast(H), true, h8.seed);
                enc.memoryBarrier();
                hk.encodeHint8Stacked(
                    enc,
                    &self.hint8_act_buf.?,
                    0,
                    &self.hint8_act_scales.?,
                    0,
                    h8.bankView(h8.layers[li].qkv_bank),
                    .{
                        .{ .buf = &self.blk_q, .offset = 0 },
                        .{ .buf = &self.blk_k, .offset = 0 },
                        .{ .buf = &self.blk_v, .offset = 0 },
                        .{ .buf = &self.blk_q, .offset = 0 },
                    },
                    false,
                    @intCast(B),
                    true,
                    false,
                );
            } else if (self.blk_q_fmt != .none) {
                const QL = self.blk_q_layers[li];
                self.encodeBlkQuantFused2Or3(
                    enc,
                    &self.blk_norm,
                    0,
                    QL.q_p,
                    QL.q_s,
                    QL.k_p,
                    QL.k_s,
                    QL.v_p,
                    QL.v_s,
                    &self.blk_q,
                    0,
                    &self.blk_k,
                    0,
                    &self.blk_v,
                    0,
                    @intCast(B),
                    @intCast(H),
                    @intCast(Q),
                    @intCast(KV),
                    @intCast(KV),
                );
            } else {
                try self.encodeLinearFused2Or3(
                    enc,
                    &self.blk_norm,
                    0,
                    L.q_proj_off,
                    L.k_proj_off,
                    L.v_proj_off,
                    &self.blk_q,
                    0,
                    &self.blk_k,
                    0,
                    &self.blk_v,
                    0,
                    @intCast(B),
                    @intCast(H),
                    @intCast(Q),
                    @intCast(KV),
                    @intCast(KV),
                );
            }
            // Overlap layers `1..NL-1` context K/V projections with Layer 0 QKV (disjoint buffers!).
            if (defer_ctx_tail_layers and li == 0) {
                for (1..NL) |cli| {
                    const CL = self.dw.layers[cli];
                    const m_off = cli * mixed_layer_bytes;
                    const kv_off = cli * kv_layer_bytes;
                    if (use_q_ctx_ingest) {
                        const CQL = self.blk_q_layers[cli];
                        self.encodeBlkQuantFused2Or3(
                            enc,
                            &self.mixed_ctx_buf,
                            m_off,
                            CQL.k_ctx_p,
                            CQL.k_ctx_s,
                            CQL.v_ctx_p,
                            CQL.v_ctx_s,
                            CQL.k_ctx_p,
                            CQL.k_ctx_s,
                            &self.k_ctx_tmp,
                            kv_off,
                            &self.v_ctx_tmp,
                            kv_off,
                            &self.k_ctx_tmp,
                            kv_off,
                            @intCast(ingest_m),
                            @intCast(H),
                            @intCast(KV),
                            @intCast(KV),
                            0,
                        );
                    } else {
                        try self.encodeLinearFused2Or3(
                            enc,
                            &self.mixed_ctx_buf,
                            m_off,
                            CL.k_proj_ctx_off,
                            CL.v_proj_ctx_off,
                            CL.k_proj_ctx_off,
                            &self.k_ctx_tmp,
                            kv_off,
                            &self.v_ctx_tmp,
                            kv_off,
                            &self.k_ctx_tmp,
                            kv_off,
                            @intCast(ingest_m),
                            @intCast(H),
                            @intCast(KV),
                            @intCast(KV),
                            0,
                        );
                    }
                }
            }
            enc.memoryBarrier();

            // On the final DSpark layer, only query rows `1..n_draft` are read after SDPA (rows
            // `n_draft+1..B-1` are dead), while `k_blk`/`v_blk` keep all `B` rows for full block attention.
            const is_last_layer = (li + 1 == dc.num_hidden_layers);
            const q_active_m: usize = if (is_last_layer) @min(n_draft + 1, B) else B;

            // Q and K head norm + RoPE run concurrently (disjoint buffers), along with tail context
            // KV cache appends (`1..NL-1`) on Layer 0.
            const layer_cap: u32 = @intCast(self.layerCacheCap(li));
            const q_rope_p = kernels_mod.DSparkRopeParams{
                .m = @intCast(q_active_m),
                .num_heads = @intCast(dc.num_attention_heads),
                .head_dim = @intCast(dc.head_dim),
                .start_pos = @intCast(eff_ctx_len),
                .cache_cap = layer_cap,
                .write_to_cache = 0,
                .rope_theta = dc.rope_theta,
                .eps = dc.rms_norm_eps,
            };
            enc.dispatchThreadgroupsFast(
                &self.kernels.dspark_head_norm_rope,
                .{ dc.num_attention_heads, q_active_m, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = &self.blk_q, .index = 0 },
                    .{ .buffer = &self.dw.buf, .offset = L.q_norm_off, .index = 1 },
                    .{ .buffer = &self.blk_v, .index = 2 },
                    .{ .buffer = &sb.k_caches[li], .index = 3 },
                    .{ .buffer = &sb.v_caches[li], .index = 4 },
                },
                &.{BytesBinding.fromValue(kernels_mod.DSparkRopeParams, &q_rope_p, 5)},
            );

            const k_rope_p = kernels_mod.DSparkRopeParams{
                .m = @intCast(B),
                .num_heads = @intCast(dc.num_key_value_heads),
                .head_dim = @intCast(dc.head_dim),
                .start_pos = @intCast(eff_ctx_len),
                .cache_cap = layer_cap,
                .write_to_cache = 0,
                .rope_theta = dc.rope_theta,
                .eps = dc.rms_norm_eps,
            };
            enc.dispatchThreadgroupsFast(
                &self.kernels.dspark_head_norm_rope,
                .{ dc.num_key_value_heads, B, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = &self.blk_k, .index = 0 },
                    .{ .buffer = &self.dw.buf, .offset = L.k_norm_off, .index = 1 },
                    .{ .buffer = &self.blk_v, .index = 2 },
                    .{ .buffer = &sb.k_caches[li], .index = 3 },
                    .{ .buffer = &sb.v_caches[li], .index = 4 },
                },
                &.{BytesBinding.fromValue(kernels_mod.DSparkRopeParams, &k_rope_p, 5)},
            );
            if (defer_ctx_tail_layers and li == 0) {
                for (1..NL) |cli| {
                    const CL = self.dw.layers[cli];
                    const kv_off = cli * kv_layer_bytes;
                    const tail_rope_p = kernels_mod.DSparkRopeParams{
                        .m = @intCast(ingest_m),
                        .num_heads = @intCast(dc.num_key_value_heads),
                        .head_dim = @intCast(dc.head_dim),
                        .start_pos = @intCast(ingest_start_pos),
                        .cache_cap = @intCast(self.layerCacheCap(cli)),
                        .write_to_cache = 1,
                        .rope_theta = dc.rope_theta,
                        .eps = dc.rms_norm_eps,
                    };
                    enc.dispatchThreadgroupsFast(
                        &self.kernels.dspark_head_norm_rope,
                        .{ dc.num_key_value_heads, ingest_m, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = &self.k_ctx_tmp, .offset = kv_off, .index = 0 },
                            .{ .buffer = &self.dw.buf, .offset = CL.k_norm_ctx_off, .index = 1 },
                            .{ .buffer = &self.v_ctx_tmp, .offset = kv_off, .index = 2 },
                            .{ .buffer = &sb.k_caches[cli], .index = 3 },
                            .{ .buffer = &sb.v_caches[cli], .index = 4 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.DSparkRopeParams, &tail_rope_p, 5)},
                    );
                }
            }
            enc.memoryBarrier();

            const sdpa_p = kernels_mod.DSparkSdpaParams{
                .block_size = @intCast(B),
                .ctx_len = @intCast(eff_ctx_len),
                .num_heads = @intCast(dc.num_attention_heads),
                .num_kv_heads = @intCast(dc.num_key_value_heads),
                .head_dim = @intCast(dc.head_dim),
                .window_size = @intCast(dc.sliding_window_size),
                .is_sliding = if (dc.is_sliding[li]) 1 else 0,
                .cache_cap = layer_cap,
            };
            enc.dispatchThreadgroupsFast(
                &self.kernels.dspark_sdpa,
                .{ dc.num_attention_heads, q_active_m, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = &self.blk_q, .index = 0 },
                    .{ .buffer = &sb.k_caches[li], .index = 1 },
                    .{ .buffer = &sb.v_caches[li], .index = 2 },
                    .{ .buffer = &self.blk_k, .index = 3 },
                    .{ .buffer = &self.blk_v, .index = 4 },
                    .{ .buffer = &self.blk_attn, .index = 5 },
                },
                &.{BytesBinding.fromValue(kernels_mod.DSparkSdpaParams, &sdpa_p, 6)},
            );
            enc.memoryBarrier();

            // On the final DSpark layer, only rows `1..n_draft` are read after SDPA (row 0 and
            // rows `n_draft+1..B-1` are dead), so trim post-SDPA projections, norms, and SwiGLU to `n_draft`.
            const post_m: u32 = if (is_last_layer) @intCast(n_draft) else @intCast(B);
            const post_h_off: u64 = if (is_last_layer) H * 4 else 0;
            const post_q_off: u64 = if (is_last_layer) Q * 4 else 0;
            const post_i_off: u64 = if (is_last_layer) I * 4 else 0;

            // Fused residual o_proj into `alt_h`, then ping-pong.
            if (use_h8_blk) {
                const h8 = &self.dw.hint8.?;
                const hk = &self.kernels.hint8.?;
                hk.encodePrepActAuto(enc, &self.blk_attn, post_q_off, false, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, post_m, @intCast(Q), true, h8.seed);
                enc.memoryBarrier();
                hk.encodeHint8Linear(enc, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, h8.matrixView(h8.layers[li].o_proj), &self.blk_norm, post_h_off, false, post_m, true, 0.0);
                enc.memoryBarrier();
                try self.kernels.encodeVecAdd(enc, cur_h, post_h_off, &self.blk_norm, post_h_off, alt_h, post_h_off, @intCast(@as(usize, post_m) * H));
            } else if (self.blk_q_fmt != .none) {
                const QL = self.blk_q_layers[li];
                self.encodeBlkQuantLinear(enc, &self.blk_attn, post_q_off, QL.o_p, QL.o_s, cur_h, post_h_off, alt_h, post_h_off, post_m, @intCast(H), @intCast(Q));
            } else {
                try self.kernels.encodeLinear(enc, &self.blk_attn, post_q_off, &self.dw.buf, L.o_proj_off, null, 0, cur_h, post_h_off, alt_h, post_h_off, post_m, @intCast(H), @intCast(Q), 0.0);
            }
            std.mem.swap(*const Buffer, &cur_h, &alt_h);
            enc.memoryBarrier();

            // MLP: fused `gate_proj + up_proj` + SwiGLU.
            try self.kernels.encodeRmsNorm(enc, cur_h, post_h_off, &self.dw.buf, L.post_norm_off, &self.blk_norm, post_h_off, post_m, @intCast(H), dc.rms_norm_eps);
            enc.memoryBarrier();

            if (use_h8_blk) {
                const h8 = &self.dw.hint8.?;
                const hk = &self.kernels.hint8.?;
                hk.encodePrepActAuto(enc, &self.blk_norm, post_h_off, false, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, post_m, @intCast(H), true, h8.seed);
                enc.memoryBarrier();
                hk.encodeHint8Stacked(
                    enc,
                    &self.hint8_act_buf.?,
                    0,
                    &self.hint8_act_scales.?,
                    0,
                    h8.bankView(h8.layers[li].gate_up_bank),
                    .{
                        .{ .buf = &self.blk_gate, .offset = post_i_off },
                        .{ .buf = &self.blk_up, .offset = post_i_off },
                        .{ .buf = &self.blk_gate, .offset = post_i_off },
                        .{ .buf = &self.blk_gate, .offset = post_i_off },
                    },
                    false,
                    post_m,
                    true,
                    false,
                );
            } else if (self.blk_q_fmt != .none) {
                const QL = self.blk_q_layers[li];
                self.encodeBlkQuantFused2Or3(
                    enc,
                    &self.blk_norm,
                    post_h_off,
                    QL.gate_p,
                    QL.gate_s,
                    QL.up_p,
                    QL.up_s,
                    QL.gate_p,
                    QL.gate_s,
                    &self.blk_gate,
                    post_i_off,
                    &self.blk_up,
                    post_i_off,
                    &self.blk_gate,
                    post_i_off,
                    post_m,
                    @intCast(H),
                    @intCast(I),
                    @intCast(I),
                    0,
                );
            } else {
                try self.encodeLinearFused2Or3(
                    enc,
                    &self.blk_norm,
                    post_h_off,
                    L.gate_proj_off,
                    L.up_proj_off,
                    L.gate_proj_off,
                    &self.blk_gate,
                    post_i_off,
                    &self.blk_up,
                    post_i_off,
                    &self.blk_gate,
                    post_i_off,
                    post_m,
                    @intCast(H),
                    @intCast(I),
                    @intCast(I),
                    0,
                );
            }
            enc.memoryBarrier();
            const sw_count: u64 = @as(u64, post_m) * I;
            const sw_p = kernels_mod.ElemParams{ .count = @intCast(sw_count) };
            enc.dispatchThreadsFast(
                &self.kernels.dspark_swiglu,
                .{ sw_count, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = &self.blk_gate, .offset = post_i_off, .index = 0 },
                    .{ .buffer = &self.blk_up, .offset = post_i_off, .index = 1 },
                    .{ .buffer = &self.blk_gate, .offset = post_i_off, .index = 2 },
                },
                &.{BytesBinding.fromValue(kernels_mod.ElemParams, &sw_p, 3)},
            );
            enc.memoryBarrier();

            // Fused residual down_proj into `alt_h`, then ping-pong.
            if (use_h8_blk) {
                const h8 = &self.dw.hint8.?;
                const hk = &self.kernels.hint8.?;
                hk.encodePrepActAuto(enc, &self.blk_gate, post_i_off, false, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, post_m, @intCast(I), true, h8.seed);
                enc.memoryBarrier();
                hk.encodeHint8Linear(enc, &self.hint8_act_buf.?, 0, &self.hint8_act_scales.?, 0, h8.matrixView(h8.layers[li].down_proj), &self.blk_norm, post_h_off, false, post_m, true, 0.0);
                enc.memoryBarrier();
                try self.kernels.encodeVecAdd(enc, cur_h, post_h_off, &self.blk_norm, post_h_off, alt_h, post_h_off, @intCast(@as(usize, post_m) * H));
            } else if (self.blk_q_fmt != .none) {
                const QL = self.blk_q_layers[li];
                self.encodeBlkQuantLinear(enc, &self.blk_gate, post_i_off, QL.down_p, QL.down_s, cur_h, post_h_off, alt_h, post_h_off, post_m, @intCast(H), @intCast(I));
            } else {
                try self.kernels.encodeLinear(enc, &self.blk_gate, post_i_off, &self.dw.buf, L.down_proj_off, null, 0, cur_h, post_h_off, alt_h, post_h_off, post_m, @intCast(H), @intCast(I), 0.0);
            }
            std.mem.swap(*const Buffer, &cur_h, &alt_h);
            enc.memoryBarrier();
        }

        // Final DSpark norm (only slots 1..n_draft are read by the Markov RNN loop)
        const first_draft_off: u64 = H * 4;
        try self.kernels.encodeRmsNorm(enc, cur_h, first_draft_off, &self.dw.buf, self.dw.norm_off, &self.blk_rows, first_draft_off, @intCast(n_draft), @intCast(H), dc.rms_norm_eps);
        enc.memoryBarrier();

        // 2. GPU-resident autoregressive Markov RNN + 2-stage Unembed Argmax across slots 1..n_draft
        //    (all inside the SAME command buffer — 0 intermediate syncs, 0 logits downloads!).
        const upd_p = kernels_mod.DSparkMarkovParams{
            .rank = @intCast(R),
            .hidden = @intCast(H),
            .prev_tok = 0,
        };
        for (0..n_draft) |step| {
            const row_off: u64 = (step + 1) * H * 4;

            self.kernels.encodeDSparkMarkovPackDev(
                enc,
                &self.markov_state,
                0,
                &self.dw.buf,
                self.dw.markov_w1_off,
                &self.blk_rows,
                row_off,
                sb.newest_buf,
                0,
                &self.draft_toks_buf,
                tok_buf_off,
                &self.markov_fed,
                0,
                @intCast(R),
                @intCast(H),
                @intCast(step),
                step == 0,
            );
            enc.memoryBarrier();

            try self.kernels.encodeLinear(
                enc,
                &self.markov_fed,
                0,
                &self.dw.buf,
                self.dw.rnn_proj_w_off,
                &self.dw.buf,
                self.dw.rnn_proj_b_off,
                null,
                0,
                &self.markov_p,
                0,
                1,
                @intCast(3 * R),
                @intCast(rnn_in),
                0.0,
            );
            enc.memoryBarrier();

            enc.dispatchThreadsFast(
                &self.kernels.dspark_markov_update,
                .{ R, 1, 1 },
                .{ @min(@as(u64, 256), R), 1, 1 },
                &.{
                    .{ .buffer = &self.markov_p, .index = 0 },
                    .{ .buffer = &self.markov_state, .index = 1 },
                    .{ .buffer = &self.markov_latent, .index = 2 },
                },
                &.{BytesBinding.fromValue(kernels_mod.DSparkMarkovParams, &upd_p, 3)},
            );
            enc.memoryBarrier();

            // final_h = rows[step+1] + hidden_out(latent) + hidden_out.bias
            try self.kernels.encodeLinear(
                enc,
                &self.markov_latent,
                0,
                &self.dw.buf,
                self.dw.hidden_out_w_off,
                &self.dw.buf,
                self.dw.hidden_out_b_off,
                &self.blk_rows,
                row_off,
                &self.markov_final_h,
                0,
                1,
                @intCast(H),
                @intCast(R),
                0.0,
            );
            enc.memoryBarrier();

            // 2-stage fused unembed argmax: when target uses HINT8-PC, reuse target's HINT8-PC
            // unembed directly (0 extra VRAM, exact W8A32!); else use draft-only Q4_0 / BF16.
            if (self.weights.hint8 != null and self.kernels.hint8 != null) {
                const th8 = &self.weights.hint8.?;
                const hk = &self.kernels.hint8.?;
                const u_view = th8.matrixView(th8.unembed, &self.weights.trunk_buf, self.weights.shard_bufs);
                hk.encodeHint8LmHeadArgmax(
                    enc,
                    &self.markov_final_h,
                    0,
                    &self.hint8_act_buf.?,
                    0,
                    u_view,
                    &self.argmax_p_vals,
                    0,
                    &self.argmax_p_ids,
                    0,
                    &self.argmax_p_flags,
                    0,
                    &self.draft_toks_buf,
                    tok_buf_off,
                    &self.draft_vals_buf,
                    tok_buf_off,
                    &self.draft_flags_buf,
                    tok_buf_off,
                    1,
                    @intCast(step + 1),
                    0.0,
                );
            } else if (self.unembed_q4_packed != null and self.unembed_q4_scales != null) {
                self.kernels.encodeQ4_0UnembedArgmax(
                    enc,
                    &self.markov_final_h,
                    0,
                    &self.unembed_q4_packed.?,
                    0,
                    &self.unembed_q4_scales.?,
                    0,
                    &self.argmax_p_vals,
                    0,
                    &self.argmax_p_ids,
                    0,
                    &self.argmax_p_flags,
                    0,
                    &self.draft_toks_buf,
                    tok_buf_off,
                    &self.draft_vals_buf,
                    tok_buf_off,
                    &self.draft_flags_buf,
                    tok_buf_off,
                    1,
                    @intCast(V_unpad),
                    @intCast(H),
                    @intCast(step + 1),
                );
            } else {
                self.kernels.encodeUnembedArgmax(
                    enc,
                    &self.markov_final_h,
                    0,
                    &self.weights.trunk_buf,
                    self.weights.unembed_off,
                    &self.argmax_p_vals,
                    0,
                    &self.argmax_p_ids,
                    0,
                    &self.argmax_p_flags,
                    0,
                    &self.draft_toks_buf,
                    tok_buf_off,
                    &self.draft_vals_buf,
                    tok_buf_off,
                    &self.draft_flags_buf,
                    tok_buf_off,
                    1,
                    @intCast(V_unpad),
                    @intCast(H),
                    @intCast(step + 1),
                );
            }
            if (step + 1 < n_draft) enc.memoryBarrier();
        }
    }

    fn draftBlockFixedInternal(
        self: *DSparkSession,
        anchor_tok: u32,
        out_tokens: []u32,
        taps_buf: ?*const Buffer,
        tap_m_stride: usize,
        ingest_m: usize,
        ingest_start_pos: usize,
    ) !usize {
        const dc = self.cfg;
        const B = dc.block_size;
        const max_draft = B - 1;
        const n_draft = @min(out_tokens.len, max_draft);
        const has_ingest = (taps_buf != null and ingest_m > 0);
        const eff_ctx_len = if (has_ingest) ingest_start_pos + ingest_m else self.ctx_len;
        if (n_draft == 0 or eff_ctx_len == 0) {
            if (has_ingest) {
                try self.ingestTaps(taps_buf.?, tap_m_stride, ingest_m, ingest_start_pos);
            }
            return 0;
        }

        if (has_ingest) {
            try self.ensureKvCap(eff_ctx_len);
        }
        try self.ensureUnembedQ4Allocated();

        // Seed slot 0 of GPU-resident token buffer with `anchor_tok` (4 bytes).
        const toks_mut = try self.draft_toks_buf.asSliceMut(u32);
        toks_mut[0] = anchor_tok;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        const qf = self.encodeLazyQuantIfNeeded(&enc);
        try self.encodeDraftSlotInCb(&enc, 0, anchor_tok, n_draft, eff_ctx_len, 0, taps_buf, tap_m_stride, 0, ingest_m, ingest_start_pos);

        enc.end();
        _ = try cmd.commitAndWait(null, "dspark");
        if (has_ingest) self.ctx_len = eff_ctx_len;
        self.last_draft_included_q4_init = qf.unembed or qf.blk;
        if (qf.unembed) self.unembed_q4_ready = true;
        if (qf.blk) self.blk_q_ready = true;

        // Read back only `n_draft * 4` bytes of token IDs + non-finite flags.
        const toks = try self.draft_toks_buf.asSliceConst(u32);
        const flags = try self.draft_flags_buf.asSliceConst(u32);
        var valid: usize = 0;
        for (0..n_draft) |step| {
            if ((flags[step + 1] & 1) != 0) break;
            out_tokens[step] = toks[step + 1];
            valid += 1;
        }
        return valid;
    }

    /// Single-CB multi-slot DSpark drafting + fused deferred tap ingestion for `B = 2..4` concurrent
    /// streams (`reqs.len <= MAX_DSPARK_SLOTS`), sharing all quantized Q8_0/Q4_0 weights & scratch buffers.
    pub fn draftBatchSlots(
        self: *DSparkSession,
        reqs: []const dspark_module.BatchDraftSlotReq,
        taps_buf: ?*const Buffer,
        tap_m_stride: usize,
        out_tokens: [][MAX_DRAFT_TOKENS]u32,
        out_lens: []usize,
    ) !void {
        if (reqs.len > dspark_module.MAX_DSPARK_SLOTS or out_tokens.len < reqs.len or out_lens.len < reqs.len) {
            return error.InvalidConfig;
        }
        for (0..reqs.len) |ri| out_lens[ri] = 0;
        if (reqs.len == 0) return;

        const B = self.cfg.block_size;
        const max_draft = B - 1;

        var max_need_ctx: usize = 0;
        for (reqs) |req| {
            try self.ensureSlot(req.slot);
            if (taps_buf != null and req.ingest_m > 0) {
                max_need_ctx = @max(max_need_ctx, req.ingest_start_pos + req.ingest_m);
            }
        }
        if (max_need_ctx > 0) try self.ensureKvCap(max_need_ctx);
        try self.ensureUnembedQ4Allocated();

        const toks_mut = try self.draft_toks_buf.asSliceMut(u32);
        for (reqs, 0..) |req, ri| {
            toks_mut[ri * B] = req.anchor_tok;
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();

        const qf = self.encodeLazyQuantIfNeeded(&enc);
        var encoded_any = false;
        var req_n_draft: [dspark_module.MAX_DSPARK_SLOTS]usize = @splat(0);
        var req_eff_ctx: [dspark_module.MAX_DSPARK_SLOTS]usize = @splat(0);

        for (reqs, 0..) |req, ri| {
            const n_draft = @min(req.k, max_draft);
            const has_ingest = (taps_buf != null and req.ingest_m > 0);
            const eff_ctx_len = if (has_ingest) req.ingest_start_pos + req.ingest_m else self.slotCtxLen(req.slot);
            req_eff_ctx[ri] = eff_ctx_len;
            if (!has_ingest and (n_draft == 0 or eff_ctx_len == 0)) continue;

            if (encoded_any) enc.memoryBarrier();
            if (n_draft == 0 or eff_ctx_len == 0) {
                try self.encodeIngestTapsForSlot(&enc, req.slot, taps_buf.?, tap_m_stride, req.ingest_row_off, req.ingest_m, req.ingest_start_pos);
            } else {
                const tok_off: u64 = @intCast(ri * B * 4);
                try self.encodeDraftSlotInCb(
                    &enc,
                    req.slot,
                    req.anchor_tok,
                    n_draft,
                    eff_ctx_len,
                    tok_off,
                    if (has_ingest) taps_buf else null,
                    tap_m_stride,
                    req.ingest_row_off,
                    req.ingest_m,
                    req.ingest_start_pos,
                );
                req_n_draft[ri] = n_draft;
            }
            encoded_any = true;
        }

        enc.end();
        if (encoded_any or qf.unembed or qf.blk) {
            _ = try cmd.commitAndWait(null, "dspark_batch");
        }
        if (qf.unembed) self.unembed_q4_ready = true;
        if (qf.blk) self.blk_q_ready = true;
        self.last_draft_included_q4_init = qf.unembed or qf.blk;

        const toks = try self.draft_toks_buf.asSliceConst(u32);
        const flags = try self.draft_flags_buf.asSliceConst(u32);
        for (reqs, 0..) |req, ri| {
            if (taps_buf != null and req.ingest_m > 0) {
                self.setSlotCtxLen(req.slot, req_eff_ctx[ri]);
            }
            const n_draft = req_n_draft[ri];
            if (n_draft == 0) continue;
            const base = ri * B;
            var valid: usize = 0;
            for (0..n_draft) |step| {
                if ((flags[base + step + 1] & 1) != 0) break;
                out_tokens[ri][step] = toks[base + step + 1];
                valid += 1;
            }
            out_lens[ri] = valid;
        }
    }
};

test "dspark: cost-aware adaptive K controller K=1, per-position acc_pos, fast verify priors, cooloff, and recovery" {
    var ctrl = DSparkAdaptiveController{};

    // Step 1 calibrates K=7; Step 2 calibrates plain decode (K=0).
    try std.testing.expectEqual(@as(usize, 7), ctrl.recommendedDraftLen(7));
    ctrl.recordOutcome(7, 0, 4_300_000, 45_000_000);
    ctrl.recordIngestNs(0);

    try std.testing.expectEqual(@as(usize, 0), ctrl.recommendedDraftLen(7));
    ctrl.recordPlainDecodeNs(13_600_000);

    // Record another low-accept miss -> cools off (returns 0), then probes cheaply (K=1..7) after `INITIAL_COOLOFF_PERIOD`.
    ctrl.recordOutcome(3, 0, 2_500_000, 27_000_000);
    try std.testing.expectEqual(@as(usize, 0), ctrl.recommendedDraftLen(7));
    for (0..DSparkAdaptiveController.INITIAL_COOLOFF_PERIOD) |_| ctrl.recordPlainDecodeNs(13_600_000);
    const probe_k = ctrl.recommendedDraftLen(7);
    try std.testing.expect(probe_k >= 1 and probe_k <= 7);

    // Probe hits 4/4 -> fast-recovers `ema_p >= 0.70` and stays engaged.
    ctrl.recordOutcome(4, 4, 2_900_000, 18_500_000);
    try std.testing.expect(ctrl.ema_p >= 0.70);
    try std.testing.expect(ctrl.recommendedDraftLen(7) >= 3);

    // Calibrated M5 Max BF16 verify priors (`plain=13.86 ms` -> `K=1: ~16.36, K=3: ~20.63, K=7: ~26.89 ms`).
    ctrl.reset();
    ctrl.recordPlainDecodeNs(13_860_000);
    try std.testing.expectApproxEqAbs(@as(f64, 16_360_000.0), ctrl.estimateVerifyNs(1), 250_000.0);
    try std.testing.expectApproxEqAbs(@as(f64, 20_630_000.0), ctrl.estimateVerifyNs(3), 250_000.0);
    try std.testing.expectApproxEqAbs(@as(f64, 26_890_000.0), ctrl.estimateVerifyNs(7), 250_000.0);

    // K=1 profitability at p ~ 0.35 with fast Wave 6 m=2 verify (~15.5ms) & draft (~1.5-2.0ms):
    // eliminates plain cooloff on Ctx ~499 and spec:novel!
    ctrl.reset();
    ctrl.recordPlainDecodeNs(14_000_000);
    ctrl.recordOutcome(1, 1, 1_800_000, 15_500_000);
    ctrl.recordOutcome(1, 0, 1_800_000, 15_500_000);
    ctrl.recordOutcome(1, 0, 1_800_000, 15_500_000);
    ctrl.recordOutcome(1, 1, 1_800_000, 15_500_000);
    ctrl.recordOutcome(1, 0, 1_800_000, 15_500_000);
    try std.testing.expect(ctrl.ema_p >= 0.32 and ctrl.ema_p <= 0.48);
    const k_low_p = ctrl.recommendedDraftLen(7);
    try std.testing.expect(k_low_p >= 1 and k_low_p <= 3);

    // Per-position falling conditional curve (`p_0 ~ 0.80`, `p_1 ~ 0.10`):
    // selects K=1 accurately instead of over-drafting K=3..5!
    ctrl.reset();
    ctrl.recordPlainDecodeNs(14_000_000);
    ctrl.recordOutcome(7, 1, 4_300_000, 21_500_000);
    for (0..8) |_| {
        ctrl.recordOutcome(2, 1, 2_000_000, 16_500_000);
    }
    try std.testing.expect(ctrl.posAcceptProb(0) > 0.70);
    try std.testing.expect(ctrl.posAcceptProb(1) < 0.25);
    try std.testing.expectEqual(@as(usize, 1), ctrl.recommendedDraftLen(7));

    // Per-position rising conditional curve (`p_0 ~ 0.45`, once slot 0 hits slots 1..4 hit ~0.85):
    // captures exact `1 + sum_{i=0}^{K-1} prod_{j=0}^{i} p_j` and drafts K >= 3!
    ctrl.reset();
    ctrl.recordPlainDecodeNs(14_000_000);
    for (0..6) |_| {
        ctrl.recordOutcome(5, 5, 3_400_000, 19_500_000);
        ctrl.recordOutcome(5, 0, 3_400_000, 19_500_000);
    }
    try std.testing.expect(ctrl.posAcceptProb(0) < 0.65);
    try std.testing.expect(ctrl.posAcceptProb(1) > 0.75);
    try std.testing.expect(ctrl.posAcceptProb(2) > 0.75);
    try std.testing.expect(ctrl.recommendedDraftLen(7) >= 4);

    // Per-K verify modeling: when K=2 (16.5ms) and K=3 (18.5ms) are cheap while K=7 is slower (25ms),
    // moderate acceptance (p ~ 0.55) picks K=2..4 instead of cooling off to K=0!
    ctrl.reset();
    ctrl.recordPlainDecodeNs(13_500_000);
    ctrl.recordIngestNs(250_000);
    ctrl.recordOutcome(7, 1, 5_100_000, 25_000_000);
    ctrl.recordOutcome(2, 1, 2_650_000, 16_500_000);
    ctrl.recordOutcome(3, 2, 3_100_000, 18_500_000);
    try std.testing.expect(ctrl.has_verify_by_k[2] and ctrl.has_verify_by_k[3] and ctrl.has_verify_by_k[7]);
    try std.testing.expectApproxEqAbs(@as(f64, 16_500_000.0), ctrl.estimateVerifyNs(2), 1.0);
    try std.testing.expectApproxEqAbs(@as(f64, 18_500_000.0), ctrl.estimateVerifyNs(3), 1.0);
    const k_mod = ctrl.recommendedDraftLen(7);
    try std.testing.expect(k_mod >= 1 and k_mod <= 4);

    // Unbiased geometric MLE check: alternating 0/7 and 4/7 (total acc=4, trials=6 -> true p = 0.667)
    // must NOT collapse below 0.60 like biased E[acc/trials] (= 0.40)!
    ctrl.reset();
    ctrl.recordPlainDecodeNs(13_500_000);
    ctrl.recordIngestNs(250_000);
    for (0..6) |_| {
        ctrl.recordOutcome(7, 4, 5_100_000, 24_000_000);
        ctrl.recordOutcome(7, 0, 5_100_000, 24_000_000);
    }
    try std.testing.expect(ctrl.ema_p >= 0.62 and ctrl.ema_p <= 0.72);
    try std.testing.expect(ctrl.recommendedDraftLen(7) >= 4);

    // High acceptance (p=0.85) with fast single-CB DSpark (~4.3ms for K=7) + batched verify (~21.5ms vs 13.5ms plain) -> selects K=7.
    ctrl.reset();
    ctrl.recordPlainDecodeNs(13_500_000);
    ctrl.recordOutcome(7, 7, 4_300_000, 21_500_000);
    ctrl.recordOutcome(7, 6, 4_300_000, 21_500_000);
    const k_fast = ctrl.recommendedDraftLen(7);
    try std.testing.expect(k_fast >= 5 and k_fast <= 7);

    // Censored-tail release & ceiling-hit escape: after an early miss depresses slot 2,
    // hitting K=2 full-block acceptance (`2/2`) twice in a row MUST break out past K=2!
    ctrl.reset();
    ctrl.recordPlainDecodeNs(13_800_000);
    ctrl.recordOutcome(7, 2, 4_800_000, 30_000_000);
    ctrl.recordOutcome(7, 2, 4_800_000, 30_000_000);
    ctrl.recordOutcome(2, 2, 2_350_000, 20_500_000);
    ctrl.recordOutcome(2, 2, 2_350_000, 20_500_000);
    try std.testing.expect(ctrl.recommendedDraftLen(7) >= 4);

    // Prefix-cached turn rollback clears stale acceptance/per-pos/cooloff while keeping GPU timing calibration.
    ctrl.ema_p = 0.20;
    ctrl.cooloff_period = DSparkAdaptiveController.MAX_COOLOFF_PERIOD;
    ctrl.resetAcceptanceKeepTimings();
    try std.testing.expectApproxEqAbs(@as(f64, 0.55), ctrl.ema_p, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), ctrl.ema_pos_trials[0], 1e-6);
    try std.testing.expectEqual(DSparkAdaptiveController.INITIAL_COOLOFF_PERIOD, ctrl.cooloff_period);
    try std.testing.expect(ctrl.has_plain and ctrl.has_dspark_sample);

    // Unrelated new request keeps hardware-constant Markov/ingest & dimensionless verify ratios
    // while clearing context-dependent `ema_block_ns`, `last_draft_k`, plain, and per-K verify timings.
    const saved_mkv = ctrl.ema_markov_ns;
    ctrl.resetForNewContextKeepDraftTimings();
    try std.testing.expectApproxEqAbs(saved_mkv, ctrl.ema_markov_ns, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), ctrl.ema_block_ns, 1e-6);
    try std.testing.expectEqual(@as(usize, 0), ctrl.last_draft_k);
    try std.testing.expect(!ctrl.has_plain and !ctrl.has_dspark_sample and !ctrl.has_verify_by_k[7]);
    try std.testing.expect(ctrl.has_verify_ratio_by_k[7]);

    // Non-monotonic verify cliff protection: measuring K=4=30ms and K=7=28.9ms must NOT inflate
    // K=3 above K=7, and ceiling-hit escape from K=3 must skip dominated K=5 (34ms) for K=7 (28.9ms)!
    ctrl.reset();
    ctrl.recordPlainDecodeNs(13_700_000);
    ctrl.recordOutcome(7, 3, 4_750_000, 28_900_000);
    ctrl.recordOutcome(4, 1, 3_330_000, 30_000_000);
    ctrl.recordOutcome(5, 1, 3_850_000, 34_000_000);
    try std.testing.expect(ctrl.estimateVerifyNs(3) < 23_500_000.0);
    ctrl.recordOutcome(3, 3, 2_840_000, 22_300_000);
    ctrl.recordOutcome(3, 3, 2_840_000, 22_300_000);
    try std.testing.expectEqual(@as(usize, 7), ctrl.recommendedDraftLen(7));

    // Warm-server Step-2 plain skip on high Step-1 acceptance + cross-context block recovery:
    ctrl.resetForNewContextKeepDraftTimings();
    ctrl.recordOutcome(7, 4, 4_800_000, 29_000_000);
    try std.testing.expect(ctrl.has_plain and ctrl.plain_is_inferred);
    try std.testing.expect(ctrl.ema_block_ns > 800_000.0 and ctrl.ema_block_ns < 2_500_000.0);
    try std.testing.expect(ctrl.recommendedDraftLen(7) >= 3);

    // Batched per-slot adaptive K (`B=2..4`) & zero single-stream timing pollution:
    var bctrl = DSparkAdaptiveController{};
    try std.testing.expectEqual(@as(usize, 4), bctrl.recommendedBatchDraftLen(5, 2));
    try std.testing.expectEqual(@as(usize, 3), bctrl.recommendedBatchDraftLen(3, 4));
    for (0..5) |_| bctrl.recordBatchAcceptanceOnly(4, 4);
    try std.testing.expectEqual(@as(usize, 5), bctrl.recommendedBatchDraftLen(5, 2));
    try std.testing.expect(!bctrl.has_verify_by_k[4] and bctrl.ema_block_ns == 0.0);
    for (0..8) |_| bctrl.recordBatchAcceptanceOnly(3, 0);
    try std.testing.expectEqual(@as(usize, 1), bctrl.recommendedBatchDraftLen(5, 2));

    // Wave 9: isotonic cross-request verify ratio immunity against transient K=4 contention spikes.
    ctrl.reset();
    ctrl.recordPlainDecodeNs(13_700_000);
    ctrl.recordOutcome(7, 3, 4_750_000, 28_500_000); // ratio[7] ~ 2.08
    ctrl.recordOutcome(4, 2, 3_300_000, 35_000_000); // noisy spike 2.55x -> clamped <= ratio[7]
    try std.testing.expect(ctrl.ema_verify_ratio_by_k[4] <= ctrl.ema_verify_ratio_by_k[7] + 1e-9);
    ctrl.resetForNewContextKeepDraftTimings();
    ctrl.recordPlainDecodeNs(14_000_000);
    try std.testing.expect(ctrl.estimateVerifyNs(4) <= ctrl.estimateVerifyNs(7) + 1.0);

    // Wave 9: single-CB draft timing spike immunity (`ema_markov_ns` never explodes on transient jitter).
    ctrl.reset();
    ctrl.recordPlainDecodeNs(13_700_000);
    ctrl.recordOutcome(7, 4, 4_750_000, 28_500_000);
    ctrl.recordOutcome(3, 2, 2_800_000, 22_000_000);
    const mkv_before = ctrl.ema_markov_ns;
    ctrl.recordOutcome(5, 3, 15_000_000, 26_000_000); // 3x transient contention spike
    try std.testing.expect(ctrl.ema_markov_ns < 650_000.0);
    try std.testing.expect(ctrl.ema_markov_ns < mkv_before * 1.30);

    // Wave 9: pooled `continuationPrior()` escapes K=2 censoring on bursty prompts (p_0 ~ 0.50, p_1 ~ 0.90)
    // while `chooseProbeK` stays cheap (K=1) during low-p cooloff.
    ctrl.reset();
    ctrl.recordPlainDecodeNs(13_700_000);
    ctrl.recordOutcome(7, 2, 4_750_000, 25_000_000);
    for (0..6) |_| {
        ctrl.recordOutcome(2, 2, 2_320_000, 19_000_000);
        ctrl.recordOutcome(2, 0, 2_320_000, 19_000_000);
    }
    try std.testing.expect(ctrl.posAcceptProb(2) > ctrl.posAcceptProb(0) + 0.10);
    try std.testing.expect(ctrl.recommendedDraftLen(7) >= 3);

    ctrl.reset();
    ctrl.recordPlainDecodeNs(13_700_000);
    ctrl.recordOutcome(7, 0, 4_750_000, 28_500_000);
    ctrl.recordOutcome(1, 0, 1_820_000, 17_500_000);
    try std.testing.expectEqual(@as(usize, 1), ctrl.chooseProbeK(7));

    // Wave 10: real-text K=2 camping & K=3 dead-zone fix + boundary-rejection immunity +
    // warm-server plain skip on Step-1 accept + novel K=1..2 preservation.
    ctrl.reset();
    ctrl.current_ctx_len = 500;
    ctrl.recordPlainDecodeNs(13_850_000);
    ctrl.recordOutcome(7, 2, 4_640_000, 26_740_000);
    // A single normal 2/7 Step-1 rejection at pos=2 must NOT poison pos=3..6 or camp at K=2!
    try std.testing.expect(ctrl.posAcceptProb(3) >= 0.55);
    try std.testing.expect(ctrl.recommendedDraftLen(7) >= 3);
    ctrl.recordOutcome(2, 2, 2_190_000, 18_750_000);
    try std.testing.expect(ctrl.recommendedDraftLen(7) >= 3);

    // Warm request with ctx_len=4100 skips forced K=0 calibration on Step 1 acc=1 (even when ema_p < 0.55)!
    ctrl.resetForNewContextKeepDraftTimings();
    ctrl.current_ctx_len = 4100;
    ctrl.recordOutcome(7, 1, 4_640_000, 27_200_000);
    try std.testing.expect(ctrl.has_plain and ctrl.plain_is_inferred);
    try std.testing.expect(ctrl.ema_plain_ns > 13_850_000.0 and ctrl.ema_plain_ns < 15_000_000.0);

    // Novel low-p0 (~0.40) stays tight at K=1..2 with zero over-drafting!
    ctrl.reset();
    ctrl.recordPlainDecodeNs(13_850_000);
    ctrl.recordOutcome(7, 0, 4_640_000, 26_740_000);
    for (0..6) |_| {
        ctrl.recordOutcome(1, 1, 1_690_000, 16_420_000);
        ctrl.recordOutcome(1, 0, 1_690_000, 16_420_000);
        ctrl.recordOutcome(1, 0, 1_690_000, 16_420_000);
    }
    const k_novel = ctrl.recommendedDraftLen(7);
    try std.testing.expect(k_novel <= 2);

    // Wave 10+11 Monte-Carlo oracle regret verification across all real-text regimes
    // (`short`, `499t_2k`, `4.1k`, `novel_low`, `novel_mid`) on baseline, Wave 10, and Wave 11 curves.
    const VerifyCurve = struct {
        name: []const u8,
        plain_ns: u64,
        verify_ns: [8]u64,
        draft_ns: [8]u64,
    };
    const Regime = struct {
        name: []const u8,
        p: [7]f64,
        max_regret_frac: f64,
    };
    const curves = [_]VerifyCurve{
        .{
            .name = "base_0a7dd36",
            .plain_ns = 13_850_000,
            .verify_ns = .{ 13_850_000, 16_420_000, 18_750_000, 21_550_000, 23_050_000, 24_400_000, 25_630_000, 26_740_000 },
            .draft_ns = .{ 0, 1_690_000, 2_190_000, 2_770_000, 3_210_000, 3_670_000, 4_160_000, 4_640_000 },
        },
        .{
            .name = "wave10_fast",
            .plain_ns = 13_500_000,
            .verify_ns = .{ 13_500_000, 15_800_000, 17_300_000, 18_200_000, 19_100_000, 20_000_000, 20_800_000, 21_500_000 },
            .draft_ns = .{ 0, 1_550_000, 2_050_000, 2_550_000, 3_000_000, 3_450_000, 3_920_000, 4_350_000 },
        },
        .{
            .name = "wave11_bf16_split",
            .plain_ns = 11_200_000,
            .verify_ns = .{ 11_200_000, 14_000_000, 16_400_000, 18_500_000, 19_800_000, 20_800_000, 21_700_000, 22_500_000 },
            .draft_ns = .{ 0, 1_690_000, 2_190_000, 2_700_000, 3_180_000, 3_650_000, 4_130_000, 4_600_000 },
        },
        .{
            .name = "m5_bf16_measured",
            .plain_ns = 13_860_000,
            .verify_ns = .{ 13_860_000, 16_160_000, 17_690_000, 19_260_000, 21_040_000, 24_070_000, 25_300_000, 26_500_000 },
            .draft_ns = .{ 0, 1_770_000, 2_250_000, 2_720_000, 3_140_000, 3_610_000, 4_080_000, 4_540_000 },
        },
    };
    const regimes = [_]Regime{
        .{ .name = "short", .p = .{ 0.60, 0.65, 0.74, 0.68, 0.65, 0.65, 0.65 }, .max_regret_frac = 0.045 },
        .{ .name = "real_short", .p = .{ 0.72, 0.54, 0.55, 0.85, 0.55, 0.70, 0.70 }, .max_regret_frac = 0.045 },
        .{ .name = "499t_2k", .p = .{ 0.62, 0.68, 0.78, 0.82, 0.84, 0.85, 0.85 }, .max_regret_frac = 0.045 },
        .{ .name = "real_499", .p = .{ 0.70, 0.58, 0.68, 0.82, 0.80, 0.82, 0.82 }, .max_regret_frac = 0.045 },
        .{ .name = "4.1k", .p = .{ 0.72, 0.78, 0.85, 0.88, 0.88, 0.88, 0.88 }, .max_regret_frac = 0.045 },
        .{ .name = "real_novel", .p = .{ 0.53, 0.42, 0.35, 0.35, 0.35, 0.35, 0.35 }, .max_regret_frac = 0.045 },
        .{ .name = "novel_low", .p = .{ 0.33, 0.38, 0.42, 0.45, 0.45, 0.45, 0.45 }, .max_regret_frac = 0.045 },
        .{ .name = "novel_mid", .p = .{ 0.42, 0.46, 0.50, 0.50, 0.50, 0.50, 0.50 }, .max_regret_frac = 0.045 },
    };

    var max_seen_regret: f64 = 0.0;
    for (curves) |cv| {
        for (regimes) |rg| {
            // Compute exact oracle best fixed K in 0..7 for this (curve, regime).
            var oracle_tps: f64 = 1e9 / @as(f64, @floatFromInt(cv.plain_ns));
            for (1..8) |fk| {
                var e_acc: f64 = 0.0;
                var surv: f64 = 1.0;
                for (0..fk) |j| {
                    surv *= rg.p[j];
                    e_acc += surv;
                }
                const tps = (1.0 + e_acc) * 1e9 / @as(f64, @floatFromInt(cv.draft_ns[fk] + cv.verify_ns[fk]));
                if (tps > oracle_tps) {
                    oracle_tps = tps;
                }
            }

            // Simulate 40 warm episodes of 192 tokens each using deterministic LCG.
            var sim = DSparkAdaptiveController{};
            sim.current_ctx_len = 500;
            sim.recordPlainDecodeNs(cv.plain_ns);
            sim.recordOutcome(7, 3, cv.draft_ns[7], cv.verify_ns[7]);

            var rng_state: u64 = 0x9e3779b97f4a7c15;
            var total_toks: usize = 0;
            var total_ns: u64 = 0;
            var k_hist: [8]usize = @splat(0);

            for (0..40) |_| {
                sim.resetForNewContextKeepDraftTimings();
                sim.current_ctx_len = 500;
                var toks: usize = 0;
                while (toks < 192) {
                    const k = sim.recommendedDraftLen(7);
                    k_hist[k] += 1;
                    if (k == 0) {
                        sim.recordPlainDecodeNs(cv.plain_ns);
                        toks += 1;
                        total_toks += 1;
                        total_ns += cv.plain_ns;
                    } else {
                        var acc: usize = 0;
                        while (acc < k) : (acc += 1) {
                            rng_state = rng_state *% 6364136223846793005 +% 1442695040888963407;
                            const u = @as(f64, @floatFromInt(rng_state >> 11)) * (1.0 / 9007199254740992.0);
                            if (u >= rg.p[acc]) break;
                        }
                        sim.recordOutcome(k, acc, cv.draft_ns[k], cv.verify_ns[k]);
                        toks += 1 + acc;
                        total_toks += 1 + acc;
                        total_ns += cv.draft_ns[k] + cv.verify_ns[k];
                    }
                }
            }
            const auto_tps = @as(f64, @floatFromInt(total_toks)) * 1e9 / @as(f64, @floatFromInt(total_ns));
            const regret = (oracle_tps - auto_tps) / oracle_tps;
            try std.testing.expect(regret <= rg.max_regret_frac);
            if (regret > max_seen_regret) max_seen_regret = regret;
            if (std.mem.eql(u8, cv.name, "wave10_fast") and std.mem.eql(u8, rg.name, "short")) {
                try std.testing.expect(k_hist[3] >= 200);
            }
            if (std.mem.eql(u8, cv.name, "wave11_bf16_split") and std.mem.eql(u8, rg.name, "499t_2k")) {
                // On Wave 11's concave split-MoE curve, `~499`/`~2k` must reach K=4..7 cleanly.
                const high_k = k_hist[4] + k_hist[5] + k_hist[6] + k_hist[7];
                try std.testing.expect(high_k > k_hist[0] + k_hist[1] + k_hist[2]);
            }
            if (std.mem.eql(u8, cv.name, "wave11_bf16_split") and std.mem.eql(u8, rg.name, "novel_low")) {
                // Low-p0 `novel` drops swiftly to Wave 11's ~89 tok/s `m=1` or `K=1`.
                try std.testing.expect(k_hist[0] + k_hist[1] > (k_hist[3] + k_hist[4] + k_hist[5] + k_hist[6] + k_hist[7]) * 4);
            }
        }
    }
    try std.testing.expect(max_seen_regret <= 0.045);
}

test "dspark: Wave 11 post-conformance timing poisoning immunity and inferred-plain ratio self-correction" {
    const w11_plain: u64 = 11_200_000;
    const w11_verify = [8]u64{ 11_200_000, 14_000_000, 16_400_000, 18_500_000, 19_800_000, 20_800_000, 21_700_000, 22_500_000 };
    const w11_draft = [8]u64{ 0, 1_690_000, 2_190_000, 2_700_000, 3_180_000, 3_650_000, 4_130_000, 4_600_000 };

    // 1. Cold server hit FIRST by a stochastic conformance burst (plain=25ms, verify=38ms),
    //    followed by fast greedy turns (plain=11.2ms, verify(7)=22.5ms): must invalidate poisoned
    //    prior on Step 1, recalibrate on Step 2, and stay locked on optimal K with ZERO degradation!
    var ctrl = DSparkAdaptiveController{};
    ctrl.current_ctx_len = 256;
    ctrl.recordOutcome(7, 3, 4_600_000, 38_000_000);
    ctrl.recordPlainDecodeNs(25_000_000);
    ctrl.recordOutcome(3, 2, 2_700_000, 32_000_000);
    try std.testing.expectApproxEqAbs(@as(f64, 25_000_000.0), ctrl.prior_plain_ns, 1e-3);

    // Fast greedy request begins: Step 1 sees verify(7)=22.5ms < 25ms * min_ratio(7) -> invalidates prior!
    ctrl.resetForNewContextKeepDraftTimings();
    ctrl.current_ctx_len = 500;
    ctrl.recordOutcome(7, 3, w11_draft[7], w11_verify[7]);
    try std.testing.expect(!ctrl.has_plain);
    try std.testing.expectEqual(@as(usize, 0), ctrl.recommendedDraftLen(7));
    // Step 2 measures clean 11.2ms plain -> permanently fixes prior_plain_ns & ratio[7] (~2.01)!
    ctrl.recordPlainDecodeNs(w11_plain);
    try std.testing.expectApproxEqAbs(@as(f64, 11_200_000.0), ctrl.prior_plain_ns, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 22.5 / 11.2), ctrl.ema_verify_ratio_by_k[7], 0.02);
    try std.testing.expect(ctrl.recommendedDraftLen(7) >= 3);

    // 2. Warm fast greedy server hit by stochastic conformance burst (plain=25ms, verify=38ms):
    //    outlier rejection blocks BOTH spikes so prior_plain_ns & verify ratios stay pristine!
    ctrl.resetForNewContextKeepDraftTimings();
    ctrl.current_ctx_len = 256;
    ctrl.recordOutcome(7, 2, 10_000_000, 38_000_000); // > 1.60x verify spike & > 1.80x draft spike
    ctrl.recordPlainDecodeNs(25_000_000); // > 1.65x plain spike
    try std.testing.expectApproxEqAbs(@as(f64, 11_200_000.0), ctrl.prior_plain_ns, 1e-3);
    try std.testing.expect(ctrl.ema_verify_ratio_by_k[7] < 2.10);

    // 3. `plain_is_inferred == true` continuous self-correction: artificially inflate ratio[7] to 2.75
    //    (simulating stale conformance poisoning), then run warm greedy turns with inferred plain:
    //    ratio[7] must smoothly self-correct downward toward ~2.01 while ema_plain_ns stays anchored!
    ctrl.ema_verify_ratio_by_k[7] = 2.75;
    ctrl.has_verify_ratio_by_k[7] = true;
    for (0..8) |_| {
        ctrl.resetForNewContextKeepDraftTimings();
        ctrl.current_ctx_len = 500;
        ctrl.recordOutcome(7, 4, w11_draft[7], w11_verify[7]);
        try std.testing.expect(ctrl.has_plain and ctrl.plain_is_inferred);
        try std.testing.expect(ctrl.ema_plain_ns > 10_800_000.0 and ctrl.ema_plain_ns < 11_600_000.0);
    }
    try std.testing.expect(ctrl.ema_verify_ratio_by_k[7] < 2.15);

    // 4. Caller-guarded zero timings (`recordPlainDecodeNs(0)`, `recordOutcome(k, acc, 0, 0)`)
    //    preserve timing EMAs untouched while still updating acceptance stats & cooloff counters.
    const saved_plain = ctrl.prior_plain_ns;
    const saved_ratio7 = ctrl.ema_verify_ratio_by_k[7];
    ctrl.resetForNewContextKeepDraftTimings();
    ctrl.current_ctx_len = 500;
    ctrl.recordOutcome(7, 5, 0, 0);
    ctrl.recordPlainDecodeNs(0);
    try std.testing.expectApproxEqAbs(saved_plain, ctrl.prior_plain_ns, 1e-6);
    try std.testing.expectApproxEqAbs(saved_ratio7, ctrl.ema_verify_ratio_by_k[7], 1e-6);
    try std.testing.expect(ctrl.ema_p > 0.65);

    // 5. End-to-end fresh vs post-conformance throughput equivalence on `short` & `~499`:
    //    must achieve ZERO post-conformance degradation (`post_conf_tps >= fresh_tps * 0.99`).
    const p_499 = [7]f64{ 0.62, 0.68, 0.78, 0.82, 0.84, 0.85, 0.85 };
    const runBatch = struct {
        fn sim(start_poisoned: bool, p: [7]f64, plain_ns: u64, v_ns: [8]u64, d_ns: [8]u64) f64 {
            var s = DSparkAdaptiveController{};
            s.current_ctx_len = 500;
            if (start_poisoned) {
                s.recordOutcome(7, 3, 4_600_000, 38_000_000);
                s.recordPlainDecodeNs(25_000_000);
                s.recordOutcome(3, 2, 2_700_000, 32_000_000);
                s.recordOutcome(5, 2, 3_700_000, 36_000_000);
            } else {
                s.recordPlainDecodeNs(plain_ns);
                s.recordOutcome(7, 3, d_ns[7], v_ns[7]);
            }
            var rng: u64 = 0x123456789abcdef0;
            var toks_tot: usize = 0;
            var ns_tot: u64 = 0;
            for (0..30) |_| {
                s.resetForNewContextKeepDraftTimings();
                s.current_ctx_len = 500;
                var toks: usize = 0;
                while (toks < 192) {
                    const k = s.recommendedDraftLen(7);
                    if (k == 0) {
                        s.recordPlainDecodeNs(plain_ns);
                        toks += 1;
                        toks_tot += 1;
                        ns_tot += plain_ns;
                    } else {
                        var acc: usize = 0;
                        while (acc < k) : (acc += 1) {
                            rng = rng *% 6364136223846793005 +% 1442695040888963407;
                            const u = @as(f64, @floatFromInt(rng >> 11)) * (1.0 / 9007199254740992.0);
                            if (u >= p[acc]) break;
                        }
                        s.recordOutcome(k, acc, d_ns[k], v_ns[k]);
                        toks += 1 + acc;
                        toks_tot += 1 + acc;
                        ns_tot += d_ns[k] + v_ns[k];
                    }
                }
            }
            return @as(f64, @floatFromInt(toks_tot)) * 1e9 / @as(f64, @floatFromInt(ns_tot));
        }
    }.sim;
    const fresh_tps = runBatch(false, p_499, w11_plain, w11_verify, w11_draft);
    const post_conf_tps = runBatch(true, p_499, w11_plain, w11_verify, w11_draft);
    try std.testing.expect(post_conf_tps >= fresh_tps * 0.99);

    // 6. Cross-context ratio-kink immunity (10k prefix-cache ctx -> ~500t ctx):
    //    After `ctx=10314` updates `rat[3]=1.36` while `rat[4]=1.66` remains stale from a short ctx,
    //    measuring `K=3 (21.2ms)` and `K=7 (27.2ms)` on a new `ctx=687` request MUST interpolate
    //    smoothly between current-context anchors (`K=4 < 23.6ms`, NO fake brick wall!).
    ctrl.reset();
    ctrl.current_ctx_len = 265;
    ctrl.recordPlainDecodeNs(13_700_000);
    ctrl.recordOutcome(4, 2, 3_200_000, 22_800_000); // rat[4] ~ 1.66
    ctrl.recordOutcome(7, 3, 4_600_000, 27_200_000); // rat[7] ~ 1.99
    ctrl.resetForNewContextKeepDraftTimings();
    ctrl.current_ctx_len = 10_314;
    ctrl.recordPlainDecodeNs(16_200_000);
    ctrl.recordOutcome(3, 2, 2_800_000, 22_000_000); // rat[3] ~ 1.36
    ctrl.resetForNewContextKeepDraftTimings();
    ctrl.current_ctx_len = 687;
    ctrl.recordOutcome(7, 3, 4_600_000, 27_200_000);
    ctrl.recordOutcome(3, 3, 2_800_000, 21_200_000);
    const est4 = ctrl.estimateVerifyNs(4);
    const est5 = ctrl.estimateVerifyNs(5);
    try std.testing.expect(est4 > 21_200_000.0 and est4 < 23_600_000.0);
    try std.testing.expect(est5 > est4 and est5 < 25_200_000.0);
}

test "dspark: setSamplingMode isolates greedy vs stochastic timing profiles and prevents creative K=0 stall" {
    var ctrl = DSparkAdaptiveController{ .parallel_draft = true, .target_is_hint8 = true };
    ctrl.current_ctx_len = 500;

    // 1. Calibrate greedy profile (~10.6 ms plain, ~22.5 ms verify(7))
    ctrl.setSamplingMode(false);
    ctrl.recordPlainDecodeNs(10_600_000);
    ctrl.recordOutcome(7, 4, 1_600_000, 22_500_000);
    try std.testing.expect(ctrl.has_plain);
    try std.testing.expectApproxEqAbs(@as(f64, 10_600_000.0), ctrl.ema_plain_ns, 1.0);

    // 2. Switch to stochastic/creative mode: must NOT inherit greedy plain_ns or poison greedy profile!
    ctrl.setSamplingMode(true);
    try std.testing.expect(ctrl.stochastic_mode);
    try std.testing.expect(!ctrl.has_plain);

    // Step 1 drafts K=7, step 2 requests plain calibration (K=0), step 3+ resumes drafting!
    try std.testing.expectEqual(@as(usize, 7), ctrl.recommendedDraftLen(7));
    ctrl.recordOutcome(7, 3, 1_650_000, 25_000_000);
    try std.testing.expectEqual(@as(usize, 0), ctrl.recommendedDraftLen(7));
    ctrl.recordPlainDecodeNs(11_800_000);
    const k_creative = ctrl.recommendedDraftLen(7);
    try std.testing.expect(k_creative >= 3);

    // 3. Switch back to greedy: greedy profile is intact and uncontaminated by creative's 11.8ms / 25.0ms!
    ctrl.setSamplingMode(false);
    try std.testing.expect(!ctrl.stochastic_mode);
    try std.testing.expect(ctrl.has_plain);
    try std.testing.expectApproxEqAbs(@as(f64, 10_600_000.0), ctrl.ema_plain_ns, 1.0);
    try std.testing.expectApproxEqAbs(@as(f64, 22_500_000.0), ctrl.ema_verify_ns_by_k[7], 1.0);

    // 4. Context reset preserves both greedy and creative saved hardware timing profiles!
    ctrl.resetForNewContextKeepDraftTimings();
    ctrl.setSamplingMode(true);
    try std.testing.expectApproxEqAbs(@as(f64, 11_800_000.0), ctrl.prior_plain_ns, 1.0);
}
