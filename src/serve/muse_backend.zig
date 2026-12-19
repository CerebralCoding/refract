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
pub const MAX_PREFIX_SLOTS: usize = 4;
pub const BATCH_INTERLEAVE_PREFILL_CHUNK: usize = 1024;

pub const has_muse_kv_precision = @hasDecl(muse, "MuseKvPrecision");
pub const has_muse_batch_slots = @hasDecl(muse.MuseMetalSession, "MAX_BATCH_SLOTS") and
    @hasDecl(muse.MuseMetalSession, "verifyBatchSlotsGreedy") and
    @hasDecl(muse.MuseMetalSession, "prefillSlotChunk");
pub const has_muse_prefill_batch_slots = has_muse_batch_slots and
    @hasDecl(muse.MuseMetalSession, "prefillBatchSlots");
pub const has_muse_snap_slack = @hasDecl(muse.MusePrefixSnapshot, "maxRollbackSlack");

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
    dflash2_dir: ?[]const u8 = null,
    verify_checksum: bool = false,

    pub fn resolvedKvFormat(self: MuseServeConfig) MuseKvFormat {
        if (self.kv_format) |kf| return kf;
        return switch (self.kv_precision) {
            .f32 => .f32,
            .i8 => .i8,
        };
    }
};

/// Measured Apple M5 Max pure-8-bit HINT8-PC Muse Glimmer 1.5 (26.5 GB dense decode weights)
/// verify step latencies (ms) indexed by `M - 1` (`M = 1 + k` for `k in 0..15`).
/// Because dense 30B streams all weights regardless of `M`, incremental slope is ~0.40 ms/token.
pub const MUSE_VERIFY_STEP_TIME_MS = [16]f64{
    48.0, 48.4, 48.8, 49.2, 49.6, 50.0, 50.4, 50.8,
    51.2, 51.6, 52.0, 52.4, 52.8, 53.2, 53.6, 54.0,
};
pub const MUSE_DRAFT_STEP_OVERHEAD_SMALL_MS: f64 = 4.6;
pub const MUSE_DRAFT_STEP_OVERHEAD_LARGE_MS: f64 = 6.2;
pub const MUSE_VERIFY_CTX_COST_MS_PER_1K: f64 = 0.06;

/// Ex-ante confidence- and latency-aware optimal verify width `K* in 0..min(slot_probs.len, 15)`
/// for Muse Glimmer 1.5 DFlash-2, maximizing `(1 + E[A(k)]) / (draft_ms + ctx_ms + T_verify(1 + k))`.
pub fn selectOptimalMuseVerifyKForContext(slot_probs: []const f32, ctx_len: usize, eff_dl: usize) usize {
    const max_k: usize = @min(slot_probs.len, MUSE_VERIFY_STEP_TIME_MS.len - 1);
    const draft_ms: f64 = if (eff_dl <= 4) MUSE_DRAFT_STEP_OVERHEAD_SMALL_MS else MUSE_DRAFT_STEP_OVERHEAD_LARGE_MS;
    const ctx_extra_ms: f64 = @min(6.0, (@as(f64, @floatFromInt(ctx_len)) / 1024.0) * MUSE_VERIFY_CTX_COST_MS_PER_1K);
    const base_overhead = draft_ms + ctx_extra_ms;
    var best_k: usize = 0;
    var best_rate: f64 = 1.0 / (base_overhead + MUSE_VERIFY_STEP_TIME_MS[0]);

    var cum_accept: f64 = 0.0;
    var prefix_prob: f64 = 1.0;
    for (0..max_k) |i| {
        const raw_p = slot_probs[i];
        const p: f64 = if (std.math.isFinite(raw_p)) std.math.clamp(@as(f64, raw_p), 0.0, 1.0) else 0.0;
        prefix_prob *= p;
        cum_accept += prefix_prob;
        const k = i + 1;
        const rate = (1.0 + cum_accept) / (base_overhead + MUSE_VERIFY_STEP_TIME_MS[k]);
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

/// Muse-calibrated adaptive verify-K, draft-row limit (`eff_dl` in `4..15`), novel-streak skip,
/// and SuffixDecoding cascade router for Muse Glimmer 1.5.
/// - Predictable / code / normal text keeps `eff_dl = 15` to capture full 8..15-token chains.
/// - Sustained novel streaks (`ema_df_accepted < 1.5`) trim `eff_dl` down to `4` (hitting DFlash-2's
///   fast `dl <= 4` pre-rotated HINT8 GEMV + 3.75x smaller Top-K/selector) and skip 2 steps via
///   async tap stash on consecutive zero-accept streaks so novel throughput stays high.
/// - Adaptive SuffixDecoding minimum length drops to `3` on novel text and rises to `8` on highly
///   predictable text so free CPU suffix hits never undercut long 10..15-token DFlash-2 chains.
pub const MuseDFlash2VerifyKController = struct {
    pub const EARLY_EXIT_PROBE_INTERVAL: usize = 4;
    pub const NOVEL_DRAFT_LIMIT_FLOOR: usize = 4;
    pub const NORMAL_DRAFT_LIMIT_FLOOR: usize = 15;
    pub const NOVEL_SKIP_STREAK_THRESHOLD: usize = 2;
    pub const NOVEL_SKIP_STEPS: usize = 2;

    cur_k: usize = 15,
    ema_df_accepted: f32 = 5.0,
    consecutive_zeros: usize = 0,
    early_exit_streak: usize = 0,
    novel_miss_streak: usize = 0,
    skip_draft_remaining: usize = 0,

    pub fn draftLimit(self: MuseDFlash2VerifyKController, max_k: usize) usize {
        if (max_k == 0) return 0;
        if (self.ema_df_accepted >= 1.2 or self.consecutive_zeros < 2) {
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
        const avail = @min(slot_probs.len, max_k);
        if (avail == 0) return 0;
        const k_star = @min(avail, selectOptimalMuseVerifyKForContext(slot_probs[0..avail], ctx_len, eff_dl));
        if (k_star > 0) {
            self.early_exit_streak = 0;
            const p0: f32 = if (std.math.isFinite(slot_probs[0])) slot_probs[0] else 0.0;
            if (p0 >= 0.20) return avail;
            return @min(avail, @max(k_star, @as(usize, 8)));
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

fn computeDefaultPrefixCacheBudget(device: *const Device) u64 {
    const min_budget: u64 = 256 * 1024 * 1024; // 256 MiB
    const max_budget: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB
    const rec = device.info.recommended_max_working_set_size;
    if (rec == 0) return max_budget;
    const fifteen_pct = (rec / 100) * 15;
    return std.math.clamp(fifteen_pct, min_budget, max_budget);
}

const PrefixSlot = struct {
    tokens: []u32 = &.{},
    first_logits: []f32 = &.{},
    snap: ?muse.MusePrefixSnapshot = null,
    df_ckpt_slot: ?usize = null,
    last_used: u64 = 0,
    valid: bool = false,

    fn gpuBytes(self: *const PrefixSlot) u64 {
        if (!self.valid) return 0;
        return if (self.snap) |*s| s.gpuBytes() else 0;
    }

    fn deinit(self: *PrefixSlot, allocator: std.mem.Allocator) void {
        if (self.snap) |*s| s.deinit();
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
    photon_k: metal.PhotonKernelLib,
    int8_k: metal.int8_kernels.Int8KernelLib,
    q38_k: qwen38.Qwen38KernelLib,
    weights: muse.MuseMetalWeights,
    session: muse.MuseMetalSession,

    // Optional DFlash-2 drafter (embedded in `.rfrt` or loaded from `--dflash2-dir`)
    external_df_weights: ?qwen38.dflash2.DFlash2MetalWeights = null,
    df_kernels: ?qwen38.dflash2.DFlash2KernelLib = null,
    df_session: ?qwen38.dflash2.DFlash2MetalSession = null,
    lm_head_view: qwen38.gdn_metal.MetalLinearWeight = undefined,

    // Suffix drafter for cascade speculative decoding
    suffix_drafter: suffix_draft.AdaptiveSuffixDrafter,

    // Live session token history for zero-blit multi-turn / exact-prefix reuse
    committed_tokens: std.ArrayList(u32) = .empty,
    committed_valid: bool = false,
    committed_df_synced: bool = false,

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

    // Reusable buffers
    logit_scratch: []f32 = &.{},
    batch_tok_flat: []u32 = &.{},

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

        var muse_k = try muse.MuseKernelLib.init(device);
        errdefer muse_k.deinit();
        var photon_k = try metal.PhotonKernelLib.init(device);
        errdefer photon_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(device);
        errdefer int8_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(device);
        errdefer q38_k.deinit();

        var rf = try muse.MuseRfrtFile.open(allocator, dir, io, rfrt_path, cfg.verify_checksum);
        defer rf.close();

        const want_df = (cfg.draft_mode == .dflash2 or cfg.draft_mode == .cascade);
        const load_embedded_df = want_df and cfg.dflash2_dir == null and rf.header.hasDFlash2();
        var weights = try muse.MuseMetalWeights.loadFromRfrt(allocator, device, &rf, rf.header.hasVision(), load_embedded_df);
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

        const max_verify: usize = if (df_weights_ptr) |dfw|
            @max(dflash2BlockSizeOverride(dfw.config) orelse dfw.config.block_size, muse.session.MAX_VERIFY_TOKENS)
        else
            muse.session.MAX_VERIFY_TOKENS;

        const logit_scratch = try allocator.alloc(f32, weights.config.vocab_size);
        errdefer allocator.free(logit_scratch);

        const max_batch_toks = @max(cfg.prefill_chunk, @max(max_verify, MAX_BATCH_VERIFY_ROWS));
        const batch_tok_flat = try allocator.alloc(u32, max_batch_toks);
        errdefer allocator.free(batch_tok_flat);

        var suffix = try suffix_draft.AdaptiveSuffixDrafter.init(allocator, .{ .max_draft = 15 });
        errdefer suffix.deinit();

        const budget = cfg.max_prefix_cache_gpu_bytes orelse computeDefaultPrefixCacheBudget(device);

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
            self.df_kernels = try qwen38.dflash2.DFlash2KernelLib.init(device);
            errdefer if (self.df_kernels) |*dk| dk.deinit();

            self.df_session = try qwen38.dflash2.DFlash2MetalSession.init(
                allocator,
                device,
                &self.photon_k,
                &self.q38_k,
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

        return self;
    }

    pub fn destroy(self: *MuseServeEngine) void {
        for (&self.prefix_slots) |*sl| sl.deinit(self.allocator);
        self.committed_tokens.deinit(self.allocator);
        if (self.df_session) |*ds| ds.deinit();
        if (self.df_kernels) |*dk| dk.deinit();
        self.session.deinit();
        if (self.external_df_weights) |*e| e.deinit();
        self.weights.deinit();
        self.q38_k.deinit();
        self.int8_k.deinit();
        self.photon_k.deinit();
        self.muse_k.deinit();
        self.suffix_drafter.deinit();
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
            if (sl.valid and sl.tokens.len == prompt.len and sl.first_logits.len == self.weights.config.vocab_size and std.mem.eql(u32, sl.tokens, prompt)) {
                return true;
            }
        }
        return false;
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
            @min(@as(u64, @intCast(pos)), @as(u64, @intCast(mc.sliding_window)))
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
                break :blk 2 * kv_heads * ((hd / 2) + n_groups * @sizeOf(f16));
            },
        };
        return (@as(u64, @intCast(n_swa)) * swa_len + @as(u64, @intCast(n_full)) * global_len) * bytes_per_tok_layer;
    }

    fn findBestPrefixSlot(self: *const MuseServeEngine, prompt: []const u32) ?struct { idx: usize, matched: usize, exact: bool } {
        if (prompt.len < 16) return null;
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        var best_full_snap = false;
        for (&self.prefix_slots, 0..) |*sl, si| {
            if (!sl.valid or sl.tokens.len == 0 or sl.snap == null) continue;
            const common = commonPrefixLen(sl.tokens, prompt);
            if (common < 32) continue;

            // Exact full-prompt match (reuse saved `first_logits` directly with 0 prefill tokens!)
            if (common == prompt.len and common == sl.tokens.len and sl.first_logits.len == self.weights.config.vocab_size) {
                return .{ .idx = si, .matched = common, .exact = true };
            }
            // Partial or strict-prefix extension match: ensure >= 1 uncached token remains and SWA rollback is lossless
            const usable = @min(common, prompt.len - 1);
            if (usable < 32) continue;
            const rollback_needed = sl.tokens.len - usable;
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
        if (prompt_prefix.len < 32) return null;
        // Update existing exact slot in-place if already cached
        if (self.findExactPrefixSlot(prompt_prefix)) |existing| {
            const sl = &self.prefix_slots[existing];
            if (first_logits_opt) |lg| {
                if (sl.first_logits.len != lg.len) {
                    if (sl.first_logits.len > 0) self.allocator.free(sl.first_logits);
                    sl.first_logits = self.allocator.dupe(f32, lg) catch &.{};
                } else {
                    @memcpy(sl.first_logits, lg);
                }
            }
            self.prefix_clock += 1;
            sl.last_used = self.prefix_clock;
            return existing;
        }

        // Enforce 1M-context safe GPU RAM budget BEFORE allocating new snapshot buffers!
        const est_bytes = self.estimateSnapshotGpuBytes(prompt_prefix.len);
        if (est_bytes > self.max_prefix_cache_gpu_bytes) return null;
        while (self.prefixCacheGpuBytes() + est_bytes > self.max_prefix_cache_gpu_bytes) {
            if (!self.evictLruSlotExcept(protected_a, protected_b)) {
                // Retry allowing eviction of protected slots only if cache still cannot fit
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
            if (!self.prefix_slots[victim].valid) {
                // slot 0 was unused
            } else {
                self.prefix_evictions += 1;
                self.prefix_slots[victim].deinit(self.allocator);
            }
        }

        const snap = self.session.savePrefixSnapshot(self.allocator) catch return null;
        const toks = self.allocator.dupe(u32, prompt_prefix) catch {
            var tmp = snap;
            tmp.deinit();
            return null;
        };
        const lg_copy: []f32 = if (first_logits_opt) |lg|
            self.allocator.dupe(f32, lg) catch {
                self.allocator.free(toks);
                var tmp = snap;
                tmp.deinit();
                return null;
            }
        else
            &.{};

        self.prefix_clock += 1;
        var df_ckpt: ?usize = null;
        if (self.df_session) |*ds| {
            if (ds.stashed_tap_count > 0) {
                ds.flushStashedTargetContextGpu() catch {};
            }
            if (ds.ctx_len == prompt_prefix.len) {
                if (ds.savePrefixCheckpointAt(victim) catch false) {
                    df_ckpt = victim;
                }
            }
        }
        self.prefix_slots[victim] = .{
            .tokens = toks,
            .first_logits = lg_copy,
            .snap = snap,
            .df_ckpt_slot = df_ckpt,
            .last_used = self.prefix_clock,
            .valid = true,
        };
        return victim;
    }

    fn isStop(self: *const MuseServeEngine, req: Q38pRunRequest, tok: u32) bool {
        if (req.ignore_eos) return false;
        if (req.eos_token_id) |eos| if (tok == eos) return true;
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

    fn prefillBalancedWithDFlash2(
        self: *MuseServeEngine,
        tokens: []const u32,
        df_opt: ?*qwen38.dflash2.DFlash2MetalSession,
    ) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len <= self.session.max_batch) {
            return self.session.prefillWithDFlash2(tokens, df_opt);
        }
        var off: usize = 0;
        var last_logits: []const f32 = &.{};
        while (off < tokens.len) {
            const take = q4_backend.nextBalancedChunkLen(tokens.len - off, self.session.max_batch);
            const chunk_end = off + take;
            const is_last = (chunk_end == tokens.len);
            if (try self.session.prefillChunk(tokens[off..chunk_end], is_last)) |lg| {
                last_logits = lg;
            }
            if (df_opt) |df| {
                const keep_from = tokens.len -| df.ring_cap;
                if (chunk_end > keep_from) {
                    const skip_in_chunk = keep_from -| off;
                    if (skip_in_chunk > 0) df.advanceContextLen(skip_in_chunk);
                    const tail_cnt = chunk_end - @max(off, keep_from);
                    if (self.session.tappedHiddenTailRange(tail_cnt)) |tap_slice| {
                        try df.ingestTargetContextGpu(tap_slice, tail_cnt, false);
                    }
                } else {
                    df.advanceContextLen(take);
                }
            }
            off += take;
        }
        return last_logits;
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

        self.total_requests += 1;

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
        var restored_slot: ?usize = null;
        const df_ptr: ?*qwen38.dflash2.DFlash2MetalSession = if (self.df_session != null) &self.df_session.? else null;
        var df_synced = false;

        if (muse_images.len == 0) {
            // 1. Check live resident session first (zero-blit multi-turn extension!)
            const live_ok = self.committed_valid and self.committed_tokens.items.len > 0 and self.session.pos == self.committed_tokens.items.len;
            const live_common = if (live_ok) commonPrefixLen(self.committed_tokens.items, req.prompt) else 0;
            const live_usable: usize = if (live_common >= 32 and live_common < req.prompt.len and live_common == self.committed_tokens.items.len)
                live_common
            else
                0;

            const slot_hit = self.findBestPrefixSlot(req.prompt);
            const use_live = (live_usable > 0) and (slot_hit == null or (!slot_hit.?.exact and live_usable >= slot_hit.?.matched));

            if (use_live) {
                self.prefix_hits += 1;
                cached_tokens = live_usable;
                self.cached_prompt_tokens += cached_tokens;
                if (df_ptr) |ds| {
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
                }
            } else if (slot_hit) |hit| {
                self.prefix_hits += 1;
                self.prefix_clock += 1;
                const slot = &self.prefix_slots[hit.idx];
                slot.last_used = self.prefix_clock;
                self.session.reset();
                try self.session.restorePrefixSnapshot(&slot.snap.?);
                const full_snap_match = (hit.matched == slot.tokens.len);
                if (!full_snap_match) {
                    self.session.rollbackTo(hit.matched);
                }
                self.committed_tokens.clearRetainingCapacity();
                try self.committed_tokens.appendSlice(self.allocator, req.prompt[0..hit.matched]);
                self.committed_valid = true;

                if (df_ptr) |ds| {
                    if (full_snap_match and slot.df_ckpt_slot != null) {
                        if (ds.restorePrefixCheckpointAt(slot.df_ckpt_slot.?)) |_| {
                            df_synced = true;
                        } else |_| {
                            ds.resetLiveContext();
                            df_synced = false;
                        }
                    } else {
                        // Partial rollback: reset live DFlash-2 ring only (preserving other slots' checkpoints!)
                        ds.resetLiveContext();
                        df_synced = false;
                    }
                }
                cached_tokens = hit.matched;
                restored_slot = hit.idx;
                if (hit.exact) exact_hit_slot = hit.idx;
                self.cached_prompt_tokens += cached_tokens;
            } else {
                self.prefix_misses += 1;
                self.session.reset();
                self.committed_tokens.clearRetainingCapacity();
                self.committed_valid = true;
                if (df_ptr) |ds| ds.resetLiveContext();
                df_synced = (df_ptr != null);
            }
        } else {
            self.prefix_misses += 1;
            self.session.reset();
            self.committed_tokens.clearRetainingCapacity();
            self.committed_valid = false;
            if (df_ptr) |ds| ds.resetLiveContext();
            df_synced = false;
        }
        self.committed_df_synced = df_synced;

        // Compute optional tail-split checkpoint offset inside uncached suffix so sibling questions
        // over a shared long document hit an EXACT 0-rollback checkpoint + intact DFlash-2 ring!
        var tail_saved_slot: ?usize = null;
        const tail_split_abs: ?usize = blk: {
            if (muse_images.len > 0 or exact_hit_slot != null) break :blk null;
            const uncached = req.prompt[cached_tokens..];
            if (uncached.len < 256) break :blk null;
            const rel = q4_backend.computeTailSplitOffset(
                uncached,
                mc.stop_token_ids[0..mc.stop_token_count],
                if (df_ptr) |ds| ds.ring_cap else null,
                self.config.prefill_chunk,
            ) orelse break :blk null;
            const abs_split = cached_tokens + rel;
            if (abs_split <= cached_tokens or abs_split >= req.prompt.len) break :blk null;
            if (self.findExactPrefixSlot(req.prompt[0..abs_split]) != null) break :blk null;
            break :blk abs_split;
        };

        // Prefill uncached suffix (with optional tail-split checkpoint), multimodal prompt, or reuse exact cached logits
        const first_logits: []const f32 = if (exact_hit_slot) |si|
            self.prefix_slots[si].first_logits
        else if (muse_images.len > 0)
            try self.session.prefillMultimodal(req.prompt, muse_images, df_ptr)
        else blk: {
            if (tail_split_abs) |ts| {
                // Prefill [cached_tokens .. ts) without computing logits, capture tail-split checkpoint, then [ts .. end)
                const seg1 = req.prompt[cached_tokens..ts];
                if (seg1.len > 0) {
                    var off: usize = 0;
                    while (off < seg1.len) {
                        const take = q4_backend.nextBalancedChunkLen(seg1.len - off, self.session.max_batch);
                        const chunk_end = off + take;
                        _ = try self.session.prefillChunk(seg1[off..chunk_end], false);
                        if (df_ptr) |ds| {
                            const keep_from = seg1.len -| ds.ring_cap;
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
                    try self.committed_tokens.appendSlice(self.allocator, seg1);
                    tail_saved_slot = self.savePrefixSlot(req.prompt[0..ts], null, restored_slot, null);
                }
                const seg2 = req.prompt[ts..];
                const lg = try self.prefillBalancedWithDFlash2(seg2, df_ptr);
                try self.committed_tokens.appendSlice(self.allocator, seg2);
                break :blk lg;
            }
            const uncached = req.prompt[cached_tokens..];
            const lg = try self.prefillBalancedWithDFlash2(uncached, df_ptr);
            try self.committed_tokens.appendSlice(self.allocator, uncached);
            break :blk lg;
        };
        if (df_ptr) |ds| {
            self.committed_df_synced = (muse_images.len == 0 and ds.ctx_len == self.session.pos);
        }

        var emitted: usize = 0;
        var stop_reason: generation.StopReason = .max_tokens;
        if (req.max_new_tokens == 0) {
            if (muse_images.len == 0 and exact_hit_slot == null and req.prompt.len >= 32 and (cached_tokens == 0 or req.prompt.len >= cached_tokens + 32)) {
                _ = self.savePrefixSlot(req.prompt, first_logits, tail_saved_slot, restored_slot);
            }
            return .{ .completed = .{
                .tokens_emitted = 0,
                .cached_prompt_tokens = cached_tokens,
                .stop_reason = .max_tokens,
            } };
        }

        // Sample & push token 0 IMMEDIATELY before synchronous prefix-cache blit and suffix indexing
        // so cold TTFT never stalls on snapshot allocation/copy or CPU automaton ingestion!
        const first = try self.sampleFromLogits(first_logits, &sampler, &pen_state, req);
        var cur_tok = first.tok;
        if (self.isStop(req, cur_tok)) {
            if (muse_images.len == 0 and exact_hit_slot == null and req.prompt.len >= 32 and (cached_tokens == 0 or req.prompt.len >= cached_tokens + 32)) {
                _ = self.savePrefixSlot(req.prompt, first_logits, tail_saved_slot, restored_slot);
            }
            return .{ .completed = .{
                .tokens_emitted = 0,
                .cached_prompt_tokens = cached_tokens,
                .stop_reason = .eos,
            } };
        }

        try req.emitter.push(cur_tok, first.logprob);
        if (req.mask) |m| m.advanceToken(cur_tok);
        if (req.sampling.hasPenalties()) try pen_state.recordGeneratedToken(self.allocator, cur_tok);
        emitted += 1;
        self.total_tokens_emitted += 1;

        // Save full prefill-end snapshot while `session.pos == req.prompt.len` and `first_logits` is intact
        var prefill_end_slot: ?usize = exact_hit_slot;
        if (muse_images.len == 0 and exact_hit_slot == null and req.prompt.len >= 32 and (cached_tokens == 0 or req.prompt.len >= cached_tokens + 32)) {
            prefill_end_slot = self.savePrefixSlot(req.prompt, first_logits, tail_saved_slot, restored_slot);
        }

        // Seed suffix drafter after token 0 is already streamed to client
        const use_suffix = (self.config.draft_mode == .suffix or self.config.draft_mode == .cascade);
        if (use_suffix) {
            self.suffix_drafter.resetAll();
            try self.suffix_drafter.appendTokens(req.prompt);
            try self.suffix_drafter.appendToken(cur_tok);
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
        df_vocab_ctrl.observeToken(cur_tok);
        defer if (df_ptr) |ds| ds.setDraftVocabWindow(.full);

        const greedy = (req.sampling.mode == .greedy);
        const seeded_stochastic = (!greedy and req.sampling.seed != 0);
        const can_fast_greedy = (req.mask == null and !req.return_logprobs and !req.sampling.hasPenalties() and greedy);
        const can_stoch_spec = (req.mask == null and !req.return_logprobs and !req.sampling.hasPenalties() and !greedy and !seeded_stochastic);
        const can_spec = ((can_fast_greedy or can_stoch_spec) and (df_ptr != null or use_suffix));
        const shared_ref = self.session.sharedDFlash2Ref(&self.lm_head_view);
        var pending_df_ingest_n: usize = 0;
        var df_k_ctrl = MuseDFlash2VerifyKController{};

        while (emitted < req.max_new_tokens) {
            if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                stop_reason = .cancelled;
                break;
            }
            if (self.session.pos + 1 >= self.config.max_context_tokens) {
                stop_reason = .context_limit;
                break;
            }

            // Mid-flight peer arrival handover into Continuous Batch Slot 0!
            if (comptime has_muse_batch_slots) {
                if (waiting_peers) |wp| {
                    if (wp.load(.acquire) > 0 and muse_images.len == 0) {
                        if (df_ptr) |ds| {
                            if (ds.stashed_tap_count > 0) try ds.flushStashedTargetContextGpu();
                            if (pending_df_ingest_n > 0) {
                                if (self.session.tappedHiddenRange(pending_df_ingest_n)) |tr| {
                                    try ds.ingestTargetContextGpu(tr, pending_df_ingest_n, false);
                                }
                                pending_df_ingest_n = 0;
                            }
                            try ds.handoverMainToBatchSlot(0);
                        }
                        try self.session.copyFromSessionToBatchSlot(0);
                        const handed_pen = pen_state;
                        pen_state = .{};
                        return .{ .handed_over = .{
                            .slot_idx = 0,
                            .req = req,
                            .sampler = sampler,
                            .spec_rng = spec_rng,
                            .penalty_state = handed_pen,
                            .df_vocab_ctrl = df_vocab_ctrl,
                            .cached_tokens = cached_tokens,
                            .emitted = emitted,
                            .next_tok = cur_tok,
                            .has_df_state = (df_ptr != null),
                        } };
                    }
                }
            }

            if (can_spec and emitted + 2 <= req.max_new_tokens and self.session.pos + 16 < self.config.max_context_tokens) {
                var verify_buf: [17]u32 = undefined;
                verify_buf[0] = cur_tok;
                var draft_len: usize = 0;
                var used_suffix = false;
                var used_dflash2 = false;
                var step_df_cap: usize = 0;
                var step_df_eff_dl: usize = 0;
                var step_df_res: qwen38.dflash2.DFlash2DraftResult = .{};

                // 1. Try SuffixDecoding first (free CPU draft on repetitive/code/JSON spans)
                if (use_suffix) {
                    const max_suf = @min(
                        @min(self.config.draft_k, self.session.session_cfg.max_verify_tokens - 1),
                        req.max_new_tokens - emitted - 1,
                    );
                    const min_suf: usize = if (df_ptr != null) df_k_ctrl.adaptiveCascadeMinSuffix(3) else 2;
                    if (max_suf >= min_suf) {
                        const prop = self.suffix_drafter.propose(max_suf);
                        if (prop.shouldUse() and prop.len >= min_suf) {
                            @memcpy(verify_buf[1 .. 1 + prop.len], prop.slice());
                            draft_len = prop.len;
                            used_suffix = true;
                        }
                    }
                }

                // 2. Otherwise use DFlash-2 block-diffusion drafter with adaptive vocab window + adaptive verify-K
                if (draft_len == 0) {
                    if (df_ptr) |ds| {
                        const df_cap = @min(
                            @min(self.config.draft_k, self.session.session_cfg.max_verify_tokens - 1),
                            @min(ds.draftLen(), req.max_new_tokens - emitted - 1),
                        );
                        step_df_cap = df_cap;
                        if (df_cap >= 1 and !df_k_ctrl.shouldSkipDraft()) {
                            const eff_dl = df_k_ctrl.draftLimit(df_cap);
                            step_df_eff_dl = eff_dl;
                            ds.setDraftVocabWindow(df_vocab_ctrl.currentWindow());
                            const samp_opt: ?generation.SamplingConfig = if (greedy) null else req.sampling;
                            const rng_opt: ?*generation.SplitMix64 = if (greedy) null else &spec_rng;
                            step_df_res = if (pending_df_ingest_n > 0 or ds.stashed_tap_count > 0) blk: {
                                const tr = if (pending_df_ingest_n > 0)
                                    (self.session.tappedHiddenRange(pending_df_ingest_n) orelse metal.BufferSlice.whole(&ds.ctx_taps_buf))
                                else
                                    metal.BufferSlice.whole(&ds.ctx_taps_buf);
                                const r = try ds.ingestAndDraftStepWithLimit(tr, pending_df_ingest_n, cur_tok, shared_ref, samp_opt, rng_opt, eff_dl);
                                pending_df_ingest_n = 0;
                                break :blk r;
                            } else try ds.draftStepWithLimit(cur_tok, shared_ref, samp_opt, rng_opt, eff_dl);

                            const avail_df = @min(step_df_res.len, eff_dl);
                            const k = df_k_ctrl.resolveVerifyKForContext(step_df_res.slot_probs[0..avail_df], avail_df, self.session.pos, eff_dl);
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
                        if (self.session.tappedHiddenRange(pending_df_ingest_n)) |tr| {
                            try ds.stashTargetContextGpu(tr, pending_df_ingest_n);
                        }
                    }
                    pending_df_ingest_n = 0;
                }

                if (draft_len > 0) {
                    const saved_pos = self.session.pos;
                    const verify_n = 1 + draft_len;
                    self.spec_proposed += draft_len;

                    var accepted: usize = 0;
                    var bonus_tok: u32 = 0;
                    if (can_fast_greedy) {
                        const target_toks = try self.session.verifyTokensGreedy(verify_buf[0..verify_n]);
                        while (accepted < draft_len and target_toks[accepted] == verify_buf[1 + accepted]) : (accepted += 1) {}
                        bonus_tok = target_toks[accepted];
                    } else {
                        const target_logits = try self.session.verifyTokens(verify_buf[0..verify_n]);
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
                        const v_out = try speculative.verifySparseStochastic(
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

                    // Coalesce all accepted draft tokens + bonus token into ONE emitter.pushBatch call!
                    var burst_toks: [17]u32 = undefined;
                    var burst_len: usize = 0;
                    var emitted_drafts: usize = 0;
                    var hit_eos = false;
                    var stop_in_drafts = false;

                    for (0..accepted) |ai| {
                        const target_tok = verify_buf[1 + ai];
                        if (self.isStop(req, target_tok)) {
                            hit_eos = true;
                            stop_in_drafts = true;
                            break;
                        }
                        burst_toks[burst_len] = target_tok;
                        burst_len += 1;
                        emitted_drafts += 1;
                        df_vocab_ctrl.observeToken(target_tok);
                        if (use_suffix) try self.suffix_drafter.appendToken(target_tok);
                        cur_tok = target_tok;
                        if (emitted + burst_len >= req.max_new_tokens) {
                            stop_in_drafts = true;
                            break;
                        }
                    }

                    if (!stop_in_drafts) {
                        if (self.isStop(req, bonus_tok)) {
                            hit_eos = true;
                        } else if (emitted + burst_len < req.max_new_tokens) {
                            burst_toks[burst_len] = bonus_tok;
                            burst_len += 1;
                            df_vocab_ctrl.observeToken(bonus_tok);
                            if (use_suffix) try self.suffix_drafter.appendToken(bonus_tok);
                            cur_tok = bonus_tok;
                        }
                    }

                    if (burst_len > 0) {
                        try req.emitter.pushBatch(burst_toks[0..burst_len], null);
                        emitted += burst_len;
                        self.total_tokens_emitted += burst_len;
                    }

                    self.spec_accepted += accepted;
                    if (used_suffix) self.suffix_drafter.recordOutcome(draft_len, accepted);
                    if (used_dflash2) df_k_ctrl.recordVerifiedStep(step_df_eff_dl, draft_len, accepted, step_df_cap);

                    const kept = 1 + emitted_drafts;
                    self.session.rollbackTo(saved_pos + kept);
                    if (self.committed_valid) {
                        try self.committed_tokens.appendSlice(self.allocator, verify_buf[0..kept]);
                    }
                    if (df_ptr != null) pending_df_ingest_n = kept;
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
                    if (self.session.tappedHiddenRange(pending_df_ingest_n)) |tr| {
                        try ds.stashTargetContextGpu(tr, pending_df_ingest_n);
                    }
                }
                pending_df_ingest_n = 0;
            }
            const fed_tok = cur_tok;
            if (can_fast_greedy) {
                cur_tok = try self.session.stepGreedy(fed_tok);
                if (self.committed_valid) try self.committed_tokens.append(self.allocator, fed_tok);
                if (df_ptr != null) pending_df_ingest_n = 1;
                if (self.isStop(req, cur_tok)) {
                    stop_reason = .eos;
                    break;
                }
                try req.emitter.push(cur_tok, null);
                df_vocab_ctrl.observeToken(cur_tok);
                if (use_suffix) try self.suffix_drafter.appendToken(cur_tok);
                emitted += 1;
                self.total_tokens_emitted += 1;
            } else {
                const logits = try self.session.step(fed_tok);
                if (self.committed_valid) try self.committed_tokens.append(self.allocator, fed_tok);
                if (df_ptr != null) pending_df_ingest_n = 1;
                const next = try self.sampleFromLogits(logits, &sampler, &pen_state, req);
                cur_tok = next.tok;
                if (self.isStop(req, cur_tok)) {
                    stop_reason = .eos;
                    break;
                }
                try req.emitter.push(cur_tok, next.logprob);
                df_vocab_ctrl.observeToken(cur_tok);
                if (req.mask) |m| m.advanceToken(cur_tok);
                if (req.sampling.hasPenalties()) try pen_state.recordGeneratedToken(self.allocator, cur_tok);
                if (use_suffix) try self.suffix_drafter.appendToken(cur_tok);
                emitted += 1;
                self.total_tokens_emitted += 1;
            }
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
                if (self.session.tappedHiddenRange(pending_df_ingest_n)) |tr| {
                    ds.ingestTargetContextGpu(tr, pending_df_ingest_n, false) catch {
                        self.committed_df_synced = false;
                    };
                } else {
                    self.committed_df_synced = false;
                }
                pending_df_ingest_n = 0;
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

/// True Continuous Batched Speculative Engine for Muse Glimmer 1.5 (`B = 1..MAX_BATCH_SLOTS`):
/// - Packs multi-slot prefill (`stepPrefillBatch`) across all admitted prompts into ONE dense pass.
/// - Reuses saved prefix snapshots via `restorePrefixSnapshotToSlot` + DFlash-2 batch checkpoint blit.
/// - Runs Tier-1 per-slot SuffixDecoding + Tier-2 Batched DFlash-2 (`draftBatchStep` with merged
///   `AdaptiveDraftVocabController`) + Batched Continuous Speculative Verification
///   (`verifyBatchSlotsGreedy` / `verifyBatchSlots` packing up to `MAX_BATCH_VERIFY_ROWS = 64` rows
///   into ONE `BM = 64` W8A8 NAX weight sweep!) + O(1) pure-KV `rollbackBatchSlot`!
/// - Keeps the main single-stream session and 4-slot prefix cache completely intact!
pub const MuseContinuousBatch = struct {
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
        suffix: ?generation.AdaptiveSuffixDrafter = null,
        df_vocab_ctrl: qwen38.dflash2.AdaptiveDraftVocabController = undefined,
        cached_tokens: usize = 0,
        prefill_off: usize = 0,
        emitted: usize = 0,
        next_tok: u32 = 0,
        has_df_state: bool = false,
    };

    engine: *MuseServeEngine,
    slots: [MAX_BATCH_SLOTS]Slot = @splat(.{}),
    active_count: usize = 0,

    pub fn init(engine: *MuseServeEngine) !MuseContinuousBatch {
        if (!has_muse_batch_slots) return error.InvalidConfig;
        return .{ .engine = engine };
    }

    pub fn deinit(self: *MuseContinuousBatch) void {
        for (0..MAX_BATCH_SLOTS) |si| {
            if (self.slots[si].phase != .empty) {
                self.releaseSlot(si);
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

    fn activeDFlash2(self: *MuseContinuousBatch) ?*qwen38.dflash2.DFlash2MetalSession {
        return if (self.engine.df_session != null) &self.engine.df_session.? else null;
    }

    fn useSuffix(self: *const MuseContinuousBatch) bool {
        return self.engine.config.draft_mode == .suffix or self.engine.config.draft_mode == .cascade;
    }

    fn releaseSlot(self: *MuseContinuousBatch, slot_idx: usize) void {
        const sl = &self.slots[slot_idx];
        if (sl.phase == .empty) return;
        sl.penalty_state.deinit(self.engine.allocator);
        sl.penalty_state = .{};
        if (sl.suffix) |*suf| suf.deinit();
        sl.suffix = null;
        sl.phase = .empty;
        sl.user_ctx = null;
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

        var suf_opt: ?generation.AdaptiveSuffixDrafter = null;
        errdefer if (suf_opt) |*s| s.deinit();
        if (self.useSuffix()) {
            var suf = try generation.AdaptiveSuffixDrafter.init(self.engine.allocator, .{ .max_draft = 15 });
            errdefer suf.deinit();
            try suf.appendTokens(handover.req.prompt);
            try suf.appendToken(handover.next_tok);
            suf_opt = suf;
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
    /// reusing any matching prefix-cache snapshot directly into that slot!
    pub fn admitRequest(self: *MuseContinuousBatch, req: Q38pRunRequest, user_ctx: *anyopaque) !usize {
        if (!has_muse_batch_slots) return error.InvalidConfig;
        if (req.prompt.len == 0) return error.EmptyPrompt;
        const mc = &self.engine.weights.config;
        for (req.prompt) |tok| {
            if (tok >= mc.vocab_size) return error.InvalidTokenId;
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
            try suf.appendTokens(req.prompt);
            suf_opt = suf;
        }

        const df_opt = self.activeDFlash2();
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
        var has_df_state = (df_opt != null);

        // Reuse any matching non-exact (strict prefix) cached snapshot directly into this batch slot!
        if (comptime @hasDecl(muse.MuseMetalSession, "restorePrefixSnapshotToSlot")) {
            if (self.engine.findBestPrefixSlot(req.prompt)) |hit| {
                if (!hit.exact and hit.matched < req.prompt.len) {
                    const pslot = &self.engine.prefix_slots[hit.idx];
                    self.engine.prefix_hits += 1;
                    self.engine.prefix_clock += 1;
                    pslot.last_used = self.engine.prefix_clock;
                    try sess.restorePrefixSnapshotToSlot(si, &pslot.snap.?);
                    const full_snap = (hit.matched == pslot.tokens.len);
                    if (!full_snap) {
                        sess.rollbackBatchSlot(si, hit.matched);
                    }
                    cached_toks = hit.matched;
                    self.engine.cached_prompt_tokens += cached_toks;
                    if (df_opt) |df| {
                        if (full_snap and pslot.df_ckpt_slot != null) {
                            df.restorePrefixCheckpointToBatchSlot(pslot.df_ckpt_slot.?, si) catch {
                                try df.resetBatchSlot(si);
                                has_df_state = false;
                            };
                        } else {
                            try df.resetBatchSlot(si);
                        }
                    }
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
            .cached_tokens = cached_toks,
            .prefill_off = cached_toks,
            .emitted = 0,
            .next_tok = 0,
            .has_df_state = has_df_state,
        };
        self.active_count += 1;
        return si;
    }

    fn finishSlot(self: *MuseContinuousBatch, slot_idx: usize, stop_reason: generation.StopReason) BatchStepFinished {
        const sl = self.slots[slot_idx];
        const ctx = sl.user_ctx.?;
        const out = Q38pRunOutcome{
            .stop_reason = stop_reason,
            .cached_prompt_tokens = sl.cached_tokens,
            .tokens_emitted = sl.emitted,
        };
        self.releaseSlot(slot_idx);
        return .{
            .slot_idx = slot_idx,
            .user_ctx = ctx,
            .outcome = out,
        };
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

    /// Packed multi-slot prefill step: concatenates all `.prefilling` slots up to `total_budget`
    /// into ONE `prefillBatchSlots` dense pass (reading 26.5 GB weights ONCE across all prompts!),
    /// ingests tapped hidden states into DFlash-2 batch slots, and immediately emits token 0 for
    /// every prompt that finishes in this step.
    pub fn stepPrefillBatch(
        self: *MuseContinuousBatch,
        total_budget: usize,
        finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished,
    ) !usize {
        if (!has_muse_batch_slots) return 0;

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
            slot_ids[n_pref] = si;
            sum_rem += (sl.req.prompt.len - sl.prefill_off);
            n_pref += 1;
        }
        if (n_pref == 0) return fin_count;

        const sess = &self.engine.session;
        const vocab_size = self.engine.weights.config.vocab_size;
        const budget = @max(n_pref, @min(total_budget, @min(sess.max_batch, self.engine.batch_tok_flat.len)));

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
                used_m += take;
            }

            const all_logits = try sess.prefillBatchSlots(
                slot_ids[0..n_pref],
                self.engine.batch_tok_flat[0..used_m],
                lens[0..n_pref],
                comp_lg[0..n_pref],
            );

            if (self.activeDFlash2()) |df| {
                if (sess.tap_hidden_buf) |*tb| {
                    try df.ingestBatchTargetContextGpu(slot_ids[0..n_pref], tb, row_offs[0..n_pref], lens[0..n_pref]);
                }
            }

            var lg_idx: usize = 0;
            for (0..n_pref) |bi| {
                const si = slot_ids[bi];
                const sl = &self.slots[si];
                sl.prefill_off += lens[bi];
                if (!comp_lg[bi]) continue;

                const row_lg = all_logits[lg_idx * vocab_size ..][0..vocab_size];
                lg_idx += 1;

                if (sl.req.max_new_tokens == 0) {
                    finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                    fin_count += 1;
                    continue;
                }
                if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
                    finished_out[fin_count] = self.finishSlot(si, .cancelled);
                    fin_count += 1;
                    continue;
                }

                const first = try self.sampleSlotFromLogits(sl, row_lg);
                if (self.engine.isStop(sl.req, first.tok)) {
                    finished_out[fin_count] = self.finishSlot(si, .eos);
                    fin_count += 1;
                    continue;
                }
                try sl.req.emitter.push(first.tok, first.lp);
                sl.emitted += 1;
                self.engine.total_tokens_emitted += 1;
                try self.observeEmittedToken(sl, first.tok, true);
                if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.max_seq) {
                    finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                    fin_count += 1;
                    continue;
                }
                sl.phase = .decoding;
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
            if (self.activeDFlash2()) |df| {
                if (sess.tap_hidden_buf) |*tb| {
                    try df.ingestBatchTargetContextGpu(&.{si}, tb, &.{0}, &.{take});
                }
            }
            sl.prefill_off += take;
            if (!is_last) return fin_count;
            if (sl.req.max_new_tokens == 0) {
                finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                fin_count += 1;
                return fin_count;
            }
            const first = try self.sampleSlotFromLogits(sl, lg_opt.?);
            if (self.engine.isStop(sl.req, first.tok)) {
                finished_out[fin_count] = self.finishSlot(si, .eos);
                fin_count += 1;
                return fin_count;
            }
            try sl.req.emitter.push(first.tok, first.lp);
            sl.emitted += 1;
            self.engine.total_tokens_emitted += 1;
            try self.observeEmittedToken(sl, first.tok, true);
            if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.max_seq) {
                finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                fin_count += 1;
                return fin_count;
            }
            sl.phase = .decoding;
            return fin_count;
        }
    }

    /// Executes ONE Batched Continuous Speculative Verification step across all active `.decoding` slots:
    /// - Packs `B` streams into `<= MAX_BATCH_VERIFY_ROWS` (64) rows -> ONE `BM = 64` W8A8 NAX sweep!
    /// - Tier-1 CPU SuffixDecoding + Tier-2 single-CB Batched DFlash-2 (`draftBatchStep` with merged
    ///   adaptive vocab window!) -> ONE 52-layer Muse verify pass -> O(1) pure-KV rollback ->
    ///   coalesced `emitter.pushBatch` -> batched DFlash-2 tap ingest!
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

            if (sl.req.sampling.mode != .greedy or sl.req.sampling.hasPenalties() or sl.req.return_logprobs or sl.req.mask != null) {
                all_fast_greedy = false;
            }
            slot_ids[b_len] = si;
            saved_pos[b_len] = cur_p;
            b_len += 1;
        }
        if (b_len == 0) return fin_count;

        // Pack all `b_len` streams into ONE `BM = 64` NAX tile (`B=2 -> k<=15`, `B=4 -> k<=15 (M=64)`, `B=8 -> k<=7 (M=64)`)
        const global_k_cap: usize = @min(
            self.engine.config.draft_k,
            @min(
                self.engine.session.session_cfg.max_verify_tokens - 1,
                (MAX_BATCH_VERIFY_ROWS / b_len) -| 1,
            ),
        );

        var verify_bufs: [MAX_BATCH_SLOTS][17]u32 = undefined;
        var slot_k: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_max_k: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_used_df: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_df_res: [MAX_BATCH_SLOTS]qwen38.dflash2.DFlash2DraftResult = undefined;

        var df_req_slots: [MAX_BATCH_SLOTS]usize = undefined;
        var df_req_bi: [MAX_BATCH_SLOTS]usize = undefined;
        var df_req_anchors: [MAX_BATCH_SLOTS]u32 = undefined;
        var df_req_samplings: [MAX_BATCH_SLOTS]?generation.SamplingConfig = undefined;
        var df_req_rngs: [MAX_BATCH_SLOTS]?*generation.SplitMix64 = undefined;
        var n_df_req: usize = 0;
        var df_batch_max_k: usize = 0;
        var merged_win: ?qwen38.dflash2.DFlash2DraftVocabWindow = null;

        for (0..b_len) |bi| {
            const si = slot_ids[bi];
            const sl = &self.slots[si];
            verify_bufs[bi][0] = sl.next_tok;

            const seeded_stochastic = (sl.req.sampling.mode != .greedy and sl.req.sampling.seed != 0);
            const can_spec = !seeded_stochastic and (sl.req.mask == null) and !sl.req.return_logprobs and !sl.req.sampling.hasPenalties() and
                (self.engine.config.draft_mode == .suffix or self.engine.config.draft_mode == .dflash2 or self.engine.config.draft_mode == .cascade);
            if (!can_spec or global_k_cap == 0) continue;

            const rem_gen = sl.req.max_new_tokens - sl.emitted;
            const rem_ctx = (sess.max_seq - 1) -| saved_pos[bi];
            const cap = @min(global_k_cap, @min(rem_gen, rem_ctx) -| 1);
            if (cap == 0) continue;
            slot_max_k[bi] = cap;

            var got_suffix = false;
            if (sl.suffix) |*suf| {
                const prop = suf.propose(cap);
                if (prop.shouldUse() and (prop.len >= 4 or (df_opt == null and prop.len >= 2))) {
                    @memcpy(verify_bufs[bi][1 .. 1 + prop.len], prop.slice());
                    slot_k[bi] = prop.len;
                    got_suffix = true;
                }
            }

            if (!got_suffix and sl.has_df_state) {
                if (df_opt) |df| {
                    const k_here = @min(cap, df.draftLen());
                    if (k_here > 0) {
                        df_req_slots[n_df_req] = si;
                        df_req_bi[n_df_req] = bi;
                        df_req_anchors[n_df_req] = sl.next_tok;
                        const is_g = (sl.req.sampling.mode == .greedy);
                        df_req_samplings[n_df_req] = if (is_g) null else sl.req.sampling;
                        df_req_rngs[n_df_req] = if (is_g) null else &sl.spec_rng;
                        if (k_here > df_batch_max_k) df_batch_max_k = k_here;
                        const w = sl.df_vocab_ctrl.currentWindow();
                        merged_win = if (merged_win) |mw| mergeVocabWindow(mw, w) else w;
                        n_df_req += 1;
                    }
                }
            }
        }

        if (n_df_req > 0) {
            const df = df_opt.?;
            df.setDraftVocabWindow(merged_win orelse .full);
            defer df.setDraftVocabWindow(.full);
            var df_out: [MAX_BATCH_SLOTS]qwen38.dflash2.DFlash2DraftResult = undefined;
            const shared_ref = sess.sharedDFlash2Ref(&self.engine.lm_head_view);
            try df.draftBatchStep(
                df_req_slots[0..n_df_req],
                df_req_anchors[0..n_df_req],
                df_batch_max_k,
                shared_ref,
                df_req_samplings[0..n_df_req],
                df_req_rngs[0..n_df_req],
                df_out[0..n_df_req],
            );
            for (0..n_df_req) |di| {
                const bi = df_req_bi[di];
                const k_take = @min(df_out[di].len, slot_max_k[bi]);
                if (k_take > 0) {
                    @memcpy(verify_bufs[bi][1 .. 1 + k_take], df_out[di].tokens[0..k_take]);
                    slot_k[bi] = k_take;
                    slot_used_df[bi] = true;
                    slot_df_res[bi] = df_out[di];
                }
            }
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

        var argmax_all: []const u32 = &.{};
        var logits_all: []const f32 = &.{};
        if (all_fast_greedy) {
            argmax_all = try sess.verifyBatchSlotsGreedy(slot_ids[0..b_len], flat_toks[0..total_m], lens[0..b_len]);
        } else {
            logits_all = try sess.verifyBatchSlots(slot_ids[0..b_len], flat_toks[0..total_m], lens[0..b_len]);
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

            if (all_fast_greedy) {
                const row_am = argmax_all[ro .. ro + m_b];
                while (accepted < k_b and row_am[accepted] == verify_bufs[bi][1 + accepted]) : (accepted += 1) {}
                bonus_tok = row_am[accepted];
            } else {
                const slot_logits = logits_all[ro * vocab_size .. (ro + m_b) * vocab_size];
                if (k_b == 0) {
                    const sampled = try self.sampleSlotFromLogits(sl, slot_logits[0..vocab_size]);
                    bonus_tok = sampled.tok;
                    bonus_lp = sampled.lp;
                } else if (sl.req.sampling.mode == .greedy) {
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
                    } else null;
                    const v_out = try speculative.verifySparseStochastic(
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
                if (k_b > 0 and !slot_used_df[bi]) suf.recordOutcome(k_b, accepted);
            }

            var burst_toks: [17]u32 = undefined;
            var burst_lps: [17]generation.TokenLogprob = undefined;
            var burst_len: usize = 0;
            var emitted_drafts: usize = 0;
            var stop_reason_opt: ?generation.StopReason = null;

            for (0..accepted) |j| {
                const tok = verify_bufs[bi][1 + j];
                if (self.engine.isStop(sl.req, tok)) {
                    stop_reason_opt = .eos;
                    break;
                }
                burst_toks[burst_len] = tok;
                burst_len += 1;
                emitted_drafts += 1;
                try self.observeEmittedToken(sl, tok, true);
                if (sl.emitted + burst_len >= sl.req.max_new_tokens) {
                    stop_reason_opt = .max_tokens;
                    break;
                }
            }

            const commit_n = 1 + emitted_drafts;
            sess.rollbackBatchSlot(si, saved_pos[bi] + commit_n);

            if (stop_reason_opt == null) {
                if (self.engine.isStop(sl.req, bonus_tok)) {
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
                finished_out[fin_count] = self.finishSlot(si, sr);
                fin_count += 1;
            } else if (sl.has_df_state) {
                ing_slots[n_ing] = si;
                ing_row_offs[n_ing] = ro;
                ing_counts[n_ing] = commit_n;
                n_ing += 1;
            }
        }

        if (df_opt) |df| {
            if (n_ing > 0) {
                if (sess.tap_hidden_buf) |*tb| {
                    try df.ingestBatchTargetContextGpu(ing_slots[0..n_ing], tb, ing_row_offs[0..n_ing], ing_counts[0..n_ing]);
                }
            }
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
}
