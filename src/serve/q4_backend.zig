const std = @import("std");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const generation = @import("../generation/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const qwen4 = @import("../qwen4/mod.zig");
const q38p_backend = @import("q38p_backend.zig");
const json_mask = @import("json_mask.zig");

const Device = metal.Device;
const KvPrecision = metal.KvPrecision;
const speculative = generation.speculative;
const suffix_draft = generation.suffix_draft;
const DraftMode = qwen38.DraftMode;
const Q38pStatsSnapshot = q38p_backend.Q38pStatsSnapshot;
const Q38pRunRequest = q38p_backend.Q38pRunRequest;
const Q38pRunOutcome = q38p_backend.Q38pRunOutcome;
const AdaptiveSpecController = q38p_backend.AdaptiveSpecController;

pub const DEFAULT_QWEN4_MAX_CONTEXT: usize = 32768;
pub const DEFAULT_QWEN4_PREFILL_CHUNK: usize = 8192;
pub const MAX_QWEN4_CONTEXT: usize = 1_048_576;
pub const MAX_PREFIX_SLOTS: usize = qwen4.session.MAX_PREFIX_CHECKPOINTS;
pub const MAX_PREFIX_HEADER_STEPS: usize = 15;
pub const MAX_BATCH_SLOTS: usize = qwen4.session.MAX_BATCH_SLOTS;
pub const MAX_BATCH_VERIFY_ROWS: usize = qwen4.session.MAX_BATCH_VERIFY_ROWS;
pub const BATCH_INTERLEAVE_PREFILL_CHUNK: usize = 2048;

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

fn buildQwen4SpecialTokens(
    cfg: *const qwen4.Qwen4Config,
    req_eos: ?u32,
    df_mask: ?u32,
    out_buf: *[7]u32,
) []const u32 {
    var n: usize = 0;
    out_buf[n] = cfg.eos_token_id;
    n += 1;
    for (cfg.stop_token_ids[0..cfg.stop_token_count]) |st| {
        if (n < out_buf.len) {
            out_buf[n] = st;
            n += 1;
        }
    }
    if (req_eos) |eos| {
        if (n < out_buf.len) {
            out_buf[n] = eos;
            n += 1;
        }
    }
    if (df_mask) |m| {
        if (n < out_buf.len) {
            out_buf[n] = m;
            n += 1;
        }
    }
    return out_buf[0..n];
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

/// Handover state emitted when a single-stream request yields mid-decode so it can seamlessly
/// continue in Batch Slot 0 alongside newly arrived concurrent requests.
pub const BatchHandoverState = struct {
    slot_idx: usize,
    req: Q38pRunRequest,
    sampler: generation.Sampler,
    spec_rng: generation.SplitMix64 = generation.SplitMix64.init(1),
    penalty_state: generation.TokenPenaltyState,
    df_vocab_ctrl: qwen38.dflash2.AdaptiveDraftVocabController = qwen38.dflash2.AdaptiveDraftVocabController.init(0, &.{}),
    df_k_ctrl: DFlash2VerifyKController = .{},
    has_df_state: bool = false,
    has_mtp_state: bool = false,
    cached_tokens: usize,
    emitted: usize,
    next_tok: u32,
    think_forced_close: bool,
    in_think: bool,
    think_tokens_emitted: usize,
    used_guest_scope: bool,

    pub fn deinit(self: *BatchHandoverState, allocator: std.mem.Allocator) void {
        self.penalty_state.deinit(allocator);
    }
};

pub const RunOrHandover = union(enum) {
    completed: Q38pRunOutcome,
    handed_over: BatchHandoverState,
};

pub const BatchStepFinished = struct {
    slot_idx: usize,
    user_ctx: *anyopaque,
    outcome: Q38pRunOutcome,
};

/// Continuous batched MoE speculative decode + interleaved chunked prefill coordinator for `Qwen4ServeEngine`.
/// Operates exclusively on `Qwen4MetalSession`'s lazy `BatchSlotPool` (`0..MAX_BATCH_SLOTS-1`),
/// reusing self-contained prefix cache checkpoints in `admitRequest` and running fused batched
/// SuffixDecoding + DFlash-2 speculative verification with GPU Split-V Argmax/Top-K!
pub const Qwen4ContinuousBatch = struct {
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
        spec_rng: generation.SplitMix64 = generation.SplitMix64.init(1),
        penalty_state: generation.TokenPenaltyState = .{},
        suffix: ?suffix_draft.AdaptiveSuffixDrafter = null,
        df_vocab_ctrl: qwen38.dflash2.AdaptiveDraftVocabController = qwen38.dflash2.AdaptiveDraftVocabController.init(0, &.{}),
        df_k_ctrl: DFlash2VerifyKController = .{},
        has_df_state: bool = false,
        has_mtp_state: bool = false,
        pending_mtp_accepted: [16]u32 = undefined,
        pending_mtp_accepted_len: usize = 0,
        exact_hit_slot: ?usize = null,
        cached_tokens: usize = 0,
        prefill_off: usize = 0,
        emitted: usize = 0,
        next_tok: u32 = 0,
        think_forced_close: bool = false,
        in_think: bool = false,
        think_tokens_emitted: usize = 0,
        used_guest_scope: bool = false,
    };

    engine: *Qwen4ServeEngine,
    slots: [MAX_BATCH_SLOTS]Slot = @splat(.{}),
    active_count: usize = 0,
    taps_configured: bool = false,
    mtp_configured: bool = false,
    pending_ing_slots: [MAX_BATCH_SLOTS]usize = undefined,
    pending_ing_row_offs: [MAX_BATCH_SLOTS]usize = undefined,
    pending_ing_counts: [MAX_BATCH_SLOTS]usize = undefined,
    pending_ing_n: usize = 0,

    pub fn init(engine: *Qwen4ServeEngine) Qwen4ContinuousBatch {
        return .{ .engine = engine };
    }

    pub fn deinit(self: *Qwen4ContinuousBatch) void {
        self.pending_ing_n = 0;
        if (self.taps_configured) {
            self.engine.session.setHiddenTapLayers(&.{}) catch {};
            self.taps_configured = false;
        }
        if (self.mtp_configured) {
            self.engine.session.setMtpEnabled(false);
            self.engine.session.setMtpDraftVocabWindow(.full);
            self.mtp_configured = false;
        }
        if (self.activeDFlash2()) |df| {
            df.setDraftVocabWindow(.full);
        }
        for (0..MAX_BATCH_SLOTS) |si| {
            if (self.slots[si].phase != .empty) {
                self.releaseSlot(si);
            }
        }
    }

    fn activeDFlash2(self: *Qwen4ContinuousBatch) ?*qwen38.dflash2.DFlash2MetalSession {
        if (self.engine.config.draft_mode != .cascade and self.engine.config.draft_mode != .dflash2) return null;
        if (self.engine.dflash2_session) |*df| return df;
        return null;
    }

    fn useSuffix(self: *const Qwen4ContinuousBatch) bool {
        return self.engine.config.draft_mode == .cascade or self.engine.config.draft_mode == .suffix;
    }

    fn useMtp(self: *const Qwen4ContinuousBatch) bool {
        if (!self.engine.session.hasMtp()) return false;
        return self.engine.config.draft_mode == .mtp or
            (self.engine.config.draft_mode == .cascade and self.engine.dflash2_session == null);
    }

    fn ensureTapsConfigured(self: *Qwen4ContinuousBatch) !void {
        if (self.useMtp() and !self.mtp_configured) {
            self.engine.session.setMtpEnabled(true);
            self.mtp_configured = true;
        }
        if (self.taps_configured) return;
        const df = self.activeDFlash2() orelse return;
        const tids = df.weights.config.targetLayers();
        if (tids.len == 0 or tids.len > qwen4.session.MAX_TAP_LAYERS) return error.InvalidConfig;
        var tap_u16: [qwen4.session.MAX_TAP_LAYERS]u16 = undefined;
        for (tids, 0..) |tid, ti| tap_u16[ti] = @intCast(tid);
        try self.engine.session.setHiddenTapLayers(tap_u16[0..tids.len]);
        self.taps_configured = true;
    }

    fn flushPendingBatchIngest(self: *Qwen4ContinuousBatch) !void {
        const n_raw = self.pending_ing_n;
        self.pending_ing_n = 0;
        if (n_raw == 0) return;
        const df = self.activeDFlash2() orelse return;
        const sess = &self.engine.session;
        const tb = &(sess.tap_hidden_buf orelse return);

        var ing_slots: [MAX_BATCH_SLOTS]usize = undefined;
        var ing_offs: [MAX_BATCH_SLOTS]usize = undefined;
        var ing_cnts: [MAX_BATCH_SLOTS]usize = undefined;
        var n_act: usize = 0;
        for (0..n_raw) |i| {
            const si = self.pending_ing_slots[i];
            if (si < MAX_BATCH_SLOTS and self.slots[si].phase == .decoding and self.slots[si].has_df_state) {
                ing_slots[n_act] = si;
                ing_offs[n_act] = self.pending_ing_row_offs[i];
                ing_cnts[n_act] = self.pending_ing_counts[i];
                n_act += 1;
            }
        }
        if (n_act > 0) {
            try df.ingestBatchTargetContextGpu(ing_slots[0..n_act], tb, ing_offs[0..n_act], ing_cnts[0..n_act]);
        }
    }

    pub fn hasFreeSlot(self: *const Qwen4ContinuousBatch) bool {
        return self.active_count < MAX_BATCH_SLOTS;
    }

    pub fn hasDecodingSlots(self: *const Qwen4ContinuousBatch) bool {
        for (self.slots) |sl| {
            if (sl.phase == .decoding) return true;
        }
        return false;
    }

    pub fn nextPrefillingSlot(self: *const Qwen4ContinuousBatch) ?usize {
        for (self.slots, 0..) |sl, si| {
            if (sl.phase == .prefilling) return si;
        }
        return null;
    }

    fn releaseSlot(self: *Qwen4ContinuousBatch, slot_idx: usize) void {
        const sl = &self.slots[slot_idx];
        if (sl.phase == .empty) return;
        if (sl.suffix) |*suf| {
            suf.deinit();
            sl.suffix = null;
        }
        sl.penalty_state.deinit(self.engine.allocator);
        sl.penalty_state = .{};
        sl.phase = .empty;
        sl.user_ctx = null;
        sl.has_df_state = false;
        sl.has_mtp_state = false;
        sl.pending_mtp_accepted_len = 0;
        sl.exact_hit_slot = null;
        if (self.activeDFlash2()) |df| {
            df.releaseBatchSlot(slot_idx);
        }
        self.engine.session.releaseBatchSlot(slot_idx);
        self.active_count -= 1;
    }

    pub fn failSlot(self: *Qwen4ContinuousBatch, slot_idx: usize) ?*anyopaque {
        if (slot_idx >= MAX_BATCH_SLOTS or self.slots[slot_idx].phase == .empty) return null;
        const ctx = self.slots[slot_idx].user_ctx;
        self.releaseSlot(slot_idx);
        return ctx;
    }

    pub fn failAllActive(self: *Qwen4ContinuousBatch, out_ctxs: *[MAX_BATCH_SLOTS]*anyopaque) usize {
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
    /// Transfers ownership of `handover.penalty_state` into the batch slot.
    pub fn adoptHandover(self: *Qwen4ContinuousBatch, handover: *BatchHandoverState, user_ctx: *anyopaque) !usize {
        try self.engine.ensureWarmupReady();
        const si = handover.slot_idx;
        if (si >= MAX_BATCH_SLOTS or self.slots[si].phase != .empty) return error.InvalidConfig;
        try self.ensureTapsConfigured();

        var suf_opt: ?suffix_draft.AdaptiveSuffixDrafter = null;
        errdefer if (suf_opt) |*s| s.deinit();
        if (self.useSuffix()) {
            var suf = try suffix_draft.AdaptiveSuffixDrafter.init(self.engine.allocator, .{ .max_draft = QWEN4_MAX_VERIFY - 1 });
            errdefer suf.deinit();
            const seed_start = handover.req.prompt.len -| 4096;
            try suf.appendTokens(handover.req.prompt[seed_start..]);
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
            .df_k_ctrl = handover.df_k_ctrl,
            .has_df_state = handover.has_df_state,
            .has_mtp_state = handover.has_mtp_state and self.useMtp() and self.engine.session.batchSlotHasMtpState(si),
            .pending_mtp_accepted_len = 0,
            .exact_hit_slot = null,
            .cached_tokens = handover.cached_tokens,
            .prefill_off = handover.req.prompt.len,
            .emitted = handover.emitted,
            .next_tok = handover.next_tok,
            .think_forced_close = handover.think_forced_close,
            .in_think = handover.in_think,
            .think_tokens_emitted = handover.think_tokens_emitted,
            .used_guest_scope = handover.used_guest_scope,
        };
        handover.penalty_state = .{};
        self.active_count += 1;
        return si;
    }

    /// Validates and admits a text-only request into the first free batch slot (phase = `.prefilling`),
    /// reusing ANY matching self-contained prefix checkpoint (both exact 0-prefill hits and strict
    /// prefix hits!) directly into that slot!
    pub fn admitRequest(self: *Qwen4ContinuousBatch, req: Q38pRunRequest, user_ctx: *anyopaque) !usize {
        try self.engine.ensureWarmupReady();
        if (req.prompt.len == 0) return error.EmptyPrompt;
        if (req.preprocessed_images.len > 0) return error.InvalidConfig;
        const cfg = &self.engine.weights.config;
        const vocab_size = cfg.vocab_size;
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
        try self.ensureTapsConfigured();

        const sampler = try generation.Sampler.init(req.sampling);
        var pen_state = generation.TokenPenaltyState{};
        errdefer pen_state.deinit(self.engine.allocator);
        if (req.sampling.hasPenalties()) {
            try pen_state.recordPromptTokens(self.engine.allocator, req.prompt);
        }

        const df_opt = self.activeDFlash2();
        var suf_opt: ?suffix_draft.AdaptiveSuffixDrafter = null;
        errdefer if (suf_opt) |*s| s.deinit();
        if (self.useSuffix()) {
            var suf = try suffix_draft.AdaptiveSuffixDrafter.init(self.engine.allocator, .{ .max_draft = QWEN4_MAX_VERIFY - 1 });
            errdefer suf.deinit();
            const seed_cap: usize = if (df_opt != null) 4096 else 32_768;
            const seed_start = req.prompt.len -| seed_cap;
            try suf.appendTokens(req.prompt[seed_start..]);
            suf_opt = suf;
        }

        var spec_buf: [7]u32 = undefined;
        const specials = buildQwen4SpecialTokens(
            cfg,
            req.eos_token_id,
            if (df_opt) |df| df.weights.config.mask_token_id else null,
            &spec_buf,
        );
        var df_vctrl = qwen38.dflash2.AdaptiveDraftVocabController.init(vocab_size, specials);
        df_vctrl.observePromptTail(req.prompt);

        const sess = &self.engine.session;
        try sess.resetBatchSlot(si);
        errdefer sess.releaseBatchSlot(si);

        var cached_toks: usize = 0;
        var exact_slot: ?usize = null;
        var has_df_state = (df_opt != null);
        var has_mtp_state = self.useMtp();

        // Scan self-contained prefix checkpoints (`has_qsa_kv == true`) for exact or strict prefix match!
        var best_ck: ?usize = null;
        var best_len: usize = 0;
        var best_exact = false;
        for (self.engine.prefix_slots, 0..) |psl, ci| {
            if (!psl.valid or psl.tokens.items.len == 0 or !sess.prefixCheckpointHasQsaKv(ci)) continue;
            const lcp = Qwen4ServeEngine.longestCommonPrefix(psl.tokens.items, req.prompt);
            const is_strict = (lcp == psl.tokens.items.len and lcp < req.prompt.len);
            const is_exact = (lcp == psl.tokens.items.len and lcp == req.prompt.len and psl.has_prefill_logits);
            if ((is_strict or is_exact) and lcp > best_len) {
                best_len = lcp;
                best_ck = ci;
                best_exact = is_exact;
            }
        }

        if (best_ck) |ci| {
            try sess.restorePrefixCheckpointToBatchSlot(si, ci);
            self.engine.prefix_use_counter += 1;
            self.engine.prefix_slots[ci].last_used_seq = self.engine.prefix_use_counter;
            cached_toks = best_len;
            if (best_exact) exact_slot = ci;
            self.engine.prefix_reuse_hits += 1;
            self.engine.total_cached_prompt_tokens += cached_toks;
            if (has_mtp_state) {
                has_mtp_state = sess.batchSlotHasMtpState(si);
            }
            if (df_opt) |df| {
                if (df.prefixCheckpointPosAt(ci) == best_len) {
                    df.restorePrefixCheckpointToBatchSlot(ci, si) catch {
                        try df.resetBatchSlot(si);
                        has_df_state = false;
                    };
                } else {
                    try df.resetBatchSlot(si);
                    has_df_state = false;
                }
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
            .df_k_ctrl = .{},
            .has_df_state = has_df_state,
            .has_mtp_state = has_mtp_state,
            .pending_mtp_accepted_len = 0,
            .exact_hit_slot = exact_slot,
            .cached_tokens = cached_toks,
            .prefill_off = cached_toks,
            .emitted = 0,
            .next_tok = 0,
            .think_forced_close = false,
            .in_think = if (req.think_budget) |tb| tb.prompt_opened_think else false,
            .think_tokens_emitted = 0,
            .used_guest_scope = false,
        };
        self.active_count += 1;
        return si;
    }

    fn sampleSlotFromLogits(
        self: *Qwen4ContinuousBatch,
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

    fn finishSlot(self: *Qwen4ContinuousBatch, slot_idx: usize, stop_reason: generation.StopReason) BatchStepFinished {
        const sl = self.slots[slot_idx];
        const ctx = sl.user_ctx.?;
        const out = Q38pRunOutcome{
            .stop_reason = stop_reason,
            .cached_prompt_tokens = sl.cached_tokens,
            .tokens_emitted = sl.emitted,
            .used_guest_scope = sl.used_guest_scope,
            .think_budget_forced_close = sl.think_forced_close,
        };
        self.releaseSlot(slot_idx);
        return .{
            .slot_idx = slot_idx,
            .user_ctx = ctx,
            .outcome = out,
        };
    }

    fn observeEmittedToken(self: *Qwen4ContinuousBatch, sl: *Slot, tok: u32, record_pen: bool) !void {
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

    fn recordEmittedToken(self: *Qwen4ContinuousBatch, sl: *Slot, tok: u32, lp: ?generation.TokenLogprob) !void {
        try sl.req.emitter.push(tok, lp);
        sl.emitted += 1;
        self.engine.total_tokens_emitted += 1;
        try self.observeEmittedToken(sl, tok, true);
    }

    fn completePrefillSlotWithLogits(
        self: *Qwen4ContinuousBatch,
        si: usize,
        row_lg: []const f32,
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
        const first = try self.sampleSlotFromLogits(sl, row_lg);
        if (self.engine.isStopToken(first.tok, sl.req, sl.emitted)) {
            finished_out[fin_count.*] = self.finishSlot(si, .eos);
            fin_count.* += 1;
            return;
        }
        try self.recordEmittedToken(sl, first.tok, first.lp);
        if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.scfg.max_seq) {
            finished_out[fin_count.*] = self.finishSlot(si, .max_tokens);
            fin_count.* += 1;
            return;
        }
        sl.phase = .decoding;
    }

    /// Advances one chunk of prefill for `slot_idx`. On the final chunk, samples and immediately
    /// emits token 0 so TTFT is minimized, then promotes the slot to `.decoding` (or finishes it).
    pub fn stepPrefillChunk(self: *Qwen4ContinuousBatch, slot_idx: usize, chunk_limit: usize) !?BatchStepFinished {
        const sl = &self.slots[slot_idx];
        if (sl.phase != .prefilling) return null;
        if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
            return self.finishSlot(slot_idx, .cancelled);
        }
        const vocab_size = self.engine.weights.config.vocab_size;
        if (sl.exact_hit_slot) |ei| {
            const pslot = &self.engine.prefix_slots[ei];
            if (pslot.valid and pslot.has_prefill_logits and pslot.prefill_logits.len == vocab_size) {
                var tmp_fin: [MAX_BATCH_SLOTS]BatchStepFinished = undefined;
                var n_fin: usize = 0;
                try self.completePrefillSlotWithLogits(slot_idx, pslot.prefill_logits, &tmp_fin, &n_fin);
                return if (n_fin > 0) tmp_fin[0] else null;
            }
            sl.exact_hit_slot = null;
        }

        try self.flushPendingBatchIngest();
        const sess = &self.engine.session;
        const cap = @max(@as(usize, 1), @min(chunk_limit, sess.scfg.max_prefill_chunk));
        const remaining = sl.req.prompt.len - sl.prefill_off;
        const take = nextBalancedChunkLen(remaining, cap);
        const start_off = sl.prefill_off;
        const next_off = start_off + take;
        const is_last = (next_off == sl.req.prompt.len);

        const df_opt = self.activeDFlash2();
        const saved_taps = sess.num_tap_layers;
        defer sess.num_tap_layers = saved_taps;
        if (df_opt) |df| {
            const keep_from = sl.req.prompt.len -| df.ring_cap;
            if (!sl.has_df_state or next_off <= keep_from) {
                sess.num_tap_layers = 0;
            }
        }

        const lg_opt = try sess.prefillSlotChunk(slot_idx, sl.req.prompt[start_off..next_off], is_last);
        sess.num_tap_layers = saved_taps;

        if (df_opt) |df| {
            if (sl.has_df_state) {
                const keep_from = sl.req.prompt.len -| df.ring_cap;
                if (next_off <= keep_from) {
                    try df.advanceBatchSlotContextLen(slot_idx, take);
                } else if (sess.tap_hidden_buf) |*tb| {
                    const skip = keep_from -| start_off;
                    if (skip > 0) try df.advanceBatchSlotContextLen(slot_idx, skip);
                    try df.ingestBatchTargetContextGpu(&.{slot_idx}, tb, &.{skip}, &.{take - skip});
                }
            }
        }

        sl.prefill_off = next_off;
        if (!is_last) return null;

        var tmp_fin: [MAX_BATCH_SLOTS]BatchStepFinished = undefined;
        var n_fin: usize = 0;
        try self.completePrefillSlotWithLogits(slot_idx, lg_opt.?, &tmp_fin, &n_fin);
        return if (n_fin > 0) tmp_fin[0] else null;
    }

    /// Packed multi-slot prefill step: resolves exact prefix-cache hits with 0 GPU prefill tokens,
    /// concatenates remaining `.prefilling` chunks into ONE `prefillBatchSlots` forward pass (reading
    /// 35 GiB weights ONCE across all concurrent prompts!), and streams in-window hidden taps into DFlash-2!
    pub fn stepPrefillBatch(
        self: *Qwen4ContinuousBatch,
        total_budget: usize,
        finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished,
    ) !usize {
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
        if (n_pref == 1) {
            if (try self.stepPrefillChunk(slot_ids[0], total_budget)) |fin| {
                finished_out[fin_count] = fin;
                fin_count += 1;
            }
            return fin_count;
        }

        try self.flushPendingBatchIngest();

        const sess = &self.engine.session;
        const budget = @max(n_pref, @min(total_budget, sess.max_batch));
        const df_opt = self.activeDFlash2();

        if (sum_rem > budget) {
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
        var lens: [MAX_BATCH_SLOTS]usize = undefined;
        var used_m: usize = 0;
        var any_in_df_win = false;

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
            tok_slices[bi] = sl.req.prompt[sl.prefill_off .. sl.prefill_off + take];
            comp_lg[bi] = (sl.prefill_off + take == sl.req.prompt.len);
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
        if (df_opt != null and !any_in_df_win) {
            sess.num_tap_layers = 0;
        }

        const all_logits = try sess.prefillBatchSlots(slot_ids[0..n_pref], tok_slices[0..n_pref], comp_lg[0..n_pref]);
        sess.num_tap_layers = saved_taps;

        if (df_opt) |df| {
            if (sess.tap_hidden_buf) |*tb| {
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
            try self.completePrefillSlotWithLogits(si, row_lg, finished_out, &fin_count);
        }
        return fin_count;
    }

    /// Executes ONE Batched Continuous Speculative Verification step across all active `.decoding` slots:
    /// 1. Per-slot Tier-1 SuffixDecoding + Tier-2 fused single-CB Batched DFlash-2 (`ingestAndDraftBatchStep`)
    ///    with MoE-calibrated draft caps (`B=1: 7..15`, `B=2: 7`, `B=3..4: 5`, `B=5..8: 3`).
    /// 2. ONE 40-layer Qwen4 MoE verify pass with GPU Split-V Argmax (`greedy`), GPU Split-V Top-K (`top_k`),
    ///    GPU Split-V Top-K + `sum_exp` (`top_p`/`min_p`), or full FP32 fallback (penalties/logprobs/mask).
    /// 3. Per-slot exact greedy/lossless-stochastic verification, O(1) ping-pong `commitBatchSlotVerify`,
    ///    coalesced `emitter.pushBatch`, and deferred tap tracking for the next fused DFlash-2 step!
    pub fn stepDecode(self: *Qwen4ContinuousBatch, finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished) !usize {
        const sess = &self.engine.session;
        const vocab_size = self.engine.weights.config.vocab_size;
        const df_opt = self.activeDFlash2();

        var fin_count: usize = 0;
        var slot_ids: [MAX_BATCH_SLOTS]usize = undefined;
        var saved_pos: [MAX_BATCH_SLOTS]usize = undefined;
        var b_len: usize = 0;
        var all_fast_greedy = true;
        var all_uniform_topk = true;
        var uniform_topk_k: usize = 0;
        var all_uniform_sumexp = true;
        var uniform_temp: f32 = 0.0;

        for (0..MAX_BATCH_SLOTS) |si| {
            const sl = &self.slots[si];
            if (sl.phase != .decoding) continue;

            if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
                finished_out[fin_count] = self.finishSlot(si, .cancelled);
                fin_count += 1;
                continue;
            }
            const cur_p = sess.batchSlotPos(si);
            if (sl.emitted >= sl.req.max_new_tokens or cur_p + 1 >= sess.scfg.max_seq) {
                finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                fin_count += 1;
                continue;
            }

            // Handle opt-in think-budget force-close cleanly on this slot before packing the batch
            if (sl.req.think_budget) |tb| {
                if (sl.in_think and sl.think_tokens_emitted >= tb.max_thinking_tokens and tb.close_tokens.len > 0) {
                    sl.in_think = false;
                    sl.think_forced_close = true;
                    try self.flushPendingBatchIngest();
                    _ = try sess.prefillSlotChunk(si, &.{sl.next_tok}, false);
                    if (df_opt) |df| {
                        if (sl.has_df_state) {
                            if (sess.tap_hidden_buf) |*tb_buf| {
                                try df.ingestBatchTargetContextGpu(&.{si}, tb_buf, &.{0}, &.{1});
                            }
                        }
                    }
                    var hit_limit = false;
                    for (tb.close_tokens, 0..) |ct, ci| {
                        if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.scfg.max_seq) {
                            hit_limit = true;
                            break;
                        }
                        try self.recordEmittedToken(sl, ct, null);
                        const is_last_close = (ci + 1 == tb.close_tokens.len);
                        const lg_opt = try sess.prefillSlotChunk(si, &.{ct}, is_last_close);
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
                    if (hit_limit or sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.scfg.max_seq) {
                        finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                        fin_count += 1;
                        continue;
                    }
                    const post = try self.sampleSlotFromLogits(sl, self.engine.logits_scratch);
                    if (self.engine.isStopToken(post.tok, sl.req, sl.emitted)) {
                        finished_out[fin_count] = self.finishSlot(si, .eos);
                        fin_count += 1;
                        continue;
                    }
                    try self.recordEmittedToken(sl, post.tok, post.lp);
                    if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.scfg.max_seq) {
                        finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                        fin_count += 1;
                    }
                    continue;
                }
            }

            const s_cfg = sl.req.sampling;
            const no_extra = !s_cfg.hasPenalties() and !sl.req.return_logprobs and Qwen4ServeEngine.maskIsUnconstrained(sl.req.mask, vocab_size);
            if (!no_extra or s_cfg.mode != .greedy) {
                all_fast_greedy = false;
            }
            if (!no_extra or s_cfg.mode != .stochastic) {
                all_uniform_topk = false;
                all_uniform_sumexp = false;
            } else {
                if (s_cfg.top_k) |tk| {
                    if (tk >= 2 and tk <= qwen4.metal_kernels.TOPK_SPLITV_MAX_K) {
                        if (uniform_topk_k == 0) {
                            uniform_topk_k = tk;
                        } else if (uniform_topk_k != tk) {
                            all_uniform_topk = false;
                        }
                    } else {
                        all_uniform_topk = false;
                    }
                    all_uniform_sumexp = false;
                } else {
                    all_uniform_topk = false;
                    if (s_cfg.top_p < 1.0 or s_cfg.min_p > 0.0) {
                        if (uniform_temp == 0.0) {
                            uniform_temp = s_cfg.temperature;
                        } else if (uniform_temp != s_cfg.temperature) {
                            all_uniform_sumexp = false;
                        }
                    } else {
                        all_uniform_sumexp = false;
                    }
                }
            }

            slot_ids[b_len] = si;
            saved_pos[b_len] = cur_p;
            b_len += 1;
        }

        if (b_len == 0) {
            self.pending_ing_n = 0;
            return fin_count;
        }

        // Phase 1: Per-slot draft planning (Tier-1 Suffix + Tier-2 Batched DFlash-2) with MoE-calibrated width caps
        const moe_k_cap: usize = switch (b_len) {
            1, 2 => @min(QWEN4_MAX_VERIFY - 1, @max(@as(usize, 7), self.engine.config.draft_k)),
            3, 4 => 7,
            5, 6 => 5,
            else => 4,
        };
        const max_verify_m = @min(QWEN4_MAX_VERIFY, sess.scfg.max_verify_tokens);
        const hard_k_max = @min(moe_k_cap, max_verify_m -| 1);

        var verify_bufs: [MAX_BATCH_SLOTS][QWEN4_MAX_VERIFY]u32 = undefined;
        var slot_k: [MAX_BATCH_SLOTS]usize = @splat(0);
        var want_k: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_df_cap: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_used_suffix: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_want_df: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_used_df: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_want_mtp: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_used_mtp: [MAX_BATCH_SLOTS]bool = @splat(false);
        var slot_df_eff_dl: [MAX_BATCH_SLOTS]usize = @splat(0);
        var slot_df_res: [MAX_BATCH_SLOTS]qwen38.dflash2.DFlash2DraftResult = undefined;
        var slot_mtp_res: [MAX_BATCH_SLOTS]qwen4.Qwen4MetalSession.MtpStochasticDraftResult = undefined;
        const batch_use_mtp = self.useMtp();
        const mtp_batch_cap: usize = switch (b_len) {
            1 => @min(DFlash2VerifyKController.MTP_MAX_K, self.engine.config.draft_k),
            2 => 5,
            3, 4 => 4,
            else => 4,
        };

        for (0..b_len) |bi| {
            const si = slot_ids[bi];
            const sl = &self.slots[si];
            verify_bufs[bi][0] = sl.next_tok;

            const can_spec = (self.engine.config.draft_mode == .cascade or self.engine.config.draft_mode == .suffix or self.engine.config.draft_mode == .mtp) and
                Qwen4ServeEngine.maskIsUnconstrained(sl.req.mask, vocab_size) and (sl.req.mask == null or !sl.req.sampling.hasPenalties()) and !sl.req.return_logprobs;
            if (!can_spec or hard_k_max == 0) continue;

            const rem_gen = sl.req.max_new_tokens - sl.emitted;
            const rem_ctx = (sess.scfg.max_seq - 1) -| saved_pos[bi];
            const think_cap: usize = if (sl.req.think_budget) |tb|
                (if (sl.in_think) (tb.max_thinking_tokens -| sl.think_tokens_emitted) -| 1 else hard_k_max)
            else
                hard_k_max;
            const slot_cap = @min(@min(hard_k_max, think_cap), @min(rem_gen, rem_ctx) -| 1);
            if (slot_cap == 0) continue;

            if (sl.suffix) |*suf| {
                const max_suf = @min(max_verify_m -| 1, @min(rem_gen, rem_ctx) -| 1);
                const min_suf: usize = if ((df_opt != null and sl.has_df_state) or (batch_use_mtp and sl.has_mtp_state)) 3 else 2;
                if (max_suf >= min_suf) {
                    const prop = suf.propose(max_suf);
                    if (prop.shouldUse() and prop.len >= min_suf) {
                        @memcpy(verify_bufs[bi][1 .. 1 + prop.len], prop.slice());
                        want_k[bi] = prop.len;
                        slot_used_suffix[bi] = true;
                        continue;
                    }
                }
            }

            if (sl.has_df_state) {
                if (df_opt) |df| {
                    const df_cap = @min(@min(self.engine.config.draft_k, df.draftLen()), slot_cap);
                    slot_df_cap[bi] = df_cap;
                    if (b_len >= 2) {
                        if (df_cap > 0) {
                            want_k[bi] = df_cap;
                            slot_want_df[bi] = true;
                        }
                    } else if (df_cap > 0 and !sl.df_k_ctrl.shouldSkipDraft()) {
                        want_k[bi] = sl.df_k_ctrl.draftLimit(df_cap);
                        slot_want_df[bi] = true;
                    }
                }
            } else if (batch_use_mtp and sl.has_mtp_state) {
                const mtp_cap = @min(mtp_batch_cap, slot_cap);
                if (mtp_cap > 0) {
                    if (b_len == 1) {
                        if (!sl.df_k_ctrl.shouldSkipMtpDraft()) {
                            want_k[bi] = sl.df_k_ctrl.mtpDraftDepth(mtp_cap);
                            slot_want_mtp[bi] = true;
                        }
                    } else {
                        want_k[bi] = mtp_cap;
                        slot_want_mtp[bi] = true;
                    }
                }
            }
        }

        // Water-fill `MAX_BATCH_VERIFY_ROWS - b_len` rows fairly across all wanting slots!
        var alloc_k: [MAX_BATCH_SLOTS]usize = @splat(0);
        var rem_budget: usize = MAX_BATCH_VERIFY_ROWS -| b_len;
        while (rem_budget > 0) {
            var progressed = false;
            for (0..b_len) |bi| {
                if (alloc_k[bi] < want_k[bi] and rem_budget > 0) {
                    alloc_k[bi] += 1;
                    rem_budget -= 1;
                    progressed = true;
                }
            }
            if (!progressed) break;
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
        var mtp_req_acc: [MAX_BATCH_SLOTS][]const u32 = undefined;
        var mtp_req_anchors: [MAX_BATCH_SLOTS]u32 = undefined;
        var mtp_req_samplings: [MAX_BATCH_SLOTS]?generation.SamplingConfig = undefined;
        var mtp_req_rngs: [MAX_BATCH_SLOTS]?*generation.SplitMix64 = undefined;
        var n_mtp_req: usize = 0;
        var mtp_batch_max_k: usize = 0;
        var mtp_merged_win: ?qwen38.dflash2.DFlash2DraftVocabWindow = null;

        var mtp_ing_slots: [MAX_BATCH_SLOTS]usize = undefined;
        var mtp_ing_acc: [MAX_BATCH_SLOTS][]const u32 = undefined;
        var mtp_ing_anchors: [MAX_BATCH_SLOTS]u32 = undefined;
        var n_mtp_ing: usize = 0;

        for (0..b_len) |bi| {
            const si = slot_ids[bi];
            const sl = &self.slots[si];
            if (slot_used_suffix[bi]) {
                if (alloc_k[bi] >= 2) {
                    slot_k[bi] = alloc_k[bi];
                } else {
                    slot_used_suffix[bi] = false;
                }
                if (batch_use_mtp and sl.has_mtp_state) {
                    mtp_ing_slots[n_mtp_ing] = si;
                    mtp_ing_acc[n_mtp_ing] = sl.pending_mtp_accepted[0..sl.pending_mtp_accepted_len];
                    mtp_ing_anchors[n_mtp_ing] = sl.next_tok;
                    n_mtp_ing += 1;
                }
            } else if (slot_want_df[bi] and alloc_k[bi] > 0) {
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
            } else if (slot_want_mtp[bi] and alloc_k[bi] > 0) {
                mtp_req_slots[n_mtp_req] = si;
                mtp_req_bi[n_mtp_req] = bi;
                mtp_req_acc[n_mtp_req] = sl.pending_mtp_accepted[0..sl.pending_mtp_accepted_len];
                mtp_req_anchors[n_mtp_req] = sl.next_tok;
                const is_g = (sl.req.sampling.mode == .greedy);
                mtp_req_samplings[n_mtp_req] = if (is_g) null else sl.req.sampling;
                mtp_req_rngs[n_mtp_req] = if (is_g) null else &sl.spec_rng;
                if (alloc_k[bi] > mtp_batch_max_k) mtp_batch_max_k = alloc_k[bi];
                const w = sl.df_vocab_ctrl.currentWindow();
                mtp_merged_win = if (mtp_merged_win) |mw| mergeVocabWindow(mw, w) else w;
                n_mtp_req += 1;
            } else if (batch_use_mtp and sl.has_mtp_state) {
                mtp_ing_slots[n_mtp_ing] = si;
                mtp_ing_acc[n_mtp_ing] = sl.pending_mtp_accepted[0..sl.pending_mtp_accepted_len];
                mtp_ing_anchors[n_mtp_ing] = sl.next_tok;
                n_mtp_ing += 1;
            }
        }

        if (n_df_req > 0) {
            const df = df_opt.?;
            df.setDraftVocabWindow(merged_win orelse .full);
            defer df.setDraftVocabWindow(.full);
            var df_out: [MAX_BATCH_SLOTS]qwen38.dflash2.DFlash2DraftResult = undefined;
            var lm_head_view: qwen38.gdn_metal.MetalLinearWeight = undefined;
            const shared_ref = try sess.sharedDFlash2Ref(&lm_head_view);

            var act_ing_slots: [MAX_BATCH_SLOTS]usize = undefined;
            var act_ing_offs: [MAX_BATCH_SLOTS]usize = undefined;
            var act_ing_cnts: [MAX_BATCH_SLOTS]usize = undefined;
            var n_act_ing: usize = 0;
            const n_raw = self.pending_ing_n;
            self.pending_ing_n = 0;
            for (0..n_raw) |i| {
                const psi = self.pending_ing_slots[i];
                if (psi < MAX_BATCH_SLOTS and self.slots[psi].phase == .decoding and self.slots[psi].has_df_state) {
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

            for (0..n_df_req) |di| {
                const bi = df_req_bi[di];
                const si = slot_ids[bi];
                const sl = &self.slots[si];
                const avail = @min(df_out[di].len, alloc_k[bi]);
                if (avail > 0) {
                    const is_stoch = (sl.req.sampling.mode == .stochastic);
                    const k_take: usize = if (b_len == 1)
                        (if (is_stoch and df_out[di].top_k > 0)
                            sl.df_k_ctrl.resolveDFlash2StochasticVerifyKForContext(
                                df_out[di].slot_probs[0..avail],
                                &df_out[di].topk_probs,
                                df_out[di].top_k,
                                avail,
                                saved_pos[bi],
                            )
                        else
                            sl.df_k_ctrl.resolveVerifyKForContext(df_out[di].slot_probs[0..avail], avail, saved_pos[bi]))
                    else blk: {
                        // In B >= 2 MoE batches, trim hopeless tail drafts so novel slots don't bloat total M.
                        // In stochastic mode, use nucleus-concentration-calibrated acceptance instead of raw top-1!
                        var k_keep: usize = 0;
                        var cum_p: f32 = 1.0;
                        var chain_decay: f32 = 1.0;
                        const emp = std.math.clamp(sl.df_k_ctrl.ema_df_step_acc, 0.35, 0.94);
                        for (0..avail) |j| {
                            const raw_p = if (std.math.isFinite(df_out[di].slot_probs[j])) df_out[di].slot_probs[j] else 0.0;
                            const p: f32 = if (is_stoch and df_out[di].top_k > 0) sblk: {
                                var n_eff: usize = 0;
                                for (0..df_out[di].top_k) |tk_i| {
                                    if (df_out[di].topk_probs[j][tk_i] > 0.0) n_eff += 1;
                                }
                                const conc: f32 = DFlash2VerifyKController.stochasticNucleusConc(raw_p, n_eff);
                                const ep = std.math.clamp((0.60 * conc + 0.40 * emp) * chain_decay, 0.0, 0.98);
                                chain_decay *= if (n_eff <= 6) @as(f32, 0.95) else if (n_eff <= 16) @as(f32, 0.88) else @as(f32, 0.78);
                                break :sblk ep;
                            } else raw_p;
                            cum_p *= p;
                            if (j == 0 and p < 0.12) break;
                            if (j > 0 and cum_p < 0.08) break;
                            k_keep = j + 1;
                        }
                        break :blk k_keep;
                    };
                    if (k_take > 0) {
                        @memcpy(verify_bufs[bi][1 .. 1 + k_take], df_out[di].tokens[0..k_take]);
                        slot_k[bi] = k_take;
                        slot_used_df[bi] = true;
                        slot_df_res[bi] = df_out[di];
                    } else if (b_len == 1) {
                        sl.df_k_ctrl.recordEarlyExit(slot_df_cap[bi]);
                    }
                }
            }
        } else {
            try self.flushPendingBatchIngest();
        }

        if (n_mtp_ing > 0) {
            try sess.mtpIngestBatchSlots(mtp_ing_slots[0..n_mtp_ing], mtp_ing_acc[0..n_mtp_ing], mtp_ing_anchors[0..n_mtp_ing]);
            for (0..n_mtp_ing) |ii| {
                self.slots[mtp_ing_slots[ii]].pending_mtp_accepted_len = 0;
            }
        }

        if (n_mtp_req > 0) {
            const win: qwen38.dflash2.DFlash2DraftVocabWindow = mtp_merged_win orelse .full;
            sess.setMtpDraftVocabWindow(win);
            defer sess.setMtpDraftVocabWindow(.full);
            var mtp_out: [MAX_BATCH_SLOTS]qwen4.Qwen4MetalSession.MtpStochasticDraftResult = undefined;
            try sess.mtpDraftBatchSlotsMultiStep(
                mtp_req_slots[0..n_mtp_req],
                mtp_req_acc[0..n_mtp_req],
                mtp_req_anchors[0..n_mtp_req],
                mtp_batch_max_k,
                mtp_req_samplings[0..n_mtp_req],
                mtp_req_rngs[0..n_mtp_req],
                mtp_out[0..n_mtp_req],
            );
            const step_ms: f64 = if (win.prefix_len == 0) MTP_DRAFT_STEP_MS_FULL else MTP_DRAFT_STEP_MS_TIGHT;
            for (0..n_mtp_req) |di| {
                const bi = mtp_req_bi[di];
                const si = slot_ids[bi];
                const sl = &self.slots[si];
                sl.pending_mtp_accepted_len = 0;
                const avail = @min(mtp_out[di].len, alloc_k[bi]);
                if (avail > 0) {
                    const is_stoch = (sl.req.sampling.mode == .stochastic);
                    const k_take: usize = if (b_len == 1) blk: {
                        const draft_ms = @as(f64, @floatFromInt(avail)) * step_ms;
                        break :blk if (is_stoch)
                            sl.df_k_ctrl.resolveMtpStochasticVerifyKForContextWithDraftMs(
                                mtp_out[di].slot_probs[0..avail],
                                mtp_out[di].topk_lens[0..avail],
                                avail,
                                saved_pos[bi],
                                draft_ms,
                            )
                        else
                            sl.df_k_ctrl.resolveMtpVerifyKForContextWithDraftMs(
                                mtp_out[di].slot_probs[0..avail],
                                avail,
                                saved_pos[bi],
                                false,
                                draft_ms,
                            );
                    } else blk: {
                        var k_keep: usize = 0;
                        var cum_p: f32 = 1.0;
                        var chain_decay: f32 = 1.0;
                        const emp = std.math.clamp(sl.df_k_ctrl.ema_mtp_step_acc, 0.35, 0.94);
                        for (0..avail) |j| {
                            const raw_p = if (std.math.isFinite(mtp_out[di].slot_probs[j])) mtp_out[di].slot_probs[j] else 0.0;
                            const ep: f32 = if (is_stoch) sblk: {
                                const n_eff = mtp_out[di].topk_lens[j];
                                const conc = DFlash2VerifyKController.stochasticNucleusConc(raw_p, n_eff);
                                const v = std.math.clamp((0.60 * conc + 0.40 * emp) * chain_decay, 0.0, 0.98);
                                chain_decay *= if (n_eff <= 6) @as(f32, 0.95) else if (n_eff <= 16) @as(f32, 0.88) else @as(f32, 0.78);
                                break :sblk v;
                            } else if (raw_p >= 0.20)
                                @max(raw_p, @min(@as(f32, 0.95), @sqrt(raw_p) * (0.45 + 0.55 * emp)))
                            else
                                raw_p;
                            cum_p *= ep;
                            if (j == 0 and ep < 0.16) break;
                            if (j > 0 and cum_p < 0.12) break;
                            k_keep = j + 1;
                        }
                        break :blk k_keep;
                    };
                    if (k_take > 0) {
                        @memcpy(verify_bufs[bi][1 .. 1 + k_take], mtp_out[di].tokens[0..k_take]);
                        slot_k[bi] = k_take;
                        slot_used_mtp[bi] = true;
                        slot_mtp_res[bi] = mtp_out[di];
                    } else if (b_len == 1) {
                        sl.df_k_ctrl.recordMtpEarlyExit();
                    }
                }
            }
        }

        // Phase 2: Pack verification slices and run ONE 40-layer Qwen4 MoE verify pass!
        var tok_slices: [MAX_BATCH_SLOTS][]const u32 = undefined;
        var row_offs: [MAX_BATCH_SLOTS]usize = undefined;
        var total_m: usize = 0;
        var any_spec = false;
        for (0..b_len) |bi| {
            row_offs[bi] = total_m;
            const m_b = 1 + slot_k[bi];
            tok_slices[bi] = verify_bufs[bi][0..m_b];
            total_m += m_b;
            if (slot_k[bi] > 0) any_spec = true;
            self.engine.total_spec_proposed += slot_k[bi];
        }

        // Pure M=1 fallback path when no slot has drafts AND neither DFlash-2 nor MTP is active
        if (!any_spec and df_opt == null and !batch_use_mtp and all_fast_greedy) {
            var cur_toks: [MAX_BATCH_SLOTS]u32 = undefined;
            for (0..b_len) |bi| cur_toks[bi] = verify_bufs[bi][0];
            const argmax_toks = try sess.decodeBatchStepGreedy(slot_ids[0..b_len], cur_toks[0..b_len]);
            for (0..b_len) |bi| {
                const si = slot_ids[bi];
                const sl = &self.slots[si];
                const tok = argmax_toks[bi];
                if (self.engine.isStopToken(tok, sl.req, sl.emitted)) {
                    finished_out[fin_count] = self.finishSlot(si, .eos);
                    fin_count += 1;
                    continue;
                }
                try self.recordEmittedToken(sl, tok, null);
                if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.scfg.max_seq) {
                    finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                    fin_count += 1;
                }
            }
            return fin_count;
        }

        var argmax_all: []const u32 = &.{};
        var topk_res: ?qwen4.session.VerifyTopKResult = null;
        var sumexp_res: ?qwen4.session.VerifyTopKStatsResult = null;
        var logits_all: []const f32 = &.{};

        if (all_fast_greedy) {
            argmax_all = try sess.verifyBatchSlotsGreedy(slot_ids[0..b_len], tok_slices[0..b_len]);
        } else if (all_uniform_topk and uniform_topk_k >= 2) {
            topk_res = try sess.verifyBatchSlotsTopK(slot_ids[0..b_len], tok_slices[0..b_len], uniform_topk_k);
        } else if (all_uniform_sumexp and uniform_temp > 0.0) {
            sumexp_res = try sess.verifyBatchSlotsTopKWithSumExp(
                slot_ids[0..b_len],
                tok_slices[0..b_len],
                qwen4.metal_kernels.TOPK_SPLITV_MAX_K,
                uniform_temp,
            );
        } else {
            logits_all = try sess.verifyBatchSlots(slot_ids[0..b_len], tok_slices[0..b_len]);
        }

        // Phase 3: Per-slot verification, commitBatchSlotVerify, coalesced emission, and deferred DFlash-2 taps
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

            if (all_fast_greedy) {
                const row_am = argmax_all[ro .. ro + m_b];
                while (accepted < k_b and row_am[accepted] == verify_bufs[bi][1 + accepted]) : (accepted += 1) {}
                bonus_tok = row_am[accepted];
            } else if (topk_res) |tk| {
                const tk_k = tk.top_k;
                var sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                const sparse_opt: ?[]const speculative.SparseDraftDist = if (k_b > 0 and slot_used_df[bi] and slot_df_res[bi].top_k > 0) sblk: {
                    for (0..k_b) |j| {
                        sparse_dists[j] = .{
                            .ids = slot_df_res[bi].topk_ids[j][0..slot_df_res[bi].top_k],
                            .probs = slot_df_res[bi].topk_probs[j][0..slot_df_res[bi].top_k],
                        };
                    }
                    break :sblk sparse_dists[0..k_b];
                } else if (k_b > 0 and slot_used_mtp[bi] and slot_mtp_res[bi].len >= k_b) mblk: {
                    for (0..k_b) |j| {
                        const nk = slot_mtp_res[bi].topk_lens[j];
                        sparse_dists[j] = .{
                            .ids = slot_mtp_res[bi].topk_ids[j][0..nk],
                            .probs = slot_mtp_res[bi].topk_probs[j][0..nk],
                        };
                    }
                    break :mblk sparse_dists[0..k_b];
                } else null;
                const v_out = try speculative.verifySparseStochasticFromTopK(
                    self.engine.allocator,
                    verify_bufs[bi][1 .. 1 + k_b],
                    sparse_opt,
                    tk.ids[ro * tk_k .. (ro + m_b) * tk_k],
                    tk.vals[ro * tk_k .. (ro + m_b) * tk_k],
                    tk.flags[ro .. ro + m_b],
                    tk_k,
                    tk.logits[ro * vocab_size .. (ro + m_b) * vocab_size],
                    vocab_size,
                    sl.req.sampling,
                    &sl.spec_rng,
                );
                accepted = v_out.accepted_count;
                bonus_tok = v_out.next_token;
            } else if (sumexp_res) |sr| {
                const tk_k = sr.top_k;
                var sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                const sparse_opt: ?[]const speculative.SparseDraftDist = if (k_b > 0 and slot_used_df[bi] and slot_df_res[bi].top_k > 0) sblk: {
                    for (0..k_b) |j| {
                        sparse_dists[j] = .{
                            .ids = slot_df_res[bi].topk_ids[j][0..slot_df_res[bi].top_k],
                            .probs = slot_df_res[bi].topk_probs[j][0..slot_df_res[bi].top_k],
                        };
                    }
                    break :sblk sparse_dists[0..k_b];
                } else if (k_b > 0 and slot_used_mtp[bi] and slot_mtp_res[bi].len >= k_b) mblk: {
                    for (0..k_b) |j| {
                        const nk = slot_mtp_res[bi].topk_lens[j];
                        sparse_dists[j] = .{
                            .ids = slot_mtp_res[bi].topk_ids[j][0..nk],
                            .probs = slot_mtp_res[bi].topk_probs[j][0..nk],
                        };
                    }
                    break :mblk sparse_dists[0..k_b];
                } else null;
                const v_out = try speculative.verifySparseStochasticFromTopKWithSumExp(
                    self.engine.allocator,
                    verify_bufs[bi][1 .. 1 + k_b],
                    sparse_opt,
                    sr.ids[ro * tk_k .. (ro + m_b) * tk_k],
                    sr.vals[ro * tk_k .. (ro + m_b) * tk_k],
                    sr.flags[ro .. ro + m_b],
                    sr.sum_exp[ro .. ro + m_b],
                    tk_k,
                    sr.logits[ro * vocab_size .. (ro + m_b) * vocab_size],
                    vocab_size,
                    sl.req.sampling,
                    &sl.spec_rng,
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
                            self.engine.logits_scratch,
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
                    } else if (slot_used_mtp[bi] and slot_mtp_res[bi].len >= k_b) mblk: {
                        for (0..k_b) |j| {
                            const nk = slot_mtp_res[bi].topk_lens[j];
                            sparse_dists[j] = .{
                                .ids = slot_mtp_res[bi].topk_ids[j][0..nk],
                                .probs = slot_mtp_res[bi].topk_probs[j][0..nk],
                            };
                        }
                        break :mblk sparse_dists[0..k_b];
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
                            self.engine.logits_scratch,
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

            self.engine.total_spec_accepted += accepted;
            if (slot_used_suffix[bi]) {
                if (sl.suffix) |*suf| suf.recordOutcome(k_b, accepted);
            }
            if (slot_used_df[bi]) {
                sl.df_k_ctrl.recordVerifiedStep(slot_df_eff_dl[bi], k_b, accepted, slot_df_cap[bi]);
            }
            if (slot_used_mtp[bi]) {
                sl.df_k_ctrl.recordMtpVerifiedStep(k_b, accepted, mtp_batch_cap);
            }

            // Build coalesced emission burst (accepted drafts + bonus token, stopping cleanly on EOS / limits)
            var burst_toks: [QWEN4_MAX_VERIFY]u32 = undefined;
            var burst_lps: [QWEN4_MAX_VERIFY]generation.TokenLogprob = undefined;
            var burst_len: usize = 0;
            var emitted_drafts: usize = 0;
            var stop_idx: ?usize = null;
            var hit_think_limit = false;
            var hit_mask_constrained = false;

            for (0..accepted) |j| {
                const tok = verify_bufs[bi][1 + j];
                if (self.engine.isStopToken(tok, sl.req, sl.emitted + burst_len)) {
                    stop_idx = j;
                    break;
                }
                burst_toks[burst_len] = tok;
                burst_len += 1;
                emitted_drafts += 1;
                try self.observeEmittedToken(sl, tok, !pen_recorded_in_verify);
                if (sl.emitted + burst_len >= sl.req.max_new_tokens) break;
                if (sl.req.think_budget) |tb| {
                    if (sl.in_think and sl.think_tokens_emitted >= tb.max_thinking_tokens) {
                        hit_think_limit = true;
                        break;
                    }
                }
                if (sl.req.mask) |m| {
                    if (!m.isUnconstrained()) {
                        hit_mask_constrained = true;
                        break;
                    }
                }
            }

            const hit_early_stop = hit_think_limit or hit_mask_constrained;
            const commit_n = if (stop_idx) |stp|
                (1 + stp + 1)
            else if (hit_early_stop)
                emitted_drafts
            else
                (1 + emitted_drafts);
            try sess.commitBatchSlotVerify(si, commit_n);
            if (batch_use_mtp and sl.has_mtp_state) {
                const acc_keep = if (commit_n > 0) commit_n - 1 else 0;
                if (acc_keep > 0) {
                    @memcpy(sl.pending_mtp_accepted[0..acc_keep], verify_bufs[bi][1..commit_n]);
                }
                sl.pending_mtp_accepted_len = acc_keep;
            }

            const will_emit_bonus = (stop_idx == null) and
                !hit_early_stop and
                (sl.emitted + burst_len < sl.req.max_new_tokens) and
                !self.engine.isStopToken(bonus_tok, sl.req, sl.emitted + burst_len);
            if (will_emit_bonus) {
                burst_toks[burst_len] = bonus_tok;
                if (bonus_lp) |lp| burst_lps[burst_len] = lp;
                burst_len += 1;
                try self.observeEmittedToken(sl, bonus_tok, true);
            } else if (hit_early_stop and emitted_drafts > 0) {
                sl.next_tok = burst_toks[emitted_drafts - 1];
            }

            if (burst_len > 0) {
                try sl.req.emitter.pushBatch(
                    burst_toks[0..burst_len],
                    if (sl.req.return_logprobs and k_b == 0) burst_lps[0..burst_len] else null,
                );
                sl.emitted += burst_len;
                self.engine.total_tokens_emitted += burst_len;
            }

            if (stop_idx != null or (!will_emit_bonus and !hit_early_stop and sl.emitted < sl.req.max_new_tokens)) {
                finished_out[fin_count] = self.finishSlot(si, .eos);
                fin_count += 1;
            } else if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.scfg.max_seq) {
                finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                fin_count += 1;
            } else if (df_opt != null and sl.has_df_state) {
                self.pending_ing_slots[n_ing] = si;
                self.pending_ing_row_offs[n_ing] = ro;
                self.pending_ing_counts[n_ing] = commit_n;
                n_ing += 1;
            }
        }

        self.pending_ing_n = n_ing;
        return fin_count;
    }
};

pub fn dflash2BlockSizeOverride(cfg: qwen38.dflash2.DFlash2Config) ?usize {
    if (cfg.hidden_size >= 1024 and
        cfg.sliding_window >= qwen38.dflash2.MAX_DFLASH2_BLOCK and
        cfg.block_size < qwen38.dflash2.MAX_DFLASH2_BLOCK)
    {
        return qwen38.dflash2.MAX_DFLASH2_BLOCK;
    }
    return null;
}

pub const Qwen4ServeConfig = struct {
    max_context_tokens: usize = DEFAULT_QWEN4_MAX_CONTEXT,
    guest_max_seq: usize = q38p_backend.GUEST_SESSION_MAX_SEQ,
    prefill_chunk: usize = DEFAULT_QWEN4_PREFILL_CHUNK,
    kv_precision: KvPrecision = .i8,
    /// Optional explicit GPU memory budget for prefix-cache QSA KV snapshots (`null` auto-sizes from remaining headroom).
    max_prefix_cache_gpu_bytes: ?u64 = null,
    draft_mode: DraftMode = .cascade,
    draft_k: usize = 15,
    dflash2_dir: ?[]const u8 = null,
    use_wy64_prefill: bool = true,
    async_warmup: bool = false,
};

/// Measured Apple M5 Max pure-8-bit (`HINT8-PC` + indirect MoE / W8A8 NAX BM=16) Qwen4-35B-A3B
/// short-context verify step latencies (ms) indexed by `M - 1` (`M = 1 + k` for `k in 0..15`).
pub const VERIFY_STEP_TIME_MS = [16]f64{
    5.85,  8.05,  10.40, 12.10, 13.50, 14.80, 16.00, 17.10,
    18.15, 19.15, 20.10, 21.00, 21.85, 22.65, 23.40, 24.10,
};

/// Sunk post-Wave-3A fused DFlash-2 draft step overhead (ms) already paid before
/// `selectOptimalVerifyK` runs (`ingestAndDraft` ~2.02 ms + ~0.03 ms selector).
/// Must be included in the denominator `(1 + E[A(k)]) / (DRAFT_STEP_OVERHEAD_MS + T_verify(1 + k))`
/// so `k = 0` early-exit (`M = 1`) does not look artificially cheap and over-truncate `K*`.
pub const DRAFT_STEP_OVERHEAD_MS: f64 = 2.05;

/// Effective maximum verify batch size for Qwen4 (automatically scales 8 -> 16 once
/// `qwen4.session.MAX_VERIFY_TOKENS` is raised to 16).
pub const QWEN4_MAX_VERIFY: usize = if (@hasDecl(qwen4.session, "MAX_VERIFY_TOKENS"))
    qwen4.session.MAX_VERIFY_TOKENS
else
    8;

/// Measured Apple M5 Max Qwen4-35B-A3B verify step latencies (ms) for native MTP-N
/// (GPU PLE Engram + 40-layer MoE HINT8-PC, indexed by `M - 1` for `k in 0..8`).
pub const MTP_VERIFY_STEP_TIME_MS = [9]f64{
    8.75, 11.70, 13.62, 14.75, 15.55, 16.52, 17.78, 18.98, 20.10,
};

/// Sunk MTP draft overhead (ms) baseline retained for external reference.
pub const MTP_DRAFT_STEP_OVERHEAD_MS: f64 = 2.60;
/// Measured marginal per-step Q4-G64 MTP draft latency (ms) in `.tight`/`.compact` vs `.full` vocab windows.
pub const MTP_DRAFT_STEP_MS_TIGHT: f64 = 0.32;
pub const MTP_DRAFT_STEP_MS_FULL: f64 = 0.63;

/// Measured linear QSA KV-scan verify latency slope per 1024 context tokens on M5 Max
/// (`+0.30..0.73 ms` across `M = 1..8` from `ctx = 64` to `ctx = 16384`), capped at `+4.0 ms`.
pub const VERIFY_CTX_COST_MS_PER_1K: f64 = 0.038;

/// Ex-ante confidence- and MoE-cost-aware optimal MTP verify width `K* in 0..min(slot_probs.len, 8)`
/// adjusted for live context length `ctx_len` and actual sunk draft overhead `draft_overhead_ms`.
pub fn selectOptimalMtpVerifyKForContextWithDraftMs(
    slot_probs: []const f32,
    ctx_len: usize,
    draft_overhead_ms: f64,
) usize {
    const max_k: usize = @min(slot_probs.len, MTP_VERIFY_STEP_TIME_MS.len - 1);
    const ctx_extra_ms: f64 = @min(4.0, (@as(f64, @floatFromInt(ctx_len)) / 1024.0) * VERIFY_CTX_COST_MS_PER_1K);
    const base_overhead = @max(0.0, draft_overhead_ms) + ctx_extra_ms;
    var best_k: usize = 0;
    var best_rate: f64 = 1.0 / (base_overhead + MTP_VERIFY_STEP_TIME_MS[0]);

    var cum_accept: f64 = 0.0;
    var prefix_prob: f64 = 1.0;
    for (0..max_k) |i| {
        const raw_p = slot_probs[i];
        const p: f64 = if (std.math.isFinite(raw_p)) std.math.clamp(@as(f64, raw_p), 0.0, 1.0) else 0.0;
        prefix_prob *= p;
        cum_accept += prefix_prob;
        const k = i + 1;
        const rate = (1.0 + cum_accept) / (base_overhead + MTP_VERIFY_STEP_TIME_MS[k]);
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

/// Ex-ante confidence- and MoE-cost-aware optimal MTP verify width `K* in 0..min(slot_probs.len, 8)`
/// adjusted for live context length `ctx_len` with draft overhead scaled dynamically by executed steps.
pub fn selectOptimalMtpVerifyKForContext(slot_probs: []const f32, ctx_len: usize) usize {
    const max_k: usize = @min(slot_probs.len, MTP_VERIFY_STEP_TIME_MS.len - 1);
    const est_draft_ms: f64 = @as(f64, @floatFromInt(max_k)) * MTP_DRAFT_STEP_MS_TIGHT;
    return selectOptimalMtpVerifyKForContextWithDraftMs(slot_probs, ctx_len, est_draft_ms);
}

pub fn selectOptimalMtpVerifyK(slot_probs: []const f32) usize {
    return selectOptimalMtpVerifyKForContext(slot_probs, 0);
}

/// Ex-ante confidence- and MoE-cost-aware optimal verify width `K* in 0..min(slot_probs.len, 7)`
/// adjusted for live context length `ctx_len`.
pub fn selectOptimalVerifyKForContext(slot_probs: []const f32, ctx_len: usize) usize {
    const max_k: usize = @min(slot_probs.len, VERIFY_STEP_TIME_MS.len - 1);
    const ctx_extra_ms: f64 = @min(4.0, (@as(f64, @floatFromInt(ctx_len)) / 1024.0) * VERIFY_CTX_COST_MS_PER_1K);
    const base_overhead = DRAFT_STEP_OVERHEAD_MS + ctx_extra_ms;
    var best_k: usize = 0;
    var best_rate: f64 = 1.0 / (base_overhead + VERIFY_STEP_TIME_MS[0]);

    var cum_accept: f64 = 0.0;
    var prefix_prob: f64 = 1.0;
    for (0..max_k) |i| {
        const raw_p = slot_probs[i];
        const p: f64 = if (std.math.isFinite(raw_p)) std.math.clamp(@as(f64, raw_p), 0.0, 1.0) else 0.0;
        prefix_prob *= p;
        cum_accept += prefix_prob;
        const k = i + 1;
        const rate = (1.0 + cum_accept) / (base_overhead + VERIFY_STEP_TIME_MS[k]);
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

/// Ex-ante confidence- and MoE-cost-aware optimal verify width `K* in 0..min(slot_probs.len, 7)`.
/// Maximizes expected token throughput `(1.0 + E[A(k)]) / (DRAFT_STEP_OVERHEAD_MS + T_hat(1 + k))`
/// where `E[A(k)] = sum_{i=0..k-1} prod_{t=0..i} slot_probs[t]`, returning `0` for fast `M=1`
/// early-exit when verifying even 1 draft token has lower expected throughput than `decodeStep`.
pub fn selectOptimalVerifyK(slot_probs: []const f32) usize {
    return selectOptimalVerifyKForContext(slot_probs, 0);
}

/// Computes the next chunk size to split `remaining` tokens into `ceil(remaining / max_chunk)`
/// balanced 64-token-aligned chunks (matching WY-64 GDN, QSA-64, and NAX tile alignment),
/// avoiding tiny fragmented tail chunks that waste full MoE weight sweeps.
pub fn nextBalancedChunkLen(remaining: usize, max_chunk: usize) usize {
    if (remaining == 0) return 0;
    const cap = @max(@as(usize, 1), max_chunk);
    if (remaining <= cap) return remaining;
    const n_chunks = (remaining + cap - 1) / cap;
    const raw = (remaining + n_chunks - 1) / n_chunks;
    if (cap >= 64) {
        const aligned = std.mem.alignForward(usize, raw, 64);
        return @min(cap, @min(remaining, aligned));
    }
    return raw;
}

/// Returns true when splitting `[0..seg_len)` at `df_win_start` adds zero extra chunks
/// (`ceil(df_win_start / max_chunk) + ceil((seg_len - df_win_start) / max_chunk) == ceil(seg_len / max_chunk)`),
/// keeping all pre-window chunks 100% async (taps OFF) and confining DFlash-2 tap writes/ingest
/// to the minimal final chunk(s) with zero tiny-chunk fragmentation.
pub fn shouldSplitAtDfWindow(seg_len: usize, df_win_start: usize, max_chunk: usize) bool {
    if (df_win_start == 0 or df_win_start >= seg_len) return false;
    const cap = @max(@as(usize, 1), max_chunk);
    const n_total = (seg_len + cap - 1) / cap;
    const n_pre = (df_win_start + cap - 1) / cap;
    const n_win = ((seg_len - df_win_start) + cap - 1) / cap;
    return (n_pre + n_win) == n_total;
}

/// Chooses an optional tail prefix-cache checkpoint offset inside `uncached` (`< uncached.len`)
///
/// Priority:
/// 1. Semantic chat-turn boundary: scans backwards inside `[10..min(256, max_margin_cap)]` tokens
///    from the end for the penultimate stop/turn-end token (e.g. Qwen4 `<|im_end|>`), checkpointing
///    right after the system/document message even when the user question exceeds 64 tokens.
/// 2. Tight fallback tail margin (`40` tokens, clamped to `ring_cap / 2`), snapping down by up to
///    `24` tokens (total margin `<= 64`) when `split` barely overflows a `max_prefill_chunk` boundary.
pub fn computeTailSplitOffset(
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

/// Trap-free MoE-aware adaptive verify truncation controller for Qwen4 DFlash-2 (`K in 1..7`).
/// Controls DFlash-2's active `lm_head`/`TopK` draft limit (`eff_dl`) with a floor of `4`
/// (matching the pre-rotated HINT8 GEMV sweet spot so novel text skips padded-16 W8A8 NAX `lm_head`)
/// and fast `+3` ramping (`4 -> 7` in 1 step), paired with ex-ante confidence truncation and
/// optional MTP-N hybrid fallback on sustained novel-text streaks.
pub const DFlash2VerifyKController = struct {
    pub const EARLY_EXIT_PROBE_INTERVAL: usize = 4;
    pub const DRAFT_LIMIT_FLOOR: usize = 4;
    pub const NOVEL_SKIP_STREAK_THRESHOLD: usize = 2;
    pub const NOVEL_SKIP_STEPS: usize = 2;
    pub const SUSTAINED_NOVEL_SKIP_STEPS: usize = 4;
    pub const MTP_PROBE_INTERVAL: usize = 6;
    pub const MTP_LONG_CTX_THRESHOLD: usize = 4096;
    pub const MTP_LONG_CTX_PROBE_INTERVAL: usize = 12;

    pub const MTP_MAX_K: usize = 8;
    pub const MTP_MIN_K: usize = 2;

    cur_k: usize = 4,
    ema_df_accepted: f32 = 3.0,
    ema_df_step_acc: f32 = 0.78,
    ema_mtp_accepted: f32 = 3.2,
    ema_mtp_step_acc: f32 = 0.78,
    mtp_cur_k: usize = 5,
    mtp_early_exit_streak: usize = 0,
    consecutive_zeros: usize = 0,
    early_exit_streak: usize = 0,
    novel_miss_streak: usize = 0,
    skip_draft_remaining: usize = 0,
    mtp_active: bool = false,
    mtp_steps_since_probe: usize = 0,
    mtp_zero_streak: usize = 0,
    mtp_novel_miss_streak: usize = 0,
    mtp_skip_draft_remaining: usize = 0,
    long_ctx_df_hot: bool = false,

    /// Routes novel streaks to lightweight native Qwen4 MTP-N when available, probing DFlash-2
    /// periodically so predictable/code bursts switch back immediately.
    pub fn shouldUseMtp(self: *DFlash2VerifyKController, has_mtp: bool) bool {
        if (!has_mtp) return false;
        if (!self.mtp_active) {
            if (self.ema_df_accepted < 1.8 or self.novel_miss_streak >= NOVEL_SKIP_STREAK_THRESHOLD) {
                self.mtp_active = true;
                self.mtp_steps_since_probe = 0;
                self.mtp_zero_streak = 0;
                return true;
            }
            return false;
        }
        if (self.mtp_steps_since_probe >= MTP_PROBE_INTERVAL) {
            self.mtp_steps_since_probe = 0;
            return false;
        }
        return true;
    }

    /// Context-aware hybrid `DFlash-2 <-> 1M-Context QSA MTP-N` router:
    /// Past DFlash-2's 2048 sliding window (`ctx_len > 2048`), switches rapidly to native
    /// 1M-context QSA MTP-N whenever DFlash-2 acceptance dips (`ema_df_accepted < 2.5` or
    /// `novel_miss_streak >= 1`), probing DFlash-2 every `MTP_LONG_CTX_PROBE_INTERVAL` steps
    /// so locally predictable bursts snap back immediately.
    pub fn shouldUseMtpForContext(self: *DFlash2VerifyKController, has_mtp: bool, ctx_len: usize) bool {
        if (!has_mtp) return false;
        if (ctx_len <= 2048) return self.shouldUseMtp(has_mtp);
        if (!self.mtp_active) {
            if (self.ema_df_accepted < 2.5 or self.novel_miss_streak >= 1) {
                self.mtp_active = true;
                self.mtp_steps_since_probe = 0;
                self.mtp_zero_streak = 0;
                return true;
            }
            return false;
        }
        if (self.mtp_steps_since_probe >= MTP_LONG_CTX_PROBE_INTERVAL) {
            self.mtp_steps_since_probe = 0;
            return false;
        }
        return true;
    }

    /// Consumes one deferred `M=1` skip slot during sustained hard-novel MTP streaks so we pay only
    /// async zero-wait `mtpIngestBatch` + `M=1` instead of a full MTP draft CB + sync.
    pub fn shouldSkipMtpDraft(self: *DFlash2VerifyKController) bool {
        if (self.mtp_skip_draft_remaining > 0 and self.mtp_early_exit_streak < EARLY_EXIT_PROBE_INTERVAL) {
            self.mtp_skip_draft_remaining -= 1;
            self.mtp_early_exit_streak += 1;
            return true;
        }
        self.mtp_skip_draft_remaining = 0;
        return false;
    }

    /// Adaptive SAM-over-MTP bypass floor (`max(3, min(5, floor(ema_mtp_accepted)))`) so weak
    /// 2-token suffix matches don't hijack healthy 4-token MTP steps while still paying MTP ingest.
    pub fn adaptiveMtpMinSuffix(self: DFlash2VerifyKController, has_mtp: bool) usize {
        if (!has_mtp) return 2;
        const ema_floor: usize = if (self.ema_mtp_accepted >= 0.0) @intFromFloat(@floor(self.ema_mtp_accepted)) else 0;
        return @max(@as(usize, 3), @min(@as(usize, 5), ema_floor));
    }

    pub fn mtpDraftDepth(self: DFlash2VerifyKController, max_k: usize) usize {
        if (max_k == 0) return 0;
        const cap = @min(max_k, MTP_MAX_K);
        const floor = @min(cap, MTP_MIN_K);
        return @min(cap, @max(floor, self.mtp_cur_k));
    }

    /// Nucleus-concentration-aware stochastic MTP verify width selector with explicit draft overhead.
    pub fn resolveMtpStochasticVerifyKForContextWithDraftMs(
        self: *DFlash2VerifyKController,
        slot_probs: []const f32,
        topk_lens: []const usize,
        max_k: usize,
        ctx_len: usize,
        draft_overhead_ms: f64,
    ) usize {
        const avail = @min(@min(slot_probs.len, max_k), MTP_MAX_K);
        if (avail == 0) return 0;

        var eff_probs: [MTP_MAX_K]f32 = undefined;
        const emp = std.math.clamp(self.ema_mtp_step_acc, 0.35, 0.94);
        var chain_decay: f32 = 1.0;
        for (0..avail) |i| {
            const raw = slot_probs[i];
            const top1 = if (std.math.isFinite(raw)) std.math.clamp(raw, 0.0, 1.0) else 0.0;
            const n_eff: usize = if (i < topk_lens.len and topk_lens[i] > 0) topk_lens[i] else 8;
            const conc_acc: f32 = if (n_eff <= 2)
                @max(top1, 0.88)
            else if (n_eff <= 6)
                @max(top1, 0.80)
            else if (n_eff <= 12)
                @max(top1, 0.72)
            else if (n_eff <= 20)
                @max(top1, 0.62)
            else if (n_eff < 30)
                @max(top1, 0.50)
            else
                @max(top1, 0.40);
            eff_probs[i] = std.math.clamp((0.60 * conc_acc + 0.40 * emp) * chain_decay, 0.0, 0.98);
            chain_decay *= if (n_eff <= 6) @as(f32, 0.95) else if (n_eff <= 16) @as(f32, 0.88) else @as(f32, 0.78);
        }

        const k_star = @min(avail, selectOptimalMtpVerifyKForContextWithDraftMs(eff_probs[0..avail], ctx_len, draft_overhead_ms));
        if (k_star > 0) {
            self.mtp_early_exit_streak = 0;
            return k_star;
        }
        if (self.mtp_early_exit_streak >= EARLY_EXIT_PROBE_INTERVAL) {
            self.mtp_early_exit_streak = 0;
            return 1;
        }
        self.mtp_early_exit_streak += 1;
        return 0;
    }

    pub fn resolveMtpStochasticVerifyKForContext(
        self: *DFlash2VerifyKController,
        slot_probs: []const f32,
        topk_lens: []const usize,
        max_k: usize,
        ctx_len: usize,
    ) usize {
        const avail = @min(@min(slot_probs.len, max_k), MTP_MAX_K);
        const est_draft_ms: f64 = @as(f64, @floatFromInt(avail)) * MTP_DRAFT_STEP_MS_TIGHT;
        return self.resolveMtpStochasticVerifyKForContextWithDraftMs(slot_probs, topk_lens, max_k, ctx_len, est_draft_ms);
    }

    pub fn resolveMtpVerifyKForContextWithDraftMs(
        self: *DFlash2VerifyKController,
        slot_probs: []const f32,
        max_k: usize,
        ctx_len: usize,
        is_stochastic: bool,
        draft_overhead_ms: f64,
    ) usize {
        if (is_stochastic) {
            return self.resolveMtpStochasticVerifyKForContextWithDraftMs(slot_probs, &.{}, max_k, ctx_len, draft_overhead_ms);
        }
        const avail = @min(@min(slot_probs.len, max_k), MTP_MAX_K);
        if (avail == 0) return 0;

        // Calibrate greedy argmax agreement P(argmax_T == argmax_D) >= P_draft(top1) using live EMA
        // when top1 >= 0.20, while preserving strict early-exit on flat/uncertain (< 0.20) steps.
        var eff_probs: [MTP_MAX_K]f32 = undefined;
        const emp = std.math.clamp(self.ema_mtp_step_acc, 0.35, 0.95);
        for (0..avail) |i| {
            const raw = slot_probs[i];
            const top1 = if (std.math.isFinite(raw)) std.math.clamp(raw, 0.0, 1.0) else 0.0;
            eff_probs[i] = if (top1 >= 0.20)
                @max(top1, @min(@as(f32, 0.95), @sqrt(top1) * (0.45 + 0.55 * emp)))
            else
                top1;
        }

        const k_star = @min(avail, selectOptimalMtpVerifyKForContextWithDraftMs(eff_probs[0..avail], ctx_len, draft_overhead_ms));
        if (k_star > 0) {
            self.mtp_early_exit_streak = 0;
            return k_star;
        }
        if (self.mtp_early_exit_streak >= EARLY_EXIT_PROBE_INTERVAL) {
            self.mtp_early_exit_streak = 0;
            return 1;
        }
        self.mtp_early_exit_streak += 1;
        return 0;
    }

    pub fn resolveMtpVerifyKForContext(
        self: *DFlash2VerifyKController,
        slot_probs: []const f32,
        max_k: usize,
        ctx_len: usize,
        is_stochastic: bool,
    ) usize {
        const avail = @min(@min(slot_probs.len, max_k), MTP_MAX_K);
        const est_draft_ms: f64 = @as(f64, @floatFromInt(avail)) * MTP_DRAFT_STEP_MS_TIGHT;
        return self.resolveMtpVerifyKForContextWithDraftMs(slot_probs, max_k, ctx_len, is_stochastic, est_draft_ms);
    }

    pub fn recordMtpEarlyExit(self: *DFlash2VerifyKController) void {
        self.ema_mtp_accepted = 0.70 * self.ema_mtp_accepted;
        self.ema_mtp_step_acc = 0.70 * self.ema_mtp_step_acc + 0.30 * 0.15;
        self.mtp_cur_k = @max(MTP_MIN_K, self.mtp_cur_k -| 1);
        self.mtp_steps_since_probe += 1;
        self.mtp_novel_miss_streak += 1;
        if (self.mtp_novel_miss_streak >= NOVEL_SKIP_STREAK_THRESHOLD) {
            self.mtp_skip_draft_remaining = if (self.ema_mtp_accepted < 0.45)
                SUSTAINED_NOVEL_SKIP_STEPS
            else
                NOVEL_SKIP_STEPS;
            self.mtp_novel_miss_streak = NOVEL_SKIP_STREAK_THRESHOLD - 1;
        }
    }

    pub fn recordMtpVerifiedStep(self: *DFlash2VerifyKController, draft_len: usize, accepted: usize, max_k: usize) void {
        const cap = @min(@max(max_k, MTP_MIN_K), MTP_MAX_K);
        self.ema_mtp_accepted = 0.70 * self.ema_mtp_accepted + 0.30 * @as(f32, @floatFromInt(accepted));
        const obs_step_acc: f32 = if (draft_len > 0 and accepted >= draft_len)
            @min(@as(f32, 0.96), @as(f32, @floatFromInt(draft_len)) / (@as(f32, @floatFromInt(draft_len)) + 0.5))
        else
            @as(f32, @floatFromInt(accepted)) / @as(f32, @floatFromInt(accepted + 1));
        self.ema_mtp_step_acc = 0.70 * self.ema_mtp_step_acc + 0.30 * obs_step_acc;
        self.mtp_steps_since_probe += 1;

        if (draft_len > 0 and accepted >= draft_len) {
            self.mtp_zero_streak = 0;
            self.mtp_novel_miss_streak = 0;
            self.mtp_skip_draft_remaining = 0;
            self.mtp_cur_k = @min(cap, @max(self.mtp_cur_k, draft_len) + 2);
        } else if (accepted == 0) {
            self.mtp_zero_streak += 1;
            self.mtp_novel_miss_streak += 1;
            if (self.mtp_novel_miss_streak >= NOVEL_SKIP_STREAK_THRESHOLD) {
                self.mtp_skip_draft_remaining = if (self.mtp_zero_streak >= 3 and self.ema_mtp_accepted < 0.45)
                    SUSTAINED_NOVEL_SKIP_STEPS
                else
                    NOVEL_SKIP_STEPS;
                self.mtp_novel_miss_streak = NOVEL_SKIP_STREAK_THRESHOLD - 1;
            }
            self.mtp_cur_k = @max(MTP_MIN_K, self.mtp_cur_k -| 1);
            if (self.mtp_zero_streak >= 3) {
                self.mtp_active = false;
                self.mtp_zero_streak = 0;
            }
        } else {
            self.mtp_zero_streak = 0;
            self.mtp_novel_miss_streak = 0;
            self.mtp_skip_draft_remaining = 0;
            const desired = @max(MTP_MIN_K, @min(cap, accepted + 2));
            self.mtp_cur_k = @min(cap, (self.mtp_cur_k + desired + 1) / 2);
        }
    }

    pub fn recordMtpStep(self: *DFlash2VerifyKController, accepted: usize) void {
        self.recordMtpVerifiedStep(self.mtp_cur_k, accepted, MTP_MAX_K);
    }

    /// Consumes one deferred `M=1` skip slot during sustained hard-novel streaks so we pay only
    /// `~5.85 ms` (`171+ tok/s`) instead of `~10.1 ms` (`99 tok/s`), keeping DFlash-2 synced via async tap stash.
    /// Respects `EARLY_EXIT_PROBE_INTERVAL` so periodic `K=1` calibration probes are never starved.
    pub fn shouldSkipDraft(self: *DFlash2VerifyKController) bool {
        if (self.skip_draft_remaining > 0 and self.early_exit_streak < EARLY_EXIT_PROBE_INTERVAL) {
            self.skip_draft_remaining -= 1;
            self.early_exit_streak += 1;
            return true;
        }
        self.skip_draft_remaining = 0;
        return false;
    }

    pub fn currentK(self: DFlash2VerifyKController, max_k: usize) usize {
        if (max_k == 0) return 0;
        return @min(max_k, @max(@as(usize, 1), self.cur_k));
    }

    /// Active `lm_head` + `TopK` draft row limit (`eff_dl`) for DFlash-2, keeping a floor of
    /// `min(max_k, DRAFT_LIMIT_FLOOR)` (`4`) so novel text uses fast pre-rotated HINT8 GEMV while
    /// predictable/code bursts ramp immediately to `max_k` (`7`).
    pub fn draftLimit(self: DFlash2VerifyKController, max_k: usize) usize {
        if (max_k == 0) return 0;
        const floor: usize = @min(max_k, DRAFT_LIMIT_FLOOR);
        return @min(max_k, @max(floor, self.cur_k));
    }

    /// Combines ex-ante confidence `K* = selectOptimalVerifyKForContext(slot_probs, ctx_len)` with a
    /// bounded periodic `K = 1` (`M = 2` ping-pong) probe after `EARLY_EXIT_PROBE_INTERVAL`
    /// consecutive `K* == 0` early-exits so miscalibrated/high-temperature regimes never stall at `K = 0`.
    pub fn resolveVerifyKForContext(self: *DFlash2VerifyKController, slot_probs: []const f32, max_k: usize, ctx_len: usize) usize {
        const avail = @min(slot_probs.len, max_k);
        if (avail == 0) return 0;
        const k_star = @min(avail, selectOptimalVerifyKForContext(slot_probs[0..avail], ctx_len));
        if (k_star > 0) {
            self.early_exit_streak = 0;
            return k_star;
        }
        if (self.early_exit_streak >= EARLY_EXIT_PROBE_INTERVAL) {
            self.early_exit_streak = 0;
            return 1;
        }
        self.early_exit_streak += 1;
        return 0;
    }

    pub inline fn stochasticNucleusConc(top1: f32, n_eff: usize) f32 {
        const eff_n = if (n_eff > 0) n_eff else 8;
        return if (eff_n <= 2)
            @max(top1, 0.88)
        else if (eff_n <= 6)
            @max(top1, 0.80)
        else if (eff_n <= 12)
            @max(top1, 0.72)
        else if (eff_n <= 20)
            @max(top1, 0.62)
        else if (eff_n < 30)
            @max(top1, 0.50)
        else
            @max(top1, 0.40);
    }

    /// Nucleus-concentration-aware stochastic DFlash-2 verify width selector:
    /// In lossless stochastic rejection sampling (`min(1, p_t(x) / p_d(x))`), expected acceptance tracks
    /// `1 - TV(p_t, p_d)` rather than raw top-1 probability, preventing creative (`t=1.0, top_p=0.95`)
    /// steps from over-truncating to M=1 when drafter and target share the same nucleus support.
    pub fn resolveDFlash2StochasticVerifyKForContext(
        self: *DFlash2VerifyKController,
        slot_probs: []const f32,
        topk_probs: *const [qwen38.dflash2.MAX_DFLASH2_BLOCK][qwen38.dflash2.MAX_DFLASH2_TOP_K]f64,
        top_k: usize,
        max_k: usize,
        ctx_len: usize,
    ) usize {
        const avail = @min(@min(slot_probs.len, max_k), VERIFY_STEP_TIME_MS.len - 1);
        if (avail == 0) return 0;

        var eff_probs: [VERIFY_STEP_TIME_MS.len - 1]f32 = undefined;
        const emp = std.math.clamp(self.ema_df_step_acc, 0.35, 0.94);
        var chain_decay: f32 = 1.0;
        const lim_tk = @min(top_k, qwen38.dflash2.MAX_DFLASH2_TOP_K);
        for (0..avail) |i| {
            const raw = slot_probs[i];
            const top1 = if (std.math.isFinite(raw)) std.math.clamp(raw, 0.0, 1.0) else 0.0;
            var n_eff: usize = 0;
            for (0..lim_tk) |tk_i| {
                if (topk_probs[i][tk_i] > 0.0) n_eff += 1;
            }
            const conc_acc = stochasticNucleusConc(top1, n_eff);
            eff_probs[i] = std.math.clamp((0.60 * conc_acc + 0.40 * emp) * chain_decay, 0.0, 0.98);
            chain_decay *= if (n_eff <= 6) @as(f32, 0.95) else if (n_eff <= 16) @as(f32, 0.88) else @as(f32, 0.78);
        }

        const k_star = @min(avail, selectOptimalVerifyKForContext(eff_probs[0..avail], ctx_len));
        if (k_star > 0) {
            self.early_exit_streak = 0;
            return k_star;
        }
        if (self.early_exit_streak >= EARLY_EXIT_PROBE_INTERVAL) {
            self.early_exit_streak = 0;
            return 1;
        }
        self.early_exit_streak += 1;
        return 0;
    }

    pub fn resolveVerifyK(self: *DFlash2VerifyKController, slot_probs: []const f32, max_k: usize) usize {
        return self.resolveVerifyKForContext(slot_probs, max_k, 0);
    }

    pub fn recordEarlyExit(self: *DFlash2VerifyKController, max_k: usize) void {
        if (max_k == 0) return;
        self.ema_df_accepted = 0.70 * self.ema_df_accepted;
        self.ema_df_step_acc = 0.70 * self.ema_df_step_acc + 0.30 * 0.15;
        self.long_ctx_df_hot = false;
        self.consecutive_zeros += 1;
        self.novel_miss_streak += 1;
        if (self.novel_miss_streak >= NOVEL_SKIP_STREAK_THRESHOLD) {
            self.skip_draft_remaining = if (self.consecutive_zeros >= 4 and self.ema_df_accepted < 0.45)
                SUSTAINED_NOVEL_SKIP_STEPS
            else
                NOVEL_SKIP_STEPS;
            self.novel_miss_streak = NOVEL_SKIP_STREAK_THRESHOLD - 1;
        }
        const floor: usize = @min(max_k, DRAFT_LIMIT_FLOOR);
        const clamped_k = @min(max_k, @max(floor, self.cur_k));
        self.cur_k = @min(max_k, @max(floor, clamped_k -| 1));
    }

    pub fn recordVerifiedStep(
        self: *DFlash2VerifyKController,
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
        const obs_df_step_acc: f32 = if (draft_len > 0 and accepted >= draft_len)
            @min(@as(f32, 0.96), @as(f32, @floatFromInt(draft_len)) / (@as(f32, @floatFromInt(draft_len)) + 0.5))
        else
            @as(f32, @floatFromInt(accepted)) / @as(f32, @floatFromInt(accepted + 1));
        self.ema_df_step_acc = 0.70 * self.ema_df_step_acc + 0.30 * obs_df_step_acc;
        if (accepted >= 4) {
            self.long_ctx_df_hot = true;
            self.mtp_active = false;
            self.mtp_steps_since_probe = 0;
        } else if (accepted >= 3) {
            self.mtp_active = false;
            self.mtp_steps_since_probe = 0;
        } else if (accepted < 2 or self.ema_df_accepted < 2.2) {
            self.long_ctx_df_hot = false;
        }
        const floor: usize = @min(max_k, DRAFT_LIMIT_FLOOR);
        const clamped_k = @min(max_k, @max(floor, self.cur_k));
        // Qwen4's embedded DFlash-2 is trained at `block_size = 8` (`eff_dl <= 7`); crossing to
        // extrapolated `B = 16` (`eff_dl > 7`) doubles draft work, so only cross when a step
        // genuinely saturates `B = 8` (`accepted >= 6`), and snap back to `<= 7` when `accepted < 5`.
        const b8_cap: usize = @min(max_k, @as(usize, 7));
        if (accepted >= 6 and ((accepted >= eff_dl and eff_dl > 0) or accepted >= draft_len)) {
            self.consecutive_zeros = 0;
            self.novel_miss_streak = 0;
            self.skip_draft_remaining = 0;
            self.cur_k = @min(max_k, clamped_k + 4);
        } else if ((accepted >= eff_dl and eff_dl > 0) or (accepted >= draft_len and accepted >= 2)) {
            self.consecutive_zeros = 0;
            self.novel_miss_streak = 0;
            self.skip_draft_remaining = 0;
            self.cur_k = @min(b8_cap, clamped_k + 3);
        } else if (accepted >= draft_len) {
            self.consecutive_zeros = 0;
            self.novel_miss_streak = 0;
            self.skip_draft_remaining = 0;
            const headroom = @max(floor, accepted + 2);
            const blended = (clamped_k + accepted + 2) / 2;
            const next_k = @min(max_k, @max(headroom, blended));
            self.cur_k = if (accepted < 5) @min(b8_cap, next_k) else next_k;
        } else if (accepted == 0) {
            self.consecutive_zeros += 1;
            self.novel_miss_streak += 1;
            if (self.novel_miss_streak >= NOVEL_SKIP_STREAK_THRESHOLD) {
                self.skip_draft_remaining = if (self.consecutive_zeros >= 4 and self.ema_df_accepted < 0.45)
                    SUSTAINED_NOVEL_SKIP_STEPS
                else
                    NOVEL_SKIP_STEPS;
                self.novel_miss_streak = NOVEL_SKIP_STREAK_THRESHOLD - 1;
            }
            self.cur_k = @min(b8_cap, @max(floor, clamped_k -| 1));
        } else {
            self.consecutive_zeros = 0;
            self.novel_miss_streak = 0;
            self.skip_draft_remaining = 0;
            const headroom = @max(floor, accepted + 2);
            const blended = (clamped_k + accepted + 2) / 2;
            const next_k = @min(max_k, @max(headroom, blended));
            self.cur_k = if (accepted < 5) @min(b8_cap, next_k) else next_k;
        }
    }

    pub fn recordStep(self: *DFlash2VerifyKController, draft_len: usize, accepted: usize, max_k: usize) void {
        if (max_k == 0 or draft_len == 0) return;
        const clamped_k = @min(max_k, @max(@as(usize, 1), self.cur_k));
        if (accepted >= draft_len) {
            self.consecutive_zeros = 0;
            self.cur_k = @min(max_k, clamped_k + 2);
        } else if (accepted == 0) {
            self.consecutive_zeros += 1;
            const floor: usize = if (self.consecutive_zeros >= 2) 1 else 2;
            self.cur_k = @min(max_k, @max(floor, clamped_k -| 1));
        } else {
            self.consecutive_zeros = 0;
            const headroom = @max(@as(usize, 2), accepted + 1);
            const blended = (clamped_k + accepted + 1) / 2;
            self.cur_k = @min(max_k, @max(headroom, blended));
        }
    }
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
    last_used_seq: u64 = 0,
};

/// Single-GPU serving engine for `qwen4-moe` `.rfrt` checkpoints (Qwen4-35B-A3B).
/// Heap-allocated so session pointers into owned weights/kernels remain stable.
pub const Qwen4ServeEngine = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    config: Qwen4ServeConfig,

    qwen4_kernels: qwen4.Qwen4KernelLib,
    qwen38_kernels: qwen38.Qwen38KernelLib,
    fast_kernels: qwen38.Qwen38FastKernelLib,
    int8_kernels: metal.int8_kernels.Int8KernelLib,
    photon_kernels: ?metal.PhotonKernelLib = null,
    vision_kernels: ?qwen38.Qwen38VisionKernelLib = null,
    dflash2_kernels: ?qwen38.dflash2.DFlash2KernelLib = null,
    dflash2_weights: ?qwen38.dflash2.DFlash2MetalWeights = null,
    dflash2_session: ?qwen38.dflash2.DFlash2MetalSession = null,
    dflash2_synced: bool = false,
    weights: qwen4.Qwen4MetalWeights,
    session: qwen4.Qwen4MetalSession,
    guest_session: ?qwen4.Qwen4MetalSession = null,
    guest_dflash2_session: ?qwen38.dflash2.DFlash2MetalSession = null,
    guest_suffix_drafter: ?suffix_draft.AdaptiveSuffixDrafter = null,

    // 4-slot branch-preserving prefix cache
    prefix_slots: [MAX_PREFIX_SLOTS]PrefixSlot = @splat(.{}),
    active_slot_idx: ?usize = null,
    active_tokens: std.ArrayList(u32) = .empty,
    prefix_use_counter: u64 = 0,

    // Reusable buffers
    logits_scratch: []f32,
    suffix_drafter: suffix_draft.AdaptiveSuffixDrafter,
    spec_ctrl: AdaptiveSpecController,

    // Background post-startup warmup (parallel mmap pre-fault + Metal residency commit + MTP Q4/coarse prep)
    warmup_thread: ?std.Thread = null,
    warmup_done: std.atomic.Value(bool) = std.atomic.Value(bool).init(true),
    warmup_err: ?anyerror = null,
    initial_weights_gpu_bytes: u64 = 0,

    // Telemetry
    prefix_reuse_hits: u64 = 0,
    prefix_reuse_misses: u64 = 0,
    total_cached_prompt_tokens: u64 = 0,
    total_spec_proposed: u64 = 0,
    total_spec_accepted: u64 = 0,
    total_tokens_emitted: u64 = 0,
    guest_requests_served: u64 = 0,

    pub fn create(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        rfrt_path: []const u8,
        cfg: Qwen4ServeConfig,
    ) !*Qwen4ServeEngine {
        switch (cfg.draft_mode) {
            .none, .suffix, .dflash2, .mtp, .cascade => {},
            else => return error.InvalidConfig,
        }

        const self = try allocator.create(Qwen4ServeEngine);
        errdefer allocator.destroy(self);

        const mtp_policy: qwen4.Qwen4MetalWeights.MtpLoadPolicy = switch (cfg.draft_mode) {
            .mtp => .always,
            .cascade => if (cfg.dflash2_dir != null) .never else .only_if_no_dflash2,
            .none, .suffix, .dflash2 => .never,
            else => .never,
        };

        // Overlap Metal kernel library compilation (Q4 + Q38 + Q38Fast + Int8) with zero-copy weight loading!
        const Q38Result = @typeInfo(@TypeOf(qwen38.Qwen38KernelLib.init)).@"fn".return_type.?;
        const FastResult = @typeInfo(@TypeOf(qwen38.Qwen38FastKernelLib.init)).@"fn".return_type.?;
        const I8Result = @typeInfo(@TypeOf(metal.int8_kernels.Int8KernelLib.init)).@"fn".return_type.?;
        const WeightsResult = @typeInfo(@TypeOf(qwen4.Qwen4MetalWeights.loadFromRfrtWithOpts)).@"fn".return_type.?;
        var q38_res: ?Q38Result = null;
        var fast_res: ?FastResult = null;
        var i8_res: ?I8Result = null;
        var weights_res: ?WeightsResult = null;

        const Q38Init = struct {
            fn run(dev: *Device, out: *?Q38Result) void {
                out.* = qwen38.Qwen38KernelLib.init(dev);
            }
        };
        const FastInit = struct {
            fn run(dev: *Device, out: *?FastResult) void {
                out.* = qwen38.Qwen38FastKernelLib.init(dev);
            }
        };
        const I8Init = struct {
            fn run(dev: *Device, out: *?I8Result) void {
                out.* = metal.int8_kernels.Int8KernelLib.init(dev);
            }
        };
        const WeightsInit = struct {
            fn run(
                a: std.mem.Allocator,
                dev: *Device,
                d: Io.Dir,
                io_in: Io,
                path: []const u8,
                policy: qwen4.Qwen4MetalWeights.MtpLoadPolicy,
                out: *?WeightsResult,
            ) void {
                out.* = qwen4.Qwen4MetalWeights.loadFromRfrtWithOpts(a, dev, d, io_in, path, .{
                    .mtp_policy = policy,
                });
            }
        };

        const t_q38 = std.Thread.spawn(.{}, Q38Init.run, .{ device, &q38_res }) catch null;
        const t_fast = std.Thread.spawn(.{}, FastInit.run, .{ device, &fast_res }) catch null;
        const t_i8 = std.Thread.spawn(.{}, I8Init.run, .{ device, &i8_res }) catch null;
        const t_weights = std.Thread.spawn(.{}, WeightsInit.run, .{ allocator, device, dir, io, rfrt_path, mtp_policy, &weights_res }) catch null;

        const q4_res = qwen4.Qwen4KernelLib.init(device);
        if (t_q38) |t| t.join() else Q38Init.run(device, &q38_res);
        if (t_fast) |t| t.join() else FastInit.run(device, &fast_res);
        if (t_i8) |t| t.join() else I8Init.run(device, &i8_res);
        if (t_weights) |t| t.join() else WeightsInit.run(allocator, device, dir, io, rfrt_path, mtp_policy, &weights_res);

        // Clean up any succeeded concurrent results before returning on error.
        var q4_kernels = q4_res catch |err| {
            if (q38_res.?) |*ok| ok.deinit() else |_| {}
            if (fast_res.?) |*ok| ok.deinit() else |_| {}
            if (i8_res.?) |*ok| ok.deinit() else |_| {}
            if (weights_res.?) |*ok| ok.deinit() else |_| {}
            return err;
        };
        errdefer q4_kernels.deinit();

        var q38_kernels = q38_res.? catch |err| {
            if (fast_res.?) |*ok| ok.deinit() else |_| {}
            if (i8_res.?) |*ok| ok.deinit() else |_| {}
            if (weights_res.?) |*ok| ok.deinit() else |_| {}
            return err;
        };
        errdefer q38_kernels.deinit();

        var fast_kernels = fast_res.? catch |err| {
            if (i8_res.?) |*ok| ok.deinit() else |_| {}
            if (weights_res.?) |*ok| ok.deinit() else |_| {}
            return err;
        };
        errdefer fast_kernels.deinit();

        var int8_kernels = i8_res.? catch |err| {
            if (weights_res.?) |*ok| ok.deinit() else |_| {}
            return err;
        };
        errdefer int8_kernels.deinit();

        var weights = try weights_res.?;
        errdefer weights.deinit();

        const has_mtp_weights = weights.mtp != null;
        const want_dflash2 = (cfg.draft_mode == .cascade or cfg.draft_mode == .dflash2) and
            (cfg.dflash2_dir != null or weights.config.has_dflash2);
        if (cfg.draft_mode == .dflash2 and !want_dflash2) {
            return error.InvalidConfig;
        }
        if (cfg.draft_mode == .mtp and !has_mtp_weights) {
            return error.InvalidConfig;
        }
        if (cfg.draft_mode == .cascade and !want_dflash2 and !has_mtp_weights) {
            return error.InvalidConfig;
        }

        // Vision & Photon pipelines are compiled lazily on first multimodal request unless DFlash-2 needs Photon now.
        var photon_kernels: ?metal.PhotonKernelLib = null;
        errdefer if (photon_kernels) |*pk| pk.deinit();
        const vision_kernels: ?qwen38.Qwen38VisionKernelLib = null;
        var dflash2_kernels: ?qwen38.dflash2.DFlash2KernelLib = null;
        errdefer if (dflash2_kernels) |*dk| dk.deinit();
        var dflash2_weights: ?qwen38.dflash2.DFlash2MetalWeights = null;
        errdefer if (dflash2_weights) |*dw| dw.deinit();

        if (want_dflash2) {
            photon_kernels = try metal.PhotonKernelLib.init(device);
            dflash2_kernels = try qwen38.dflash2.DFlash2KernelLib.init(device);
            var dw = if (cfg.dflash2_dir) |df_dir|
                try qwen38.dflash2.DFlash2MetalWeights.loadFromSafetensorsDir(
                    allocator,
                    io,
                    device,
                    df_dir,
                    .i8,
                    .private,
                )
            else if (weights.engram_rfrt) |*rf|
                try qwen38.dflash2.DFlash2MetalWeights.loadFromQ4Rfrt(allocator, device, rf, .private)
            else blk: {
                var rf = try qwen4.Q4RfrtFile.open(allocator, dir, io, rfrt_path);
                defer rf.deinit();
                break :blk try qwen38.dflash2.DFlash2MetalWeights.loadFromQ4Rfrt(allocator, device, &rf, .private);
            };
            errdefer dw.deinit();
            if (dw.config.hidden_size != weights.config.hidden_size or
                dw.config.vocab_size != weights.config.vocab_size)
            {
                return error.InvalidConfig;
            }
            for (dw.config.targetLayers()) |tid| {
                if (tid >= weights.config.num_hidden_layers) return error.InvalidConfig;
            }
            dflash2_weights = dw;
        }

        const max_verify: usize = QWEN4_MAX_VERIFY;
        const vocab_size = weights.config.vocab_size;

        const logits_scratch = try allocator.alloc(f32, vocab_size);
        errdefer allocator.free(logits_scratch);

        var suffix_drafter = try suffix_draft.AdaptiveSuffixDrafter.init(allocator, .{
            .max_draft = QWEN4_MAX_VERIFY - 1,
        });
        errdefer suffix_drafter.deinit();

        var spec_ctrl = AdaptiveSpecController.init(@max(@as(usize, 1), @min(cfg.draft_k, max_verify - 1)));
        spec_ctrl.min_suffix_bypass_len = 3;

        self.* = .{
            .allocator = allocator,
            .device = device,
            .config = cfg,
            .qwen4_kernels = q4_kernels,
            .qwen38_kernels = q38_kernels,
            .fast_kernels = fast_kernels,
            .int8_kernels = int8_kernels,
            .photon_kernels = photon_kernels,
            .vision_kernels = vision_kernels,
            .dflash2_kernels = dflash2_kernels,
            .dflash2_weights = dflash2_weights,
            .dflash2_session = null,
            .dflash2_synced = false,
            .weights = weights,
            .session = undefined,
            .guest_session = null,
            .logits_scratch = logits_scratch,
            .suffix_drafter = suffix_drafter,
            .spec_ctrl = spec_ctrl,
        };

        const q4_weights_bytes: u64 = self.weights.gpuBytes() +
            (if (self.dflash2_weights) |*dw| @as(u64, @intCast(dw.gpuByteLen())) else 0);
        const prefix_kv_budget = device.computePrefixCacheBudgetBytes(
            q4_weights_bytes,
            4 * 1024 * 1024 * 1024,
            cfg.max_prefix_cache_gpu_bytes,
        );

        self.session = try qwen4.Qwen4MetalSession.init(
            allocator,
            device,
            &self.qwen4_kernels,
            &self.qwen38_kernels,
            &self.weights,
            .{
                .max_seq = cfg.max_context_tokens,
                .max_prefill_chunk = cfg.prefill_chunk,
                .max_verify_tokens = max_verify,
                .kv_precision = cfg.kv_precision,
                .use_wy64_prefill = cfg.use_wy64_prefill,
                .max_prefix_cache_gpu_bytes = prefix_kv_budget,
                .borrowed_fast_kernels = &self.fast_kernels,
                .borrowed_int8_kernels = &self.int8_kernels,
            },
        );
        errdefer self.session.deinit();

        if (want_dflash2) {
            self.dflash2_session = try qwen38.dflash2.DFlash2MetalSession.init(
                allocator,
                device,
                &self.photon_kernels.?,
                &self.qwen38_kernels,
                &self.int8_kernels,
                &self.dflash2_kernels.?,
                &self.dflash2_weights.?,
                .{
                    .max_ctx_chunk = 256,
                    .allocate_logits_buffer = true,
                    .block_size_override = dflash2BlockSizeOverride(self.dflash2_weights.?.config),
                },
            );
        }

        self.initial_weights_gpu_bytes = self.weights.gpuBytes() +
            (if (self.dflash2_weights) |*dw| dw.gpuByteLen() else 0);
        self.warmup_done.store(false, .release);
        self.weights.zone0_warm_stop.store(false, .release);
        if (cfg.async_warmup) {
            self.warmup_thread = std.Thread.spawn(.{}, warmupWorker, .{self}) catch null;
        }
        if (self.warmup_thread == null) {
            warmupWorker(self);
            if (self.warmup_err) |e| return e;
        }

        return self;
    }

    inline fn maskIsUnconstrained(mask: anytype, model_vocab: usize) bool {
        const m = mask orelse return true;
        return m.isUnconstrained() and m.vocab.vocab_size >= model_vocab;
    }

    fn warmupWorker(self: *Qwen4ServeEngine) void {
        defer self.warmup_done.store(true, .release);
        if (self.weights.zone0_warm_stop.load(.acquire)) return;

        if (self.dflash2_session) |*df| {
            df.prewarmQ4() catch {};
            if (self.weights.zone0_warm_stop.load(.acquire)) return;
            var lm_head_view: qwen38.gdn_metal.MetalLinearWeight = undefined;
            if (self.session.sharedDFlash2Ref(&lm_head_view)) |shared_ref| {
                df.prewarmFastLmHead(shared_ref) catch {};
            } else |_| {}
            if (self.weights.zone0_warm_stop.load(.acquire)) return;
        }

        if (self.weights.mtp != null) {
            self.weights.ensureMtpCoarseLmHead(self.device, &self.qwen4_kernels) catch |err| {
                self.warmup_err = err;
                return;
            };
            if (self.weights.zone0_warm_stop.load(.acquire)) return;
            self.weights.compressMtpToQ4(self.device, &self.qwen4_kernels) catch |err| {
                self.warmup_err = err;
                return;
            };
        } else {
            // Flush Metal 4 residency set in background so the first request hits warm GPU page tables.
            if (self.device.beginCommandBuffer()) |cb_val| {
                var cb = cb_val;
                defer cb.deinit();
                _ = cb.commitAndWait(null, "qwen4_residency_warmup") catch {};
            } else |_| {}
        }
    }

    pub fn ensureWarmupReady(self: *Qwen4ServeEngine) !void {
        if (!self.warmup_done.load(.acquire) or self.warmup_thread != null) {
            if (self.warmup_thread) |t| {
                t.join();
                self.warmup_thread = null;
            }
        }
        if (self.warmup_err) |e| return e;
    }

    /// Attaches pre-loaded/synthetic DFlash-2 Metal weights to an initialized engine (transfers ownership of `dw`).
    pub fn attachDFlash2Weights(
        self: *Qwen4ServeEngine,
        dw: qwen38.dflash2.DFlash2MetalWeights,
        draft_mode: DraftMode,
    ) !void {
        try self.ensureWarmupReady();
        if (draft_mode != .cascade and draft_mode != .dflash2) return error.InvalidConfig;
        if (dw.config.hidden_size != self.weights.config.hidden_size or
            dw.config.vocab_size != self.weights.config.vocab_size)
        {
            return error.InvalidConfig;
        }
        if (self.photon_kernels == null) {
            self.photon_kernels = try metal.PhotonKernelLib.init(self.device);
        }
        if (self.dflash2_kernels == null) {
            self.dflash2_kernels = try qwen38.dflash2.DFlash2KernelLib.init(self.device);
        }
        if (self.guest_dflash2_session) |*gds| {
            gds.deinit();
            self.guest_dflash2_session = null;
        }
        if (self.dflash2_session) |*ds| {
            ds.deinit();
            self.dflash2_session = null;
        }
        if (self.dflash2_weights) |*old_w| {
            old_w.deinit();
            self.dflash2_weights = null;
        }
        self.dflash2_weights = dw;
        self.dflash2_session = try qwen38.dflash2.DFlash2MetalSession.init(
            self.allocator,
            self.device,
            &self.photon_kernels.?,
            &self.qwen38_kernels,
            &self.int8_kernels,
            &self.dflash2_kernels.?,
            &self.dflash2_weights.?,
            .{
                .max_ctx_chunk = 256,
                .allocate_logits_buffer = true,
                .block_size_override = dflash2BlockSizeOverride(self.dflash2_weights.?.config),
            },
        );
        self.config.draft_mode = draft_mode;
        self.dflash2_synced = (self.session.pos == 0);
    }

    pub fn destroy(self: *Qwen4ServeEngine) void {
        self.weights.zone0_warm_stop.store(true, .release);
        if (self.warmup_thread) |t| {
            t.join();
            self.warmup_thread = null;
        }
        if (self.guest_dflash2_session) |*gds| gds.deinit();
        if (self.guest_suffix_drafter) |*gsd| gsd.deinit();
        if (self.dflash2_session) |*ds| ds.deinit();
        if (self.guest_session) |*gs| gs.deinit();
        self.session.deinit();
        for (&self.prefix_slots) |*sl| {
            sl.tokens.deinit(self.allocator);
            if (sl.prefill_logits.len > 0) self.allocator.free(sl.prefill_logits);
        }
        self.active_tokens.deinit(self.allocator);
        self.suffix_drafter.deinit();
        self.allocator.free(self.logits_scratch);
        if (self.dflash2_weights) |*dw| dw.deinit();
        if (self.dflash2_kernels) |*dk| dk.deinit();
        self.weights.deinit();
        if (self.vision_kernels) |*vk| vk.deinit();
        if (self.photon_kernels) |*pk| pk.deinit();
        self.int8_kernels.deinit();
        self.fast_kernels.deinit();
        self.qwen38_kernels.deinit();
        self.qwen4_kernels.deinit();
        self.allocator.destroy(self);
    }

    pub fn quantName(self: *const Qwen4ServeEngine) []const u8 {
        _ = self;
        return "hint8";
    }

    pub fn kvQuantName(self: *const Qwen4ServeEngine) []const u8 {
        return self.config.kv_precision.name();
    }

    pub fn maxContextTokens(self: *const Qwen4ServeEngine) usize {
        return self.config.max_context_tokens;
    }

    pub fn vocabSize(self: *const Qwen4ServeEngine) usize {
        return self.weights.config.vocab_size;
    }

    pub fn weightsGpuBytes(self: *const Qwen4ServeEngine) u64 {
        if (!self.warmup_done.load(.acquire)) return self.initial_weights_gpu_bytes;
        var total = self.weights.gpuBytes();
        if (self.dflash2_weights) |*dw| total += dw.gpuByteLen();
        return total;
    }

    pub fn hasDFlash2(self: *const Qwen4ServeEngine) bool {
        return self.dflash2_session != null;
    }

    pub fn hasMtp(self: *const Qwen4ServeEngine) bool {
        return self.weights.mtp != null;
    }

    pub fn hasGpuEngram(self: *const Qwen4ServeEngine) bool {
        return self.weights.hasGpuEngram();
    }

    pub fn hasPle(self: *const Qwen4ServeEngine) bool {
        return self.weights.ple != null;
    }

    pub fn hasVision(self: *const Qwen4ServeEngine) bool {
        return self.weights.vision != null;
    }

    fn ensureVisionKernels(self: *Qwen4ServeEngine) !void {
        if (self.photon_kernels == null) {
            self.photon_kernels = try metal.PhotonKernelLib.init(self.device);
        }
        if (self.vision_kernels == null) {
            self.vision_kernels = try qwen38.Qwen38VisionKernelLib.init(self.device);
        }
    }

    pub fn visionConfig(self: *const Qwen4ServeEngine) ?qwen38.VisionMetadata {
        if (self.weights.vision) |*vw| return vw.config;
        return null;
    }

    pub fn modelConfig(self: *const Qwen4ServeEngine) *const qwen4.Qwen4Config {
        return &self.weights.config;
    }

    pub fn smartResizeOptions(self: *const Qwen4ServeEngine) qwen38.SmartResizeOptions {
        if (self.weights.vision) |*vw| {
            const vm = vw.config;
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

    pub fn statsSnapshot(self: *const Qwen4ServeEngine) Q38pStatsSnapshot {
        var valid_slots: usize = 0;
        var max_toks: usize = self.active_tokens.items.len;
        for (self.prefix_slots) |sl| {
            if (sl.valid) {
                valid_slots += 1;
                if (sl.tokens.items.len > max_toks) max_toks = sl.tokens.items.len;
            }
        }
        return .{
            .has_cached_prefix = valid_slots > 0 or self.active_tokens.items.len > 0,
            .cached_prefix_tokens = max_toks,
            .cached_prefix_slots = valid_slots,
            .prefix_reuse_hits = self.prefix_reuse_hits,
            .prefix_reuse_misses = self.prefix_reuse_misses,
            .total_cached_prompt_tokens = self.total_cached_prompt_tokens,
            .total_spec_proposed = self.total_spec_proposed,
            .total_spec_accepted = self.total_spec_accepted,
            .total_tokens_emitted = self.total_tokens_emitted,
            .guest_requests_served = self.guest_requests_served,
        };
    }

    fn longestCommonPrefix(a: []const u32, b: []const u32) usize {
        const lim = @min(a.len, b.len);
        var i: usize = 0;
        while (i < lim and a[i] == b[i]) : (i += 1) {}
        return i;
    }

    fn selectSlotForSave(self: *const Qwen4ServeEngine, protected_a: ?usize, protected_b: ?usize) usize {
        for (self.prefix_slots, 0..) |sl, i| {
            if (!sl.valid) return i;
        }
        var oldest_idx: usize = 0;
        var oldest_seq: u64 = std.math.maxInt(u64);
        var found_non_protected = false;
        for (self.prefix_slots, 0..) |sl, i| {
            if ((protected_a != null and i == protected_a.?) or (protected_b != null and i == protected_b.?)) continue;
            if (!found_non_protected or sl.last_used_seq < oldest_seq) {
                oldest_seq = sl.last_used_seq;
                oldest_idx = i;
                found_non_protected = true;
            }
        }
        if (found_non_protected) return oldest_idx;
        return 0;
    }

    /// Invalidates ONLY prefix slots that lack a self-contained QSA KV snapshot (`!has_qsa_kv`).
    /// Self-contained slots survive disjoint requests (e.g. `title-generator` or branch switches)
    /// completely intact so multi-turn `omp` sessions never lose their warm 12K+ prefix cache!
    fn invalidateNonSelfContainedPrefixSlots(self: *Qwen4ServeEngine) void {
        for (&self.prefix_slots, 0..) |*sl, si| {
            if (!sl.valid) continue;
            if (self.session.prefixCheckpointHasQsaKv(si)) continue;
            sl.tokens.clearRetainingCapacity();
            sl.has_prefill_logits = false;
            sl.has_first_argmax = false;
            sl.header_len = 0;
            sl.valid = false;
            sl.last_used_seq = 0;
            self.session.invalidatePrefixCheckpoint(si);
            if (self.dflash2_session) |*df| df.freePrefixCheckpointAt(si);
        }
        self.active_slot_idx = null;
    }

    fn invalidateDeeperPrefixSlots(self: *Qwen4ServeEngine, max_keep_pos: usize) void {
        for (&self.prefix_slots, 0..) |*sl, si| {
            if (sl.valid and sl.tokens.items.len > max_keep_pos and !self.session.prefixCheckpointHasQsaKv(si)) {
                sl.tokens.clearRetainingCapacity();
                sl.has_prefill_logits = false;
                sl.has_first_argmax = false;
                sl.header_len = 0;
                sl.valid = false;
                sl.last_used_seq = 0;
                self.session.invalidatePrefixCheckpoint(si);
                if (self.dflash2_session) |*df| df.freePrefixCheckpointAt(si);
            }
        }
    }

    pub fn hasExactPrefixCacheHit(self: *const Qwen4ServeEngine, prompt: []const u32) bool {
        if (prompt.len == 0) return false;
        for (&self.prefix_slots) |*sl| {
            if (sl.valid and (sl.has_prefill_logits or sl.has_first_argmax) and sl.tokens.items.len == prompt.len and std.mem.eql(u32, sl.tokens.items, prompt)) {
                return true;
            }
        }
        return false;
    }

    fn findExactPrefixSlot(self: *const Qwen4ServeEngine, tokens: []const u32) ?usize {
        for (&self.prefix_slots, 0..) |*sl, idx| {
            if (sl.valid and sl.tokens.items.len == tokens.len and std.mem.eql(u32, sl.tokens.items, tokens)) {
                return idx;
            }
        }
        return null;
    }

    fn longestValidMainPrefixLen(self: *const Qwen4ServeEngine) usize {
        var best: usize = self.active_tokens.items.len;
        for (&self.prefix_slots) |*sl| {
            if (sl.valid and sl.tokens.items.len > best) {
                best = sl.tokens.items.len;
            }
        }
        return best;
    }

    fn bestMainPrefixMatchLen(self: *const Qwen4ServeEngine, prompt: []const u32) usize {
        var best: usize = if (self.active_tokens.items.len > 0)
            longestCommonPrefix(self.active_tokens.items, prompt)
        else
            0;
        for (&self.prefix_slots) |*sl| {
            if (sl.valid and sl.tokens.items.len > 0) {
                const m = longestCommonPrefix(sl.tokens.items, prompt);
                if (m > best) best = m;
            }
        }
        return best;
    }

    fn findDeepestStrictAncestorSlot(self: *const Qwen4ServeEngine, max_len: usize) ?usize {
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (self.prefix_slots, 0..) |sl, i| {
            if (sl.valid and sl.tokens.items.len < max_len and sl.tokens.items.len > best_len) {
                best_len = sl.tokens.items.len;
                best_idx = i;
            }
        }
        return best_idx;
    }

    fn saveActiveCheckpoint(
        self: *Qwen4ServeEngine,
        protected_a: ?usize,
        protected_b: ?usize,
        logits_opt: ?[]const f32,
        first_argmax_opt: ?u32,
    ) !?usize {
        if (self.active_tokens.items.len == 0) return null;
        std.debug.assert(self.session.pos == self.active_tokens.items.len);
        if (self.findExactPrefixSlot(self.active_tokens.items)) |existing_idx| {
            const sl = &self.prefix_slots[existing_idx];
            if (logits_opt) |lg| {
                if (sl.prefill_logits.len != lg.len) {
                    if (sl.prefill_logits.len > 0) self.allocator.free(sl.prefill_logits);
                    sl.prefill_logits = try self.allocator.alloc(f32, lg.len);
                }
                @memcpy(sl.prefill_logits, lg);
                sl.has_prefill_logits = true;
            }
            if (first_argmax_opt) |fa| {
                sl.first_argmax = fa;
                sl.has_first_argmax = true;
            } else if (!sl.has_first_argmax) {
                if (logits_opt) |lg| {
                    sl.first_argmax = argmaxSliceF32(lg);
                    sl.has_first_argmax = true;
                }
            }
            self.prefix_use_counter += 1;
            sl.last_used_seq = self.prefix_use_counter;
            self.active_slot_idx = existing_idx;
            return existing_idx;
        }
        const slot_idx = self.selectSlotForSave(protected_a, protected_b);
        try self.session.prepareSavePrefixCheckpoint(slot_idx);
        const want_df_save = if (self.dflash2_session) |*df|
            (self.dflash2_synced and df.ctx_len == self.active_tokens.items.len)
        else
            false;
        var df_saved = false;
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            try self.session.encodeSavePrefixCheckpoint(slot_idx, &blit);
            if (want_df_save) {
                df_saved = try self.dflash2_session.?.encodeSavePrefixCheckpointAt(slot_idx, &blit);
            }
            blit.end();
            _ = try cmd.commitAndWait(null, "q4_save_prefix_ckpt");
        }
        self.session.finishSavePrefixCheckpoint(slot_idx);
        if (df_saved) {
            self.dflash2_session.?.finishSavePrefixCheckpointAt(slot_idx);
        }

        const sl = &self.prefix_slots[slot_idx];
        sl.tokens.clearRetainingCapacity();
        try sl.tokens.appendSlice(self.allocator, self.active_tokens.items);
        if (logits_opt) |lg| {
            if (sl.prefill_logits.len != lg.len) {
                if (sl.prefill_logits.len > 0) self.allocator.free(sl.prefill_logits);
                sl.prefill_logits = try self.allocator.alloc(f32, lg.len);
            }
            @memcpy(sl.prefill_logits, lg);
            sl.has_prefill_logits = true;
        } else {
            sl.has_prefill_logits = false;
        }
        if (first_argmax_opt) |fa| {
            sl.first_argmax = fa;
            sl.has_first_argmax = true;
        } else if (logits_opt) |lg| {
            sl.first_argmax = argmaxSliceF32(lg);
            sl.has_first_argmax = true;
        } else {
            sl.has_first_argmax = false;
        }
        sl.header_len = 0;
        sl.valid = true;
        self.prefix_use_counter += 1;
        sl.last_used_seq = self.prefix_use_counter;
        self.active_slot_idx = slot_idx;
        return slot_idx;
    }

    fn restorePrefixSlotFused(self: *Qwen4ServeEngine, si: usize, expected_len: usize) !void {
        try self.session.prepareRestorePrefixCheckpoint(si);
        const restore_df = if (self.dflash2_session) |*df|
            (df.prefixCheckpointPosAt(si) == expected_len)
        else
            false;
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            try self.session.encodeRestorePrefixCheckpoint(si, &blit);
            if (restore_df) {
                try self.dflash2_session.?.encodeRestorePrefixCheckpointAt(si, &blit);
            }
            blit.end();
            _ = try cmd.commitAndWait(null, "q4_restore_prefix_ckpt");
        }
        self.session.finishRestorePrefixCheckpoint(si);
        if (self.dflash2_session) |*df| {
            if (restore_df) {
                df.finishRestorePrefixCheckpointAt(si);
                self.dflash2_synced = true;
            } else {
                df.reset();
                self.dflash2_synced = false;
            }
        }
    }

    fn shouldUseGuestScope(self: *const Qwen4ServeEngine, req: Q38pRunRequest) bool {
        if (req.preprocessed_images.len > 0) return false;
        const main_len = self.longestValidMainPrefixLen();
        if (main_len < q38p_backend.GUEST_MIN_MAIN_PREFIX) return false;
        const guest_cap: usize = @min(self.config.guest_max_seq, self.config.max_context_tokens);
        if (req.prompt.len >= guest_cap) return false;
        if (req.prompt.len > q38p_backend.GUEST_MAX_PROMPT_TOKENS) return false;
        if (req.prompt.len * 2 > main_len) return false;
        const match_len = self.bestMainPrefixMatchLen(req.prompt);
        return match_len < q38p_backend.GUEST_MAX_SHARED_PREFIX and match_len * 4 < main_len;
    }

    fn ensureGuestSession(self: *Qwen4ServeEngine) !*qwen4.Qwen4MetalSession {
        if (self.guest_session == null) {
            const guest_max_seq: usize = @max(
                @as(usize, 32),
                @min(self.config.guest_max_seq, self.config.max_context_tokens),
            );
            self.guest_session = try qwen4.Qwen4MetalSession.init(
                self.allocator,
                self.device,
                &self.qwen4_kernels,
                &self.qwen38_kernels,
                &self.weights,
                .{
                    .max_seq = guest_max_seq,
                    .max_prefill_chunk = @min(self.config.prefill_chunk, @as(usize, 1024)),
                    .max_verify_tokens = QWEN4_MAX_VERIFY,
                    .kv_precision = self.config.kv_precision,
                    .use_wy64_prefill = self.config.use_wy64_prefill,
                    .borrowed_fast_kernels = &self.fast_kernels,
                    .borrowed_int8_kernels = &self.int8_kernels,
                },
            );
        }
        const guest_use_dflash2 = (self.config.draft_mode == .cascade or self.config.draft_mode == .dflash2);
        const guest_use_suffix = (self.config.draft_mode == .cascade or self.config.draft_mode == .suffix);
        if (guest_use_dflash2 and self.dflash2_weights != null) {
            if (self.guest_dflash2_session == null) {
                self.guest_dflash2_session = try qwen38.dflash2.DFlash2MetalSession.init(
                    self.allocator,
                    self.device,
                    &self.photon_kernels.?,
                    &self.qwen38_kernels,
                    &self.int8_kernels,
                    &self.dflash2_kernels.?,
                    &self.dflash2_weights.?,
                    .{
                        .max_ctx_chunk = 256,
                        .allocate_logits_buffer = true,
                        .block_size_override = dflash2BlockSizeOverride(self.dflash2_weights.?.config),
                    },
                );
            }
        }
        if (guest_use_suffix and self.guest_suffix_drafter == null) {
            self.guest_suffix_drafter = try suffix_draft.AdaptiveSuffixDrafter.init(self.allocator, .{
                .max_draft = QWEN4_MAX_VERIFY - 1,
                .enable_cross_turn = false,
            });
        }
        return &self.guest_session.?;
    }

    fn isStopToken(self: *const Qwen4ServeEngine, tok: u32, req: Q38pRunRequest, emitted_before_this: usize) bool {
        if (emitted_before_this < req.min_tokens) return false;
        if (req.isStopTokenId(tok, emitted_before_this)) return true;
        if (req.ignore_eos) return false;
        const cfg = &self.weights.config;
        for (cfg.stop_token_ids[0..cfg.stop_token_count]) |st| {
            if (tok == st) return true;
        }
        return false;
    }

    pub fn runRequest(self: *Qwen4ServeEngine, req: Q38pRunRequest) !Q38pRunOutcome {
        return self.runRequestWithShadow(req, null, "");
    }

    pub fn runRequestWithShadow(
        self: *Qwen4ServeEngine,
        req: Q38pRunRequest,
        shadow_tok: ?*const model.Tokenizer,
        shadow_text: []const u8,
    ) !Q38pRunOutcome {
        return switch (try self.runRequestWithPeerWatch(req, shadow_tok, shadow_text, null)) {
            .completed => |o| o,
            .handed_over => unreachable,
        };
    }

    /// Runs a single-stream request on our full-speed `SAM + DFlash-2-Agent` + prefix cache +
    /// `GuestScope` path. When `waiting_peers` becomes `> 0` mid-decode, cleanly hands the live
    /// stream off into Batch Slot 0 (leaving main prefix cache & DFlash-2 intact) so newly
    /// arrived concurrent requests immediately enter true continuous batching (`B = 2..8`)!
    pub fn runRequestWithPeerWatch(
        self: *Qwen4ServeEngine,
        req: Q38pRunRequest,
        shadow_tok: ?*const model.Tokenizer,
        shadow_text: []const u8,
        waiting_peers: ?*const std.atomic.Value(usize),
    ) !RunOrHandover {
        try self.ensureWarmupReady();
        if (req.prompt.len == 0) return error.EmptyPrompt;
        const vocab_size = self.weights.config.vocab_size;
        for (req.prompt) |tok| {
            if (tok >= vocab_size) return error.InvalidTokenId;
        }
        const has_images = req.preprocessed_images.len > 0;
        if (!has_images and req.prompt.len >= self.config.max_context_tokens) return error.ContextLengthExceeded;

        // 1. Check GuestScope for disjoint short background requests (e.g. title/summary/smol calls)
        if (self.shouldUseGuestScope(req)) {
            const gs = try self.ensureGuestSession();
            try gs.reset();
            if (self.guest_dflash2_session) |*gdf| gdf.reset();
            if (self.guest_suffix_drafter) |*gsd| gsd.resetAll();
            self.guest_requests_served += 1;
            var handover: BatchHandoverState = undefined;
            var did_handover = false;
            const out = try self.runGenerationOnSession(gs, req, 0, true, null, null, "", waiting_peers, &handover, &did_handover);
            if (did_handover) return .{ .handed_over = handover };
            return .{ .completed = out };
        }

        // 2. Find best matching prefix across active session and saved checkpoints (text-only requests)
        const can_fast_greedy = (req.sampling.mode == .greedy and !req.sampling.hasPenalties() and !req.return_logprobs and maskIsUnconstrained(req.mask, self.weights.config.vocab_size));
        const live_valid = !has_images and
            self.active_tokens.items.len > 0 and
            self.session.pos == self.active_tokens.items.len;
        const live_lcp = if (live_valid) longestCommonPrefix(self.active_tokens.items, req.prompt) else 0;
        var best_len: usize = if (live_valid and live_lcp == self.active_tokens.items.len and live_lcp < req.prompt.len) live_lcp else 0;
        var best_slot: ?usize = null; // null = live active session if best_len > 0

        if (!has_images) {
            for (self.prefix_slots, 0..) |sl, si| {
                if (!sl.valid or sl.tokens.items.len == 0) continue;
                const lcp = longestCommonPrefix(sl.tokens.items, req.prompt);
                const strict_prefix = (lcp == sl.tokens.items.len and lcp < req.prompt.len);
                const exact_repeat = (lcp == sl.tokens.items.len and lcp == req.prompt.len and (sl.has_prefill_logits or (can_fast_greedy and sl.has_first_argmax)));
                if ((strict_prefix or exact_repeat) and lcp > best_len) {
                    best_len = lcp;
                    best_slot = si;
                }
            }
        }

        // 3. Prepare main session (prefix cache hit or fresh reset).
        // On exact repeats, defer the fused 1-CB GPU restore until AFTER Token 0 is pushed (<1 ms TTFT!).
        var cached_tokens: usize = 0;
        var deferred_exact_slot: ?usize = null;
        if (best_len > 0) {
            if (best_slot) |si| {
                if (best_len == req.prompt.len) {
                    deferred_exact_slot = si;
                    self.prefix_use_counter += 1;
                    self.prefix_slots[si].last_used_seq = self.prefix_use_counter;
                    if (self.dflash2_session) |*df| {
                        self.dflash2_synced = (df.prefixCheckpointPosAt(si) == self.prefix_slots[si].tokens.items.len);
                    }
                } else {
                    try self.restorePrefixSlotFused(si, best_len);
                    self.invalidateDeeperPrefixSlots(best_len);
                    self.active_tokens.clearRetainingCapacity();
                    try self.active_tokens.appendSlice(self.allocator, self.prefix_slots[si].tokens.items);
                    self.prefix_use_counter += 1;
                    self.prefix_slots[si].last_used_seq = self.prefix_use_counter;
                    self.active_slot_idx = si;
                }
            } else {
                if (self.dflash2_session) |*df| {
                    if (!self.dflash2_synced or df.ctx_len != self.active_tokens.items.len) {
                        df.reset();
                        self.dflash2_synced = false;
                    }
                }
            }
            cached_tokens = best_len;
            self.prefix_reuse_hits += 1;
            self.total_cached_prompt_tokens += cached_tokens;
        } else {
            try self.session.reset();
            self.active_tokens.clearRetainingCapacity();
            self.invalidateNonSelfContainedPrefixSlots();
            self.suffix_drafter.resetAll();
            if (self.dflash2_session) |*df| df.reset();
            self.dflash2_synced = (!has_images and self.dflash2_session != null);
            self.prefix_reuse_misses += 1;
        }

        var handover: BatchHandoverState = undefined;
        var did_handover = false;
        const out = try self.runGenerationOnSession(&self.session, req, cached_tokens, false, deferred_exact_slot, shadow_tok, shadow_text, waiting_peers, &handover, &did_handover);
        if (did_handover) return .{ .handed_over = handover };
        return .{ .completed = out };
    }

    fn runGenerationOnSession(
        self: *Qwen4ServeEngine,
        sess_in: *qwen4.Qwen4MetalSession,
        req: Q38pRunRequest,
        cached_tokens: usize,
        is_guest_in: bool,
        deferred_exact_restore_slot_in: ?usize,
        shadow_tok: ?*const model.Tokenizer,
        shadow_text: []const u8,
        waiting_peers: ?*const std.atomic.Value(usize),
        handover_out: ?*BatchHandoverState,
        did_handover: *bool,
    ) !Q38pRunOutcome {
        var sess = sess_in;
        var is_guest = is_guest_in;
        var deferred_exact_restore_slot = deferred_exact_restore_slot_in;
        const vocab_size = self.weights.config.vocab_size;
        const uncached = req.prompt[cached_tokens..];

        var guest_spec_ctrl = AdaptiveSpecController.init(@max(@as(usize, 1), @min(self.config.draft_k, sess.scfg.max_verify_tokens - 1)));
        guest_spec_ctrl.min_suffix_bypass_len = 3;
        const spec_ctrl: *AdaptiveSpecController = if (is_guest) &guest_spec_ctrl else blk: {
            self.spec_ctrl.reset();
            break :blk &self.spec_ctrl;
        };

        const has_penalties = req.sampling.hasPenalties();
        const has_images = req.preprocessed_images.len > 0;
        const allow_dflash2 = (self.config.draft_mode == .cascade or self.config.draft_mode == .dflash2);
        const allow_suffix = (self.config.draft_mode == .cascade or self.config.draft_mode == .suffix);
        var df_opt: ?*qwen38.dflash2.DFlash2MetalSession = if (is_guest)
            (if (allow_dflash2 and self.guest_dflash2_session != null) &self.guest_dflash2_session.? else null)
        else
            (if (allow_dflash2 and self.dflash2_session != null) &self.dflash2_session.? else null);
        const suf_drafter_opt: ?*suffix_draft.AdaptiveSuffixDrafter = if (!allow_suffix)
            null
        else if (is_guest)
            (if (self.guest_suffix_drafter != null) &self.guest_suffix_drafter.? else null)
        else
            &self.suffix_drafter;
        if (has_images) {
            if (df_opt) |df| {
                df.reset();
                if (!is_guest) self.dflash2_synced = true;
            }
        }
        var keep_dflash2_synced = df_opt != null and (is_guest or self.dflash2_synced);
        const allow_mtp = (self.config.draft_mode == .mtp) or (self.config.draft_mode == .cascade);
        const has_mtp_decl = comptime @hasDecl(qwen4.Qwen4MetalSession, "hasMtp");
        const has_mtp = if (has_mtp_decl) (allow_mtp and sess.hasMtp()) else false;
        if (has_mtp_decl and has_mtp) {
            sess.setMtpEnabled(true);
        }
        defer if (has_mtp_decl and has_mtp) {
            sess.setMtpEnabled(false);
        };

        const can_fast_greedy = (req.sampling.mode == .greedy and !has_penalties and !req.return_logprobs and maskIsUnconstrained(req.mask, vocab_size));
        const use_spec = (keep_dflash2_synced or has_mtp or suf_drafter_opt != null) and
            (req.mask == null or !has_penalties) and
            !req.return_logprobs;
        var can_use_dflash2 = use_spec and keep_dflash2_synced;
        const can_use_suffix = use_spec and suf_drafter_opt != null;

        var tap_u16: [qwen4.session.MAX_TAP_LAYERS]u16 = undefined;
        var tap_count: usize = 0;
        var taps_enabled = false;
        if (keep_dflash2_synced) {
            const df = df_opt.?;
            const tids = df.weights.config.targetLayers();
            if (tids.len == 0 or tids.len > qwen4.session.MAX_TAP_LAYERS) {
                return error.InvalidConfig;
            }
            tap_count = tids.len;
            for (tids, 0..) |tid, ti| tap_u16[ti] = @intCast(tid);
        }
        defer if (keep_dflash2_synced) {
            sess.setHiddenTapLayers(&.{}) catch {};
        };

        var encoded_imgs: std.ArrayList(qwen38.EncodedImageResult) = .empty;
        defer {
            for (encoded_imgs.items) |*ei| ei.deinit();
            encoded_imgs.deinit(self.allocator);
        }
        var img_spans: std.ArrayList(qwen38.gdn_cpu.MultimodalImageSpan) = .empty;
        defer img_spans.deinit(self.allocator);

        if (has_images) {
            if (!self.hasVision()) return error.InvalidConfig;
            try self.ensureVisionKernels();
            try encoded_imgs.ensureTotalCapacity(self.allocator, req.preprocessed_images.len);
            try img_spans.ensureTotalCapacity(self.allocator, req.preprocessed_images.len);
            for (req.preprocessed_images, 0..) |*pre, img_i| {
                if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                    return .{
                        .stop_reason = .cancelled,
                        .cached_prompt_tokens = 0,
                        .tokens_emitted = 0,
                        .used_guest_scope = is_guest,
                    };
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
                    &self.photon_kernels.?,
                    &self.vision_kernels.?,
                    &self.weights.vision.?,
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
        }

        // For long uncached prompts, save a semantic chat-boundary or tight tail checkpoint
        // so follow-up questions against the same document reuse ~99.6% of KV/GDN state.
        const stop_slice = self.weights.config.stop_token_ids[0..self.weights.config.stop_token_count];
        const tail_split_opt: ?usize = if (!is_guest and !has_images)
            computeTailSplitOffset(
                uncached,
                stop_slice,
                if (keep_dflash2_synced) df_opt.?.ring_cap else null,
                sess.scfg.max_prefill_chunk,
            )
        else
            null;
        var tail_slot_idx: ?usize = if (!is_guest and !has_images) self.findDeepestStrictAncestorSlot(cached_tokens) else null;
        var appended_uncached_off: usize = 0;
        var exact_header_tokens: [MAX_PREFIX_HEADER_STEPS]u32 = @splat(0);
        var exact_header_len: usize = 0;
        if (deferred_exact_restore_slot) |si| {
            if (can_fast_greedy and self.prefix_slots[si].header_len > 0) {
                exact_header_len = @min(self.prefix_slots[si].header_len, MAX_PREFIX_HEADER_STEPS);
                @memcpy(exact_header_tokens[0..exact_header_len], self.prefix_slots[si].header_tokens[0..exact_header_len]);
            }
        }
        var deferred_prefill_df_n: usize = 0;
        var deferred_prefill_df_tail: bool = false;
        var have_greedy_prefill_tok: bool = false;
        var greedy_prefill_tok: u32 = 0;
        var pending_copy_prefill_logits: bool = false;
        var prefill_logits_view: []const f32 = self.logits_scratch;

        // Prefill uncached prompt suffix (or multimodal prompt with 3D M-RoPE + ViT embeddings).
        // Exact repeat hits (`uncached.len == 0`) defer GPU restore until after Token 0 and skip prefill completely.
        if (has_images) {
            if (keep_dflash2_synced and !taps_enabled) {
                try sess.setHiddenTapLayers(tap_u16[0..tap_count]);
                taps_enabled = true;
            }
            const prefill_logits = try sess.prefillMultimodalWithDFlash2(
                req.prompt,
                img_spans.items,
                if (keep_dflash2_synced) df_opt else null,
            );
            @memcpy(self.logits_scratch, prefill_logits);
            prefill_logits_view = self.logits_scratch;
        } else if (uncached.len == 0) {
            if (deferred_exact_restore_slot) |si| {
                if (self.prefix_slots[si].has_prefill_logits) {
                    prefill_logits_view = self.prefix_slots[si].prefill_logits;
                }
            }
        } else {
            try sess.ensureQsaCapacity(sess.pos + uncached.len);
            errdefer sess.waitInFlightPrefill() catch {};
            const df_win_start: usize = if (keep_dflash2_synced) blk: {
                const df = df_opt.?;
                const win_anchor = tail_split_opt orelse uncached.len;
                break :blk if (win_anchor > df.ring_cap) win_anchor - df.ring_cap else 0;
            } else uncached.len;
            const win_anchor = tail_split_opt orelse uncached.len;
            const split_at_df_win = keep_dflash2_synced and shouldSplitAtDfWindow(
                win_anchor,
                df_win_start,
                sess.scfg.max_prefill_chunk,
            );
            var off: usize = 0;
            var ple_preloaded = false;
            // Split each segment into balanced chunks (`ceil(len / max_prefill_chunk)`) to eliminate
            // tiny fragmented pre-window chunks. When splitting at `df_win_start` adds zero extra
            // chunks, keep pre-window chunks strictly before `df_win_start` (100% async, taps OFF);
            // otherwise balance across the full segment and ingest only the in-window tail.
            while (off < uncached.len) {
                var seg_limit = if (tail_split_opt) |ts|
                    (if (off < ts) ts else uncached.len)
                else
                    uncached.len;
                if (split_at_df_win and off < df_win_start and df_win_start < seg_limit) {
                    seg_limit = df_win_start;
                }
                const take = nextBalancedChunkLen(seg_limit - off, sess.scfg.max_prefill_chunk);
                const next_off = off + take;
                const is_last = (next_off == uncached.len);
                const is_tail_split = (tail_split_opt != null and next_off == tail_split_opt.?);
                const overlaps_window = keep_dflash2_synced and (next_off > df_win_start);
                if (keep_dflash2_synced) {
                    if (!overlaps_window and taps_enabled) {
                        try sess.setHiddenTapLayers(&.{});
                        taps_enabled = false;
                    } else if (overlaps_window and !taps_enabled) {
                        try sess.setHiddenTapLayers(tap_u16[0..tap_count]);
                        taps_enabled = true;
                    }
                }
                const next_tokens: ?[]const u32 = if (!is_last and !is_tail_split) blk: {
                    var next_lim = if (tail_split_opt) |ts|
                        (if (next_off < ts) ts else uncached.len)
                    else
                        uncached.len;
                    if (split_at_df_win and next_off < df_win_start and df_win_start < next_lim) {
                        next_lim = df_win_start;
                    }
                    const next_take = nextBalancedChunkLen(next_lim - next_off, sess.scfg.max_prefill_chunk);
                    break :blk uncached[next_off .. next_off + next_take];
                } else null;

                if (!overlaps_window and !is_last and !is_tail_split) {
                    try sess.prefillChunkAsync(
                        uncached[off..next_off],
                        ple_preloaded,
                        next_tokens,
                    );
                    ple_preloaded = (next_tokens != null);
                    if (keep_dflash2_synced) df_opt.?.advanceContextLen(take);
                } else {
                    var lg_opt: ?[]const f32 = null;
                    if (is_last and can_fast_greedy) {
                        greedy_prefill_tok = try sess.prefillChunkOverlappedGreedy(
                            uncached[off..next_off],
                            ple_preloaded,
                            next_tokens,
                        );
                        have_greedy_prefill_tok = true;
                        pending_copy_prefill_logits = true;
                    } else {
                        lg_opt = try sess.prefillChunkOverlapped(
                            uncached[off..next_off],
                            is_last,
                            ple_preloaded,
                            next_tokens,
                        );
                        if (is_last) {
                            prefill_logits_view = lg_opt.?;
                            pending_copy_prefill_logits = true;
                        }
                    }
                    ple_preloaded = (next_tokens != null);

                    if (keep_dflash2_synced) {
                        const df = df_opt.?;
                        if (overlaps_window) {
                            if (is_last) {
                                // Defer final prefill chunk DFlash-2 ingest past Token 0 (-4 to -8 ms cold TTFT!).
                                if (off < df_win_start) {
                                    df.advanceContextLen(df_win_start - off);
                                    deferred_prefill_df_n = next_off - df_win_start;
                                    deferred_prefill_df_tail = true;
                                } else {
                                    deferred_prefill_df_n = take;
                                    deferred_prefill_df_tail = false;
                                }
                            } else if (off < df_win_start) {
                                const skip_n = df_win_start - off;
                                const ingest_n = next_off - df_win_start;
                                df.advanceContextLen(skip_n);
                                const tap_range = sess.tappedHiddenTailRange(ingest_n) orelse return error.InvalidConfig;
                                try df.ingestTargetContextGpu(tap_range, ingest_n, false);
                            } else {
                                const tap_range = sess.tappedHiddenRange(take) orelse return error.InvalidConfig;
                                try df.ingestTargetContextGpu(tap_range, take, false);
                            }
                        } else {
                            df.advanceContextLen(take);
                        }
                    }
                    if (is_tail_split) {
                        try self.active_tokens.appendSlice(self.allocator, uncached[appended_uncached_off..next_off]);
                        appended_uncached_off = next_off;
                        std.debug.assert(sess.pos == self.active_tokens.items.len);
                        tail_slot_idx = try self.saveActiveCheckpoint(self.active_slot_idx, null, null, null);
                    }
                }
                off = next_off;
            }
        }
        var prefill_slot_idx: ?usize = null;
        if (!is_guest and !has_images and deferred_exact_restore_slot == null) {
            if (appended_uncached_off < uncached.len) {
                try self.active_tokens.appendSlice(self.allocator, uncached[appended_uncached_off..]);
            }
            std.debug.assert(sess.pos == self.active_tokens.items.len);
        }

        var sampler = try generation.Sampler.init(req.sampling);
        var penalty_state = generation.TokenPenaltyState{};
        defer penalty_state.deinit(self.allocator);
        if (has_penalties) {
            try penalty_state.recordPromptTokens(self.allocator, req.prompt);
        }
        var pen_cache = if (use_spec and has_penalties)
            try IncrementalVerifyPenaltyCache.init(self.allocator, &penalty_state, req.sampling)
        else
            IncrementalVerifyPenaltyCache{};
        defer pen_cache.deinit(self.allocator);
        const proc_opt: ?generation.LogitProcessor = if (req.mask) |m| m.logitProcessor() else null;
        var generated: std.ArrayList(u32) = .empty;
        defer generated.deinit(self.allocator);

        var emitted: usize = 0;
        var stop_reason: generation.StopReason = .max_tokens;
        var think_forced_close = false;
        var in_think = if (req.think_budget) |tb| tb.prompt_opened_think else false;
        var think_tokens_emitted: usize = 0;

        const SampleOut = struct { tok: u32, lp: ?generation.TokenLogprob };
        // Helper to apply mask + penalties + sample from `logits_buf`
        const sampleFrom = struct {
            fn call(
                allocator: std.mem.Allocator,
                samp: *generation.Sampler,
                logits: []const f32,
                pen: *const generation.TokenPenaltyState,
                proc: ?generation.LogitProcessor,
                ret_lp: bool,
                top_lp: u8,
            ) !SampleOut {
                const tok = try samp.sampleFull(allocator, logits, pen, proc);
                const lp: ?generation.TokenLogprob = if (ret_lp)
                    try generation.computeTokenLogprobs(logits, tok, top_lp)
                else
                    null;
                return .{ .tok = tok, .lp = lp };
            }
        }.call;

        var next_tok: u32 = 0;
        var have_next = false;

        // Emit token 0 immediately BEFORE exact-hit GPU blit restore, final DFlash-2 tap ingest,
        // logits memcpy, prefill-end checkpoint blit, and SAM prompt indexing!
        var first_tok_was_stop = false;
        if (req.max_new_tokens > 0) {
            if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                return .{
                    .stop_reason = .cancelled,
                    .cached_prompt_tokens = cached_tokens,
                    .tokens_emitted = 0,
                    .used_guest_scope = is_guest,
                };
            }
            const first: SampleOut = if (deferred_exact_restore_slot != null and can_fast_greedy and self.prefix_slots[deferred_exact_restore_slot.?].has_first_argmax)
                .{ .tok = self.prefix_slots[deferred_exact_restore_slot.?].first_argmax, .lp = null }
            else if (have_greedy_prefill_tok)
                .{ .tok = greedy_prefill_tok, .lp = null }
            else
                try sampleFrom(self.allocator, &sampler, prefill_logits_view, &penalty_state, proc_opt, req.return_logprobs, req.top_logprobs);

            if (self.isStopToken(first.tok, req, emitted)) {
                first_tok_was_stop = true;
            } else {
                try req.emitter.push(first.tok, first.lp);
                try generated.append(self.allocator, first.tok);
                if (has_penalties) {
                    try penalty_state.recordGeneratedToken(self.allocator, first.tok);
                    if (use_spec) try pen_cache.recordGenerated(self.allocator, first.tok);
                }
                if (req.mask) |m| m.advanceToken(first.tok);
                emitted += 1;
                self.total_tokens_emitted += 1;
                next_tok = first.tok;
                have_next = true;

                if (req.think_budget) |tb| {
                    if (tb.think_open_token_id) |oid| {
                        if (first.tok == oid) in_think = true;
                    }
                    if (tb.think_close_token_id) |cid| {
                        if (first.tok == cid) in_think = false;
                    }
                    if (in_think) think_tokens_emitted += 1;
                }
            }
        }

        // Complete deferred exact-hit fused 1-CB GPU restore AFTER Token 0 is already streamed!
        if (deferred_exact_restore_slot) |si| {
            try self.restorePrefixSlotFused(si, req.prompt.len);
            self.invalidateDeeperPrefixSlots(req.prompt.len);
            self.active_tokens.clearRetainingCapacity();
            try self.active_tokens.appendSlice(self.allocator, self.prefix_slots[si].tokens.items);
            self.active_slot_idx = si;
            prefill_slot_idx = si;
            keep_dflash2_synced = df_opt != null and (is_guest or self.dflash2_synced);
            can_use_dflash2 = use_spec and keep_dflash2_synced;
            if (keep_dflash2_synced and !taps_enabled) {
                try sess.setHiddenTapLayers(tap_u16[0..tap_count]);
                taps_enabled = true;
            }
            deferred_exact_restore_slot = null;
        }

        // Flush deferred final prefill chunk DFlash-2 tap ingest AFTER Token 0 (keeps `df.ctx_len == active_tokens.len`!).
        if (deferred_prefill_df_n > 0) {
            if (keep_dflash2_synced) {
                const df = df_opt.?;
                const tap_range = if (deferred_prefill_df_tail)
                    (sess.tappedHiddenTailRange(deferred_prefill_df_n) orelse return error.InvalidConfig)
                else
                    (sess.tappedHiddenRange(deferred_prefill_df_n) orelse return error.InvalidConfig);
                try df.ingestTargetContextGpu(tap_range, deferred_prefill_df_n, false);
            }
            deferred_prefill_df_n = 0;
        }

        if (pending_copy_prefill_logits) {
            const last_lg = try sess.lastLogitsSlice();
            @memcpy(self.logits_scratch, last_lg);
            pending_copy_prefill_logits = false;
        }

        // Save prefill boundary checkpoint + logits + cached `first_argmax` AFTER emitting Token 0
        // so cold TTFT never waits on the checkpoint blit (GPU state is still at exact prefill boundary).
        if (!is_guest and !has_images and prefill_slot_idx == null) {
            const fa_opt: ?u32 = if (have_greedy_prefill_tok) greedy_prefill_tok else null;
            prefill_slot_idx = try self.saveActiveCheckpoint(tail_slot_idx, self.active_slot_idx, self.logits_scratch, fa_opt);
        }

        if (first_tok_was_stop) {
            return .{
                .stop_reason = .eos,
                .cached_prompt_tokens = cached_tokens,
                .tokens_emitted = 0,
                .used_guest_scope = is_guest,
            };
        }

        // Maintain cross-turn suffix history & optional diff/JSON shadow views AFTER emitting token 0.
        if (can_use_suffix and have_next and emitted < req.max_new_tokens) {
            const sd = suf_drafter_opt.?;
            try sd.startNewTurn();
            if (shadow_tok) |tok| {
                if (shadow_text.len > 0) {
                    try sd.indexShadowDiffLines(tok, shadow_text);
                    try sd.indexShadowJsonEscaped(tok, shadow_text);
                }
            }
            try sd.appendTokens(req.prompt);
            try sd.appendToken(next_tok);
        }

        const pen_row: []f32 = if (use_spec and has_penalties)
            try self.allocator.alloc(f32, vocab_size)
        else
            &.{};
        defer if (pen_row.len > 0) self.allocator.free(pen_row);

        var lm_head_view: qwen38.gdn_metal.MetalLinearWeight = undefined;
        var target_shared: ?qwen38.dflash2.TargetSharedRef = if (can_use_dflash2)
            try sess.sharedDFlash2Ref(&lm_head_view)
        else
            null;
        var df_k_ctrl = DFlash2VerifyKController{};
        var df_vocab_specials: [7]u32 = undefined;
        var df_vocab_special_n: usize = 0;
        {
            const cfg_v = self.weights.config;
            df_vocab_specials[df_vocab_special_n] = cfg_v.eos_token_id;
            df_vocab_special_n += 1;
            for (cfg_v.stop_token_ids[0..cfg_v.stop_token_count]) |st| {
                if (df_vocab_special_n < df_vocab_specials.len) {
                    df_vocab_specials[df_vocab_special_n] = st;
                    df_vocab_special_n += 1;
                }
            }
            if (req.eos_token_id) |eos| {
                if (df_vocab_special_n < df_vocab_specials.len) {
                    df_vocab_specials[df_vocab_special_n] = eos;
                    df_vocab_special_n += 1;
                }
            }
            if (df_opt) |df| {
                if (df_vocab_special_n < df_vocab_specials.len) {
                    df_vocab_specials[df_vocab_special_n] = df.weights.config.mask_token_id;
                    df_vocab_special_n += 1;
                }
            }
        }
        var df_vocab_ctrl = qwen38.dflash2.AdaptiveDraftVocabController.init(vocab_size, df_vocab_specials[0..df_vocab_special_n]);
        df_vocab_ctrl.observePromptTail(req.prompt);
        if (have_next) df_vocab_ctrl.observeToken(next_tok);
        defer if (df_opt) |df| df.setDraftVocabWindow(.full);
        defer sess.setMtpDraftVocabWindow(.full);
        var pending_df_ingest_n: usize = 0;
        var pending_mtp_accepted: [16]u32 = undefined;
        var pending_mtp_accepted_len: usize = 0;
        var mtp_synced: bool = if (has_mtp_decl and has_mtp and !has_images)
            (sess.pos > 0 and sess.mtp_pos + 1 == sess.pos)
        else
            false;
        var m1_sparse_scratch: std.ArrayList(speculative.SparseProb) = .empty;
        defer m1_sparse_scratch.deinit(self.allocator);
        // Declared after `defer sess.setHiddenTapLayers(&.{})` so LIFO flushes pending/stashed taps
        // into DFlash-2 before disabling taps — keeping `df.ctx_len == active_tokens.items.len`!
        defer if (keep_dflash2_synced) {
            if (df_opt) |df| {
                if (df.stashed_tap_count > 0) {
                    df.flushStashedTargetContextGpu() catch {
                        if (!is_guest) self.dflash2_synced = false;
                    };
                }
                if (pending_df_ingest_n > 0) {
                    if (sess.tappedHiddenRange(pending_df_ingest_n)) |tap_range| {
                        df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false) catch {
                            if (!is_guest) self.dflash2_synced = false;
                        };
                    } else {
                        if (!is_guest) self.dflash2_synced = false;
                    }
                }
            }
            pending_df_ingest_n = 0;
        };

        var decode_step_idx: usize = 0;
        while (have_next and emitted < req.max_new_tokens) {
            defer decode_step_idx += 1;
            if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                stop_reason = .cancelled;
                break;
            }
            if (sess.pos + 1 >= sess.scfg.max_seq) {
                if (is_guest and sess.scfg.max_seq < self.config.max_context_tokens) {
                    // Seamless spillover: replay `prompt ++ generated[0..len-1]` onto main session
                    // so generation continues past `GUEST_SESSION_MAX_SEQ` without truncation.
                    if (keep_dflash2_synced) {
                        sess.setHiddenTapLayers(&.{}) catch {};
                        taps_enabled = false;
                    }
                    if (has_mtp_decl and has_mtp) {
                        sess.setMtpEnabled(false);
                    }
                    try self.session.reset();
                    if (self.dflash2_session) |*df| df.reset();
                    self.dflash2_synced = false;
                    self.active_tokens.clearRetainingCapacity();
                    self.invalidateNonSelfContainedPrefixSlots();

                    sess = &self.session;
                    is_guest = false;
                    df_opt = null;
                    keep_dflash2_synced = false;
                    can_use_dflash2 = false;
                    pending_df_ingest_n = 0;
                    target_shared = null;
                    mtp_synced = false;
                    pending_mtp_accepted_len = 0;

                    const hist_gen_len = generated.items.len -| 1;
                    const spill_len = req.prompt.len + hist_gen_len;
                    const spill_buf = try self.allocator.alloc(u32, spill_len);
                    defer self.allocator.free(spill_buf);
                    @memcpy(spill_buf[0..req.prompt.len], req.prompt);
                    if (hist_gen_len > 0) {
                        @memcpy(spill_buf[req.prompt.len..], generated.items[0..hist_gen_len]);
                    }
                    try sess.ensureQsaCapacity(@min(self.config.max_context_tokens, spill_len + 1));
                    var sp_off: usize = 0;
                    while (sp_off < spill_len) {
                        const take = @min(self.config.prefill_chunk, spill_len - sp_off);
                        _ = try sess.prefillChunk(spill_buf[sp_off .. sp_off + take], false);
                        sp_off += take;
                    }
                    try self.active_tokens.appendSlice(self.allocator, spill_buf);
                    std.debug.assert(sess.pos == self.active_tokens.items.len);
                } else {
                    stop_reason = .max_tokens;
                    break;
                }
            }

            // Seamless Mid-Flight Handover: if a 2nd concurrent request just arrived in the server
            // queue, flush DFlash-2 taps + copy live state into Batch Slot 0 (~0.1 ms GPU blit) so
            // both streams immediately run together in true continuous batching (`B = 2..8`)!
            if (!has_images) {
                if (waiting_peers) |wp| {
                    if (wp.load(.acquire) > 0) {
                        if (handover_out) |ho| {
                            var handover_df = false;
                            if (keep_dflash2_synced) {
                                if (df_opt.?.stashed_tap_count > 0) {
                                    try df_opt.?.flushStashedTargetContextGpu();
                                }
                                if (pending_df_ingest_n > 0) {
                                    const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                                    try df_opt.?.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                                    pending_df_ingest_n = 0;
                                }
                                if (!is_guest) {
                                    if (df_opt.?.handoverMainToBatchSlot(0)) {
                                        handover_df = true;
                                    } else |_| {
                                        handover_df = false;
                                    }
                                }
                            }
                            var handover_mtp = false;
                            if (has_mtp_decl) {
                                if (has_mtp and mtp_synced) {
                                    if (pending_mtp_accepted_len > 0) {
                                        try sess.mtpIngestBatch(0, pending_mtp_accepted[0..pending_mtp_accepted_len], false);
                                        pending_mtp_accepted_len = 0;
                                    }
                                    handover_mtp = true;
                                }
                            }
                            try self.session.copyFromSessionToBatchSlot(0, sess);
                            ho.* = .{
                                .slot_idx = 0,
                                .req = req,
                                .sampler = sampler,
                                .spec_rng = sampler.rng,
                                .penalty_state = penalty_state,
                                .df_vocab_ctrl = df_vocab_ctrl,
                                .df_k_ctrl = df_k_ctrl,
                                .has_df_state = handover_df,
                                .has_mtp_state = handover_mtp,
                                .cached_tokens = cached_tokens,
                                .emitted = emitted,
                                .next_tok = next_tok,
                                .think_forced_close = think_forced_close,
                                .in_think = in_think,
                                .think_tokens_emitted = think_tokens_emitted,
                                .used_guest_scope = is_guest,
                            };
                            penalty_state = .{};
                            did_handover.* = true;
                            return .{
                                .stop_reason = .max_tokens,
                                .cached_prompt_tokens = cached_tokens,
                                .tokens_emitted = emitted,
                                .used_guest_scope = is_guest,
                                .think_budget_forced_close = think_forced_close,
                            };
                        }
                    }
                }
            }

            // Think budget close injection
            if (req.think_budget) |tb| {
                if (in_think and think_tokens_emitted >= tb.max_thinking_tokens and tb.close_tokens.len > 0) {
                    in_think = false;
                    think_forced_close = true;
                    mtp_synced = false;
                    pending_mtp_accepted_len = 0;
                    if (keep_dflash2_synced) {
                        if (df_opt.?.stashed_tap_count > 0) try df_opt.?.flushStashedTargetContextGpu();
                        if (pending_df_ingest_n > 0) {
                            const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                            try df_opt.?.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                            pending_df_ingest_n = 0;
                        }
                    }
                    _ = try sess.decodeStep(next_tok);
                    if (keep_dflash2_synced) {
                        const tap_range = sess.tappedHiddenRange(1) orelse return error.InvalidConfig;
                        try df_opt.?.ingestTargetContextGpu(tap_range, 1, false);
                    }
                    if (!is_guest and !has_images) {
                        try self.active_tokens.append(self.allocator, next_tok);
                        std.debug.assert(sess.pos == self.active_tokens.items.len);
                    }
                    for (tb.close_tokens) |ct| {
                        if (emitted >= req.max_new_tokens or sess.pos + 1 >= sess.scfg.max_seq) break;
                        try req.emitter.push(ct, null);
                        try generated.append(self.allocator, ct);
                        df_vocab_ctrl.observeToken(ct);
                        emitted += 1;
                        self.total_tokens_emitted += 1;
                        next_tok = ct;
                        const lg = try sess.decodeStep(ct);
                        if (keep_dflash2_synced) {
                            const tap_range = sess.tappedHiddenRange(1) orelse return error.InvalidConfig;
                            try df_opt.?.ingestTargetContextGpu(tap_range, 1, false);
                        }
                        if (!is_guest and !has_images) {
                            try self.active_tokens.append(self.allocator, ct);
                            std.debug.assert(sess.pos == self.active_tokens.items.len);
                        }
                        @memcpy(self.logits_scratch, lg);
                    }
                    const post = try sampleFrom(self.allocator, &sampler, self.logits_scratch, &penalty_state, proc_opt, req.return_logprobs, req.top_logprobs);
                    if (self.isStopToken(post.tok, req, emitted)) {
                        stop_reason = .eos;
                        break;
                    }
                    try req.emitter.push(post.tok, post.lp);
                    try generated.append(self.allocator, post.tok);
                    df_vocab_ctrl.observeToken(post.tok);
                    if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, post.tok);
                    emitted += 1;
                    self.total_tokens_emitted += 1;
                    next_tok = post.tok;
                    continue;
                }
            }

            // Speculative decoding path: Tier-0 Header -> SAM (up to K=15) -> optional MTP-N -> DFlash-2-Agent cascade
            const avail_ctx = sess.scfg.max_seq - sess.pos - 1;
            const avail_out = req.max_new_tokens - emitted;
            const raw_max_k = @min(@min(avail_ctx, avail_out), sess.scfg.max_verify_tokens - 1);
            const think_cap: usize = if (req.think_budget) |tb|
                (if (in_think) (tb.max_thinking_tokens -| think_tokens_emitted) -| 1 else raw_max_k)
            else
                raw_max_k;
            const max_k = @min(raw_max_k, think_cap);

            const step_mask_unconstrained = maskIsUnconstrained(req.mask, vocab_size);
            var mtp_step_ingested = false;
            if (use_spec and step_mask_unconstrained and max_k >= 1) {
                var draft_buf: [16]u32 = undefined;
                var df_sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                var step_df_res: qwen38.dflash2.DFlash2DraftResult = .{};
                var step_mtp_stoch: qwen4.Qwen4MetalSession.MtpStochasticDraftResult = .{};
                var draft_len: usize = 0;
                var df_eff_dl: usize = 0;
                var used_suffix = false;
                var used_dflash2 = false;
                var used_mtp = false;

                // 0. Tier-0 Cached `<think>\n` Header Replay on exact greedy repeats (0.00 ms GPU draft!).
                if (decode_step_idx == 0 and can_fast_greedy and exact_header_len > 0) {
                    const h_k = @min(exact_header_len, max_k);
                    @memcpy(draft_buf[0..h_k], exact_header_tokens[0..h_k]);
                    draft_len = h_k;
                    if (keep_dflash2_synced and pending_df_ingest_n > 0) {
                        const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                        try df_opt.?.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                        pending_df_ingest_n = 0;
                    }
                }

                // 1. Try fast zero-cost SAM suffix match first (up to `max_verify_tokens - 1`, 15 once merged!)
                if (draft_len == 0 and can_use_suffix) {
                    const max_suf_k: usize = @min(max_k, sess.scfg.max_verify_tokens - 1);
                    const min_suf_len = df_k_ctrl.adaptiveMtpMinSuffix(has_mtp and mtp_synced and !can_use_dflash2);
                    const prop = suf_drafter_opt.?.propose(max_suf_k);
                    if (prop.shouldUse() and prop.len >= min_suf_len and spec_ctrl.allowSuffixProposal(prop.len)) {
                        const sl = prop.slice();
                        @memcpy(draft_buf[0..sl.len], sl);
                        draft_len = sl.len;
                        used_suffix = true;
                        // Async GPU tap stash (~2 us blit, zero CPU wait!) instead of sync DFlash-2 KV ingest!
                        if (keep_dflash2_synced and pending_df_ingest_n > 0) {
                            const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                            try df_opt.?.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                            pending_df_ingest_n = 0;
                        }
                    }
                }

                // 2. Tier-2a Native Qwen4 MTP-N (full 1M QSA attention + 2-bit coarse lm_head + exact Top-32 HINT8 rescore)
                // Dynamic K=2..8 depth + ex-ante cost-aware verify truncation for both greedy & lossless stochastic!
                var mtp_early_exited = false;
                if (has_mtp_decl) {
                    const want_mtp = draft_len == 0 and has_mtp and mtp_synced and
                        (!can_use_dflash2 or df_k_ctrl.shouldUseMtpForContext(true, sess.pos));
                    if (want_mtp) {
                        if (!can_use_dflash2 and df_k_ctrl.shouldSkipMtpDraft()) {
                            // Sustained hard-novel streak: fall through to zero-wait async `mtpIngestBatch` + `M=1`!
                            mtp_early_exited = true;
                        } else {
                            const mtp_win = df_vocab_ctrl.currentWindow();
                            sess.setMtpDraftVocabWindow(mtp_win);
                            sess.setMtpEmpStepAcc(df_k_ctrl.ema_mtp_step_acc);
                            const step_ms: f64 = if (mtp_win.prefix_len == 0)
                                MTP_DRAFT_STEP_MS_FULL
                            else
                                MTP_DRAFT_STEP_MS_TIGHT;
                            if (req.sampling.mode == .greedy) {
                                const mtp_max_k: usize = @min(max_k, DFlash2VerifyKController.MTP_MAX_K);
                                const mtp_cap: usize = df_k_ctrl.mtpDraftDepth(mtp_max_k);
                                var mtp_probs: [DFlash2VerifyKController.MTP_MAX_K]f32 = undefined;
                                const n_mtp = try sess.mtpDraftMultiStepGreedy(
                                    pending_mtp_accepted[0..pending_mtp_accepted_len],
                                    next_tok,
                                    mtp_cap,
                                    0.18,
                                    0.10,
                                    draft_buf[0..mtp_cap],
                                    mtp_probs[0..mtp_cap],
                                );
                                pending_mtp_accepted_len = 0;
                                mtp_step_ingested = true;
                                const draft_ms = @as(f64, @floatFromInt(n_mtp)) * step_ms;
                                const k_opt = df_k_ctrl.resolveMtpVerifyKForContextWithDraftMs(mtp_probs[0..n_mtp], n_mtp, sess.pos, false, draft_ms);
                                if (k_opt > 0) {
                                    draft_len = k_opt;
                                    used_mtp = true;
                                    if (keep_dflash2_synced and pending_df_ingest_n > 0) {
                                        const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                                        try df_opt.?.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                                        pending_df_ingest_n = 0;
                                    }
                                } else {
                                    df_k_ctrl.recordMtpEarlyExit();
                                    mtp_early_exited = true;
                                }
                            } else {
                                const mtp_max_k: usize = @min(max_k, qwen4.Qwen4MetalSession.MAX_MTP_STOCHASTIC_K);
                                const mtp_cap: usize = df_k_ctrl.mtpDraftDepth(mtp_max_k);
                                step_mtp_stoch = try sess.mtpDraftMultiStepStochastic(
                                    pending_mtp_accepted[0..pending_mtp_accepted_len],
                                    next_tok,
                                    mtp_cap,
                                    req.sampling,
                                    &sampler.rng,
                                    0.14,
                                    0.035,
                                );
                                pending_mtp_accepted_len = 0;
                                mtp_step_ingested = true;
                                const draft_ms = @as(f64, @floatFromInt(step_mtp_stoch.len)) * step_ms;
                                const k_opt = df_k_ctrl.resolveMtpStochasticVerifyKForContextWithDraftMs(
                                    step_mtp_stoch.slot_probs[0..step_mtp_stoch.len],
                                    step_mtp_stoch.topk_lens[0..step_mtp_stoch.len],
                                    step_mtp_stoch.len,
                                    sess.pos,
                                    draft_ms,
                                );
                                if (k_opt > 0) {
                                    draft_len = k_opt;
                                    @memcpy(draft_buf[0..draft_len], step_mtp_stoch.tokens[0..draft_len]);
                                    for (0..draft_len) |j| {
                                        const n_k = step_mtp_stoch.topk_lens[j];
                                        df_sparse_dists[j] = .{
                                            .ids = step_mtp_stoch.topk_ids[j][0..n_k],
                                            .probs = step_mtp_stoch.topk_probs[j][0..n_k],
                                        };
                                    }
                                    used_mtp = true;
                                    if (keep_dflash2_synced and pending_df_ingest_n > 0) {
                                        const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                                        try df_opt.?.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                                        pending_df_ingest_n = 0;
                                    }
                                } else {
                                    df_k_ctrl.recordMtpEarlyExit();
                                    mtp_early_exited = true;
                                }
                            }
                        }
                    }
                }

                // 3. Tier-2b DFlash-2-Agent (fused post-verify tap ingest + dynamic `eff_dl` lm_head + ex-ante K* truncation!)
                if (draft_len == 0 and !mtp_early_exited and can_use_dflash2) {
                    const df = df_opt.?;
                    if (df_k_ctrl.shouldSkipDraft()) {
                        // Sustained hard-novel streak: async stash pending tap (40 KB GPU blit) and run pure M=1 (~5.85 ms)!
                        if (pending_df_ingest_n > 0) {
                            const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                            try df.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                            pending_df_ingest_n = 0;
                        }
                    } else {
                        const greedy = req.sampling.mode == .greedy;
                        const k_cap = @min(max_k, @min(df.draftLen(), @max(@as(usize, 1), self.config.draft_k)));
                        const eff_dl = df_k_ctrl.draftLimit(k_cap);
                        df_eff_dl = eff_dl;
                        df.setDraftVocabWindow(df_vocab_ctrl.currentWindow());
                        if (pending_df_ingest_n > 0 or df.stashed_tap_count > 0) {
                            const tap_range = if (pending_df_ingest_n > 0)
                                (sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig)
                            else
                                metal.BufferSlice.whole(&df.ctx_taps_buf);
                            const df_ctx_before = df.ctx_len;
                            errdefer if (df.ctx_len != df_ctx_before) {
                                pending_df_ingest_n = 0;
                            };
                            step_df_res = try df.ingestAndDraftStepWithLimit(
                                tap_range,
                                pending_df_ingest_n,
                                next_tok,
                                target_shared.?,
                                if (greedy) null else req.sampling,
                                if (greedy) null else &sampler.rng,
                                eff_dl,
                            );
                            pending_df_ingest_n = 0;
                        } else {
                            step_df_res = try df.draftStepWithLimit(
                                next_tok,
                                target_shared.?,
                                if (greedy) null else req.sampling,
                                if (greedy) null else &sampler.rng,
                                eff_dl,
                            );
                        }
                        const avail_df = @min(step_df_res.len, eff_dl);
                        draft_len = if (!greedy and step_df_res.top_k > 0)
                            df_k_ctrl.resolveDFlash2StochasticVerifyKForContext(
                                step_df_res.slot_probs[0..avail_df],
                                &step_df_res.topk_probs,
                                step_df_res.top_k,
                                avail_df,
                                sess.pos,
                            )
                        else
                            df_k_ctrl.resolveVerifyKForContext(step_df_res.slot_probs[0..avail_df], avail_df, sess.pos);
                        if (draft_len > 0) {
                            @memcpy(draft_buf[0..draft_len], step_df_res.slice()[0..draft_len]);
                            used_dflash2 = true;
                            if (!greedy and step_df_res.top_k > 0) {
                                for (0..draft_len) |j| {
                                    df_sparse_dists[j] = .{
                                        .ids = step_df_res.topk_ids[j][0..step_df_res.top_k],
                                        .probs = step_df_res.topk_probs[j][0..step_df_res.top_k],
                                    };
                                }
                            }
                        } else {
                            df_k_ctrl.recordEarlyExit(k_cap);
                        }
                    }
                }

                if (draft_len > 0) {
                    // Keep MTP KV aligned across Suffix / DFlash-2 steps (`mtp_pos == pos` before verify).
                    if (has_mtp_decl) {
                        if (has_mtp and mtp_synced and !mtp_step_ingested) {
                            var mtp_batch: [17]u32 = undefined;
                            if (pending_mtp_accepted_len > 0) {
                                @memcpy(mtp_batch[0..pending_mtp_accepted_len], pending_mtp_accepted[0..pending_mtp_accepted_len]);
                            }
                            mtp_batch[pending_mtp_accepted_len] = next_tok;
                            try sess.mtpIngestBatch(0, mtp_batch[0 .. pending_mtp_accepted_len + 1], true);
                            pending_mtp_accepted_len = 0;
                            mtp_step_ingested = true;
                        }
                    }

                    var verify_in: [17]u32 = undefined;
                    verify_in[0] = next_tok;
                    @memcpy(verify_in[1 .. 1 + draft_len], draft_buf[0..draft_len]);
                    const m = 1 + draft_len;

                    try sess.snapshotState();

                    // Exact lossless verification (GPU argmax / GPU Split-V Top-K + full-vocab `sum_exp`
                    // with incremental O(K) penalty packing, eliminating CPU logit scans!)
                    const has_sparse_dists = (req.sampling.mode == .stochastic) and
                        ((used_dflash2 and step_df_res.top_k > 0) or (used_mtp and step_mtp_stoch.len > 0));
                    const sparse_dists_opt: ?[]const speculative.SparseDraftDist = if (has_sparse_dists)
                        df_sparse_dists[0..draft_len]
                    else
                        null;

                    const can_gpu_greedy = (req.sampling.mode == .greedy and !has_penalties);
                    const has_sum_exp_verify = comptime @hasDecl(qwen4.Qwen4MetalSession, "verifyDraftTokensTopKWithSumExp");
                    const explicit_top_k: usize = if (req.sampling.mode == .stochastic)
                        (req.sampling.top_k orelse 0)
                    else
                        0;
                    const want_sum_exp_topk = has_sum_exp_verify and
                        req.sampling.mode == .stochastic and
                        req.sampling.top_k == null and
                        (req.sampling.top_p < 1.0 or req.sampling.min_p > 0.0);
                    const gpu_topk_k: usize = if (explicit_top_k >= 2 and explicit_top_k <= qwen4.metal_kernels.TOPK_SPLITV_MAX_K)
                        explicit_top_k
                    else if (want_sum_exp_topk)
                        qwen4.metal_kernels.TOPK_SPLITV_MAX_K
                    else
                        0;
                    const pen_fits_base = !has_penalties or pen_cache.entries.items.len <= qwen4.session.MAX_GPU_PENALTY_BASE;
                    var can_gpu_topk = (gpu_topk_k >= 2 and pen_fits_base);

                    const ver_out: speculative.VerifyOutcome = if (can_gpu_greedy) blk: {
                        const argmax_toks = try sess.verifyDraftTokensGreedy(verify_in[0..m]);
                        var out_v = speculative.VerifyOutcome{
                            .accepted_count = draft_len,
                            .next_token = argmax_toks[draft_len],
                            .all_accepted = true,
                        };
                        for (0..draft_len) |di| {
                            if (draft_buf[di] != argmax_toks[di]) {
                                out_v = .{
                                    .accepted_count = di,
                                    .next_token = argmax_toks[di],
                                    .all_accepted = false,
                                };
                                break;
                            }
                        }
                        break :blk out_v;
                    } else blk: {
                        var draft_pen_buf: [qwen4.session.MAX_GPU_PENALTY_DRAFT]qwen4.metal_kernels.DraftPenEntry = undefined;
                        var draft_pen_len: usize = 0;
                        var mask_save = IncrementalVerifyPenaltyCache.MaskSave{};
                        var pen_spec_opt: ?qwen4.session.VerifyPenaltySpec = null;

                        if (can_gpu_topk and has_penalties) {
                            if (pen_cache.prepareDraftEntries(draft_buf[0..draft_len], m, &draft_pen_buf, &draft_pen_len, &mask_save)) {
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
                            const out_v: speculative.VerifyOutcome = if (want_sum_exp_topk) sblk: {
                                if (comptime !has_sum_exp_verify) unreachable;
                                const tk_res = try sess.verifyDraftTokensTopKWithSumExp(
                                    verify_in[0..m],
                                    gpu_topk_k,
                                    req.sampling.temperature,
                                    pen_spec_opt,
                                );
                                break :sblk try speculative.verifySparseStochasticFromTopKWithSumExp(
                                    self.allocator,
                                    draft_buf[0..draft_len],
                                    sparse_dists_opt,
                                    tk_res.ids,
                                    tk_res.vals,
                                    tk_res.flags,
                                    tk_res.sum_exp,
                                    tk_res.top_k,
                                    tk_res.logits,
                                    vocab_size,
                                    req.sampling,
                                    &sampler.rng,
                                );
                            } else tblk: {
                                const tk_res = try sess.verifyDraftTokensTopK(verify_in[0..m], gpu_topk_k, pen_spec_opt);
                                break :tblk try speculative.verifySparseStochasticFromTopK(
                                    self.allocator,
                                    draft_buf[0..draft_len],
                                    sparse_dists_opt,
                                    tk_res.ids,
                                    tk_res.vals,
                                    tk_res.flags,
                                    tk_res.top_k,
                                    tk_res.logits,
                                    vocab_size,
                                    req.sampling,
                                    &sampler.rng,
                                );
                            };
                            if (has_penalties) {
                                for (0..out_v.accepted_count) |ai| {
                                    try penalty_state.recordGeneratedToken(self.allocator, draft_buf[ai]);
                                    try pen_cache.recordGenerated(self.allocator, draft_buf[ai]);
                                }
                            }
                            break :blk out_v;
                        }

                        const ver_lg = try sess.verifyDraftTokens(verify_in[0..m]);
                        if (has_penalties) {
                            const out_v = if (req.sampling.mode == .greedy)
                                try verifyGreedyWithPenalties(
                                    self.allocator,
                                    draft_buf[0..draft_len],
                                    ver_lg,
                                    vocab_size,
                                    req.sampling,
                                    &penalty_state,
                                    pen_row,
                                )
                            else
                                try verifySparseStochasticWithPenalties(
                                    self.allocator,
                                    draft_buf[0..draft_len],
                                    sparse_dists_opt,
                                    ver_lg,
                                    vocab_size,
                                    req.sampling,
                                    &penalty_state,
                                    pen_row,
                                    &sampler.rng,
                                );
                            for (0..out_v.accepted_count) |ai| {
                                try pen_cache.recordGenerated(self.allocator, draft_buf[ai]);
                            }
                            break :blk out_v;
                        } else if (req.sampling.mode == .greedy) {
                            break :blk try speculative.verifyGreedy(draft_buf[0..draft_len], ver_lg, vocab_size);
                        } else {
                            break :blk try speculative.verifySparseStochastic(
                                self.allocator,
                                draft_buf[0..draft_len],
                                sparse_dists_opt,
                                ver_lg,
                                vocab_size,
                                req.sampling,
                                &sampler.rng,
                            );
                        }
                    };
                    const accepted = ver_out.accepted_count;
                    const final_tok = ver_out.next_token;
                    var stop_idx: ?usize = null;
                    var hit_think_limit = false;
                    var hit_mask_constrained = false;
                    var emitted_drafts: usize = 0;
                    var burst_toks: [17]u32 = undefined;
                    var burst_len: usize = 0;

                    for (0..accepted) |di| {
                        const tok = draft_buf[di];
                        if (self.isStopToken(tok, req, emitted + burst_len)) {
                            stop_idx = di;
                            break;
                        }
                        burst_toks[burst_len] = tok;
                        burst_len += 1;
                        try generated.append(self.allocator, tok);
                        df_vocab_ctrl.observeToken(tok);
                        if (req.mask) |mask| mask.advanceToken(tok);
                        if (can_use_suffix) try suf_drafter_opt.?.appendToken(tok);
                        emitted_drafts += 1;
                        if (req.think_budget) |tb| {
                            if (tb.think_open_token_id) |oid| {
                                if (tok == oid) in_think = true;
                            }
                            if (tb.think_close_token_id) |cid| {
                                if (tok == cid) in_think = false;
                            }
                            if (in_think) think_tokens_emitted += 1;
                            if (in_think and think_tokens_emitted >= tb.max_thinking_tokens) {
                                hit_think_limit = true;
                                break;
                            }
                        }
                        if (emitted + burst_len >= req.max_new_tokens) break;
                        if (req.mask) |mask| {
                            if (!mask.isUnconstrained()) {
                                hit_mask_constrained = true;
                                break;
                            }
                        }
                    }

                    self.total_spec_proposed += draft_len;
                    self.total_spec_accepted += accepted;
                    // Only feed Suffix outcomes into `spec_ctrl` so DFlash-2 novel misses never block Suffix hits!
                    if (used_suffix) {
                        spec_ctrl.recordStep(draft_len, accepted, true);
                        suf_drafter_opt.?.recordOutcome(draft_len, accepted);
                    }
                    if (used_dflash2) {
                        const k_cap = @min(max_k, @min(df_opt.?.draftLen(), @max(@as(usize, 1), self.config.draft_k)));
                        df_k_ctrl.recordVerifiedStep(df_eff_dl, draft_len, accepted, k_cap);
                    }
                    if (used_mtp) {
                        df_k_ctrl.recordMtpVerifiedStep(draft_len, accepted, @min(max_k, DFlash2VerifyKController.MTP_MAX_K));
                    }

                    // Restore trunk to exact committed count:
                    // - If `draft_buf[stop_idx]` hit a stop token (`<|im_end|>`), commit ONLY up through
                    //   that stop token (`1 + stop_idx + 1`), never any post-stop draft tokens!
                    // - If `hit_think_limit` or `hit_mask_constrained`, commit `emitted_drafts` so the final
                    //   emitted draft token becomes `next_tok` and triggers think-budget / constrained decode next step!
                    // - Otherwise commit `1 + emitted_drafts` (`next_tok` + emitted accepted drafts).
                    const hit_early_stop = hit_think_limit or hit_mask_constrained;
                    const consumed = if (stop_idx) |si|
                        (1 + si + 1)
                    else if (hit_early_stop)
                        emitted_drafts
                    else
                        (1 + emitted_drafts);
                    try sess.restoreStateTo(consumed);
                    if (!is_guest and !has_images) {
                        try self.active_tokens.appendSlice(self.allocator, verify_in[0..consumed]);
                        std.debug.assert(sess.pos == self.active_tokens.items.len);
                    }
                    if (keep_dflash2_synced) {
                        pending_df_ingest_n = consumed;
                    }
                    if (has_mtp_decl) {
                        if (has_mtp and mtp_synced) {
                            const acc_keep = if (consumed > 0) consumed - 1 else 0;
                            if (acc_keep > 0) {
                                @memcpy(pending_mtp_accepted[0..acc_keep], verify_in[1..consumed]);
                            }
                            pending_mtp_accepted_len = acc_keep;
                        }
                    }

                    const will_emit_bonus = (stop_idx == null) and
                        !hit_early_stop and
                        (emitted + burst_len < req.max_new_tokens) and
                        !self.isStopToken(final_tok, req, emitted + burst_len);
                    if (will_emit_bonus) {
                        burst_toks[burst_len] = final_tok;
                        burst_len += 1;
                        try generated.append(self.allocator, final_tok);
                        df_vocab_ctrl.observeToken(final_tok);
                        if (req.mask) |mask| mask.advanceToken(final_tok);
                        if (has_penalties) {
                            try penalty_state.recordGeneratedToken(self.allocator, final_tok);
                            try pen_cache.recordGenerated(self.allocator, final_tok);
                        }
                        if (can_use_suffix) try suf_drafter_opt.?.appendToken(final_tok);
                        next_tok = final_tok;
                        if (req.think_budget) |tb| {
                            if (tb.think_open_token_id) |oid| {
                                if (final_tok == oid) in_think = true;
                            }
                            if (tb.think_close_token_id) |cid| {
                                if (final_tok == cid) in_think = false;
                            }
                            if (in_think) think_tokens_emitted += 1;
                        }
                    } else if (hit_early_stop and emitted_drafts > 0) {
                        next_tok = burst_toks[emitted_drafts - 1];
                    }

                    if (burst_len > 0) {
                        // Cache Step-0 greedy burst tokens on the prefill checkpoint so exact repeats
                        // replay `<think>\n...` as a 0.00 ms Tier-0 header draft!
                        if (decode_step_idx == 0 and can_fast_greedy and req.mask == null and !is_guest and !has_images) {
                            if (prefill_slot_idx) |psi| {
                                const pslot = &self.prefix_slots[psi];
                                if (pslot.valid and pslot.header_len == 0) {
                                    const h_len = @min(burst_len, MAX_PREFIX_HEADER_STEPS);
                                    @memcpy(pslot.header_tokens[0..h_len], burst_toks[0..h_len]);
                                    pslot.header_len = h_len;
                                }
                            }
                        }
                        try req.emitter.pushBatch(burst_toks[0..burst_len], null);
                        emitted += burst_len;
                        self.total_tokens_emitted += burst_len;
                    }

                    if (stop_idx != null) {
                        stop_reason = .eos;
                        break;
                    }
                    if (emitted >= req.max_new_tokens) break;
                    if (!will_emit_bonus and !hit_early_stop) {
                        stop_reason = .eos;
                        break;
                    }
                    continue;
                }
            }

            // Async tap stash before non-speculative M=1 fallback (no sync ingest on skipped/early-exit steps!)
            if (keep_dflash2_synced and pending_df_ingest_n > 0) {
                const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                try df_opt.?.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                pending_df_ingest_n = 0;
            }
            if (has_mtp_decl) {
                if (has_mtp and mtp_synced and !mtp_step_ingested) {
                    var mtp_batch: [17]u32 = undefined;
                    if (pending_mtp_accepted_len > 0) {
                        @memcpy(mtp_batch[0..pending_mtp_accepted_len], pending_mtp_accepted[0..pending_mtp_accepted_len]);
                    }
                    mtp_batch[pending_mtp_accepted_len] = next_tok;
                    try sess.mtpIngestBatch(0, mtp_batch[0 .. pending_mtp_accepted_len + 1], true);
                    pending_mtp_accepted_len = 0;
                    mtp_step_ingested = true;
                }
            }

            // Standard M=1 decode step (GPU argmax fast path when greedy, GPU Split-V Top-K/Top-P
            // when stochastic without logprobs/mask; defer 1-token DFlash-2 tap ingest to next step).
            const can_fast_m1_greedy = (req.sampling.mode == .greedy and !has_penalties and !req.return_logprobs and step_mask_unconstrained);
            const has_m1_topk_decl = comptime @hasDecl(qwen4.Qwen4MetalSession, "decodeStepTopKWithSumExp");
            const m1_topk_valid: bool = if (req.sampling.top_k) |tk|
                (tk >= 2 and tk <= qwen4.metal_kernels.TOPK_SPLITV_MAX_K)
            else
                (req.sampling.top_p < 1.0 or req.sampling.min_p > 0.0);
            const can_fast_m1_topk = has_m1_topk_decl and
                req.sampling.mode == .stochastic and
                !req.return_logprobs and
                step_mask_unconstrained and
                m1_topk_valid and
                (!has_penalties or (use_spec and pen_cache.entries.items.len <= qwen4.session.MAX_GPU_PENALTY_BASE));

            const step: struct { tok: u32, lp: ?generation.TokenLogprob } = if (can_fast_m1_greedy) blk: {
                const tok = try sess.decodeStepGreedy(next_tok);
                if (keep_dflash2_synced) {
                    pending_df_ingest_n = 1;
                }
                if (!is_guest and !has_images) {
                    try self.active_tokens.append(self.allocator, next_tok);
                    std.debug.assert(sess.pos == self.active_tokens.items.len);
                }
                break :blk .{ .tok = tok, .lp = null };
            } else if (can_fast_m1_topk) blk: {
                if (comptime !has_m1_topk_decl) unreachable;
                const req_k: usize = if (req.sampling.top_k) |tk|
                    @min(tk, qwen4.metal_kernels.TOPK_SPLITV_MAX_K)
                else
                    qwen4.metal_kernels.TOPK_SPLITV_MAX_K;
                const pen_spec_opt: ?qwen4.session.VerifyPenaltySpec = if (has_penalties) .{
                    .base_entries = pen_cache.entries.items,
                    .draft_entries = &.{},
                    .rep_penalty = req.sampling.repetition_penalty,
                    .pres_penalty = req.sampling.presence_penalty,
                    .freq_penalty = req.sampling.frequency_penalty,
                } else null;
                const tk_res = try sess.decodeStepTopKWithSumExp(next_tok, @max(@as(usize, 2), req_k), req.sampling.temperature, pen_spec_opt);
                if (keep_dflash2_synced) {
                    pending_df_ingest_n = 1;
                }
                if (!is_guest and !has_images) {
                    try self.active_tokens.append(self.allocator, next_tok);
                    std.debug.assert(sess.pos == self.active_tokens.items.len);
                }
                const ok = try speculative.tryBuildSparseSupportFromTopKWithSumExp(
                    self.allocator,
                    tk_res.ids[0..tk_res.top_k],
                    tk_res.vals[0..tk_res.top_k],
                    tk_res.flags[0],
                    tk_res.sum_exp[0],
                    req.sampling,
                    &m1_sparse_scratch,
                ) or try speculative.tryExtractTopPFromKnownSumExp(
                    self.allocator,
                    tk_res.logits[0..vocab_size],
                    tk_res.vals[0],
                    tk_res.flags[0],
                    tk_res.sum_exp[0],
                    req.sampling,
                    &m1_sparse_scratch,
                );
                const tok: u32 = if (ok)
                    speculative.sampleFromSparse(m1_sparse_scratch.items, sampler.rng.nextUnitF64())
                else sblk: {
                    try speculative.extractFilteredSupport(self.allocator, tk_res.logits[0..vocab_size], req.sampling, &m1_sparse_scratch);
                    break :sblk speculative.sampleFromSparse(m1_sparse_scratch.items, sampler.rng.nextUnitF64());
                };
                break :blk .{ .tok = tok, .lp = null };
            } else blk: {
                const lg = try sess.decodeStep(next_tok);
                if (keep_dflash2_synced) {
                    pending_df_ingest_n = 1;
                }
                if (!is_guest and !has_images) {
                    try self.active_tokens.append(self.allocator, next_tok);
                    std.debug.assert(sess.pos == self.active_tokens.items.len);
                }
                @memcpy(self.logits_scratch, lg);
                const s = try sampleFrom(self.allocator, &sampler, self.logits_scratch, &penalty_state, proc_opt, req.return_logprobs, req.top_logprobs);
                break :blk .{ .tok = s.tok, .lp = s.lp };
            };
            if (self.isStopToken(step.tok, req, emitted)) {
                stop_reason = .eos;
                break;
            }
            if (decode_step_idx == 0 and can_fast_greedy and req.mask == null and !is_guest and !has_images) {
                if (prefill_slot_idx) |psi| {
                    const pslot = &self.prefix_slots[psi];
                    if (pslot.valid and pslot.header_len == 0) {
                        pslot.header_tokens[0] = step.tok;
                        pslot.header_len = 1;
                    }
                }
            }
            try req.emitter.push(step.tok, step.lp);
            try generated.append(self.allocator, step.tok);
            df_vocab_ctrl.observeToken(step.tok);
            if (has_penalties) {
                try penalty_state.recordGeneratedToken(self.allocator, step.tok);
                if (use_spec) try pen_cache.recordGenerated(self.allocator, step.tok);
            }
            if (req.mask) |m| m.advanceToken(step.tok);
            if (can_use_suffix) try suf_drafter_opt.?.appendToken(step.tok);
            emitted += 1;
            self.total_tokens_emitted += 1;
            next_tok = step.tok;

            if (req.think_budget) |tb| {
                if (tb.think_open_token_id) |oid| {
                    if (step.tok == oid) in_think = true;
                }
                if (tb.think_close_token_id) |cid| {
                    if (step.tok == cid) in_think = false;
                }
                if (in_think) think_tokens_emitted += 1;
            }
        }

        if (has_mtp_decl) {
            if (has_mtp and mtp_synced and pending_mtp_accepted_len > 0) {
                try sess.mtpIngestBatch(0, pending_mtp_accepted[0..pending_mtp_accepted_len], false);
                pending_mtp_accepted_len = 0;
            }
        }
        // Explicitly flush any stashed + deferred DFlash-2 taps BEFORE saving the decode-end checkpoint
        // (keeping the `defer` above as an error-only fallback!).
        if (keep_dflash2_synced) {
            if (df_opt.?.stashed_tap_count > 0) {
                try df_opt.?.flushStashedTargetContextGpu();
            }
            if (pending_df_ingest_n > 0) {
                const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                try df_opt.?.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                pending_df_ingest_n = 0;
            }
        }
        if (!is_guest and !has_images and stop_reason != .cancelled and self.active_tokens.items.len > cached_tokens + uncached.len) {
            std.debug.assert(sess.pos == self.active_tokens.items.len);
            // Save decode-end checkpoint without evicting the current turn's prefill-end or tail fallback slots!
            _ = try self.saveActiveCheckpoint(prefill_slot_idx, tail_slot_idx, null, null);
        }

        return .{
            .stop_reason = stop_reason,
            .cached_prompt_tokens = cached_tokens,
            .tokens_emitted = emitted,
            .used_guest_scope = is_guest,
            .think_budget_forced_close = think_forced_close,
        };
    }
};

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

/// Incrementally maintained GPU penalty table (`PenEntry` array + O(1) token->index map).
/// Eliminates re-walking the full prompt/generated hashmaps and heap allocation on every verify step;
/// draft tokens (`<= 15`) are temporarily masked in O(K) via `token_id = maxInt(u32)`.
const IncrementalVerifyPenaltyCache = struct {
    entries: std.ArrayList(qwen4.metal_kernels.PenEntry) = .empty,
    tok_to_idx: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    do_rep: bool = false,
    do_pres: bool = false,
    do_freq: bool = false,

    const MaskSave = struct {
        indices: [16]u32 = undefined,
        saved_toks: [16]u32 = undefined,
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
        draft_out: []qwen4.metal_kernels.DraftPenEntry,
        draft_len_out: *usize,
        mask_out: *MaskSave,
    ) bool {
        draft_len_out.* = 0;
        mask_out.len = 0;
        if (!self.do_rep and !self.do_pres and !self.do_freq) return true;

        var uniq_draft: [16]u32 = undefined;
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
