const std = @import("std");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const muse = @import("../muse/mod.zig");
const q38p_backend = @import("q38p_backend.zig");
const json_mask = @import("json_mask.zig");

const Device = metal.Device;
const KvPrecision = metal.KvPrecision;
const DraftMode = qwen38.DraftMode;
const Q38pStatsSnapshot = q38p_backend.Q38pStatsSnapshot;
const Q38pRunRequest = q38p_backend.Q38pRunRequest;
const Q38pRunOutcome = q38p_backend.Q38pRunOutcome;
const speculative = generation.speculative;
const suffix_draft = generation.suffix_draft;

pub const DEFAULT_MUSE_MAX_CONTEXT: usize = 32768;
pub const DEFAULT_MUSE_PREFILL_CHUNK: usize = 2048;
pub const MAX_MUSE_CONTEXT: usize = 1_048_576;
pub const MAX_PREFIX_SLOTS: usize = 4;

pub const MuseServeConfig = struct {
    max_context_tokens: usize = DEFAULT_MUSE_MAX_CONTEXT,
    prefill_chunk: usize = DEFAULT_MUSE_PREFILL_CHUNK,
    kv_precision: KvPrecision = .i8,
    draft_mode: DraftMode = .cascade,
    draft_k: usize = 15,
    dflash2_dir: ?[]const u8 = null,
    verify_checksum: bool = false,
};

const PrefixSlot = struct {
    tokens: []u32 = &.{},
    first_logits: []f32 = &.{},
    snap: ?muse.MusePrefixSnapshot = null,
    df_ckpt_slot: ?usize = null,
    last_used: u64 = 0,
    valid: bool = false,

    fn deinit(self: *PrefixSlot, allocator: std.mem.Allocator) void {
        if (self.snap) |*s| s.deinit();
        if (self.first_logits.len > 0) allocator.free(self.first_logits);
        if (self.tokens.len > 0) allocator.free(self.tokens);
        self.* = .{};
    }
};

pub const MuseServeEngine = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    config: MuseServeConfig,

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

    // LRU prefix cache
    prefix_slots: [MAX_PREFIX_SLOTS]PrefixSlot = @splat(.{}),
    prefix_clock: u64 = 0,
    prefix_hits: u64 = 0,
    prefix_misses: u64 = 0,
    prefix_evictions: u64 = 0,
    cached_prompt_tokens: u64 = 0,
    total_requests: u64 = 0,
    spec_proposed: u64 = 0,
    spec_accepted: u64 = 0,

    // Reusable logit scratch for masking/sampling
    logit_scratch: []f32 = &.{},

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
            @max(dfw.config.block_size, muse.session.MAX_VERIFY_TOKENS)
        else
            muse.session.MAX_VERIFY_TOKENS;

        const logit_scratch = try allocator.alloc(f32, weights.config.vocab_size);
        errdefer allocator.free(logit_scratch);

        var suffix = try suffix_draft.AdaptiveSuffixDrafter.init(allocator, .{ .max_draft = 15 });
        errdefer suffix.deinit();

        self.* = .{
            .allocator = allocator,
            .device = device,
            .config = cfg,
            .muse_k = muse_k,
            .photon_k = photon_k,
            .int8_k = int8_k,
            .q38_k = q38_k,
            .weights = weights,
            .session = undefined,
            .external_df_weights = external_df,
            .suffix_drafter = suffix,
            .logit_scratch = logit_scratch,
        };

        self.session = try muse.MuseMetalSession.init(
            allocator,
            device,
            &self.muse_k,
            &self.int8_k,
            &self.weights,
            .{
                .max_seq = cfg.max_context_tokens,
                .max_prefill_chunk = cfg.prefill_chunk,
                .max_verify_tokens = max_verify,
                .kv_precision = cfg.kv_precision,
            },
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
                    .max_ctx_chunk = 256,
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

    pub fn maxContextTokens(self: *const MuseServeEngine) usize {
        return self.config.max_context_tokens;
    }

    pub fn quantName(_: *const MuseServeEngine) []const u8 {
        return "hint8-pc";
    }

    pub fn kvQuantName(self: *const MuseServeEngine) []const u8 {
        return switch (self.config.kv_precision) {
            .i8 => "i8",
            .f32 => "f32",
        };
    }

    pub fn statsSnapshot(self: *const MuseServeEngine) Q38pStatsSnapshot {
        var entries: usize = 0;
        var last_tokens: usize = 0;
        for (&self.prefix_slots) |*sl| {
            if (sl.valid) {
                entries += 1;
                last_tokens = sl.tokens.len;
            }
        }
        return .{
            .has_cached_prefix = entries > 0,
            .cached_prefix_tokens = last_tokens,
            .cached_prefix_slots = entries,
            .prefix_reuse_hits = self.prefix_hits,
            .prefix_reuse_misses = self.prefix_misses,
            .total_cached_prompt_tokens = self.cached_prompt_tokens,
            .total_spec_proposed = self.spec_proposed,
            .total_spec_accepted = self.spec_accepted,
        };
    }

    fn findBestPrefixSlot(self: *const MuseServeEngine, prompt: []const u32) ?struct { idx: usize, matched: usize, exact: bool } {
        if (prompt.len < 16) return null;
        const max_rollback = self.session.max_batch;
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        var best_exact = false;
        for (&self.prefix_slots, 0..) |*sl, si| {
            if (!sl.valid or sl.tokens.len == 0) continue;
            const lim = @min(sl.tokens.len, prompt.len);
            var common: usize = 0;
            while (common < lim and sl.tokens[common] == prompt[common]) : (common += 1) {}
            if (common < 32) continue;

            // Exact full-prompt match (reuse saved `first_logits` directly!)
            if (common == prompt.len and common == sl.tokens.len and sl.first_logits.len == self.weights.config.vocab_size) {
                return .{ .idx = si, .matched = common, .exact = true };
            }
            // Partial or extension match: ensure at least 1 uncached token remains and SWA rollback is lossless
            const usable = @min(common, prompt.len - 1);
            if (usable < 32) continue;
            if (sl.tokens.len - usable > max_rollback) continue;
            if (usable > best_len) {
                best_len = usable;
                best_idx = si;
                best_exact = false;
            }
        }
        if (best_idx) |i| return .{ .idx = i, .matched = best_len, .exact = best_exact };
        return null;
    }

    fn savePrefixSlot(self: *MuseServeEngine, prompt_prefix: []const u32, first_logits: []const f32) void {
        if (prompt_prefix.len < 32) return;
        // Skip if exact match already cached
        for (&self.prefix_slots) |*sl| {
            if (sl.valid and std.mem.eql(u32, sl.tokens, prompt_prefix)) {
                self.prefix_clock += 1;
                sl.last_used = self.prefix_clock;
                return;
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
            if (sl.last_used < oldest_ts) {
                oldest_ts = sl.last_used;
                victim = si;
            }
        }
        if (!found_free) {
            self.prefix_evictions += 1;
            self.prefix_slots[victim].deinit(self.allocator);
        }
        const snap = self.session.savePrefixSnapshot(self.allocator) catch return;
        const toks = self.allocator.dupe(u32, prompt_prefix) catch {
            var tmp = snap;
            tmp.deinit();
            return;
        };
        const lg_copy = self.allocator.dupe(f32, first_logits) catch {
            self.allocator.free(toks);
            var tmp = snap;
            tmp.deinit();
            return;
        };
        self.prefix_clock += 1;
        var df_ckpt: ?usize = null;
        if (self.df_session) |*ds| {
            if (ds.savePrefixCheckpointAt(victim) catch false) {
                df_ckpt = victim;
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

    pub fn runRequest(
        self: *MuseServeEngine,
        req: Q38pRunRequest,
        muse_images: []const muse.MusePreprocessedImage,
    ) !Q38pRunOutcome {
        if (req.prompt.len == 0) return error.EmptyPrompt;
        const mc = &self.weights.config;
        for (req.prompt) |t| if (t >= mc.vocab_size) return error.InvalidTokenId;
        if (req.prompt.len >= self.config.max_context_tokens) return error.ContextLengthExceeded;

        self.total_requests += 1;

        var sampler = try generation.Sampler.init(req.sampling);
        var pen_state = generation.TokenPenaltyState{};
        defer pen_state.deinit(self.allocator);
        if (req.sampling.hasPenalties()) {
            try pen_state.recordPromptTokens(self.allocator, req.prompt);
        }

        // Prefix cache lookup (text-only prompts)
        var cached_tokens: usize = 0;
        var exact_hit_slot: ?usize = null;
        var df_ptr: ?*qwen38.dflash2.DFlash2MetalSession = if (self.df_session != null) &self.df_session.? else null;
        self.session.reset();
        if (df_ptr) |ds| ds.reset();

        if (muse_images.len == 0) {
            if (self.findBestPrefixSlot(req.prompt)) |hit| {
                self.prefix_hits += 1;
                self.prefix_clock += 1;
                const slot = &self.prefix_slots[hit.idx];
                slot.last_used = self.prefix_clock;
                try self.session.restorePrefixSnapshot(&slot.snap.?);
                const full_snap_match = (hit.matched == slot.tokens.len);
                if (!full_snap_match) {
                    self.session.rollbackTo(hit.matched);
                }
                if (df_ptr) |ds| {
                    if (full_snap_match and slot.df_ckpt_slot != null) {
                        ds.restorePrefixCheckpointAt(slot.df_ckpt_slot.?) catch {
                            ds.reset();
                            df_ptr = null;
                        };
                    } else {
                        // Partial rollback: reset DFlash-2 ring so it ingests the uncached tail cleanly
                        ds.reset();
                    }
                }
                cached_tokens = hit.matched;
                if (hit.exact) exact_hit_slot = hit.idx;
                self.cached_prompt_tokens += cached_tokens;
            } else {
                self.prefix_misses += 1;
            }
        } else {
            self.prefix_misses += 1;
        }

        // Prefill uncached suffix (or multimodal prompt), or reuse exact cached logits
        const first_logits: []const f32 = if (exact_hit_slot) |si|
            self.prefix_slots[si].first_logits
        else if (muse_images.len > 0)
            try self.session.prefillMultimodal(req.prompt, muse_images, df_ptr)
        else
            try self.session.prefillWithDFlash2(req.prompt[cached_tokens..], df_ptr);

        // Save prefix snapshot for future turns / exact repeats / sibling questions
        if (muse_images.len == 0 and exact_hit_slot == null and req.prompt.len >= 32 and (cached_tokens == 0 or req.prompt.len >= cached_tokens + 32)) {
            self.savePrefixSlot(req.prompt, first_logits);
        }

        // Seed suffix drafter from prompt
        const use_suffix = (self.config.draft_mode == .suffix or self.config.draft_mode == .cascade);
        if (use_suffix) {
            self.suffix_drafter.resetAll();
            try self.suffix_drafter.appendTokens(req.prompt);
        }

        var emitted: usize = 0;
        var stop_reason: generation.StopReason = .max_tokens;
        if (req.max_new_tokens == 0) {
            return .{
                .tokens_emitted = 0,
                .cached_prompt_tokens = cached_tokens,
                .stop_reason = .max_tokens,
            };
        }

        const first = try self.sampleFromLogits(first_logits, &sampler, &pen_state, req);
        var cur_tok = first.tok;
        if (self.isStop(req, cur_tok)) {
            return .{
                .tokens_emitted = 0,
                .cached_prompt_tokens = cached_tokens,
                .stop_reason = .eos,
            };
        }

        try req.emitter.push(cur_tok, first.logprob);
        if (req.mask) |m| m.advanceToken(cur_tok);
        if (req.sampling.hasPenalties()) try pen_state.recordGeneratedToken(self.allocator, cur_tok);
        if (use_suffix) try self.suffix_drafter.appendToken(cur_tok);
        emitted += 1;

        const can_fast_greedy = (req.mask == null and !req.return_logprobs and !req.sampling.hasPenalties() and
            req.sampling.mode == .greedy);
        const can_spec = (can_fast_greedy and (df_ptr != null or use_suffix));
        const shared_ref = self.session.sharedDFlash2Ref(&self.lm_head_view);
        var pending_df_ingest_n: usize = 0;
        var df_k_ctrl = q38p_backend.Q38DFlash2VerifyKController{};

        while (emitted < req.max_new_tokens) {
            if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                stop_reason = .cancelled;
                break;
            }
            if (self.session.pos + 1 >= self.config.max_context_tokens) {
                stop_reason = .context_limit;
                break;
            }

            if (can_spec and emitted + 2 <= req.max_new_tokens and self.session.pos + 16 < self.config.max_context_tokens) {
                var verify_buf: [17]u32 = undefined;
                verify_buf[0] = cur_tok;
                var draft_len: usize = 0;
                var used_suffix = false;
                var used_dflash2 = false;
                var step_df_cap: usize = 0;
                var step_df_eff_dl: usize = 0;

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

                // 2. Otherwise use DFlash-2 block-diffusion drafter with adaptive verify-K control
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
                            const df_res = if (pending_df_ingest_n > 0 or ds.stashed_tap_count > 0) blk: {
                                const tr = if (pending_df_ingest_n > 0)
                                    (self.session.tappedHiddenRange(pending_df_ingest_n) orelse metal.BufferSlice.whole(&ds.ctx_taps_buf))
                                else
                                    metal.BufferSlice.whole(&ds.ctx_taps_buf);
                                const r = try ds.ingestAndDraftStepWithLimit(tr, pending_df_ingest_n, cur_tok, shared_ref, null, null, eff_dl);
                                pending_df_ingest_n = 0;
                                break :blk r;
                            } else try ds.draftStepWithLimit(cur_tok, shared_ref, null, null, eff_dl);

                            const avail_df = @min(df_res.len, eff_dl);
                            const k = df_k_ctrl.resolveVerifyKForContext(df_res.slot_probs[0..avail_df], avail_df, self.session.pos, eff_dl);
                            if (k > 0) {
                                @memcpy(verify_buf[1 .. 1 + k], df_res.slice()[0..k]);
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
                    const target_toks = try self.session.verifyTokensGreedy(verify_buf[0..verify_n]);
                    self.spec_proposed += draft_len;

                    var accepted: usize = 0;
                    var hit_eos = false;

                    for (0..verify_n) |vi| {
                        const target_tok = target_toks[vi];
                        if (vi < draft_len and target_tok == verify_buf[vi + 1]) {
                            accepted += 1;
                            if (self.isStop(req, target_tok)) {
                                hit_eos = true;
                                break;
                            }
                            try req.emitter.push(target_tok, null);
                            if (use_suffix) try self.suffix_drafter.appendToken(target_tok);
                            emitted += 1;
                            cur_tok = target_tok;
                            if (emitted >= req.max_new_tokens) break;
                        } else {
                            if (self.isStop(req, target_tok)) {
                                hit_eos = true;
                            } else if (emitted < req.max_new_tokens) {
                                try req.emitter.push(target_tok, null);
                                if (use_suffix) try self.suffix_drafter.appendToken(target_tok);
                                emitted += 1;
                                cur_tok = target_tok;
                            }
                            break;
                        }
                    }

                    self.spec_accepted += accepted;
                    if (used_suffix) self.suffix_drafter.recordOutcome(draft_len, accepted);
                    if (used_dflash2) df_k_ctrl.recordVerifiedStep(step_df_eff_dl, draft_len, accepted, step_df_cap);
                    const kept = 1 + accepted;
                    self.session.rollbackTo(saved_pos + kept);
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
            if (can_fast_greedy) {
                cur_tok = try self.session.stepGreedy(cur_tok);
                if (df_ptr != null) pending_df_ingest_n = 1;
                if (self.isStop(req, cur_tok)) {
                    stop_reason = .eos;
                    break;
                }
                try req.emitter.push(cur_tok, null);
                if (use_suffix) try self.suffix_drafter.appendToken(cur_tok);
                emitted += 1;
            } else {
                const logits = try self.session.step(cur_tok);
                if (df_ptr != null) pending_df_ingest_n = 1;
                const next = try self.sampleFromLogits(logits, &sampler, &pen_state, req);
                cur_tok = next.tok;
                if (self.isStop(req, cur_tok)) {
                    stop_reason = .eos;
                    break;
                }
                try req.emitter.push(cur_tok, next.logprob);
                if (req.mask) |m| m.advanceToken(cur_tok);
                if (req.sampling.hasPenalties()) try pen_state.recordGeneratedToken(self.allocator, cur_tok);
                if (use_suffix) try self.suffix_drafter.appendToken(cur_tok);
                emitted += 1;
            }
        }

        return .{
            .tokens_emitted = emitted,
            .cached_prompt_tokens = cached_tokens,
            .stop_reason = stop_reason,
        };
    }

    pub fn weightsGpuBytes(self: *const MuseServeEngine) u64 {
        var total = self.weights.gpuBytes();
        if (self.external_df_weights) |*e| total += e.gpuByteLen();
        return total;
    }
};
