const std = @import("std");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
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
pub const MAX_QWEN4_CONTEXT: usize = 1_048_576;
pub const MAX_PREFIX_SLOTS: usize = qwen4.session.MAX_PREFIX_CHECKPOINTS;

pub const Qwen4ServeConfig = struct {
    max_context_tokens: usize = DEFAULT_QWEN4_MAX_CONTEXT,
    prefill_chunk: usize = qwen4.session.DEFAULT_PREFILL_CHUNK,
    kv_precision: KvPrecision = .i8,
    draft_mode: DraftMode = .cascade,
    draft_k: usize = 1,
    use_wy64_prefill: bool = true,
};

const PrefixSlot = struct {
    tokens: std.ArrayList(u32) = .empty,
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
    photon_kernels: ?metal.PhotonKernelLib = null,
    vision_kernels: ?qwen38.Qwen38VisionKernelLib = null,
    weights: qwen4.Qwen4MetalWeights,
    session: qwen4.Qwen4MetalSession,
    guest_session: ?qwen4.Qwen4MetalSession = null,

    // 4-slot branch-preserving prefix cache
    prefix_slots: [MAX_PREFIX_SLOTS]PrefixSlot = @splat(.{}),
    active_slot_idx: ?usize = null,
    active_tokens: std.ArrayList(u32) = .empty,
    prefix_use_counter: u64 = 0,

    // Reusable buffers
    logits_scratch: []f32,
    verify_logits_scratch: []f32,
    suffix_drafter: suffix_draft.AdaptiveSuffixDrafter,
    spec_ctrl: AdaptiveSpecController,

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
        const self = try allocator.create(Qwen4ServeEngine);
        errdefer allocator.destroy(self);

        var q4_kernels = try qwen4.Qwen4KernelLib.init(device);
        errdefer q4_kernels.deinit();
        var q38_kernels = try qwen38.Qwen38KernelLib.init(device);
        errdefer q38_kernels.deinit();

        var weights = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, device, dir, io, rfrt_path);
        errdefer weights.deinit();

        var photon_kernels: ?metal.PhotonKernelLib = null;
        errdefer if (photon_kernels) |*pk| pk.deinit();
        var vision_kernels: ?qwen38.Qwen38VisionKernelLib = null;
        errdefer if (vision_kernels) |*vk| vk.deinit();
        if (weights.vision != null) {
            photon_kernels = try metal.PhotonKernelLib.init(device);
            vision_kernels = try qwen38.Qwen38VisionKernelLib.init(device);
        }

        const max_verify: usize = 8;
        const vocab_size = weights.config.vocab_size;

        const logits_scratch = try allocator.alloc(f32, vocab_size);
        errdefer allocator.free(logits_scratch);
        const verify_logits_scratch = try allocator.alloc(f32, max_verify * vocab_size);
        errdefer allocator.free(verify_logits_scratch);

        var suffix_drafter = try suffix_draft.AdaptiveSuffixDrafter.init(allocator, .{});
        errdefer suffix_drafter.deinit();

        self.* = .{
            .allocator = allocator,
            .device = device,
            .config = cfg,
            .qwen4_kernels = q4_kernels,
            .qwen38_kernels = q38_kernels,
            .photon_kernels = photon_kernels,
            .vision_kernels = vision_kernels,
            .weights = weights,
            .session = undefined,
            .guest_session = null,
            .logits_scratch = logits_scratch,
            .verify_logits_scratch = verify_logits_scratch,
            .suffix_drafter = suffix_drafter,
            .spec_ctrl = AdaptiveSpecController.init(@max(@as(usize, 1), @min(cfg.draft_k, max_verify - 1))),
        };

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
            },
        );
        errdefer self.session.deinit();

        return self;
    }

    pub fn destroy(self: *Qwen4ServeEngine) void {
        if (self.guest_session) |*gs| gs.deinit();
        self.session.deinit();
        for (&self.prefix_slots) |*sl| sl.tokens.deinit(self.allocator);
        self.active_tokens.deinit(self.allocator);
        self.suffix_drafter.deinit();
        self.allocator.free(self.verify_logits_scratch);
        self.allocator.free(self.logits_scratch);
        self.weights.deinit();
        if (self.vision_kernels) |*vk| vk.deinit();
        if (self.photon_kernels) |*pk| pk.deinit();
        self.qwen38_kernels.deinit();
        self.qwen4_kernels.deinit();
        self.allocator.destroy(self);
    }

    pub fn quantName(self: *const Qwen4ServeEngine) []const u8 {
        _ = self;
        return "hint8-b256";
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
        return self.weights.gpuBytes();
    }

    pub fn hasMtp(self: *const Qwen4ServeEngine) bool {
        return self.weights.mtp != null;
    }

    pub fn hasPle(self: *const Qwen4ServeEngine) bool {
        return self.weights.ple != null;
    }

    pub fn hasVision(self: *const Qwen4ServeEngine) bool {
        return self.weights.vision != null and self.photon_kernels != null and self.vision_kernels != null;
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

    fn selectSlotForSave(self: *const Qwen4ServeEngine) usize {
        for (self.prefix_slots, 0..) |sl, i| {
            if (!sl.valid) return i;
        }
        var oldest_idx: usize = 0;
        var oldest_seq: u64 = self.prefix_slots[0].last_used_seq;
        for (self.prefix_slots[1..], 1..) |sl, i| {
            if (sl.last_used_seq < oldest_seq) {
                oldest_seq = sl.last_used_seq;
                oldest_idx = i;
            }
        }
        return oldest_idx;
    }

    fn saveActiveCheckpoint(self: *Qwen4ServeEngine) !void {
        if (self.active_tokens.items.len == 0) return;
        const slot_idx = self.selectSlotForSave();
        try self.session.savePrefixCheckpoint(slot_idx);
        const sl = &self.prefix_slots[slot_idx];
        sl.tokens.clearRetainingCapacity();
        try sl.tokens.appendSlice(self.allocator, self.active_tokens.items);
        sl.valid = true;
        self.prefix_use_counter += 1;
        sl.last_used_seq = self.prefix_use_counter;
        self.active_slot_idx = slot_idx;
    }

    fn shouldUseGuestScope(self: *const Qwen4ServeEngine, req: Q38pRunRequest, best_match: usize) bool {
        if (req.preprocessed_images.len > 0) return false;
        if (self.active_tokens.items.len < q38p_backend.GUEST_MIN_MAIN_PREFIX) return false;
        if (req.prompt.len > q38p_backend.GUEST_MAX_PROMPT_TOKENS) return false;
        if (req.max_new_tokens > q38p_backend.GUEST_MAX_NEW_TOKENS) return false;
        if (best_match > q38p_backend.GUEST_MAX_SHARED_PREFIX) return false;
        return req.prompt.len + req.max_new_tokens <= q38p_backend.GUEST_SESSION_MAX_SEQ;
    }

    fn ensureGuestSession(self: *Qwen4ServeEngine) !*qwen4.Qwen4MetalSession {
        if (self.guest_session == null) {
            self.guest_session = try qwen4.Qwen4MetalSession.init(
                self.allocator,
                self.device,
                &self.qwen4_kernels,
                &self.qwen38_kernels,
                &self.weights,
                .{
                    .max_seq = q38p_backend.GUEST_SESSION_MAX_SEQ,
                    .max_prefill_chunk = @min(self.config.prefill_chunk, @as(usize, 256)),
                    .max_verify_tokens = 4,
                    .kv_precision = self.config.kv_precision,
                    .use_wy64_prefill = self.config.use_wy64_prefill,
                },
            );
        }
        return &self.guest_session.?;
    }

    fn isStopToken(self: *const Qwen4ServeEngine, tok: u32, req: Q38pRunRequest) bool {
        if (req.ignore_eos) return false;
        if (req.eos_token_id) |eos| {
            if (tok == eos) return true;
        }
        const cfg = &self.weights.config;
        for (cfg.stop_token_ids[0..cfg.stop_token_count]) |st| {
            if (tok == st) return true;
        }
        return false;
    }

    pub fn runRequest(self: *Qwen4ServeEngine, req: Q38pRunRequest) !Q38pRunOutcome {
        if (req.prompt.len == 0) return error.EmptyPrompt;
        const vocab_size = self.weights.config.vocab_size;
        for (req.prompt) |tok| {
            if (tok >= vocab_size) return error.InvalidTokenId;
        }
        const has_images = req.preprocessed_images.len > 0;
        if (!has_images and req.prompt.len >= self.config.max_context_tokens) return error.ContextLengthExceeded;

        // 1. Find best matching prefix across active session and 4 saved checkpoints (text-only requests)
        const live_lcp = if (has_images) 0 else longestCommonPrefix(self.active_tokens.items, req.prompt);
        var best_len: usize = if (!has_images and live_lcp == self.active_tokens.items.len and live_lcp > 0 and live_lcp < req.prompt.len) live_lcp else 0;
        var best_slot: ?usize = null; // null = live active session if best_len > 0

        if (!has_images) {
            for (self.prefix_slots, 0..) |sl, si| {
                if (!sl.valid or sl.tokens.items.len == 0) continue;
                const lcp = longestCommonPrefix(sl.tokens.items, req.prompt);
                // Exact checkpoint match (strictly shorter than prompt so >= 1 token is evaluated for logits!)
                if (lcp == sl.tokens.items.len and lcp < req.prompt.len and lcp > best_len) {
                    best_len = lcp;
                    best_slot = si;
                }
            }
        }

        // 2. Check GuestScope for disjoint short background requests (title/summary)
        if (self.shouldUseGuestScope(req, @max(live_lcp, best_len))) {
            const gs = try self.ensureGuestSession();
            try gs.reset();
            self.guest_requests_served += 1;
            return self.runGenerationOnSession(gs, req, 0, true);
        }

        // 3. Prepare main session (prefix cache hit or fresh reset)
        var cached_tokens: usize = 0;
        if (best_len > 0) {
            if (best_slot) |si| {
                try self.session.restorePrefixCheckpoint(si);
                self.active_tokens.clearRetainingCapacity();
                try self.active_tokens.appendSlice(self.allocator, self.prefix_slots[si].tokens.items);
                self.prefix_use_counter += 1;
                self.prefix_slots[si].last_used_seq = self.prefix_use_counter;
                self.active_slot_idx = si;
            }
            cached_tokens = best_len;
            self.prefix_reuse_hits += 1;
            self.total_cached_prompt_tokens += cached_tokens;
        } else {
            try self.session.reset();
            self.active_tokens.clearRetainingCapacity();
            self.active_slot_idx = null;
            self.prefix_reuse_misses += 1;
        }

        const outcome = try self.runGenerationOnSession(&self.session, req, cached_tokens, false);
        // Save post-generation checkpoint for text-only requests so next multi-turn hits prefix cache
        if (!has_images) {
            try self.saveActiveCheckpoint();
        }
        return outcome;
    }

    fn runGenerationOnSession(
        self: *Qwen4ServeEngine,
        sess: *qwen4.Qwen4MetalSession,
        req: Q38pRunRequest,
        cached_tokens: usize,
        is_guest: bool,
    ) !Q38pRunOutcome {
        const vocab_size = self.weights.config.vocab_size;
        const uncached = req.prompt[cached_tokens..];

        const has_penalties = req.sampling.hasPenalties();
        const use_spec = !is_guest and
            self.config.draft_mode != .none and
            req.mask == null and
            !req.return_logprobs and
            req.think_budget == null and
            !has_penalties;
        const can_use_mtp = use_spec and
            (self.config.draft_mode == .mtp or self.config.draft_mode == .cascade) and
            self.weights.mtp != null;
        const can_use_suffix = use_spec and
            (self.config.draft_mode == .suffix or self.config.draft_mode == .cascade);

        const has_images = req.preprocessed_images.len > 0;
        var encoded_imgs: std.ArrayList(qwen38.EncodedImageResult) = .empty;
        defer {
            for (encoded_imgs.items) |*ei| ei.deinit();
            encoded_imgs.deinit(self.allocator);
        }
        var img_spans: std.ArrayList(qwen38.gdn_cpu.MultimodalImageSpan) = .empty;
        defer img_spans.deinit(self.allocator);

        if (has_images) {
            if (!self.hasVision()) return error.InvalidConfig;
            try encoded_imgs.ensureTotalCapacity(self.allocator, req.preprocessed_images.len);
            try img_spans.ensureTotalCapacity(self.allocator, req.preprocessed_images.len);
            for (req.preprocessed_images) |*pre| {
                if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                    return .{
                        .stop_reason = .cancelled,
                        .cached_prompt_tokens = 0,
                        .tokens_emitted = 0,
                        .used_guest_scope = is_guest,
                    };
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

        // Prefill uncached prompt suffix (or multimodal prompt with 3D M-RoPE + ViT embeddings)
        const prefill_logits = if (has_images)
            try sess.prefillMultimodal(req.prompt, img_spans.items, can_use_mtp)
        else if (can_use_mtp)
            try sess.prefillWithMtp(uncached)
        else
            try sess.prefill(uncached);
        @memcpy(self.logits_scratch, prefill_logits);
        if (!is_guest and !has_images) {
            try self.active_tokens.appendSlice(self.allocator, uncached);
            // Save prefill boundary checkpoint so multi-turn Jinja re-renders (e.g. stripped <think> or
            // reformatted tool_calls) still get an exact prefix-cache hit on the full prior prompt!
            try self.saveActiveCheckpoint();
        }

        // Build suffix index over prompt for instant code-edit speculative matches
        self.suffix_drafter.resetAll();
        try self.suffix_drafter.appendTokens(req.prompt);

        var sampler = try generation.Sampler.init(req.sampling);
        var penalty_state = generation.TokenPenaltyState{};
        defer penalty_state.deinit(self.allocator);
        if (has_penalties) {
            try penalty_state.recordPromptTokens(self.allocator, req.prompt);
        }
        const proc_opt: ?generation.LogitProcessor = if (req.mask) |m| m.logitProcessor() else null;
        var generated: std.ArrayList(u32) = .empty;
        defer generated.deinit(self.allocator);

        var emitted: usize = 0;
        var stop_reason: generation.StopReason = .max_tokens;
        var think_forced_close = false;
        var in_think = if (req.think_budget) |tb| tb.prompt_opened_think else false;
        var think_tokens_emitted: usize = 0;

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
            ) !struct { tok: u32, lp: ?generation.TokenLogprob } {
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

        // First token sampled directly from prefill logits
        if (req.max_new_tokens > 0) {
            if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                return .{
                    .stop_reason = .cancelled,
                    .cached_prompt_tokens = cached_tokens,
                    .tokens_emitted = 0,
                    .used_guest_scope = is_guest,
                };
            }
            const first = try sampleFrom(self.allocator, &sampler, self.logits_scratch, &penalty_state, proc_opt, req.return_logprobs, req.top_logprobs);
            if (self.isStopToken(first.tok, req)) {
                return .{
                    .stop_reason = .eos,
                    .cached_prompt_tokens = cached_tokens,
                    .tokens_emitted = 0,
                    .used_guest_scope = is_guest,
                };
            }
            try req.emitter.push(first.tok, first.lp);
            try generated.append(self.allocator, first.tok);
            if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, first.tok);
            if (req.mask) |m| m.advanceToken(first.tok);
            try self.suffix_drafter.appendToken(first.tok);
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

        var pending_mtp_acc: [8]u32 = undefined;
        var pending_mtp_len: usize = 0;

        while (have_next and emitted < req.max_new_tokens) {
            if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                stop_reason = .cancelled;
                break;
            }
            if (sess.pos + 1 >= sess.scfg.max_seq) {
                stop_reason = .max_tokens;
                break;
            }

            // Think budget close injection
            if (req.think_budget) |tb| {
                if (in_think and think_tokens_emitted >= tb.max_thinking_tokens and tb.close_tokens.len > 0) {
                    in_think = false;
                    think_forced_close = true;
                    _ = try sess.decodeStep(next_tok);
                    if (!is_guest) try self.active_tokens.append(self.allocator, next_tok);
                    for (tb.close_tokens) |ct| {
                        if (emitted >= req.max_new_tokens or sess.pos + 1 >= sess.scfg.max_seq) break;
                        try req.emitter.push(ct, null);
                        try generated.append(self.allocator, ct);
                        emitted += 1;
                        self.total_tokens_emitted += 1;
                        next_tok = ct;
                        const lg = try sess.decodeStep(ct);
                        if (!is_guest) try self.active_tokens.append(self.allocator, ct);
                        @memcpy(self.logits_scratch, lg);
                    }
                    const post = try sampleFrom(self.allocator, &sampler, self.logits_scratch, &penalty_state, proc_opt, req.return_logprobs, req.top_logprobs);
                    if (self.isStopToken(post.tok, req)) {
                        stop_reason = .eos;
                        break;
                    }
                    try req.emitter.push(post.tok, post.lp);
                    try generated.append(self.allocator, post.tok);
                    if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, post.tok);
                    emitted += 1;
                    self.total_tokens_emitted += 1;
                    next_tok = post.tok;
                    continue;
                }
            }

            // Speculative decoding path (Suffix -> MTP cascade)
            const avail_ctx = sess.scfg.max_seq - sess.pos - 1;
            const avail_out = req.max_new_tokens - emitted;
            const max_k = @min(@min(avail_ctx, avail_out), sess.scfg.max_verify_tokens - 1);

            if (use_spec and max_k >= 1) {
                var draft_buf: [8]u32 = undefined;
                var draft_len: usize = 0;
                var used_suffix = false;

                // 1. Try fast zero-cost suffix match first
                if (can_use_suffix) {
                    const prop = self.suffix_drafter.propose(@min(max_k, 7));
                    if (prop.shouldUse() and prop.len >= 2 and self.spec_ctrl.allowSuffixProposal(prop.len)) {
                        const sl = prop.slice();
                        @memcpy(draft_buf[0..sl.len], sl);
                        draft_len = sl.len;
                        used_suffix = true;
                        // Flush any deferred MTP accepted rows before switching to suffix
                        if (can_use_mtp and pending_mtp_len > 0) {
                            for (0..pending_mtp_len) |ai| {
                                try sess.mtpIngestVerifiedRow(ai, pending_mtp_acc[ai]);
                            }
                            pending_mtp_len = 0;
                        }
                    }
                }

                // 2. Otherwise propose with Qwen4's native 1-layer MTP head (fused ingest + draft!)
                var mtp_pos_after_step0 = sess.mtp_pos;
                if (draft_len == 0 and can_use_mtp) {
                    const rec_k = self.spec_ctrl.recommendNonSuffixDraftK(@min(max_k, 3));
                    if (rec_k >= 1) {
                        var cur_tok = next_tok;
                        for (0..rec_k) |dk| {
                            const mtp_lg = if (dk == 0) blk: {
                                const lg = try sess.mtpIngestAndStep(pending_mtp_acc[0..pending_mtp_len], cur_tok);
                                pending_mtp_len = 0;
                                mtp_pos_after_step0 = sess.mtp_pos;
                                break :blk lg;
                            } else try sess.mtpStepChained(cur_tok);
                            const dtok = argmaxSlice(mtp_lg);
                            draft_buf[dk] = dtok;
                            draft_len = dk + 1;
                            cur_tok = dtok;
                            if (self.isStopToken(dtok, req)) break;
                        }
                    } else if (pending_mtp_len > 0) {
                        for (0..pending_mtp_len) |ai| {
                            try sess.mtpIngestVerifiedRow(ai, pending_mtp_acc[ai]);
                        }
                        pending_mtp_len = 0;
                    }
                }

                if (draft_len > 0) {
                    var verify_in: [9]u32 = undefined;
                    verify_in[0] = next_tok;
                    @memcpy(verify_in[1 .. 1 + draft_len], draft_buf[0..draft_len]);
                    const m = 1 + draft_len;

                    try sess.snapshotState();
                    const ver_lg = try sess.verifyDraftTokens(verify_in[0..m]);
                    @memcpy(self.verify_logits_scratch[0 .. m * vocab_size], ver_lg);

                    // Exact lossless verification (greedy or Leviathan stochastic)
                    const ver_out = try speculative.verifySparseStochastic(
                        self.allocator,
                        draft_buf[0..draft_len],
                        null,
                        self.verify_logits_scratch[0 .. m * vocab_size],
                        vocab_size,
                        req.sampling,
                        &sampler.rng,
                    );
                    const accepted = ver_out.accepted_count;
                    const final_tok = ver_out.next_token;
                    var hit_stop = false;

                    for (0..accepted) |di| {
                        const tok = draft_buf[di];
                        if (self.isStopToken(tok, req)) {
                            hit_stop = true;
                            break;
                        }
                        try req.emitter.push(tok, null);
                        try generated.append(self.allocator, tok);
                        try self.suffix_drafter.appendToken(tok);
                        emitted += 1;
                        self.total_tokens_emitted += 1;
                        if (emitted >= req.max_new_tokens) break;
                    }

                    self.total_spec_proposed += draft_len;
                    self.total_spec_accepted += accepted;
                    self.spec_ctrl.recordStep(draft_len, accepted, used_suffix);
                    if (used_suffix) self.suffix_drafter.recordOutcome(draft_len, accepted);

                    // Restore trunk to exact accepted count (`1 + accepted` tokens consumed: `next_tok` + `accepted` drafts)
                    const consumed = 1 + accepted;
                    try sess.restoreStateTo(consumed);
                    try self.active_tokens.appendSlice(self.allocator, verify_in[0..consumed]);

                    // Keep MTP KV position cleanly synced (defer accepted draft ingestion to next fused step!)
                    if (can_use_mtp) {
                        if (used_suffix) {
                            sess.setMtpPos(mtp_pos_after_step0);
                        } else {
                            sess.setMtpPos(mtp_pos_after_step0);
                            if (accepted > 0) {
                                @memcpy(pending_mtp_acc[0..accepted], draft_buf[0..accepted]);
                            }
                            pending_mtp_len = accepted;
                        }
                    }

                    if (hit_stop) {
                        stop_reason = .eos;
                        break;
                    }
                    if (emitted >= req.max_new_tokens) break;
                    if (self.isStopToken(final_tok, req)) {
                        stop_reason = .eos;
                        break;
                    }
                    try req.emitter.push(final_tok, null);
                    try generated.append(self.allocator, final_tok);
                    try self.suffix_drafter.appendToken(final_tok);
                    emitted += 1;
                    self.total_tokens_emitted += 1;
                    next_tok = final_tok;
                    continue;
                }
            }

            // Flush any deferred MTP accepted rows before raw M=1 fallback
            if (can_use_mtp and pending_mtp_len > 0) {
                for (0..pending_mtp_len) |ai| {
                    try sess.mtpIngestVerifiedRow(ai, pending_mtp_acc[ai]);
                }
                pending_mtp_len = 0;
            }

            // Standard M=1 decode step
            const lg = try sess.decodeStep(next_tok);
            if (!is_guest) try self.active_tokens.append(self.allocator, next_tok);
            @memcpy(self.logits_scratch, lg);

            const step = try sampleFrom(self.allocator, &sampler, self.logits_scratch, &penalty_state, proc_opt, req.return_logprobs, req.top_logprobs);
            if (self.isStopToken(step.tok, req)) {
                stop_reason = .eos;
                break;
            }
            try req.emitter.push(step.tok, step.lp);
            try generated.append(self.allocator, step.tok);
            if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, step.tok);
            if (req.mask) |m| m.advanceToken(step.tok);
            try self.suffix_drafter.appendToken(step.tok);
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

        if (!is_guest and can_use_mtp and pending_mtp_len > 0) {
            for (0..pending_mtp_len) |ai| {
                try sess.mtpIngestVerifiedRow(ai, pending_mtp_acc[ai]);
            }
            pending_mtp_len = 0;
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

fn argmaxSlice(xs: []const f32) u32 {
    var best_i: usize = 0;
    var best_v: f32 = xs[0];
    for (xs[1..], 1..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}
