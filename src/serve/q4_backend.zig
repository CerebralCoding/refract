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
pub const MAX_QWEN4_CONTEXT: usize = 1_048_576;
pub const MAX_PREFIX_SLOTS: usize = qwen4.session.MAX_PREFIX_CHECKPOINTS;

pub const Qwen4ServeConfig = struct {
    max_context_tokens: usize = DEFAULT_QWEN4_MAX_CONTEXT,
    prefill_chunk: usize = qwen4.session.DEFAULT_PREFILL_CHUNK,
    kv_precision: KvPrecision = .i8,
    draft_mode: DraftMode = .cascade,
    draft_k: usize = 1,
    dflash2_dir: ?[]const u8 = null,
    use_wy64_prefill: bool = true,
};

/// MoE-aware adaptive verify truncation for Qwen4 DFlash-2 (`K in 4..7`):
/// always drafts full block (`K=7`) in 1 GPU pass, then truncates target verify
/// to `K=4..5` when recent accepted EMA `< 2.5` (saving unique routed MoE experts)
/// and ramps up to `K=7` when `EMA >= 3.5`.
pub fn adaptiveDFlash2VerifyK(ema_accepted: f32, max_k: usize) usize {
    if (max_k == 0) return 0;
    const target_k: usize = if (ema_accepted < 2.0)
        4
    else if (ema_accepted < 2.5)
        5
    else if (ema_accepted < 3.5)
        6
    else
        7;
    return @min(max_k, target_k);
}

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
    int8_kernels: ?metal.int8_kernels.Int8KernelLib = null,
    vision_kernels: ?qwen38.Qwen38VisionKernelLib = null,
    dflash2_kernels: ?qwen38.dflash2.DFlash2KernelLib = null,
    dflash2_weights: ?qwen38.dflash2.DFlash2MetalWeights = null,
    dflash2_session: ?qwen38.dflash2.DFlash2MetalSession = null,
    dflash2_synced: bool = false,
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

        const want_dflash2 = (cfg.dflash2_dir != null) and
            (cfg.draft_mode == .dflash2 or cfg.draft_mode == .cascade);
        if (cfg.draft_mode == .dflash2 and cfg.dflash2_dir == null) {
            return error.InvalidConfig;
        }

        var photon_kernels: ?metal.PhotonKernelLib = null;
        errdefer if (photon_kernels) |*pk| pk.deinit();
        var int8_kernels: ?metal.int8_kernels.Int8KernelLib = null;
        errdefer if (int8_kernels) |*ik| ik.deinit();
        var vision_kernels: ?qwen38.Qwen38VisionKernelLib = null;
        errdefer if (vision_kernels) |*vk| vk.deinit();
        var dflash2_kernels: ?qwen38.dflash2.DFlash2KernelLib = null;
        errdefer if (dflash2_kernels) |*dk| dk.deinit();
        var dflash2_weights: ?qwen38.dflash2.DFlash2MetalWeights = null;
        errdefer if (dflash2_weights) |*dw| dw.deinit();

        if (weights.vision != null or want_dflash2) {
            photon_kernels = try metal.PhotonKernelLib.init(device);
        }
        if (weights.vision != null) {
            vision_kernels = try qwen38.Qwen38VisionKernelLib.init(device);
        }
        if (want_dflash2) {
            int8_kernels = try metal.int8_kernels.Int8KernelLib.init(device);
            dflash2_kernels = try qwen38.dflash2.DFlash2KernelLib.init(device);
            var dw = try qwen38.dflash2.DFlash2MetalWeights.loadFromSafetensorsDir(
                allocator,
                io,
                device,
                cfg.dflash2_dir.?,
                .i8,
                .private,
            );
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

        const max_verify: usize = 8;
        const vocab_size = weights.config.vocab_size;

        const logits_scratch = try allocator.alloc(f32, vocab_size);
        errdefer allocator.free(logits_scratch);

        var suffix_drafter = try suffix_draft.AdaptiveSuffixDrafter.init(allocator, .{
            .max_draft = if (want_dflash2) 7 else 3,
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
            .photon_kernels = photon_kernels,
            .int8_kernels = int8_kernels,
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

        if (want_dflash2) {
            self.dflash2_session = try qwen38.dflash2.DFlash2MetalSession.init(
                allocator,
                device,
                &self.photon_kernels.?,
                &self.qwen38_kernels,
                &self.int8_kernels.?,
                &self.dflash2_kernels.?,
                &self.dflash2_weights.?,
                .{
                    .max_ctx_chunk = 256,
                    .allocate_logits_buffer = true,
                },
            );
        }

        return self;
    }

    /// Attaches pre-loaded/synthetic DFlash-2 Metal weights to an initialized engine (transfers ownership of `dw`).
    pub fn attachDFlash2Weights(
        self: *Qwen4ServeEngine,
        dw: qwen38.dflash2.DFlash2MetalWeights,
        draft_mode: DraftMode,
    ) !void {
        if (dw.config.hidden_size != self.weights.config.hidden_size or
            dw.config.vocab_size != self.weights.config.vocab_size)
        {
            return error.InvalidConfig;
        }
        if (self.photon_kernels == null) {
            self.photon_kernels = try metal.PhotonKernelLib.init(self.device);
        }
        if (self.int8_kernels == null) {
            self.int8_kernels = try metal.int8_kernels.Int8KernelLib.init(self.device);
        }
        if (self.dflash2_kernels == null) {
            self.dflash2_kernels = try qwen38.dflash2.DFlash2KernelLib.init(self.device);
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
            &self.int8_kernels.?,
            &self.dflash2_kernels.?,
            &self.dflash2_weights.?,
            .{
                .max_ctx_chunk = 256,
                .allocate_logits_buffer = true,
            },
        );
        self.config.draft_mode = draft_mode;
        self.dflash2_synced = (self.session.pos == 0);
    }

    pub fn destroy(self: *Qwen4ServeEngine) void {
        if (self.dflash2_session) |*ds| ds.deinit();
        if (self.guest_session) |*gs| gs.deinit();
        self.session.deinit();
        for (&self.prefix_slots) |*sl| sl.tokens.deinit(self.allocator);
        self.active_tokens.deinit(self.allocator);
        self.suffix_drafter.deinit();
        self.allocator.free(self.logits_scratch);
        if (self.dflash2_weights) |*dw| dw.deinit();
        if (self.dflash2_kernels) |*dk| dk.deinit();
        self.weights.deinit();
        if (self.vision_kernels) |*vk| vk.deinit();
        if (self.int8_kernels) |*ik| ik.deinit();
        if (self.photon_kernels) |*pk| pk.deinit();
        self.qwen38_kernels.deinit();
        self.qwen4_kernels.deinit();
        self.allocator.destroy(self);
    }

    pub fn quantName(self: *const Qwen4ServeEngine) []const u8 {
        _ = self;
        return "hint8+hint4l-moe";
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

    fn invalidateAllPrefixSlots(self: *Qwen4ServeEngine) void {
        for (&self.prefix_slots) |*sl| {
            sl.tokens.clearRetainingCapacity();
            sl.valid = false;
            sl.last_used_seq = 0;
        }
        self.active_slot_idx = null;
    }

    fn invalidateDeeperPrefixSlots(self: *Qwen4ServeEngine, max_keep_pos: usize) void {
        for (&self.prefix_slots) |*sl| {
            if (sl.valid and sl.tokens.items.len > max_keep_pos) {
                sl.tokens.clearRetainingCapacity();
                sl.valid = false;
                sl.last_used_seq = 0;
            }
        }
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

    fn saveActiveCheckpoint(self: *Qwen4ServeEngine) !void {
        if (self.active_tokens.items.len == 0) return;
        if (self.findExactPrefixSlot(self.active_tokens.items)) |existing_idx| {
            self.prefix_use_counter += 1;
            self.prefix_slots[existing_idx].last_used_seq = self.prefix_use_counter;
            self.active_slot_idx = existing_idx;
            return;
        }
        const slot_idx = self.selectSlotForSave();
        try self.session.savePrefixCheckpoint(slot_idx);
        if (self.dflash2_session) |*df| {
            if (self.dflash2_synced and df.ctx_len == self.active_tokens.items.len) {
                _ = try df.savePrefixCheckpointAt(slot_idx);
            }
        }
        const sl = &self.prefix_slots[slot_idx];
        sl.tokens.clearRetainingCapacity();
        try sl.tokens.appendSlice(self.allocator, self.active_tokens.items);
        sl.valid = true;
        self.prefix_use_counter += 1;
        sl.last_used_seq = self.prefix_use_counter;
        self.active_slot_idx = slot_idx;
    }

    fn shouldUseGuestScope(self: *const Qwen4ServeEngine, req: Q38pRunRequest) bool {
        if (req.preprocessed_images.len > 0) return false;
        const main_len = self.longestValidMainPrefixLen();
        if (main_len < q38p_backend.GUEST_MIN_MAIN_PREFIX) return false;
        const guest_cap = @min(q38p_backend.GUEST_SESSION_MAX_SEQ, self.config.max_context_tokens);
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
                @min(q38p_backend.GUEST_SESSION_MAX_SEQ, self.config.max_context_tokens),
            );
            self.guest_session = try qwen4.Qwen4MetalSession.init(
                self.allocator,
                self.device,
                &self.qwen4_kernels,
                &self.qwen38_kernels,
                &self.weights,
                .{
                    .max_seq = guest_max_seq,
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
        return self.runRequestWithShadow(req, null, "");
    }

    pub fn runRequestWithShadow(
        self: *Qwen4ServeEngine,
        req: Q38pRunRequest,
        shadow_tok: ?*const model.Tokenizer,
        shadow_text: []const u8,
    ) !Q38pRunOutcome {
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
            self.guest_requests_served += 1;
            return self.runGenerationOnSession(gs, req, 0, true, null, "");
        }

        // 2. Find best matching prefix across active session and 4 saved checkpoints (text-only requests)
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

        // 3. Prepare main session (prefix cache hit or fresh reset)
        var cached_tokens: usize = 0;
        if (best_len > 0) {
            if (best_slot) |si| {
                try self.session.restorePrefixCheckpoint(si);
                self.invalidateDeeperPrefixSlots(best_len);
                self.active_tokens.clearRetainingCapacity();
                try self.active_tokens.appendSlice(self.allocator, self.prefix_slots[si].tokens.items);
                self.prefix_use_counter += 1;
                self.prefix_slots[si].last_used_seq = self.prefix_use_counter;
                self.active_slot_idx = si;
                if (self.dflash2_session) |*df| {
                    if (df.prefixCheckpointPosAt(si) == self.prefix_slots[si].tokens.items.len) {
                        try df.restorePrefixCheckpointAt(si);
                        self.dflash2_synced = true;
                    } else {
                        df.reset();
                        self.dflash2_synced = false;
                    }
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
            self.invalidateAllPrefixSlots();
            if (self.dflash2_session) |*df| df.reset();
            self.dflash2_synced = (!has_images and self.dflash2_session != null);
            self.prefix_reuse_misses += 1;
        }

        return self.runGenerationOnSession(&self.session, req, cached_tokens, false, shadow_tok, shadow_text);
    }

    fn runGenerationOnSession(
        self: *Qwen4ServeEngine,
        sess: *qwen4.Qwen4MetalSession,
        req: Q38pRunRequest,
        cached_tokens: usize,
        is_guest: bool,
        shadow_tok: ?*const model.Tokenizer,
        shadow_text: []const u8,
    ) !Q38pRunOutcome {
        const vocab_size = self.weights.config.vocab_size;
        const uncached = req.prompt[cached_tokens..];

        if (!is_guest) {
            self.spec_ctrl.reset();
        }

        const has_penalties = req.sampling.hasPenalties();
        const has_images = req.preprocessed_images.len > 0;
        const use_spec = !is_guest and
            self.config.draft_mode != .none and
            req.mask == null and
            !req.return_logprobs and
            req.think_budget == null;
        const df_opt: ?*qwen38.dflash2.DFlash2MetalSession = if (!is_guest and self.dflash2_session != null and
            (self.config.draft_mode == .dflash2 or self.config.draft_mode == .cascade))
            &self.dflash2_session.?
        else
            null;
        if (has_images) {
            if (df_opt) |df| {
                df.reset();
                self.dflash2_synced = true;
            }
        }
        const keep_dflash2_synced = df_opt != null and self.dflash2_synced;
        const can_use_dflash2 = use_spec and keep_dflash2_synced;
        const keep_mtp_synced = !is_guest and
            self.weights.mtp != null and
            df_opt == null and
            (self.config.draft_mode == .mtp or self.config.draft_mode == .cascade);
        const can_use_mtp = use_spec and keep_mtp_synced;
        const can_use_suffix = use_spec and
            (self.config.draft_mode == .suffix or self.config.draft_mode == .cascade);

        if (keep_dflash2_synced) {
            const df = df_opt.?;
            const tids = df.weights.config.targetLayers();
            var tap_u16: [qwen4.session.MAX_TAP_LAYERS]u16 = undefined;
            for (tids, 0..) |tid, ti| tap_u16[ti] = @intCast(tid);
            try sess.setHiddenTapLayers(tap_u16[0..tids.len]);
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
        if (has_images) {
            const prefill_logits = try sess.prefillMultimodalWithDFlash2(
                req.prompt,
                img_spans.items,
                keep_mtp_synced,
                if (keep_dflash2_synced) df_opt else null,
            );
            @memcpy(self.logits_scratch, prefill_logits);
        } else if (keep_dflash2_synced) {
            const df = df_opt.?;
            const df_win_start: usize = if (uncached.len > df.ring_cap) uncached.len - df.ring_cap else 0;
            var off: usize = 0;
            while (off < uncached.len) {
                const take = @min(sess.scfg.max_prefill_chunk, uncached.len - off);
                const next_off = off + take;
                const is_last = (next_off == uncached.len);
                const lg_opt = try sess.prefillChunk(uncached[off..next_off], is_last, false);
                if (next_off <= df_win_start) {
                    df.advanceContextLen(take);
                } else if (off < df_win_start) {
                    const skip_in_chunk = df_win_start - off;
                    df.advanceContextLen(skip_in_chunk);
                    const keep_tail = take - skip_in_chunk;
                    const tap_tail = sess.tappedHiddenTailRange(keep_tail) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_tail, keep_tail, false);
                } else {
                    const tap_range = sess.tappedHiddenRange(take) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, take, false);
                }
                if (is_last) {
                    @memcpy(self.logits_scratch, lg_opt.?);
                }
                off = next_off;
            }
        } else {
            const prefill_logits = if (keep_mtp_synced)
                try sess.prefillWithMtp(uncached)
            else
                try sess.prefill(uncached);
            @memcpy(self.logits_scratch, prefill_logits);
        }
        if (!is_guest and !has_images) {
            try self.active_tokens.appendSlice(self.allocator, uncached);
            // Save prefill boundary checkpoint so multi-turn Jinja re-renders (e.g. stripped <think> or
            // reformatted tool_calls) still get an exact prefix-cache hit on the full prior prompt!
            try self.saveActiveCheckpoint();
        }

        // Maintain cross-turn suffix history & optional diff/JSON shadow views only when suffix drafting is active.
        if (can_use_suffix) {
            try self.suffix_drafter.startNewTurn();
            if (shadow_tok) |tok| {
                if (shadow_text.len > 0) {
                    try self.suffix_drafter.indexShadowDiffLines(tok, shadow_text);
                    try self.suffix_drafter.indexShadowJsonEscaped(tok, shadow_text);
                }
            }
            try self.suffix_drafter.appendTokens(req.prompt);
        }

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
            if (can_use_suffix) try self.suffix_drafter.appendToken(first.tok);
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

        var mtp_sparse_tmp: std.ArrayList(speculative.SparseProb) = .empty;
        defer mtp_sparse_tmp.deinit(self.allocator);
        var mtp_dist_ids: [8]std.ArrayList(u32) = @splat(.empty);
        var mtp_dist_probs: [8]std.ArrayList(f64) = @splat(.empty);
        defer {
            for (&mtp_dist_ids) |*l| l.deinit(self.allocator);
            for (&mtp_dist_probs) |*l| l.deinit(self.allocator);
        }

        const pen_row: []f32 = if (use_spec and has_penalties)
            try self.allocator.alloc(f32, vocab_size)
        else
            &.{};
        defer if (pen_row.len > 0) self.allocator.free(pen_row);

        var pending_mtp_acc: [8]u32 = undefined;
        var pending_mtp_len: usize = 0;
        var have_verify_hyper: bool = false;

        var lm_head_view: qwen38.gdn_metal.MetalLinearWeight = undefined;
        const target_shared: ?qwen38.dflash2.TargetSharedRef = if (can_use_dflash2)
            try sess.sharedDFlash2Ref(&lm_head_view)
        else
            null;
        var df_ema_acc: f32 = 3.5;
        var pending_df_ingest_n: usize = 0;
        // Declared after `defer sess.setHiddenTapLayers(&.{})` so LIFO flushes pending taps
        // into DFlash-2 before disabling taps — keeping `df.ctx_len == active_tokens.items.len`!
        defer if (pending_df_ingest_n > 0) {
            if (df_opt) |df| {
                if (sess.tappedHiddenRange(pending_df_ingest_n)) |tap_range| {
                    df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false) catch {
                        self.dflash2_synced = false;
                    };
                } else {
                    self.dflash2_synced = false;
                }
            }
            pending_df_ingest_n = 0;
        };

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
                    if (keep_dflash2_synced and pending_df_ingest_n > 0) {
                        const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                        try df_opt.?.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                        pending_df_ingest_n = 0;
                    }
                    if (keep_mtp_synced and pending_mtp_len > 0) {
                        for (0..pending_mtp_len) |ai| {
                            try sess.mtpIngestVerifiedRow(ai, pending_mtp_acc[ai]);
                        }
                        pending_mtp_len = 0;
                    }
                    _ = if (keep_mtp_synced)
                        try sess.prefillWithMtp(&.{next_tok})
                    else
                        try sess.decodeStep(next_tok);
                    if (keep_dflash2_synced) {
                        const tap_range = sess.tappedHiddenRange(1) orelse return error.InvalidConfig;
                        try df_opt.?.ingestTargetContextGpu(tap_range, 1, false);
                    }
                    if (keep_mtp_synced) have_verify_hyper = false;
                    if (!is_guest and !has_images) try self.active_tokens.append(self.allocator, next_tok);
                    for (tb.close_tokens) |ct| {
                        if (emitted >= req.max_new_tokens or sess.pos + 1 >= sess.scfg.max_seq) break;
                        try req.emitter.push(ct, null);
                        try generated.append(self.allocator, ct);
                        emitted += 1;
                        self.total_tokens_emitted += 1;
                        next_tok = ct;
                        const lg = if (keep_mtp_synced)
                            try sess.prefillWithMtp(&.{ct})
                        else
                            try sess.decodeStep(ct);
                        if (keep_dflash2_synced) {
                            const tap_range = sess.tappedHiddenRange(1) orelse return error.InvalidConfig;
                            try df_opt.?.ingestTargetContextGpu(tap_range, 1, false);
                        }
                        if (keep_mtp_synced) have_verify_hyper = false;
                        if (!is_guest and !has_images) try self.active_tokens.append(self.allocator, ct);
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

            // Speculative decoding path (Suffix -> DFlash-2 or Suffix -> MTP cascade)
            const avail_ctx = sess.scfg.max_seq - sess.pos - 1;
            const avail_out = req.max_new_tokens - emitted;
            const max_k = @min(@min(avail_ctx, avail_out), sess.scfg.max_verify_tokens - 1);

            if (use_spec and max_k >= 1) {
                var draft_buf: [8]u32 = undefined;
                var mtp_sparse_dists: [8]speculative.SparseDraftDist = undefined;
                var df_sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                var step_df_res: qwen38.dflash2.DFlash2DraftResult = .{};
                var draft_len: usize = 0;
                var used_suffix = false;
                var used_dflash2 = false;
                var mtp_pos_after_step0 = sess.mtp_pos;

                // 1. Try fast zero-cost suffix match first (up to K=7 with DFlash-2, K=3 with MTP)
                if (can_use_suffix) {
                    const max_suf_k: usize = if (can_use_dflash2) @min(max_k, 7) else @min(max_k, 3);
                    const prop = self.suffix_drafter.propose(max_suf_k);
                    if (prop.shouldUse() and prop.len >= 2 and self.spec_ctrl.allowSuffixProposal(prop.len)) {
                        const sl = prop.slice();
                        @memcpy(draft_buf[0..sl.len], sl);
                        draft_len = sl.len;
                        used_suffix = true;
                        // Flush deferred DFlash-2 taps before `verifyDraftTokens` overwrites `tap_hidden_buf`!
                        if (keep_dflash2_synced and pending_df_ingest_n > 0) {
                            const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                            try df_opt.?.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                            pending_df_ingest_n = 0;
                        }
                        // Ingest deferred accepted rows + `(H_{pos-1}, next_tok)` BEFORE `verifyDraftTokens`
                        // overwrites `verify_pre_mixer_hyper` and `last_pre_mixer_hyper`.
                        if (keep_mtp_synced) {
                            if (have_verify_hyper) {
                                for (0..pending_mtp_len) |ai| {
                                    try sess.mtpIngestVerifiedRow(ai, pending_mtp_acc[ai]);
                                }
                                try sess.mtpIngestVerifiedRow(pending_mtp_len, next_tok);
                                pending_mtp_len = 0;
                            } else {
                                std.debug.assert(pending_mtp_len == 0);
                                _ = try sess.mtpIngestAndStep(&.{}, next_tok);
                            }
                            mtp_pos_after_step0 = sess.mtp_pos;
                        }
                    }
                }

                // 2a. Tier-2 DFlash-2 (fused post-verify tap ingest + single-pass B=8 draft + MoE-aware adaptive truncation!)
                if (draft_len == 0 and can_use_dflash2) {
                    const df = df_opt.?;
                    const greedy = req.sampling.mode == .greedy;
                    if (pending_df_ingest_n > 0) {
                        const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                        const df_ctx_before = df.ctx_len;
                        errdefer if (df.ctx_len != df_ctx_before) {
                            pending_df_ingest_n = 0;
                        };
                        step_df_res = try df.ingestAndDraftStep(
                            tap_range,
                            pending_df_ingest_n,
                            next_tok,
                            target_shared.?,
                            if (greedy) null else req.sampling,
                            if (greedy) null else &sampler.rng,
                        );
                        pending_df_ingest_n = 0;
                    } else {
                        step_df_res = try df.draftStep(
                            next_tok,
                            target_shared.?,
                            if (greedy) null else req.sampling,
                            if (greedy) null else &sampler.rng,
                        );
                    }
                    const k_cap = if (self.config.draft_k > 1) @min(max_k, self.config.draft_k) else max_k;
                    const k_adapt = adaptiveDFlash2VerifyK(df_ema_acc, k_cap);
                    draft_len = @min(step_df_res.len, k_adapt);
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
                    }
                }

                // 2b. Otherwise propose with Qwen4's native 1-layer MTP head (fused ingest + draft!)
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

                            const eff_mtp_lg: []const f32 = if (has_penalties and hasActivePenaltyEntries(&penalty_state, req.sampling)) blk: {
                                @memcpy(pen_row, mtp_lg);
                                penalty_state.applyInPlace(req.sampling, pen_row);
                                break :blk pen_row;
                            } else mtp_lg;

                            const dtok: u32 = if (req.sampling.mode == .stochastic) blk: {
                                const sampled = try sampleMtpDraftDist(
                                    self.allocator,
                                    eff_mtp_lg,
                                    req.sampling,
                                    &sampler.rng,
                                    &mtp_sparse_tmp,
                                    &mtp_dist_ids[dk],
                                    &mtp_dist_probs[dk],
                                );
                                mtp_sparse_dists[dk] = sampled.dist;
                                break :blk sampled.tok;
                            } else try generation.sampleGreedy(eff_mtp_lg);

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

                    // Exact lossless verification (GPU argmax / GPU Split-V Top-K with optional GPU penalties,
                    // eliminating up to 8 MB CPU logit scans per step!)
                    const sparse_dists_opt: ?[]const speculative.SparseDraftDist = if (used_dflash2 and req.sampling.mode == .stochastic and step_df_res.top_k > 0)
                        df_sparse_dists[0..draft_len]
                    else if (!used_suffix and !used_dflash2 and req.sampling.mode == .stochastic)
                        mtp_sparse_dists[0..draft_len]
                    else
                        null;

                    const can_gpu_greedy = (req.sampling.mode == .greedy and !has_penalties);
                    const gpu_topk_k: usize = if (req.sampling.mode == .stochastic)
                        (req.sampling.top_k orelse 0)
                    else
                        0;
                    const gpu_pen_active = has_penalties and hasActivePenaltyEntries(&penalty_state, req.sampling);
                    const can_gpu_topk = (gpu_topk_k >= 2 and gpu_topk_k <= qwen4.metal_kernels.TOPK_SPLITV_MAX_K and
                        (!gpu_pen_active or ((if (req.sampling.repetition_penalty != 1.0) penalty_state.prompt_seen.count() else 0) +
                            penalty_state.generated_counts.count() <= qwen4.session.MAX_GPU_PENALTY_BASE)));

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
                    } else if (can_gpu_topk) blk: {
                        var base_pen_list: std.ArrayList(qwen4.metal_kernels.PenEntry) = .empty;
                        defer base_pen_list.deinit(self.allocator);
                        var draft_pen_buf: [qwen4.session.MAX_GPU_PENALTY_DRAFT]qwen4.metal_kernels.DraftPenEntry = undefined;
                        var draft_pen_len: usize = 0;

                        const pen_spec_opt: ?qwen4.session.VerifyPenaltySpec = if (has_penalties) pblk: {
                            try packVerifyPenalties(
                                self.allocator,
                                &penalty_state,
                                req.sampling,
                                draft_buf[0..draft_len],
                                m,
                                &base_pen_list,
                                &draft_pen_buf,
                                &draft_pen_len,
                            );
                            break :pblk .{
                                .base_entries = base_pen_list.items,
                                .draft_entries = draft_pen_buf[0..draft_pen_len],
                                .rep_penalty = req.sampling.repetition_penalty,
                                .pres_penalty = req.sampling.presence_penalty,
                                .freq_penalty = req.sampling.frequency_penalty,
                            };
                        } else null;

                        const tk_res = try sess.verifyDraftTokensTopK(verify_in[0..m], gpu_topk_k, pen_spec_opt);
                        const out_v = try speculative.verifySparseStochasticFromTopK(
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
                        if (has_penalties) {
                            for (0..out_v.accepted_count) |ai| {
                                try penalty_state.recordGeneratedToken(self.allocator, draft_buf[ai]);
                            }
                        }
                        break :blk out_v;
                    } else blk: {
                        const ver_lg = try sess.verifyDraftTokens(verify_in[0..m]);
                        if (has_penalties) {
                            if (req.sampling.mode == .greedy) {
                                break :blk try verifyGreedyWithPenalties(
                                    self.allocator,
                                    draft_buf[0..draft_len],
                                    ver_lg,
                                    vocab_size,
                                    req.sampling,
                                    &penalty_state,
                                    pen_row,
                                );
                            } else {
                                break :blk try verifySparseStochasticWithPenalties(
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
                            }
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
                    var hit_stop = false;

                    for (0..accepted) |di| {
                        const tok = draft_buf[di];
                        if (self.isStopToken(tok, req)) {
                            hit_stop = true;
                            break;
                        }
                        try req.emitter.push(tok, null);
                        try generated.append(self.allocator, tok);
                        if (can_use_suffix) try self.suffix_drafter.appendToken(tok);
                        emitted += 1;
                        self.total_tokens_emitted += 1;
                        if (emitted >= req.max_new_tokens) break;
                    }

                    self.total_spec_proposed += draft_len;
                    self.total_spec_accepted += accepted;
                    self.spec_ctrl.recordStep(draft_len, accepted, used_suffix);
                    if (used_suffix) self.suffix_drafter.recordOutcome(draft_len, accepted);
                    if (used_dflash2) {
                        df_ema_acc = 0.75 * df_ema_acc + 0.25 * @as(f32, @floatFromInt(accepted));
                    }

                    // Restore trunk to exact accepted count (`1 + accepted` tokens consumed: `next_tok` + `accepted` drafts)
                    const consumed = 1 + accepted;
                    try sess.restoreStateTo(consumed);
                    if (!is_guest and !has_images) {
                        try self.active_tokens.appendSlice(self.allocator, verify_in[0..consumed]);
                    }
                    if (keep_dflash2_synced) {
                        pending_df_ingest_n = consumed;
                    }

                    // Keep MTP KV position cleanly synced for BOTH MTP and Suffix verify steps:
                    // `(H_{N-1}, verify_in[0])` is already at `mtp_pos_after_step0 - 1`, and
                    // `verify_pre_mixer_hyper[0..accepted]` pairs with `draft_buf[0..accepted]` (`verify_in[1..consumed]`).
                    if (keep_mtp_synced) {
                        sess.setMtpPos(mtp_pos_after_step0);
                        if (accepted > 0) {
                            @memcpy(pending_mtp_acc[0..accepted], draft_buf[0..accepted]);
                        }
                        pending_mtp_len = accepted;
                        have_verify_hyper = true;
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
                    if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, final_tok);
                    if (can_use_suffix) try self.suffix_drafter.appendToken(final_tok);
                    emitted += 1;
                    self.total_tokens_emitted += 1;
                    next_tok = final_tok;
                    continue;
                }
            }

            // Flush any deferred DFlash-2 taps or MTP accepted rows before M=1 fallback
            if (keep_dflash2_synced and pending_df_ingest_n > 0) {
                const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                try df_opt.?.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                pending_df_ingest_n = 0;
            }
            if (keep_mtp_synced and pending_mtp_len > 0) {
                for (0..pending_mtp_len) |ai| {
                    try sess.mtpIngestVerifiedRow(ai, pending_mtp_acc[ai]);
                }
                pending_mtp_len = 0;
            }

            // Standard M=1 decode step (keeps MTP KV synced in the same command buffer when `keep_mtp_synced`)
            const lg = if (keep_mtp_synced)
                try sess.prefillWithMtp(&.{next_tok})
            else
                try sess.decodeStep(next_tok);
            if (keep_dflash2_synced) {
                const tap_range = sess.tappedHiddenRange(1) orelse return error.InvalidConfig;
                try df_opt.?.ingestTargetContextGpu(tap_range, 1, false);
            }
            if (keep_mtp_synced) have_verify_hyper = false;
            if (!is_guest and !has_images) try self.active_tokens.append(self.allocator, next_tok);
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
            if (can_use_suffix) try self.suffix_drafter.appendToken(step.tok);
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

        if (keep_mtp_synced and pending_mtp_len > 0) {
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

pub const SampledDraftDist = struct {
    tok: u32,
    dist: speculative.SparseDraftDist,
};

/// Extracts the exact filtered (or unfiltered temperature softmax) draft distribution from `logits`,
/// samples a draft token from it, and returns the matching `SparseDraftDist` for lossless Leviathan verification.
pub fn sampleMtpDraftDist(
    allocator: std.mem.Allocator,
    logits: []const f32,
    cfg: generation.SamplingConfig,
    rng: *generation.SplitMix64,
    sparse_tmp: *std.ArrayList(speculative.SparseProb),
    ids_out: *std.ArrayList(u32),
    probs_out: *std.ArrayList(f64),
) speculative.SpeculativeError!SampledDraftDist {
    ids_out.clearRetainingCapacity();
    probs_out.clearRetainingCapacity();

    const needs_filter = cfg.top_k != null or cfg.top_p < 1.0 or cfg.min_p > 0.0;
    if (needs_filter) {
        try speculative.extractFilteredSupport(allocator, logits, cfg, sparse_tmp);
        const n = sparse_tmp.items.len;
        try ids_out.ensureTotalCapacity(allocator, n);
        try probs_out.ensureTotalCapacity(allocator, n);
        for (sparse_tmp.items) |sp| {
            ids_out.appendAssumeCapacity(sp.idx);
            probs_out.appendAssumeCapacity(sp.p);
        }
        const tok = speculative.sampleFromSparse(sparse_tmp.items, rng.nextUnitF64());
        return .{
            .tok = tok,
            .dist = .{ .ids = ids_out.items, .probs = probs_out.items },
        };
    }

    if (logits.len == 0) return error.EmptyLogits;
    try cfg.validate();
    const inv_temp: f64 = 1.0 / @as(f64, @floatCast(cfg.temperature));

    var max_logit: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        if (v > max_logit) max_logit = v;
    }
    const max_f64: f64 = @floatCast(max_logit);

    try ids_out.ensureTotalCapacity(allocator, logits.len);
    try probs_out.ensureTotalCapacity(allocator, logits.len);
    var sum_exp: f64 = 0.0;
    for (logits, 0..) |v, idx| {
        const e = @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
        ids_out.appendAssumeCapacity(@intCast(idx));
        probs_out.appendAssumeCapacity(e);
        sum_exp += e;
    }
    if (sum_exp <= 0.0 or !std.math.isFinite(sum_exp)) return error.NonFiniteLogits;
    const inv_sum = 1.0 / sum_exp;
    const u = rng.nextUnitF64();
    var cum: f64 = 0.0;
    var chosen: u32 = 0;
    var picked = false;
    for (probs_out.items, 0..) |*p, idx| {
        const norm_p = p.* * inv_sum;
        p.* = norm_p;
        if (norm_p > 0.0) {
            if (!picked) {
                chosen = @intCast(idx);
                cum += norm_p;
                if (u < cum) picked = true;
            }
        }
    }
    return .{
        .tok = chosen,
        .dist = .{ .ids = ids_out.items, .probs = probs_out.items },
    };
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

fn packVerifyPenalties(
    allocator: std.mem.Allocator,
    penalty_state: *const generation.TokenPenaltyState,
    cfg: generation.SamplingConfig,
    draft_tokens: []const u32,
    m: usize,
    base_out: *std.ArrayList(qwen4.metal_kernels.PenEntry),
    draft_out: *[qwen4.session.MAX_GPU_PENALTY_DRAFT]qwen4.metal_kernels.DraftPenEntry,
    draft_len_out: *usize,
) !void {
    const do_rep = cfg.repetition_penalty != 1.0;
    const do_pres = cfg.presence_penalty != 0.0;
    const do_freq = cfg.frequency_penalty != 0.0;
    draft_len_out.* = 0;
    if (!do_rep and !do_pres and !do_freq) return;

    var uniq_draft: [8]u32 = undefined;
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
                draft_out[draft_len_out.*] = .{
                    .row = @intCast(row),
                    .token_id = dtok,
                    .count_and_prompt = in_p | @min(cnt, 0x7fff_ffff),
                };
                draft_len_out.* += 1;
            }
        }
    }
}
