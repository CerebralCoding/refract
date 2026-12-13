const std = @import("std");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const json_mask = @import("json_mask.zig");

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

const PrefixSlot = struct {
    tokens: std.ArrayList(u32) = .empty,
    valid: bool = false,
    df_valid: bool = false,
    last_used_seq: u64 = 0,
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
        const snap_cap = @min(@as(usize, 64), max_margin_cap);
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
    verify_checksum: bool = true,
    load_vision: bool = true,
    vision_resize: ?qwen38.SmartResizeOptions = null,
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

    pub fn push(self: TokenEmitter, tok: u32, lp: ?generation.TokenLogprob) !void {
        return self.push_fn(self.ctx, tok, lp);
    }
};

pub const Q38pRunRequest = struct {
    prompt: []const u32,
    preprocessed_images: []const qwen38.PreprocessedImage = &.{},
    max_new_tokens: usize,
    sampling: generation.SamplingConfig,
    eos_token_id: ?u32 = null,
    ignore_eos: bool = false,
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

    // Live telemetry counters (updated on the single dedicated GPU worker thread).
    prefix_reuse_hits: u64 = 0,
    prefix_reuse_misses: u64 = 0,
    total_cached_prompt_tokens: u64 = 0,
    total_spec_proposed: u64 = 0,
    total_spec_accepted: u64 = 0,
    total_tokens_emitted: u64 = 0,
    guest_requests_served: u64 = 0,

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

        var qwen38_kernels = try qwen38.Qwen38KernelLib.init(device);
        errdefer if (!transferred) qwen38_kernels.deinit();

        var int8_kernels: ?Int8KernelLib = try Int8KernelLib.init(device);
        errdefer if (!transferred) {
            if (int8_kernels) |*ik| ik.deinit();
        };

        const want_embedded_drafter = (config.dflash2_dir == null) and
            (if (config.draft_mode_explicit)
                (config.draft_mode == .dflash2 or config.draft_mode == .cascade)
            else
                (config.draft_mode == .none or config.draft_mode == .dflash2 or config.draft_mode == .cascade));

        var loaded = try qwen38.loadQ38pToMetal(allocator, io, device, model_path, .{
            .verify_checksum = config.verify_checksum,
            .load_hybrid_coarse = (config.mode == .photon),
            .load_mtp = (config.draft_mode == .mtp),
            .load_vision = config.load_vision,
            .load_drafter = want_embedded_drafter,
        });
        errdefer if (!transferred) loaded.deinit();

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
        resolved_cfg.draft_k = @max(@as(usize, 1), @min(config.draft_k, @as(usize, 7)));
        if (!config.draft_mode_explicit and
            config.draft_mode == .none and
            config.dflash2_dir == null and
            loaded.dflash2_weights != null)
        {
            resolved_cfg.draft_mode = .cascade;
        }

        self.* = .{
            .allocator = allocator,
            .device = device,
            .photon_kernels = photon_kernels,
            .config = resolved_cfg,
            .qwen38_kernels = qwen38_kernels,
            .int8_kernels = int8_kernels,
            .loaded = loaded,
            .w8a8_active = w8a8_active,
        };
        transferred = true;
        errdefer self.deinitInner();

        if (self.loaded.vision_weights != null) {
            self.vision_kernels = try qwen38.Qwen38VisionKernelLib.init(device);
        }

        const max_verify: usize = switch (resolved_cfg.draft_mode) {
            .none => 1,
            .suffix, .dflash2, .cascade => 16,
            .mtp, .external => 8,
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
            },
            .suffix => {
                self.suffix_drafter = try generation.AdaptiveSuffixDrafter.init(allocator, .{ .max_draft = 15 });
            },
            .dflash2 => {
                self.dflash2_kernels = try qwen38.dflash2.DFlash2KernelLib.init(device);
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
            },
            .cascade => {
                self.suffix_drafter = try generation.AdaptiveSuffixDrafter.init(allocator, .{ .max_draft = 15 });
                self.dflash2_kernels = try qwen38.dflash2.DFlash2KernelLib.init(device);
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
            },
            .external => return error.InvalidConfig,
        }

        return self;
    }

    fn deinitInner(self: *Q38pServeEngine) void {
        for (&self.prefix_slots) |*slot| {
            slot.tokens.deinit(self.allocator);
        }
        self.committed_tokens.deinit(self.allocator);
        if (self.guest_suffix_drafter) |*s| s.deinit();
        if (self.guest_dflash2_session) |*s| s.deinit();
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
        for (&self.prefix_slots) |*slot| {
            slot.tokens.clearRetainingCapacity();
            slot.valid = false;
            slot.df_valid = false;
            slot.last_used_seq = 0;
        }
    }

    fn invalidateDeeperPrefixSlots(self: *Q38pServeEngine, max_keep_pos: usize) void {
        for (&self.prefix_slots) |*slot| {
            if (slot.valid and slot.tokens.items.len > max_keep_pos) {
                slot.tokens.clearRetainingCapacity();
                slot.valid = false;
                slot.df_valid = false;
                slot.last_used_seq = 0;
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

    fn pickSavePrefixSlot(self: *const Q38pServeEngine, protected_slot: ?usize) usize {
        for (&self.prefix_slots, 0..) |*slot, idx| {
            if (!slot.valid) return idx;
        }
        var victim: usize = 0;
        var oldest_seq: u64 = std.math.maxInt(u64);
        var found_non_protected = false;
        for (&self.prefix_slots, 0..) |*slot, idx| {
            if (protected_slot != null and idx == protected_slot.?) continue;
            if (!found_non_protected or slot.last_used_seq < oldest_seq) {
                oldest_seq = slot.last_used_seq;
                victim = idx;
                found_non_protected = true;
            }
        }
        if (found_non_protected) return victim;
        return 0;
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
        const guest_cap = @min(GUEST_SESSION_MAX_SEQ, self.config.max_context_tokens);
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
            .suffix, .dflash2, .cascade => @min(@as(usize, 16), guest_max_seq),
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

    /// Executes a disjoint short-prompt guest request in a reusable compact session sharing
    /// `&self.loaded.weights` so the active long-context main session and its prefix checkpoints
    /// are never evicted or mutated. If a guest response ever outgrows `guest_session_max_seq`,
    /// seamlessly spills over to the main session without dropping or truncating any tokens.
    fn runGuestRequest(self: *Q38pServeEngine, req: Q38pRunRequest) !Q38pRunOutcome {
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
        const can_fast_greedy = greedy and (req.mask == null) and !has_penalties and !req.return_logprobs;
        const eos_opt: ?u32 = if (req.ignore_eos) null else req.eos_token_id;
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
        const use_guest_spec = (req.mask == null) and (target.maxVerifyTokens() >= 2) and
            (self.config.draft_mode == .suffix or self.config.draft_mode == .dflash2 or self.config.draft_mode == .cascade);
        var drafter: qwen38.Qwen38Drafter = if (use_guest_spec) try self.ensureGuestDrafter(chunk_sz) else .none;
        var df_opt: ?*qwen38.dflash2.DFlash2MetalSession = switch (drafter) {
            .dflash2 => |d| d,
            .cascade => |c| c.dflash2,
            else => null,
        };
        var suf_opt: ?*generation.AdaptiveSuffixDrafter = switch (drafter) {
            .suffix => |s| s,
            .cascade => |c| c.suffix,
            else => null,
        };
        defer if (df_opt != null) {
            target.setHiddenTapLayers(&.{}) catch {};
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

        while (offset < req.prompt.len) {
            if (isCancelled(req)) {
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
                try target.prefillNoLogits(chunk);
            } else if (can_fast_greedy) {
                cur_tok = try target.prefillGreedy(chunk);
            } else {
                const raw_logits = try target.prefill(chunk);
                if (drafter != .none and !greedy) {
                    const eff_logits = if (has_penalties) blk: {
                        @memcpy(pen_row, raw_logits[0..model_vocab]);
                        penalty_state.applyInPlace(req.sampling, pen_row);
                        break :blk pen_row;
                    } else raw_logits[0..model_vocab];
                    cur_tok = try sampleSingleStochastic(self.allocator, eff_logits, req.sampling, &sparse_single, &spec_rng);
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
                } else {
                    const tap_range = target.tappedHiddenRange(take) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, take, false);
                }
            }
            offset += take;
        }

        if (suf_opt) |s| {
            try s.startNewTurn();
            try s.appendTokens(req.prompt);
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
        if (suf_opt) |s| try s.appendToken(cur_tok);
        think_tracker.observeEmitted(cur_tok);
        if (eos_opt) |eos| {
            if (cur_tok == eos) {
                return .{
                    .stop_reason = .eos,
                    .cached_prompt_tokens = 0,
                    .tokens_emitted = tokens_emitted,
                    .used_guest_scope = true,
                    .think_budget_forced_close = think_tracker.forced_closed,
                };
            }
        }
        if (think_tracker.shouldForceClose()) {
            try self.injectThinkClose(
                target,
                active_max_seq,
                req,
                &think_tracker,
                &cur_tok,
                &tokens_emitted,
                if (track_spill) &guest_emitted else null,
                df_opt,
                suf_opt,
                has_penalties,
                &penalty_state,
                proc_opt,
            );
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
        var draft_toks: [generation.suffix_draft.MAX_SUFFIX_DRAFT]u32 = undefined;
        var verify_batch: [generation.suffix_draft.MAX_SUFFIX_DRAFT + 1]u32 = undefined;
        const target_shared = target.sharedDFlash2Ref();
        var pending_df_ingest_n: usize = 0;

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
                    pending_df_ingest_n = 0;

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

            if (drafter != .none and !spilled_to_main and remaining > 1 and avail_ctx > 1 and guest_target_max_k > 0 and !force_single_for_think) {
                var step_max_k: usize = @min(remaining, @min(guest_target_max_k, avail_ctx - 1));
                if (rem_think_opt) |rt| step_max_k = @min(step_max_k, rt - 1);
                var k: usize = 0;
                var step_used_suffix = false;
                var step_df_res: qwen38.dflash2.DFlash2DraftResult = .{};
                var step_has_df_sparse = false;

                switch (drafter) {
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
                        const df_cap = spec_ctrl.recommendNonSuffixDraftK(step_max_k);
                        if (df_cap > 0) {
                            if (pending_df_ingest_n > 0) {
                                const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                                step_df_res = try df.ingestAndDraftStep(
                                    tap_range,
                                    pending_df_ingest_n,
                                    cur_tok,
                                    target_shared,
                                    if (greedy) null else req.sampling,
                                    if (greedy) null else &spec_rng,
                                );
                                pending_df_ingest_n = 0;
                            } else {
                                step_df_res = try df.draftStep(
                                    cur_tok,
                                    target_shared,
                                    if (greedy) null else req.sampling,
                                    if (greedy) null else &spec_rng,
                                );
                            }
                            k = @min(step_df_res.len, df_cap);
                            @memcpy(draft_toks[0..k], step_df_res.slice()[0..k]);
                            step_has_df_sparse = (!greedy and step_df_res.top_k > 0);
                        }
                    },
                    .cascade => |c| {
                        const suf_cap = @min(step_max_k, c.suffix.config.max_draft);
                        const cascade_min_suf = if (c.dflash2.draftLen() >= 8) @max(c.min_suffix_draft, @as(usize, 6)) else c.min_suffix_draft;
                        const min_suf = @max(cascade_min_suf, c.suffix.config.min_draft);
                        const prop = if (suf_cap >= min_suf) c.suffix.propose(suf_cap) else generation.SuffixProposal{};
                        if (prop.shouldUse() and prop.len >= cascade_min_suf and spec_ctrl.allowSuffixProposal(prop.len)) {
                            k = prop.len;
                            @memcpy(draft_toks[0..k], prop.slice());
                            step_used_suffix = true;
                        } else {
                            const df_cap = spec_ctrl.recommendNonSuffixDraftK(step_max_k);
                            if (df_cap > 0) {
                                if (pending_df_ingest_n > 0) {
                                    const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                                    step_df_res = try c.dflash2.ingestAndDraftStep(
                                        tap_range,
                                        pending_df_ingest_n,
                                        cur_tok,
                                        target_shared,
                                        if (greedy) null else req.sampling,
                                        if (greedy) null else &spec_rng,
                                    );
                                    pending_df_ingest_n = 0;
                                } else {
                                    step_df_res = try c.dflash2.draftStep(
                                        cur_tok,
                                        target_shared,
                                        if (greedy) null else req.sampling,
                                        if (greedy) null else &spec_rng,
                                    );
                                }
                                k = @min(step_df_res.len, df_cap);
                                @memcpy(draft_toks[0..k], step_df_res.slice()[0..k]);
                                step_has_df_sparse = (!greedy and step_df_res.top_k > 0);
                            }
                        }
                    },
                    else => {},
                }

                if (pending_df_ingest_n > 0) {
                    if (df_opt) |df| {
                        const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                        try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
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

                    const commit_n = outcome.accepted_count + 1;
                    try target.restoreStateTo(commit_n);
                    if (track_spill) {
                        try guest_emitted.appendSlice(self.allocator, verify_batch[0..commit_n]);
                    }
                    if (df_opt != null) {
                        pending_df_ingest_n = commit_n;
                    }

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
                        if (suf_opt) |s| try s.appendToken(tok);
                        think_tracker.observeEmitted(tok);
                        if (eos_opt) |eos| {
                            if (tok == eos) {
                                return .{
                                    .stop_reason = .eos,
                                    .cached_prompt_tokens = 0,
                                    .tokens_emitted = tokens_emitted,
                                    .used_guest_scope = true,
                                    .think_budget_forced_close = think_tracker.forced_closed,
                                };
                            }
                        }
                        if (tokens_emitted >= req.max_new_tokens) {
                            return .{
                                .stop_reason = .max_tokens,
                                .cached_prompt_tokens = 0,
                                .tokens_emitted = tokens_emitted,
                                .used_guest_scope = true,
                                .think_budget_forced_close = think_tracker.forced_closed,
                            };
                        }
                        if (isCancelled(req)) {
                            return .{
                                .stop_reason = .cancelled,
                                .cached_prompt_tokens = 0,
                                .tokens_emitted = tokens_emitted,
                                .used_guest_scope = true,
                                .think_budget_forced_close = think_tracker.forced_closed,
                            };
                        }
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
                    if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
                    if (suf_opt) |s| try s.appendToken(cur_tok);
                    think_tracker.observeEmitted(cur_tok);
                    if (eos_opt) |eos| {
                        if (cur_tok == eos) {
                            return .{
                                .stop_reason = .eos,
                                .cached_prompt_tokens = 0,
                                .tokens_emitted = tokens_emitted,
                                .used_guest_scope = true,
                                .think_budget_forced_close = think_tracker.forced_closed,
                            };
                        }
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
                            suf_opt,
                            has_penalties,
                            &penalty_state,
                            proc_opt,
                        );
                    }
                    continue;
                }
            }

            if (pending_df_ingest_n > 0) {
                if (df_opt) |df| {
                    const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                }
                pending_df_ingest_n = 0;
            }

            var next_tok: u32 = undefined;
            var lp: ?generation.TokenLogprob = null;
            if (can_fast_greedy) {
                next_tok = try target.decodeGreedy(cur_tok);
            } else {
                const raw_logits = try target.decodeStep(cur_tok);
                next_tok = try sampler.sampleFull(self.allocator, raw_logits[0..sample_vocab], &penalty_state, proc_opt);
                if (proc_opt) |p| p.onToken(next_tok);
                if (req.return_logprobs) {
                    lp = try generation.computeTokenLogprobs(raw_logits[0..model_vocab], next_tok, req.top_logprobs);
                }
            }
            if (spilled_to_main) {
                try self.committed_tokens.append(self.allocator, cur_tok);
            } else if (track_spill) {
                try guest_emitted.append(self.allocator, cur_tok);
            }
            if (df_opt) |df| {
                const tap_range = target.tappedHiddenRange(1) orelse return error.InvalidConfig;
                try df.ingestTargetContextGpu(tap_range, 1, false);
            }
            if (suf_opt) |s| try s.appendToken(next_tok);
            cur_tok = next_tok;
            try req.emitter.push(cur_tok, lp);
            tokens_emitted += 1;
            self.total_tokens_emitted += 1;
            if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
            think_tracker.observeEmitted(cur_tok);
            if (eos_opt) |eos| {
                if (cur_tok == eos) {
                    return .{
                        .stop_reason = .eos,
                        .cached_prompt_tokens = 0,
                        .tokens_emitted = tokens_emitted,
                        .used_guest_scope = !spilled_to_main,
                        .think_budget_forced_close = think_tracker.forced_closed,
                    };
                }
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

    /// Executes one full Q38P generation request (chunked cancellable prefill + streaming
    /// speculative or masked single-token decode) on the dedicated GPU worker thread.
    pub fn runRequest(self: *Q38pServeEngine, req: Q38pRunRequest) !Q38pRunOutcome {
        if (req.prompt.len == 0) return error.EmptyPrompt;
        try req.sampling.validate();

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
            return .{ .stop_reason = .cancelled, .cached_prompt_tokens = 0, .tokens_emitted = 0 };
        }

        // GuestScope guard: run tiny disjoint probes in an ephemeral session sharing loaded weights
        // so a hot long-context main session is never evicted or invalidated.
        if (self.shouldUseGuestScope(req)) {
            return self.runGuestRequest(req);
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
            for (req.preprocessed_images) |*pre| {
                if (isCancelled(req)) {
                    return .{ .stop_reason = .cancelled, .cached_prompt_tokens = 0, .tokens_emitted = 0 };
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
        const use_speculative = (self.config.draft_mode != .none) and
            (req.mask == null) and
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
            else => null,
        };
        const can_fast_greedy = greedy and (req.mask == null) and !has_penalties and !req.return_logprobs;
        const eos_opt: ?u32 = if (req.ignore_eos) null else req.eos_token_id;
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
        var best_slot_len: usize = 0;
        if (!can_reuse_committed and !has_images) {
            for (&self.prefix_slots, 0..) |*slot, idx| {
                if (!slot.valid) continue;
                const slen = slot.tokens.items.len;
                if (slen == 0 or slen <= best_slot_len or eff_prompt.len <= slen) continue;
                if (target.prefixCheckpointPosAt(idx) != slen) continue;
                if (!std.mem.eql(u32, eff_prompt[0..slen], slot.tokens.items)) continue;
                const slot_df_ok = if (df_opt) |df| blk: {
                    if (!slot.df_valid) break :blk false;
                    if (df.prefixCheckpointPosAt(idx) == slen) break :blk true;
                    if (df.ctx_len < slen) break :blk false;
                    const win_start_after = eff_prompt.len -| df.ring_cap;
                    const df_oldest_intact = df.ctx_len -| df.ring_cap;
                    break :blk (win_start_after >= slen) or (df_oldest_intact <= win_start_after);
                } else true;
                if (!slot_df_ok) continue;
                best_slot_opt = idx;
                best_slot_len = slen;
            }
        }

        if (can_reuse_committed) {
            cached_prefix = self.committed_tokens.items.len;
            self.prefix_reuse_hits += 1;
            self.total_cached_prompt_tokens += cached_prefix;
            if (df_opt == null) {
                self.committed_dflash2_synced = false;
            }
        } else if (best_slot_opt) |best_idx| {
            try target.restorePrefixCheckpointAt(best_idx);
            if (df_opt) |df| {
                if (df.prefixCheckpointPosAt(best_idx) == best_slot_len) {
                    try df.restorePrefixCheckpointAt(best_idx);
                } else {
                    df.ctx_len = best_slot_len;
                    df.undo_base_ctx_len = null;
                    df.undo_count = 0;
                }
                self.committed_dflash2_synced = true;
            } else {
                self.committed_dflash2_synced = false;
            }
            self.invalidateDeeperPrefixSlots(best_slot_len);
            self.prefix_slots[best_idx].last_used_seq = self.nextPrefixSeq();
            restored_slot = best_idx;
            self.committed_tokens.clearRetainingCapacity();
            try self.committed_tokens.appendSlice(self.allocator, self.prefix_slots[best_idx].tokens.items);
            self.committed_valid = true;
            cached_prefix = best_slot_len;
            self.prefix_reuse_hits += 1;
            self.total_cached_prompt_tokens += cached_prefix;
        } else {
            self.prefix_reuse_misses += 1;
            try self.resetTarget();
            if (self.dflash2_session) |*df| df.reset();
            self.committed_tokens.clearRetainingCapacity();
            self.committed_valid = !has_images;
            self.committed_dflash2_synced = (!has_images and df_opt != null);
            self.invalidateAllPrefixSlots();
        }

        defer if (df_opt != null) {
            target.setHiddenTapLayers(&.{}) catch {};
        };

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
        // prompt even when `<think>` is stripped or rendered with empty reasoning (`<think>\n\n</think>`).
        var should_save_snap: bool = !has_images;
        var snap_target_len: usize = eff_prompt.len;
        if (!has_images) {
            const think_tid_opt: ?u32 = req.think_open_token_id orelse if (req.think_budget) |tb| tb.think_open_token_id else null;
            if (think_tid_opt) |think_tid| {
                const scan_start = eff_prompt.len -| 8;
                var scan_idx = eff_prompt.len;
                while (scan_idx > scan_start) {
                    scan_idx -= 1;
                    if (eff_prompt[scan_idx] == think_tid) {
                        if (scan_idx > cached_prefix) {
                            snap_target_len = scan_idx;
                        } else if (scan_idx == cached_prefix) {
                            if (self.findExactPrefixSlot(eff_prompt[0..scan_idx])) |existing_idx| {
                                self.prefix_slots[existing_idx].last_used_seq = self.nextPrefixSeq();
                                should_save_snap = false;
                            }
                        }
                        break;
                    }
                }
            }
            if (should_save_snap and snap_target_len > 0) {
                if (self.findExactPrefixSlot(eff_prompt[0..snap_target_len])) |existing_idx| {
                    self.prefix_slots[existing_idx].last_used_seq = self.nextPrefixSeq();
                    should_save_snap = false;
                }
            }
        }

        // 1. Chunked cancellable prefill over `eff_prompt[cached_prefix..]`.
        const chunk_sz = @max(@as(usize, 1), @min(self.config.prefill_chunk_tokens, target.maxPrefillChunk()));

        // For long uncached prompts, also save an intermediate semantic-boundary / tight-tail checkpoint
        // so follow-up questions against the same document/system prompt reuse ~99.5% of KV/GDN state.
        var tail_snap_len: ?usize = null;
        if (!has_images and eff_prompt.len > cached_prefix) {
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

        while (offset < eff_prompt.len) {
            if (isCancelled(req)) {
                self.committed_valid = false;
                self.invalidateAllPrefixSlots();
                return .{ .stop_reason = .cancelled, .cached_prompt_tokens = cached_prefix, .tokens_emitted = 0 };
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
                    try target.prefillNoLogits(chunk);
                }
            } else if (can_fast_greedy) {
                cur_tok = if (mm_expanded) |*mm|
                    try target.prefillMultimodalRangeGreedy(mm, img_spans.items, offset, take, base_rope_pos)
                else
                    try target.prefillGreedy(chunk);
            } else {
                const raw_logits = if (mm_expanded) |*mm|
                    try target.prefillMultimodalRangeLogits(mm, img_spans.items, offset, take, base_rope_pos)
                else
                    try target.prefill(chunk);
                if (use_speculative and !greedy) {
                    const eff_logits = if (has_penalties) blk: {
                        @memcpy(pen_row, raw_logits[0..model_vocab]);
                        penalty_state.applyInPlace(req.sampling, pen_row);
                        break :blk pen_row;
                    } else raw_logits[0..model_vocab];
                    cur_tok = try sampleSingleStochastic(self.allocator, eff_logits, req.sampling, &sparse_single, &spec_rng);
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
                } else {
                    const tap_range = target.tappedHiddenRange(take) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, take, false);
                }
            }

            offset += take;

            if (tail_snap_len) |ts| {
                if (offset == ts) {
                    const dst_slot = self.pickSavePrefixSlot(restored_slot);
                    if (try target.savePrefixCheckpointAt(dst_slot)) {
                        const slot = &self.prefix_slots[dst_slot];
                        slot.tokens.clearRetainingCapacity();
                        try slot.tokens.appendSlice(self.allocator, eff_prompt[0..ts]);
                        slot.valid = true;
                        slot.last_used_seq = self.nextPrefixSeq();
                        if (df_opt) |df| {
                            slot.df_valid = if (self.committed_dflash2_synced)
                                try df.savePrefixCheckpointAt(dst_slot)
                            else
                                false;
                        } else {
                            slot.df_valid = false;
                        }
                        tail_saved_slot = dst_slot;
                    }
                }
            }

            if (should_save_snap and offset == snap_target_len) {
                const dst_slot = self.pickSavePrefixSlot(tail_saved_slot orelse restored_slot);
                if (try target.savePrefixCheckpointAt(dst_slot)) {
                    const slot = &self.prefix_slots[dst_slot];
                    slot.tokens.clearRetainingCapacity();
                    try slot.tokens.appendSlice(self.allocator, eff_prompt[0..snap_target_len]);
                    slot.valid = true;
                    slot.last_used_seq = self.nextPrefixSeq();
                    if (df_opt) |df| {
                        if (self.committed_dflash2_synced) {
                            slot.df_valid = try df.savePrefixCheckpointAt(dst_slot);
                        } else {
                            slot.df_valid = false;
                        }
                    } else {
                        slot.df_valid = false;
                    }
                } else {
                    const slot = &self.prefix_slots[dst_slot];
                    slot.tokens.clearRetainingCapacity();
                    slot.valid = false;
                    slot.df_valid = false;
                    slot.last_used_seq = 0;
                }
            }
        }

        // Initialize per-request drafter state after prefill.
        switch (drafter) {
            .none => {},
            .mtp => |m| m.reset(),
            .suffix => |s| {
                try s.startNewTurn();
                try s.appendTokens(eff_prompt);
            },
            .dflash2 => {},
            .cascade => |c| {
                try c.suffix.startNewTurn();
                try c.suffix.appendTokens(eff_prompt);
            },
            .external => {},
        }

        if (req.max_new_tokens == 0) {
            return .{ .stop_reason = .max_tokens, .cached_prompt_tokens = cached_prefix, .tokens_emitted = 0 };
        }
        if (isCancelled(req)) {
            return .{ .stop_reason = .cancelled, .cached_prompt_tokens = cached_prefix, .tokens_emitted = 0 };
        }

        // Emit first token produced by prefill.
        var tokens_emitted: usize = 0;
        try req.emitter.push(cur_tok, first_lp);
        tokens_emitted += 1;
        self.total_tokens_emitted += 1;
        if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
        if (suf_opt) |s| try s.appendToken(cur_tok);
        think_tracker.observeEmitted(cur_tok);
        if (eos_opt) |eos| {
            if (cur_tok == eos) {
                return .{
                    .stop_reason = .eos,
                    .cached_prompt_tokens = cached_prefix,
                    .tokens_emitted = tokens_emitted,
                    .think_budget_forced_close = think_tracker.forced_closed,
                };
            }
        }
        var did_inject_post_prefill = false;
        if (think_tracker.shouldForceClose()) {
            try self.injectThinkClose(
                target,
                self.config.max_context_tokens,
                req,
                &think_tracker,
                &cur_tok,
                &tokens_emitted,
                if (has_images) null else &self.committed_tokens,
                df_opt,
                suf_opt,
                has_penalties,
                &penalty_state,
                proc_opt,
            );
            if (drafter == .mtp) drafter.mtp.reset();
            did_inject_post_prefill = true;
        }

        // 2. Non-speculative single-token decode path (also used when constrained JSON mask is active).
        if (drafter == .none) {
            while (tokens_emitted < req.max_new_tokens) {
                if (isCancelled(req)) {
                    return .{
                        .stop_reason = .cancelled,
                        .cached_prompt_tokens = cached_prefix,
                        .tokens_emitted = tokens_emitted,
                        .think_budget_forced_close = think_tracker.forced_closed,
                    };
                }
                if (target.pos() >= self.config.max_context_tokens) {
                    return .{
                        .stop_reason = .max_tokens,
                        .cached_prompt_tokens = cached_prefix,
                        .tokens_emitted = tokens_emitted,
                        .think_budget_forced_close = think_tracker.forced_closed,
                    };
                }
                maybeTestDelay(req);

                var next_tok: u32 = undefined;
                var lp: ?generation.TokenLogprob = null;
                if (can_fast_greedy) {
                    next_tok = try target.decodeGreedy(cur_tok);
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
                if (eos_opt) |eos| {
                    if (cur_tok == eos) {
                        return .{
                            .stop_reason = .eos,
                            .cached_prompt_tokens = cached_prefix,
                            .tokens_emitted = tokens_emitted,
                            .think_budget_forced_close = think_tracker.forced_closed,
                        };
                    }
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
            return .{
                .stop_reason = .max_tokens,
                .cached_prompt_tokens = cached_prefix,
                .tokens_emitted = tokens_emitted,
                .think_budget_forced_close = think_tracker.forced_closed,
            };
        }

        // 3. Lossless speculative decode path (`mtp` / `suffix` / `dflash2` / `cascade`) streaming every accepted token.
        //    Supports active repetition/presence/frequency penalties and EMA adaptive depth control.
        const target_max_k: usize = if (target.maxVerifyTokens() > 1) target.maxVerifyTokens() - 1 else 0;
        const max_mtp_k: usize = @max(@as(usize, 1), @min(self.config.draft_k, @min(@as(usize, 7), @max(@as(usize, 1), target_max_k))));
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
        var draft_toks: [generation.suffix_draft.MAX_SUFFIX_DRAFT]u32 = undefined;
        var verify_batch: [generation.suffix_draft.MAX_SUFFIX_DRAFT + 1]u32 = undefined;
        const needs_dense_draft_logits = (!greedy and drafter == .mtp);
        const draft_logits_opt: ?[]f32 = if (needs_dense_draft_logits)
            try self.allocator.alloc(f32, max_mtp_k * model_vocab)
        else
            null;
        defer if (draft_logits_opt) |b| self.allocator.free(b);

        const target_shared = target.sharedDFlash2Ref();
        var seed_hidden_row: usize = 0;
        var seed_from_prefill = !did_inject_post_prefill;

        // Defer post-verify DFlash-2 context ingestion so the next DFlash-2 draft fuses
        // `ingest(commit_n)` + `draftStep()` into ONE GPU command buffer. Declared AFTER
        // `defer target.setHiddenTapLayers(&.{})` so LIFO flushes taps before clearing them!
        var pending_df_ingest_n: usize = 0;
        defer if (pending_df_ingest_n > 0) {
            if (df_opt) |df| {
                if (target.tappedHiddenRange(pending_df_ingest_n)) |tap_range| {
                    df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false) catch {
                        self.committed_dflash2_synced = false;
                    };
                } else {
                    self.committed_dflash2_synced = false;
                }
            }
            pending_df_ingest_n = 0;
        };

        while (tokens_emitted < req.max_new_tokens) {
            if (isCancelled(req)) {
                return .{
                    .stop_reason = .cancelled,
                    .cached_prompt_tokens = cached_prefix,
                    .tokens_emitted = tokens_emitted,
                    .think_budget_forced_close = think_tracker.forced_closed,
                };
            }
            const cur_pos = target.pos();
            if (cur_pos >= self.config.max_context_tokens) {
                return .{
                    .stop_reason = .max_tokens,
                    .cached_prompt_tokens = cached_prefix,
                    .tokens_emitted = tokens_emitted,
                    .think_budget_forced_close = think_tracker.forced_closed,
                };
            }
            maybeTestDelay(req);

            const remaining = req.max_new_tokens - tokens_emitted;
            const avail_ctx = self.config.max_context_tokens - cur_pos;
            const rem_think_opt = think_tracker.remainingBeforeClose();
            const force_single_for_think = if (rem_think_opt) |rt| (rt <= 1) else false;

            if (remaining == 1 or avail_ctx == 1 or target_max_k == 0 or force_single_for_think) {
                if (pending_df_ingest_n > 0) {
                    if (df_opt) |df| {
                        const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                        try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                    }
                    pending_df_ingest_n = 0;
                }
                var next_tok: u32 = undefined;
                var lp: ?generation.TokenLogprob = null;
                if (can_fast_greedy) {
                    next_tok = try target.decodeGreedy(cur_tok);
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
                    if (req.return_logprobs) {
                        lp = try generation.computeTokenLogprobs(raw_logits[0..model_vocab], next_tok, req.top_logprobs);
                    }
                }
                if (!has_images) {
                    try self.committed_tokens.append(self.allocator, cur_tok);
                }
                if (df_opt) |df| {
                    const tap_range = target.tappedHiddenRange(1) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, 1, false);
                }
                if (suf_opt) |s| try s.appendToken(next_tok);
                cur_tok = next_tok;
                try req.emitter.push(cur_tok, lp);
                tokens_emitted += 1;
                self.total_tokens_emitted += 1;
                if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
                think_tracker.observeEmitted(cur_tok);
                seed_hidden_row = 0;
                seed_from_prefill = false;
                if (eos_opt) |eos| {
                    if (cur_tok == eos) {
                        return .{
                            .stop_reason = .eos,
                            .cached_prompt_tokens = cached_prefix,
                            .tokens_emitted = tokens_emitted,
                            .think_budget_forced_close = think_tracker.forced_closed,
                        };
                    }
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
                        df_opt,
                        suf_opt,
                        has_penalties,
                        &penalty_state,
                        proc_opt,
                    );
                    if (drafter == .mtp) drafter.mtp.reset();
                }
                continue;
            }

            var step_max_k: usize = @min(remaining, @min(target_max_k, avail_ctx - 1));
            if (rem_think_opt) |rt| {
                step_max_k = @min(step_max_k, rt - 1);
            }
            var k: usize = 0;
            var mtp_saved_pos: usize = 0;
            var mtp_rope_base: usize = 0;
            var step_used_suffix = false;
            var step_df_res: qwen38.dflash2.DFlash2DraftResult = .{};
            var step_has_df_sparse = false;

            switch (drafter) {
                .none, .external => unreachable,
                .mtp => |m| {
                    const mtp_cap = spec_ctrl.recommendNonSuffixDraftK(@min(max_mtp_k, step_max_k));
                    if (mtp_cap > 0 and m.pos < m.max_seq) {
                        k = @min(mtp_cap, m.max_seq - m.pos);
                        if (k > 0) {
                            const hid_row: usize = if (seed_from_prefill)
                                switch (target) {
                                    .vanilla => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                    .hybrid => |s| if (s.last_chunk_len > 0) s.last_chunk_len - 1 else 0,
                                }
                            else
                                seed_hidden_row;
                            const seed_hid = target.lastHiddenSlice(hid_row, m.use_normed_target_hidden);
                            const eff_pos = target.effectiveRopePos();
                            mtp_rope_base = if (eff_pos > 0) eff_pos - 1 else 0;
                            mtp_saved_pos = try m.draftK(
                                self.allocator,
                                cur_tok,
                                seed_hid,
                                mtp_rope_base,
                                k,
                                req.sampling,
                                &spec_rng,
                                draft_toks[0..k],
                                draft_logits_opt,
                            );
                        }
                    }
                },
                .suffix => |s| {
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
                },
                .dflash2 => |df| {
                    const df_cap = spec_ctrl.recommendNonSuffixDraftK(step_max_k);
                    if (df_cap > 0) {
                        if (pending_df_ingest_n > 0) {
                            const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                            const df_ctx_before = df.ctx_len;
                            errdefer if (df.ctx_len != df_ctx_before) {
                                pending_df_ingest_n = 0;
                            };
                            step_df_res = try df.ingestAndDraftStep(
                                tap_range,
                                pending_df_ingest_n,
                                cur_tok,
                                target_shared,
                                if (greedy) null else req.sampling,
                                if (greedy) null else &spec_rng,
                            );
                            pending_df_ingest_n = 0;
                        } else {
                            step_df_res = try df.draftStep(
                                cur_tok,
                                target_shared,
                                if (greedy) null else req.sampling,
                                if (greedy) null else &spec_rng,
                            );
                        }
                        k = @min(step_df_res.len, df_cap);
                        @memcpy(draft_toks[0..k], step_df_res.slice()[0..k]);
                        step_has_df_sparse = (!greedy and step_df_res.top_k > 0);
                    }
                },
                .cascade => |c| {
                    const suf_cap = @min(step_max_k, c.suffix.config.max_draft);
                    const cascade_min_suf = if (c.dflash2.draftLen() >= 8) @max(c.min_suffix_draft, @as(usize, 6)) else c.min_suffix_draft;
                    const min_suf = @max(cascade_min_suf, c.suffix.config.min_draft);
                    const prop = if (suf_cap >= min_suf)
                        c.suffix.propose(suf_cap)
                    else
                        generation.SuffixProposal{};
                    if (prop.shouldUse() and prop.len >= cascade_min_suf and spec_ctrl.allowSuffixProposal(prop.len)) {
                        k = prop.len;
                        @memcpy(draft_toks[0..k], prop.slice());
                        step_used_suffix = true;
                    } else {
                        const df_cap = spec_ctrl.recommendNonSuffixDraftK(step_max_k);
                        if (df_cap > 0) {
                            if (pending_df_ingest_n > 0) {
                                const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                                const df_ctx_before = c.dflash2.ctx_len;
                                errdefer if (c.dflash2.ctx_len != df_ctx_before) {
                                    pending_df_ingest_n = 0;
                                };
                                step_df_res = try c.dflash2.ingestAndDraftStep(
                                    tap_range,
                                    pending_df_ingest_n,
                                    cur_tok,
                                    target_shared,
                                    if (greedy) null else req.sampling,
                                    if (greedy) null else &spec_rng,
                                );
                                pending_df_ingest_n = 0;
                            } else {
                                step_df_res = try c.dflash2.draftStep(
                                    cur_tok,
                                    target_shared,
                                    if (greedy) null else req.sampling,
                                    if (greedy) null else &spec_rng,
                                );
                            }
                            k = @min(step_df_res.len, df_cap);
                            @memcpy(draft_toks[0..k], step_df_res.slice()[0..k]);
                            step_has_df_sparse = (!greedy and step_df_res.top_k > 0);
                        }
                    }
                },
            }

            // Flush pending DFlash-2 taps before suffix verify or deferred single-token decode overwrites them!
            if (pending_df_ingest_n > 0) {
                if (df_opt) |df| {
                    const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                }
                pending_df_ingest_n = 0;
            }

            // Drafter deferred: step target 1 token directly.
            if (k == 0) {
                var next_tok: u32 = undefined;
                var lp: ?generation.TokenLogprob = null;
                if (can_fast_greedy) {
                    next_tok = try target.decodeGreedy(cur_tok);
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
                    if (req.return_logprobs) {
                        lp = try generation.computeTokenLogprobs(raw_logits[0..model_vocab], next_tok, req.top_logprobs);
                    }
                }
                if (!has_images) {
                    try self.committed_tokens.append(self.allocator, cur_tok);
                }
                if (df_opt) |df| {
                    const tap_range = target.tappedHiddenRange(1) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, 1, false);
                }
                if (suf_opt) |s| try s.appendToken(next_tok);
                cur_tok = next_tok;
                try req.emitter.push(cur_tok, lp);
                tokens_emitted += 1;
                self.total_tokens_emitted += 1;
                if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
                think_tracker.observeEmitted(cur_tok);
                seed_hidden_row = 0;
                seed_from_prefill = false;
                if (eos_opt) |eos| {
                    if (cur_tok == eos) {
                        return .{
                            .stop_reason = .eos,
                            .cached_prompt_tokens = cached_prefix,
                            .tokens_emitted = tokens_emitted,
                            .think_budget_forced_close = think_tracker.forced_closed,
                        };
                    }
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
                        df_opt,
                        suf_opt,
                        has_penalties,
                        &penalty_state,
                        proc_opt,
                    );
                    if (drafter == .mtp) drafter.mtp.reset();
                }
                continue;
            }

            // Batched target verification of `[cur_tok, d_0, ..., d_{k-1}]`.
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
            } else blk: {
                target_logits = try target.verifyDraftTokens(verify_batch[0 .. 1 + k]);
                if (has_penalties) {
                    if (greedy) {
                        break :blk try verifyGreedyWithPenalties(
                            self.allocator,
                            draft_toks[0..k],
                            target_logits,
                            model_vocab,
                            req.sampling,
                            &penalty_state,
                            pen_row,
                        );
                    } else if (needs_dense_draft_logits) {
                        break :blk try verifyStochasticWithPenalties(
                            self.allocator,
                            draft_toks[0..k],
                            draft_logits_opt.?[0 .. k * model_vocab],
                            target_logits,
                            model_vocab,
                            req.sampling,
                            &penalty_state,
                            pen_row,
                            &spec_rng,
                        );
                    } else if (step_has_df_sparse) {
                        var sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                        for (0..k) |j| {
                            sparse_dists[j] = .{
                                .ids = step_df_res.topk_ids[j][0..step_df_res.top_k],
                                .probs = step_df_res.topk_probs[j][0..step_df_res.top_k],
                            };
                        }
                        break :blk try verifySparseStochasticWithPenalties(
                            self.allocator,
                            draft_toks[0..k],
                            sparse_dists[0..k],
                            target_logits,
                            model_vocab,
                            req.sampling,
                            &penalty_state,
                            pen_row,
                            &spec_rng,
                        );
                    } else {
                        break :blk try verifySparseStochasticWithPenalties(
                            self.allocator,
                            draft_toks[0..k],
                            null,
                            target_logits,
                            model_vocab,
                            req.sampling,
                            &penalty_state,
                            pen_row,
                            &spec_rng,
                        );
                    }
                } else if (greedy) {
                    break :blk try speculative.verifyGreedy(draft_toks[0..k], target_logits, model_vocab);
                } else if (needs_dense_draft_logits) {
                    break :blk try speculative.verifyStochastic(
                        self.allocator,
                        draft_toks[0..k],
                        draft_logits_opt.?[0 .. k * model_vocab],
                        target_logits,
                        model_vocab,
                        req.sampling,
                        &spec_rng,
                    );
                } else if (step_has_df_sparse) {
                    var sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                    for (0..k) |j| {
                        sparse_dists[j] = .{
                            .ids = step_df_res.topk_ids[j][0..step_df_res.top_k],
                            .probs = step_df_res.topk_probs[j][0..step_df_res.top_k],
                        };
                    }
                    break :blk try speculative.verifySparseStochastic(
                        self.allocator,
                        draft_toks[0..k],
                        sparse_dists[0..k],
                        target_logits,
                        model_vocab,
                        req.sampling,
                        &spec_rng,
                    );
                } else {
                    break :blk try speculative.verifySparseStochastic(
                        self.allocator,
                        draft_toks[0..k],
                        null,
                        target_logits,
                        model_vocab,
                        req.sampling,
                        &spec_rng,
                    );
                }
            };

            self.total_spec_proposed += k;
            self.total_spec_accepted += outcome.accepted_count;
            spec_ctrl.recordStep(k, outcome.accepted_count, step_used_suffix);
            if (step_used_suffix) {
                if (suf_opt) |s| s.recordOutcome(k, outcome.accepted_count);
            }

            // Roll back target & sync drafter state to exact committed `saved_pos + accepted_count + 1`.
            const commit_n = outcome.accepted_count + 1;
            try target.restoreStateTo(commit_n);
            if (!has_images) {
                try self.committed_tokens.appendSlice(self.allocator, verify_batch[0..commit_n]);
            }

            switch (drafter) {
                .none, .external => unreachable,
                .mtp => |m| {
                    if (outcome.all_accepted) {
                        var will_stop = (tokens_emitted + commit_n) >= req.max_new_tokens or (m.pos >= m.max_seq);
                        if (!will_stop) {
                            if (eos_opt) |eos| {
                                for (draft_toks[0..outcome.accepted_count]) |tok| {
                                    if (tok == eos) {
                                        will_stop = true;
                                        break;
                                    }
                                }
                                if (outcome.next_token == eos) will_stop = true;
                            }
                        }
                        if (!will_stop) {
                            const bridge_hid = target.lastHiddenSlice(k - 1, m.use_normed_target_hidden);
                            _ = try m.stepFromGpuHidden(draft_toks[k - 1], bridge_hid, mtp_rope_base + k, false);
                        }
                    } else {
                        m.rollbackTo(mtp_saved_pos + commit_n);
                    }
                },
                .suffix => {},
                .dflash2, .cascade => {
                    pending_df_ingest_n = commit_n;
                },
            }

            // Stream every accepted draft token immediately.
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
                if (suf_opt) |s| try s.appendToken(tok);
                think_tracker.observeEmitted(tok);
                if (eos_opt) |eos| {
                    if (tok == eos) {
                        return .{
                            .stop_reason = .eos,
                            .cached_prompt_tokens = cached_prefix,
                            .tokens_emitted = tokens_emitted,
                            .think_budget_forced_close = think_tracker.forced_closed,
                        };
                    }
                }
                if (tokens_emitted >= req.max_new_tokens) {
                    return .{
                        .stop_reason = .max_tokens,
                        .cached_prompt_tokens = cached_prefix,
                        .tokens_emitted = tokens_emitted,
                        .think_budget_forced_close = think_tracker.forced_closed,
                    };
                }
                if (isCancelled(req)) {
                    return .{
                        .stop_reason = .cancelled,
                        .cached_prompt_tokens = cached_prefix,
                        .tokens_emitted = tokens_emitted,
                        .think_budget_forced_close = think_tracker.forced_closed,
                    };
                }
            }

            // Stream corrected or bonus token.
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
            if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, cur_tok);
            if (suf_opt) |s| try s.appendToken(cur_tok);
            think_tracker.observeEmitted(cur_tok);
            seed_hidden_row = outcome.accepted_count;
            seed_from_prefill = false;

            if (eos_opt) |eos| {
                if (cur_tok == eos) {
                    return .{
                        .stop_reason = .eos,
                        .cached_prompt_tokens = cached_prefix,
                        .tokens_emitted = tokens_emitted,
                        .think_budget_forced_close = think_tracker.forced_closed,
                    };
                }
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
                    self.config.max_context_tokens,
                    req,
                    &think_tracker,
                    &cur_tok,
                    &tokens_emitted,
                    if (has_images) null else &self.committed_tokens,
                    df_opt,
                    suf_opt,
                    has_penalties,
                    &penalty_state,
                    proc_opt,
                );
                if (drafter == .mtp) drafter.mtp.reset();
                seed_hidden_row = 0;
                seed_from_prefill = false;
            }
        }

        if (pending_df_ingest_n > 0) {
            if (df_opt) |df| {
                const tap_range = target.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                try df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
            }
            pending_df_ingest_n = 0;
        }

        return .{
            .stop_reason = .max_tokens,
            .cached_prompt_tokens = cached_prefix,
            .tokens_emitted = tokens_emitted,
            .think_budget_forced_close = think_tracker.forced_closed,
        };
    }
};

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

/// Lossless Leviathan stochastic speculative verification with exact per-position `TokenPenaltyState`.
fn verifyStochasticWithPenalties(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits: []const f32,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: generation.SamplingConfig,
    penalty_state: *generation.TokenPenaltyState,
    pen_row: []f32,
    rng: *generation.SplitMix64,
) speculative.SpeculativeError!speculative.VerifyOutcome {
    const k = draft_tokens.len;
    if (vocab_size == 0) return error.EmptyLogits;
    if (draft_logits.len != k * vocab_size or target_logits.len != (k + 1) * vocab_size or pen_row.len != vocab_size) {
        return error.LogitsShapeMismatch;
    }

    const p_draft = try allocator.alloc(f64, vocab_size);
    defer allocator.free(p_draft);
    const p_target = try allocator.alloc(f64, vocab_size);
    defer allocator.free(p_target);
    const residual = try allocator.alloc(f64, vocab_size);
    defer allocator.free(residual);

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
