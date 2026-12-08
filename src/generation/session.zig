const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const sampler_mod = @import("sampler.zig");

pub const MAX_LEVELS: usize = photon.MAX_LEVELS;

pub const GenerationError = error{
    UnsupportedMode,
    ContextLengthExceeded,
    Cancelled,
    SessionNotPrefilled,
    AlreadyStoppedAtEos,
    KvCacheOverflow,
    InvalidSessionConfig,
};

pub const Error = GenerationError ||
    sampler_mod.SamplerError ||
    photon.Error ||
    core.CoreError ||
    std.mem.Allocator.Error;

/// Independently selectable PHOTON generation schedule (PHOTON_SPEC §5).
pub const GenerationMode = enum(u8) {
    /// Normative Eager Teacher-Forced HierGen (PHOTON_SPEC §5.2):
    /// advances encoder level `l` strictly when a level-`l` chunk completes (`T % C_{<=l} == 0`).
    hier_gen = 0,
    /// Optional Formal Appendix B.2 Def. B.2 Meta-Context HierGen (diagnostic mode):
    /// decodes hat-fed within a meta-context and re-encodes bottom-up only at meta-context boundaries.
    hier_gen_meta = 1,
    /// Reserved for Gate G3 RecGen (explicitly returns `error.UnsupportedMode` in Gate G2).
    rec_gen = 2,
};

/// Explicit fallback classification (PHOTON_SPEC §5.5–§5.6; always `.none` in HierGen).
pub const FallbackReason = enum(u8) {
    none = 0,
    multiturn_append = 1,
    explicit_partial_align = 2,
};

/// Exact per-session instrumentation counters (PHOTON_SPEC §5.5 & Gate G2 contract).
pub const GenerationCounters = struct {
    /// Total bottom-up encoder chunk invocations per level (0-based `lvl = l - 1`).
    /// Invariant in eager `.hier_gen`: `encoder_invocations[lvl] == floor(tokens_ingested / C_{<=l})`.
    encoder_invocations: [MAX_LEVELS]u64 = @splat(0),
    /// Encoder chunk invocations executed during prefill / incremental prompt append.
    enc_prefill_invocations: [MAX_LEVELS]u64 = @splat(0),
    /// Encoder chunk invocations executed during autoregressive decode steps.
    enc_decode_invocations: [MAX_LEVELS]u64 = @splat(0),

    /// Context chunker `C^(l)` chunk invocations per level.
    chunker_invocations: [MAX_LEVELS]u64 = @splat(0),
    /// Context converter `U^(l)` invocations per level.
    converter_invocations: [MAX_LEVELS]u64 = @splat(0),
    /// Local decoder `G^(l)` vector steps executed per level (`R_l` on prefix + 1 per local step).
    decoder_local_steps: [MAX_LEVELS]u64 = @splat(0),
    /// Encoder KV cache entry updates per level.
    cache_updates: [MAX_LEVELS]u64 = @splat(0),
    /// Local decoder KV cache resets/rewinds on chunk rollover per level.
    dec_kv_resets: [MAX_LEVELS]u64 = @splat(0),

    /// Total tokens ingested into session state (prompt + appended + non-EOS emitted tokens).
    tokens_ingested: u64 = 0,
    /// Prompt tokens ingested via `prefill` / `appendTokens`.
    tokens_prefilled: u64 = 0,
    /// Total tokens emitted by `stepToken` / `generate` (including terminating EOS if hit).
    tokens_emitted: u64 = 0,
    /// Set to `true` when EOS is sampled and `!ignore_eos`.
    eos_hit: bool = false,

    /// Reserved G3 RecGen trace fields (kept at zero in G2 HierGen).
    recgen_bottleneck_updates: u64 = 0,
    speculative_tokens_discarded_on_eos: u64 = 0,
    fallback_to_hiergen_count: u64 = 0,
    fallback_reason: FallbackReason = .none,

    pub fn reset(self: *GenerationCounters) void {
        self.* = .{};
    }
};

pub const SessionConfig = struct {
    mode: GenerationMode = .hier_gen,
    /// Hard upper bound on total tokens (prompt + generated) for this session.
    /// Encoder KV cache at level `l` is bounded to `floor(max_context_tokens / C_{<=l})`.
    max_context_tokens: usize = 2048,
    /// Optional EOS token ID. When sampled with `ignore_eos == false`, generation halts cleanly mid-chunk.
    eos_token_id: ?u32 = null,
    /// If `true`, EOS token is treated as an ordinary token and does not stop generation.
    ignore_eos: bool = false,
    /// Deterministic sampling configuration.
    sampling: sampler_mod.SamplingConfig = .{},
};

/// Contiguous FP32 KV cache for one Transformer stack (`[n_layers, capacity, n_kv_heads, head_dim]`).
/// Tracks active sequence length `len <= capacity` and provides exact logical/allocated byte accounting.
pub const KvCache = struct {
    allocator: std.mem.Allocator,
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    capacity: usize,
    len: usize,
    dtype: core.DType = .f32,
    k: []f32,
    v: []f32,

    pub fn init(
        allocator: std.mem.Allocator,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
    ) Error!KvCache {
        var cache = KvCache{
            .allocator = allocator,
            .n_layers = n_layers,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .capacity = capacity,
            .len = 0,
            .dtype = .f32,
            .k = &.{},
            .v = &.{},
        };
        try cache.ensureAllocated();
        return cache;
    }

    pub fn ensureAllocated(self: *KvCache) Error!void {
        if (self.capacity == 0 or self.k.len > 0) return;

        const kv_dim = std.math.mul(usize, self.n_kv_heads, self.head_dim) catch return error.ShapeOverflow;
        const per_layer = std.math.mul(usize, self.capacity, kv_dim) catch return error.ShapeOverflow;
        const total = std.math.mul(usize, self.n_layers, per_layer) catch return error.ShapeOverflow;

        const k_buf = try self.allocator.alloc(f32, total);
        errdefer self.allocator.free(k_buf);
        const v_buf = try self.allocator.alloc(f32, total);
        errdefer self.allocator.free(v_buf);

        @memset(k_buf, 0.0);
        @memset(v_buf, 0.0);
        self.k = k_buf;
        self.v = v_buf;
        self.len = 0;
    }

    pub fn release(self: *KvCache) void {
        if (self.k.len > 0) {
            self.allocator.free(self.k);
            self.k = &.{};
        }
        if (self.v.len > 0) {
            self.allocator.free(self.v);
            self.v = &.{};
        }
        self.len = 0;
    }

    pub fn deinit(self: *KvCache) void {
        self.release();
    }

    /// Resets active length to 0 and clears any previously written slots without reallocating.
    pub fn reset(self: *KvCache) void {
        if (self.len > 0 and self.k.len > 0) {
            const kv_dim = self.n_kv_heads * self.head_dim;
            const layer_stride = self.capacity * kv_dim;
            const active_elems = self.len * kv_dim;
            for (0..self.n_layers) |layer| {
                const base = layer * layer_stride;
                @memset(self.k[base .. base + active_elems], 0.0);
                @memset(self.v[base .. base + active_elems], 0.0);
            }
        }
        self.len = 0;
    }

    /// Logical byte footprint of active KV entries per PHOTON_SPEC §3.6 & §6.4:
    /// `2 * n_layers * len * n_kv_heads * head_dim * sizeof(dtype)`.
    pub fn logicalBytes(self: *const KvCache) u64 {
        const layers_u64: u64 = @intCast(self.n_layers);
        const len_u64: u64 = @intCast(self.len);
        const heads_u64: u64 = @intCast(self.n_kv_heads);
        const hd_u64: u64 = @intCast(self.head_dim);
        const dt_bytes: u64 = @intCast(self.dtype.byteSize());
        return 2 * layers_u64 * len_u64 * heads_u64 * hd_u64 * dt_bytes;
    }

    /// Currently allocated backing storage bytes (drops to `0` when released via `cancel()`).
    pub fn allocatedBytes(self: *const KvCache) u64 {
        return @as(u64, @intCast(self.k.len + self.v.len)) * @sizeOf(f32);
    }

    pub fn layerStride(self: *const KvCache) usize {
        return self.capacity * self.n_kv_heads * self.head_dim;
    }

    pub fn layerKConst(self: *const KvCache, layer: usize) []const f32 {
        std.debug.assert(layer < self.n_layers);
        const stride = self.layerStride();
        return self.k[layer * stride .. (layer + 1) * stride];
    }

    pub fn layerVConst(self: *const KvCache, layer: usize) []const f32 {
        std.debug.assert(layer < self.n_layers);
        const stride = self.layerStride();
        return self.v[layer * stride .. (layer + 1) * stride];
    }

    pub fn layerKMut(self: *KvCache, layer: usize) []f32 {
        std.debug.assert(layer < self.n_layers);
        const stride = self.layerStride();
        return self.k[layer * stride .. (layer + 1) * stride];
    }

    pub fn layerVMut(self: *KvCache, layer: usize) []f32 {
        std.debug.assert(layer < self.n_layers);
        const stride = self.layerStride();
        return self.v[layer * stride .. (layer + 1) * stride];
    }
};

/// Isolated per-request CPU generation session maintaining separate persistent encoder KV caches,
/// strictly bounded local decoder KV caches (`<= R_l + C_l - 1`), open partial chunk buffers,
/// active converter prefixes, active decoder reconstructions, and Convention-P `last_logits`.
pub const GenerationSession = struct {
    allocator: std.mem.Allocator,
    weights: *const photon.PhotonWeights,
    config: SessionConfig,
    sampler: sampler_mod.Sampler,
    counters: GenerationCounters,

    /// Precomputed cumulative strides `C_{<=l}` for `l = 0..num_levels` (`cum_strides[0] = 1`).
    cum_strides: [MAX_LEVELS + 1]usize,

    /// Persistent coarse encoder KV caches (`capacity = floor(max_context_tokens / C_{<=l})`).
    enc_kv: []KvCache,
    /// Strictly bounded chunk-local decoder KV caches (`capacity = R_l + C_l - 1 <= R_l + C_l`).
    dec_kv: []KvCache,

    /// Level-0 trailing partial tokens waiting to form a level-1 chunk (capacity `C_1`).
    open_tokens: []u32,
    open_tokens_len: usize,

    /// Partial encoder states waiting to form a chunk at level `lvl + 1` (`lvl = 1..L-1`).
    /// Index 0 is empty (level 0 uses `open_tokens`); index `lvl >= 1` holds up to `C_{lvl+1}` vectors of width `D`.
    open_enc_states: [][]f32,
    open_enc_counts: [MAX_LEVELS]usize,

    /// Unencoded tokens inside the open meta-context (used by `.hier_gen_meta`; capacity `B = C_{<=L}`).
    meta_pending_tokens: []u32,
    meta_pending_len: usize,

    /// Active converter prefix `U^(l)` for the currently open chunk at each level (`[R_l * decoderDimAt(lvl)]`).
    active_conv_prefix: [][]f32,
    /// Active conditioning / reconstructed latent at each level (`[d_model]`):
    /// - `active_rec_state[L - 1]` holds the current top-level conditioning latent `Z^(L)` (`start_latent` or `X^(L)[q_L - 1]`).
    /// - `active_rec_state[lvl]` for `lvl < L - 1` holds the active reconstruction `X_hat^(lvl + 1)` emitted by `dec[lvl + 1]`.
    active_rec_state: [][]f32,

    /// Convention-P next-token logits `[V]` predicting `t[tokens_ingested]` given `t[0..tokens_ingested - 1]`.
    last_logits: []f32,

    /// True once `prefill` has completed (valid `last_logits` ready).
    is_prefilled: bool,
    /// True after `cancel()` has been invoked (until `reset()`).
    cancelled: bool,

    pub fn init(
        allocator: std.mem.Allocator,
        weights: *const photon.PhotonWeights,
        config: SessionConfig,
    ) Error!GenerationSession {
        const cfg = &weights.config;
        try cfg.validate();

        if (config.mode == .rec_gen) {
            return error.UnsupportedMode;
        }
        if (config.eos_token_id) |eos| {
            if (eos >= cfg.vocab_size) return error.InvalidSessionConfig;
        }

        const sampler = try sampler_mod.Sampler.init(config.sampling);

        const num_levels = cfg.num_levels;
        const d_model = cfg.d_model;

        var cum_strides: [MAX_LEVELS + 1]usize = @splat(0);
        cum_strides[0] = 1;
        for (1..num_levels + 1) |l| {
            cum_strides[l] = try cfg.cumStride(l);
        }
        const meta_size = cum_strides[num_levels];

        const enc_kv = try allocator.alloc(KvCache, num_levels);
        var enc_init: usize = 0;
        errdefer {
            for (enc_kv[0..enc_init]) |*c| c.deinit();
            allocator.free(enc_kv);
        }
        for (0..num_levels) |lvl| {
            const cap = config.max_context_tokens / cum_strides[lvl + 1];
            enc_kv[lvl] = try KvCache.init(allocator, cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, cap);
            enc_init += 1;
        }

        const dec_kv = try allocator.alloc(KvCache, num_levels);
        var dec_init: usize = 0;
        errdefer {
            for (dec_kv[0..dec_init]) |*c| c.deinit();
            allocator.free(dec_kv);
        }
        for (0..num_levels) |lvl| {
            const local_cap = cfg.prefix_lens[lvl] + cfg.chunk_sizes[lvl] - 1;
            dec_kv[lvl] = try KvCache.init(allocator, cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, local_cap);
            dec_init += 1;
        }

        const open_tokens = try allocator.alloc(u32, cfg.chunk_sizes[0]);
        errdefer allocator.free(open_tokens);
        @memset(open_tokens, 0);

        const open_enc_states = try allocator.alloc([]f32, num_levels);
        var open_enc_init: usize = 0;
        errdefer {
            for (open_enc_states[0..open_enc_init]) |buf| {
                if (buf.len > 0) allocator.free(buf);
            }
            allocator.free(open_enc_states);
        }
        for (0..num_levels) |lvl| {
            if (lvl == 0) {
                open_enc_states[lvl] = &.{};
            } else {
                const cap_elems = std.math.mul(usize, cfg.chunk_sizes[lvl], d_model) catch return error.ShapeOverflow;
                const buf = try allocator.alloc(f32, cap_elems);
                @memset(buf, 0.0);
                open_enc_states[lvl] = buf;
            }
            open_enc_init += 1;
        }

        const meta_pending_tokens = try allocator.alloc(u32, meta_size);
        errdefer allocator.free(meta_pending_tokens);
        @memset(meta_pending_tokens, 0);

        const active_conv_prefix = try allocator.alloc([]f32, num_levels);
        var conv_init: usize = 0;
        errdefer {
            for (active_conv_prefix[0..conv_init]) |buf| allocator.free(buf);
            allocator.free(active_conv_prefix);
        }
        for (0..num_levels) |lvl| {
            const elems = std.math.mul(usize, cfg.prefix_lens[lvl], cfg.decoderDimAt(lvl)) catch return error.ShapeOverflow;
            const buf = try allocator.alloc(f32, elems);
            @memset(buf, 0.0);
            active_conv_prefix[lvl] = buf;
            conv_init += 1;
        }

        const active_rec_state = try allocator.alloc([]f32, num_levels);
        var rec_init: usize = 0;
        errdefer {
            for (active_rec_state[0..rec_init]) |buf| allocator.free(buf);
            allocator.free(active_rec_state);
        }
        for (0..num_levels) |lvl| {
            const buf = try allocator.alloc(f32, d_model);
            @memset(buf, 0.0);
            active_rec_state[lvl] = buf;
            rec_init += 1;
        }

        const last_logits = try allocator.alloc(f32, cfg.vocab_size);
        errdefer allocator.free(last_logits);
        @memset(last_logits, 0.0);

        return .{
            .allocator = allocator,
            .weights = weights,
            .config = config,
            .sampler = sampler,
            .counters = .{},
            .cum_strides = cum_strides,
            .enc_kv = enc_kv,
            .dec_kv = dec_kv,
            .open_tokens = open_tokens,
            .open_tokens_len = 0,
            .open_enc_states = open_enc_states,
            .open_enc_counts = @splat(0),
            .meta_pending_tokens = meta_pending_tokens,
            .meta_pending_len = 0,
            .active_conv_prefix = active_conv_prefix,
            .active_rec_state = active_rec_state,
            .last_logits = last_logits,
            .is_prefilled = false,
            .cancelled = false,
        };
    }

    pub fn deinit(self: *GenerationSession) void {
        for (self.enc_kv) |*c| c.deinit();
        self.allocator.free(self.enc_kv);

        for (self.dec_kv) |*c| c.deinit();
        self.allocator.free(self.dec_kv);

        self.allocator.free(self.open_tokens);

        for (self.open_enc_states) |buf| {
            if (buf.len > 0) self.allocator.free(buf);
        }
        self.allocator.free(self.open_enc_states);

        self.allocator.free(self.meta_pending_tokens);

        for (self.active_conv_prefix) |buf| self.allocator.free(buf);
        self.allocator.free(self.active_conv_prefix);

        for (self.active_rec_state) |buf| self.allocator.free(buf);
        self.allocator.free(self.active_rec_state);

        self.allocator.free(self.last_logits);
    }

    /// Resets all KV caches, open chunk buffers, active conditioning states, sampler RNG,
    /// and counters so post-reset execution is bit-identical to a freshly constructed session.
    /// If the session was previously cancelled, re-allocates released KV buffers.
    pub fn reset(self: *GenerationSession) Error!void {
        for (self.enc_kv) |*c| {
            try c.ensureAllocated();
            c.reset();
        }
        for (self.dec_kv) |*c| {
            try c.ensureAllocated();
            c.reset();
        }

        @memset(self.open_tokens, 0);
        self.open_tokens_len = 0;

        for (self.open_enc_states) |buf| {
            if (buf.len > 0) @memset(buf, 0.0);
        }
        self.open_enc_counts = @splat(0);

        @memset(self.meta_pending_tokens, 0);
        self.meta_pending_len = 0;

        for (self.active_conv_prefix) |buf| @memset(buf, 0.0);
        for (self.active_rec_state) |buf| @memset(buf, 0.0);
        @memset(self.last_logits, 0.0);

        self.sampler.reset();
        self.counters.reset();
        self.is_prefilled = false;
        self.cancelled = false;
    }

    /// Cancels the session and immediately releases all per-session KV backing buffers
    /// without affecting any other session (PHOTON_SPEC §6.3).
    pub fn cancel(self: *GenerationSession) void {
        self.cancelled = true;
        self.is_prefilled = false;
        for (self.enc_kv) |*c| c.release();
        for (self.dec_kv) |*c| c.release();
        self.open_tokens_len = 0;
        self.open_enc_counts = @splat(0);
        self.meta_pending_len = 0;
    }

    pub fn modelConfig(self: *const GenerationSession) *const photon.PhotonConfig {
        return &self.weights.config;
    }

    pub fn cumStride(self: *const GenerationSession, level_1based: usize) usize {
        std.debug.assert(level_1based <= self.weights.config.num_levels);
        return self.cum_strides[level_1based];
    }

    pub fn openTokens(self: *const GenerationSession) []const u32 {
        return self.open_tokens[0..self.open_tokens_len];
    }

    pub fn openEncStates(self: *const GenerationSession, lvl: usize) []const f32 {
        std.debug.assert(lvl < self.weights.config.num_levels);
        if (lvl == 0) return &.{};
        return self.open_enc_states[lvl][0 .. self.open_enc_counts[lvl] * self.weights.config.d_model];
    }

    pub fn activeConvPrefix(self: *const GenerationSession, lvl: usize) []const f32 {
        std.debug.assert(lvl < self.weights.config.num_levels);
        return self.active_conv_prefix[lvl];
    }

    pub fn activeRecState(self: *const GenerationSession, lvl: usize) []const f32 {
        std.debug.assert(lvl < self.weights.config.num_levels);
        return self.active_rec_state[lvl];
    }

    /// Returns the Convention-P logits `[V]` predicting `t[tokens_ingested]`.
    pub fn nextLogits(self: *const GenerationSession) Error![]const f32 {
        if (self.cancelled) return error.Cancelled;
        if (!self.is_prefilled) return error.SessionNotPrefilled;
        return self.last_logits;
    }

    pub fn encoderKvLen(self: *const GenerationSession, lvl: usize) usize {
        std.debug.assert(lvl < self.enc_kv.len);
        return self.enc_kv[lvl].len;
    }

    pub fn decoderKvLen(self: *const GenerationSession, lvl: usize) usize {
        std.debug.assert(lvl < self.dec_kv.len);
        return self.dec_kv[lvl].len;
    }

    pub fn totalEncoderKvLogicalBytes(self: *const GenerationSession) u64 {
        var total: u64 = 0;
        for (self.enc_kv) |*c| total += c.logicalBytes();
        return total;
    }

    pub fn totalDecoderKvLogicalBytes(self: *const GenerationSession) u64 {
        var total: u64 = 0;
        for (self.dec_kv) |*c| total += c.logicalBytes();
        return total;
    }

    pub fn totalKvLogicalBytes(self: *const GenerationSession) u64 {
        return self.totalEncoderKvLogicalBytes() + self.totalDecoderKvLogicalBytes();
    }

    pub fn totalAllocatedKvBytes(self: *const GenerationSession) u64 {
        var total: u64 = 0;
        for (self.enc_kv) |*c| total += c.allocatedBytes();
        for (self.dec_kv) |*c| total += c.allocatedBytes();
        return total;
    }
};
