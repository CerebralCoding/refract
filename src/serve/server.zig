const std = @import("std");
const Io = std.Io;
const http = std.http;
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const generation = @import("../generation/mod.zig");
const scheduler_mod = @import("../scheduler/mod.zig");
const vision = @import("../vision/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const muse = @import("../muse/mod.zig");
const inkling2 = @import("../inkling2/mod.zig");
const template = @import("template.zig");
const jinja = @import("jinja.zig");
const tool_parser = @import("tool_parser.zig");
const json_mask = @import("json_mask.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const vision_cache_mod = @import("vision_cache.zig");
const auth_mod = @import("auth.zig");
const metrics_mod = @import("metrics.zig");
const q38p_backend = @import("q38p_backend.zig");
const q4_backend = @import("q4_backend.zig");
const muse_backend = @import("muse_backend.zig");
const inkling2_backend = @import("inkling2_backend.zig");
const responses_mod = @import("responses.zig");
const messages_mod = @import("messages.zig");

pub const DEFAULT_HOST = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 8080;
pub const DEFAULT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
pub const DEFAULT_MAX_TOKENS: usize = 256;
pub const MAX_ALLOWED_MAX_TOKENS: usize = 131_072;
pub const MAX_JSON_BODY_DEPTH: usize = 4096;
pub const MAX_ERROR_MESSAGE_BYTES: usize = 512;
pub const DEFAULT_STALL_TIMEOUT_MS: u64 = 300_000;
pub const DEFAULT_CLIENT_RECV_TIMEOUT_SEC: i64 = 300;
pub const DEFAULT_KEEPALIVE_INTERVAL_MS: u64 = 5_000;
pub const DEFAULT_EOF_DRAIN_TIMEOUT_MS: u64 = 50;

pub const ServerConfig = struct {
    host: []const u8 = DEFAULT_HOST,
    port: u16 = DEFAULT_PORT,
    model_id: []const u8 = "refract-local",
    max_concurrency: usize = 8,
    /// Bounded admission queue cap (`null` defaults to `max_concurrency + 32`).
    /// When saturated, incoming generation requests immediately receive `503 Service Unavailable`
    /// with `Retry-After: 1`.
    max_queued_requests: ?usize = null,
    max_context_tokens: usize = 4096,
    /// Maximum prompt tokens processed per scheduler tick (`0` disables chunked prefill).
    prefill_chunk_tokens: usize = 512,
    /// Optional explicit GPU memory budget override for dynamic admission & prefix-cache eviction
    /// (`null` uses the scheduler default of 80% of `recommendedMaxWorkingSetSize`).
    max_gpu_budget_bytes: ?u64 = null,
    max_body_bytes: usize = DEFAULT_MAX_BODY_BYTES,
    /// Stall timeout in milliseconds of token silence (NOT total wall clock; default 300s).
    stall_timeout_ms: u64 = DEFAULT_STALL_TIMEOUT_MS,
    /// SSE socket-level keepalive interval (`: keepalive\n\n`) during silent intervals (default 5s).
    keepalive_interval_ms: u64 = DEFAULT_KEEPALIVE_INTERVAL_MS,
    /// Brief bounded drain wait after TCP FIN (`shutdown(.send)`) on SSE sockets.
    eof_drain_timeout_ms: u64 = DEFAULT_EOF_DRAIN_TIMEOUT_MS,
    kv_precision: metal.KvPrecision = .i8,
    sparse_recall_top_k_override: ?u32 = null,
    /// Keeps lower encoders resident in server mode so continuous prefill & multi-turn
    /// tool loops work indefinitely without reloading weights (default: true).
    retain_encoder_for_multiturn: bool = true,
    prefix_cache: prefix_cache_mod.PrefixCacheConfig = .{},
    /// Optional borrowed compiled Jinja2 chat template (falls back to ChatML when null).
    chat_template: ?*const template.ChatTemplate = null,
    /// Optional Bearer authentication configuration.
    auth: auth_mod.AuthConfig = .{},
    /// Enables Prometheus `/metrics` endpoint and atomic counters (default: true).
    enable_metrics: bool = true,
    /// Optional borrowed `Int8KernelLib` shared with the scheduler.
    borrowed_int8_kernels: ?*const metal.int8_kernels.Int8KernelLib = null,
    /// Optional artificial per-tick delay in ms for deterministic keepalive / queue tests (0 = off).
    test_tick_delay_ms: u64 = 0,
    /// Bounded cap on concurrent HTTP connection handler threads (`null` defaults to
    /// `max(effectiveMaxQueuedRequests() * 2 + 16, 128)`). Excess connections receive `503`.
    max_connections: ?usize = null,

    pub fn effectiveMaxQueuedRequests(self: ServerConfig) usize {
        return self.max_queued_requests orelse (self.max_concurrency + 32);
    }

    pub fn effectiveMaxConnections(self: ServerConfig) usize {
        return self.max_connections orelse @max(self.effectiveMaxQueuedRequests() * 2 + 16, 128);
    }
};

pub const HealthSnapshot = struct {
    active_requests: usize = 0,
    queued_requests: usize = 0,
    prefix_cache_entries: usize = 0,
    prefix_cache_hits: u64 = 0,
    prefix_cache_misses: u64 = 0,
    prefix_cache_evictions: u64 = 0,
    prefix_cache_gpu_bytes: u64 = 0,
    cached_prompt_tokens: u64 = 0,
    total_requests_served: u64 = 0,
    spec_proposed: u64 = 0,
    spec_accepted: u64 = 0,
    guest_requests: u64 = 0,
};

const JobTokenEvent = struct {
    token: u32,
    logprob: ?generation.TokenLogprob = null,
};

const TokenWaitResult = union(enum) {
    token: JobTokenEvent,
    timeout,
    done,
};

const TokenBatchWaitResult = union(enum) {
    tokens: usize,
    timeout,
    done,
};

const GenerationJob = struct {
    allocator: std.mem.Allocator,
    io: Io,
    job_id: u64,
    prompt: []u32,
    max_new_tokens: usize,
    session_config: generation.SessionConfig,
    mask: ?json_mask.ConstrainedJsonMask = null,
    think_budget: ?q38p_backend.ThinkBudgetConfig = null,
    think_open_token_id: ?u32 = null,
    think_close_tokens: []u32 = &.{},
    stop_token_ids: []u32 = &.{},

    // Optional decoded multimodal image tensors + segments owned by this job.
    image_tensors: []core.HostTensor = &.{},
    multimodal_segments: []vision.PromptSegment = &.{},
    q38p_images: []qwen38.PreprocessedImage = &.{},
    q38p_preencoded: []qwen38.EncodedImageResult = &.{},
    muse_images: []muse.MusePreprocessedImage = &.{},
    muse_preencoded: []?[]f32 = &.{},
    muse_preencoded_views: []?[]const f32 = &.{},
    image_cache_keys: []?vision_cache_mod.VisionCacheKey = &.{},
    // Optional pre-encoded multimodal embeddings & flags for Inkling-2 backend.
    inkling2_image_embeds: ?[]f32 = null,
    inkling2_image_hash: u64 = 0,
    inkling2_strict_determinism: bool = false,
    // Optional prompt text tail for Qwen4 suffix diff/JSON shadow indexing.
    shadow_prompt_tail: []u8 = &.{},

    // Synchronization between HTTP connection handler (consumer) and GPU worker (producer).
    mutex: Io.Mutex = .init,
    cond: Io.Condition = .init,
    tokens: std.ArrayList(u32) = .empty,
    logprobs: std.ArrayList(?generation.TokenLogprob) = .empty,
    read_cursor: usize = 0,

    // Worker-side tracking fields (owned by GPU worker thread while active).
    sched_id: ?u64 = null,
    emitted_pushed: usize = 0,
    captured_snapshot: ?metal.MetalPrefixSnapshot = null,
    pinned_prefix_id: ?u64 = null,

    // Shared completion / error / cancellation state.
    cancel_requested: std.atomic.Value(bool) = .init(false),
    done: bool = false,
    failed: bool = false,
    error_status: http.Status = .internal_server_error,
    error_code: ?[]const u8 = null,
    error_message: []const u8 = "",
    stop_reason: generation.StopReason = .max_tokens,
    cached_prompt_tokens: usize = 0,
    prompt_tokens: usize = 0,
    completion_tokens: usize = 0,

    fn deinit(self: *GenerationJob) void {
        if (self.mask) |*m| m.deinit();
        if (self.think_close_tokens.len > 0) self.allocator.free(self.think_close_tokens);
        if (self.stop_token_ids.len > 0) self.allocator.free(self.stop_token_ids);
        if (self.captured_snapshot) |*snap| snap.deinit();
        if (self.multimodal_segments.len > 0) self.allocator.free(self.multimodal_segments);
        for (self.image_tensors) |*t| t.deinit();
        if (self.image_tensors.len > 0) self.allocator.free(self.image_tensors);
        for (self.q38p_images) |*qi| qi.deinit();
        if (self.q38p_images.len > 0) self.allocator.free(self.q38p_images);
        for (self.q38p_preencoded) |*qe| qe.deinit();
        if (self.q38p_preencoded.len > 0) self.allocator.free(self.q38p_preencoded);
        for (self.muse_images) |*mi| mi.deinit();
        if (self.muse_images.len > 0) self.allocator.free(self.muse_images);
        for (self.muse_preencoded) |me_opt| {
            if (me_opt) |me| self.allocator.free(me);
        }
        if (self.muse_preencoded.len > 0) self.allocator.free(self.muse_preencoded);
        if (self.muse_preencoded_views.len > 0) self.allocator.free(self.muse_preencoded_views);
        if (self.image_cache_keys.len > 0) self.allocator.free(self.image_cache_keys);
        if (self.inkling2_image_embeds) |e| if (e.len > 0) self.allocator.free(e);
        if (self.shadow_prompt_tail.len > 0) self.allocator.free(self.shadow_prompt_tail);
        if (self.prompt.len > 0) self.allocator.free(self.prompt);
        self.tokens.deinit(self.allocator);
        self.logprobs.deinit(self.allocator);
    }

    fn pushToken(self: *GenerationJob, tok: u32, lp: ?generation.TokenLogprob) !void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (lp != null or self.logprobs.items.len > 0) {
            try self.logprobs.ensureUnusedCapacity(self.allocator, (self.tokens.items.len - self.logprobs.items.len) + 1);
            while (self.logprobs.items.len < self.tokens.items.len) {
                self.logprobs.appendAssumeCapacity(null);
            }
            self.logprobs.appendAssumeCapacity(lp);
        }
        try self.tokens.append(self.allocator, tok);
        self.completion_tokens += 1;
        self.cond.signal(self.io);
    }

    /// Coalesces a speculative burst of tokens under a single mutex lock + single condvar signal.
    fn pushTokensBatch(
        self: *GenerationJob,
        toks: []const u32,
        lps: ?[]const generation.TokenLogprob,
    ) !void {
        if (toks.len == 0) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const has_lps = (lps != null and lps.?.len > 0) or self.logprobs.items.len > 0;
        if (has_lps) {
            const pad = self.tokens.items.len - self.logprobs.items.len;
            try self.logprobs.ensureUnusedCapacity(self.allocator, pad + toks.len);
            for (0..pad) |_| self.logprobs.appendAssumeCapacity(null);
            for (0..toks.len) |i| {
                const lp: ?generation.TokenLogprob = if (lps) |lp_slice|
                    if (i < lp_slice.len) lp_slice[i] else null
                else
                    null;
                self.logprobs.appendAssumeCapacity(lp);
            }
        }
        try self.tokens.appendSlice(self.allocator, toks);
        self.completion_tokens += toks.len;
        self.cond.signal(self.io);
    }

    fn pushTokensBatchOptLps(
        self: *GenerationJob,
        toks: []const u32,
        lps: []const ?generation.TokenLogprob,
    ) !void {
        if (toks.len == 0) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const has_lps = lps.len > 0 or self.logprobs.items.len > 0;
        if (has_lps) {
            const pad = self.tokens.items.len - self.logprobs.items.len;
            try self.logprobs.ensureUnusedCapacity(self.allocator, pad + toks.len);
            for (0..pad) |_| self.logprobs.appendAssumeCapacity(null);
            for (0..toks.len) |i| {
                const lp: ?generation.TokenLogprob = if (i < lps.len) lps[i] else null;
                self.logprobs.appendAssumeCapacity(lp);
            }
        }
        try self.tokens.appendSlice(self.allocator, toks);
        self.completion_tokens += toks.len;
        self.cond.signal(self.io);
    }

    fn markDone(self: *GenerationJob, reason: generation.StopReason, cached_toks: usize) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.stop_reason = reason;
        self.cached_prompt_tokens = cached_toks;
        self.done = true;
        self.cond.broadcast(self.io);
    }

    fn markFailed(self: *GenerationJob, msg: []const u8) void {
        self.markFailedWithStatus(.internal_server_error, msg);
    }

    fn markFailedWithStatus(self: *GenerationJob, status: http.Status, msg: []const u8) void {
        self.markFailedWithStatusAndCode(status, null, msg);
    }

    fn markFailedWithStatusAndCode(
        self: *GenerationJob,
        status: http.Status,
        code: ?[]const u8,
        msg: []const u8,
    ) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.failed = true;
        self.error_status = status;
        self.error_code = code;
        self.error_message = msg;
        self.done = true;
        self.cond.broadcast(self.io);
    }

    inline fn drainAvailableLocked(self: *GenerationJob, out_buf: []JobTokenEvent) usize {
        const avail = @min(self.tokens.items.len - self.read_cursor, out_buf.len);
        const start = self.read_cursor;
        const has_lps = self.logprobs.items.len >= start + avail;
        for (0..avail) |i| {
            out_buf[i] = .{
                .token = self.tokens.items[start + i],
                .logprob = if (has_lps) self.logprobs.items[start + i] else null,
            };
        }
        self.read_cursor = start + avail;
        // Reclaim buffer immediately when consumer catches up so long streams stay O(1) RAM.
        if (self.read_cursor == self.tokens.items.len) {
            self.tokens.clearRetainingCapacity();
            self.logprobs.clearRetainingCapacity();
            self.read_cursor = 0;
        }
        return avail;
    }

    /// Waits up to `timeout_ms` for at least one token or job completion, then drains all
    /// currently buffered tokens (up to `out_buf.len`) under a single mutex acquisition.
    fn drainTokensTimeout(self: *GenerationJob, timeout_ms: u64, out_buf: []JobTokenEvent) TokenBatchWaitResult {
        std.debug.assert(out_buf.len > 0);
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.read_cursor < self.tokens.items.len) {
            return .{ .tokens = self.drainAvailableLocked(out_buf) };
        }
        if (self.done) return .done;

        const wait_ms: i64 = @intCast(@max(@as(u64, 1), @min(timeout_ms, 60_000)));
        self.cond.waitTimeout(self.io, &self.mutex, .{
            .duration = .{ .raw = .fromMilliseconds(wait_ms), .clock = .awake },
        }) catch |err| switch (err) {
            error.Timeout => {
                if (self.read_cursor < self.tokens.items.len) {
                    return .{ .tokens = self.drainAvailableLocked(out_buf) };
                }
                if (self.done) return .done;
                return .timeout;
            },
            error.Canceled => return .done,
        };

        if (self.read_cursor < self.tokens.items.len) {
            return .{ .tokens = self.drainAvailableLocked(out_buf) };
        }
        if (self.done) return .done;
        return .timeout;
    }

    fn waitUntilDone(self: *GenerationJob) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (!self.done) {
            self.cond.waitUncancelable(self.io, &self.mutex);
        }
    }
};

// Global atomic signal flag for graceful SIGINT/SIGTERM CLI shutdown.
var g_signal_stop: std.atomic.Value(bool) = .init(false);

fn handleShutdownSignal(_: std.posix.SIG) callconv(.c) void {
    g_signal_stop.store(true, .release);
}

pub fn installSignalHandlers() void {
    g_signal_stop.store(false, .release);
    const act = std.posix.Sigaction{
        .handler = .{ .handler = handleShutdownSignal },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    std.posix.sigaction(std.posix.SIG.INT, &act, null);
    std.posix.sigaction(std.posix.SIG.TERM, &act, null);
}

pub fn signalStopRequested() bool {
    return g_signal_stop.load(.acquire);
}

pub const RfrtBackend = struct {
    kernels: *const metal.PhotonKernelLib,
    weights: *const metal.MetalPhotonWeights,
    meta_stride: usize,
};

pub const ServeBackend = union(enum) {
    rfrt: RfrtBackend,
    q38p: *q38p_backend.Q38pServeEngine,
    qwen4: *q4_backend.Qwen4ServeEngine,
    muse: *muse_backend.MuseServeEngine,
    inkling2: *inkling2_backend.Inkling2ServeEngine,
};

const UnifiedStreamParser = union(enum) {
    generic: tool_parser.StreamParser,
    inkling: inkling2_backend.InklingStreamParser,

    fn deinit(self: *UnifiedStreamParser) void {
        switch (self.*) {
            .generic => |*p| p.deinit(),
            .inkling => |*p| p.deinit(),
        }
    }

    fn pushTokenBorrowed(self: *UnifiedStreamParser, server: *const RefractServer, tok: u32) !tool_parser.StreamDeltaView {
        switch (self.*) {
            .generic => |*p| {
                const raw: []const u8 = if (tok < server.vocab_table.vocab_size)
                    server.vocab_table.tokenBytes(tok)
                else
                    return .{};
                return p.pushTokenBytesBorrowed(raw);
            },
            .inkling => |*p| return p.pushTokenBorrowed(tok),
        }
    }

    fn finishBorrowed(self: *UnifiedStreamParser) !tool_parser.StreamDeltaView {
        switch (self.*) {
            .generic => |*p| return p.finishBorrowed(),
            .inkling => |*p| return p.finishBorrowed(),
        }
    }

    fn isStopped(self: *const UnifiedStreamParser) bool {
        return switch (self.*) {
            .generic => |*p| p.isStopped(),
            .inkling => |*p| p.isStopped(),
        };
    }

    fn hitStopSequence(self: *const UnifiedStreamParser) bool {
        return switch (self.*) {
            .generic => false,
            .inkling => |*p| p.hitStopSequence(),
        };
    }

    fn matchedStopSequence(self: *const UnifiedStreamParser) ?[]const u8 {
        return switch (self.*) {
            .generic => null,
            .inkling => |*p| p.matchedStopSequence(),
        };
    }

    fn wasRepetitionStopped(self: *const UnifiedStreamParser) bool {
        return switch (self.*) {
            .generic => |*p| p.wasRepetitionStopped(),
            .inkling => false,
        };
    }

    fn hadTruncatedToolCall(self: *const UnifiedStreamParser) bool {
        return switch (self.*) {
            .generic => |*p| p.hadTruncatedToolCall(),
            .inkling => false,
        };
    }

    fn hasEmittedToolCalls(self: *const UnifiedStreamParser) bool {
        return switch (self.*) {
            .generic => |*p| p.hasEmittedToolCalls(),
            .inkling => |*p| p.hasEmittedToolCalls(),
        };
    }

    fn reasoningTokenCount(self: *const UnifiedStreamParser) usize {
        return switch (self.*) {
            .generic => |*p| p.reasoningTokenCount(),
            .inkling => |*p| p.reasoningTokenCount(),
        };
    }

    fn isInThinkBlock(self: *const UnifiedStreamParser) bool {
        return switch (self.*) {
            .generic => |*p| p.isInThinkBlock(),
            .inkling => |*p| p.isInThinkBlock(),
        };
    }

    fn isInToolCall(self: *const UnifiedStreamParser) bool {
        return switch (self.*) {
            .generic => |*p| p.isInToolCall(),
            .inkling => |*p| p.isInToolCall(),
        };
    }

    fn isInContentPhase(self: *const UnifiedStreamParser) bool {
        return switch (self.*) {
            .generic => true,
            .inkling => |*p| p.isInContentPhase(),
        };
    }
};

/// Pure-Zig OpenAI-compatible HTTP/1.1 serving engine running a dedicated single GPU
/// worker (`ConcurrentScheduler` in `.batched_nax` mode for dense `photon-hierarchical`
/// `.rfrt` or `Q38pServeEngine` for `qwen38-hybrid-photon` `.rfrt`) with Jinja2 chat templates, span-provenance tokenization, full JSON Schema
/// constrained decoding, O(N) `<think>` separation, multi-family tool calling, Bearer auth,
/// Prometheus `/metrics`, bounded backpressure (`503`), and stall timeouts.
pub const RefractServer = struct {
    allocator: std.mem.Allocator,
    io: Io,
    config: ServerConfig,
    device: *metal.Device,
    backend: ServeBackend,
    tokenizer: *const model.Tokenizer,
    vocab_table: json_mask.VocabByteTable,
    schema_cache: json_mask.CompiledSchemaCache,
    vision_cache: vision_cache_mod.VisionEmbedCache,
    specials: template.SpecialTokenIds,
    inkling_ctrl: inkling2_backend.InklingControlTokens = .{},
    think_open_token_id: ?u32,
    think_close_token_id: ?u32,
    created_ts: i64,
    auth: auth_mod.AuthState,
    metrics: metrics_mod.MetricsRegistry,
    response_store: responses_mod.ResponseStore,

    // Bound TCP listener (valid after `start()`).
    net_server: ?Io.net.Server = null,
    bound_port: u16 = 0,
    listening: std.atomic.Value(bool) = .init(false),
    stopping: std.atomic.Value(bool) = .init(false),

    // Dedicated GPU worker queue & synchronization.
    worker_mutex: Io.Mutex = .init,
    worker_cond: Io.Condition = .init,
    inbox: std.ArrayList(*GenerationJob) = .empty,
    inbox_len_atomic: std.atomic.Value(usize) = .init(0),
    /// Tracks strictly in-flight active generation POST requests (incremented on POST start,
    /// `defer` decremented on request finish) rather than open keep-alive TCP sockets.
    active_gen_reqs_atomic: std.atomic.Value(usize) = .init(0),
    pending_accept_handshakes: std.atomic.Value(usize) = .init(0),
    worker_pending_count: std.atomic.Value(usize) = .init(0),
    next_job_id: u64 = 1,
    next_resp_id: std.atomic.Value(u64) = .init(1),

    // Live telemetry snapshot updated by the GPU worker thread.
    stats_mutex: Io.Mutex = .init,
    health: HealthSnapshot = .{},

    // Active HTTP client handler threads (detached on spawn; awaited via condvar on shutdown).
    conn_mutex: Io.Mutex = .init,
    conn_cond: Io.Condition = .init,
    active_conns: usize = 0,

    worker_thread: ?std.Thread = null,
    accept_thread: ?std.Thread = null,

    pub fn init(
        allocator: std.mem.Allocator,
        io: Io,
        device: *metal.Device,
        kernels: *const metal.PhotonKernelLib,
        weights: *const metal.MetalPhotonWeights,
        tokenizer: *const model.Tokenizer,
        config: ServerConfig,
    ) !*RefractServer {
        const self = try allocator.create(RefractServer);
        errdefer allocator.destroy(self);

        const cfg = &weights.config;
        const meta_stride = try cfg.cumStride(cfg.num_levels);

        var auth_state = try auth_mod.AuthState.initFromConfig(allocator, Io.Dir.cwd(), io, config.auth);
        errdefer auth_state.deinit();

        var vocab_table = try json_mask.VocabByteTable.init(allocator, tokenizer);
        errdefer vocab_table.deinit();

        const now_ts = Io.Timestamp.now(io, .real);
        const created_sec: i64 = @intCast(@divFloor(now_ts.nanoseconds, std.time.ns_per_s));

        self.* = .{
            .allocator = allocator,
            .io = io,
            .config = config,
            .device = device,
            .backend = .{ .rfrt = .{
                .kernels = kernels,
                .weights = weights,
                .meta_stride = meta_stride,
            } },
            .tokenizer = tokenizer,
            .vocab_table = vocab_table,
            .schema_cache = json_mask.CompiledSchemaCache.init(allocator),
            .vision_cache = vision_cache_mod.VisionEmbedCache.init(allocator),
            .specials = template.SpecialTokenIds.detect(tokenizer),
            .think_open_token_id = tokenizer.lookupTokenId("<think>"),
            .think_close_token_id = tokenizer.lookupTokenId("</think>"),
            .created_ts = created_sec,
            .auth = auth_state,
            .metrics = metrics_mod.MetricsRegistry.init(config.enable_metrics),
            .response_store = responses_mod.ResponseStore.init(allocator),
        };
        return self;
    }

    pub fn initQ38p(
        allocator: std.mem.Allocator,
        io: Io,
        device: *metal.Device,
        engine: *q38p_backend.Q38pServeEngine,
        tokenizer: *const model.Tokenizer,
        config: ServerConfig,
    ) !*RefractServer {
        const self = try allocator.create(RefractServer);
        errdefer allocator.destroy(self);

        var eff_config = config;
        eff_config.max_context_tokens = @min(config.max_context_tokens, engine.maxContextTokens());

        var auth_state = try auth_mod.AuthState.initFromConfig(allocator, Io.Dir.cwd(), io, eff_config.auth);
        errdefer auth_state.deinit();

        var vocab_table = try json_mask.VocabByteTable.init(allocator, tokenizer);
        errdefer vocab_table.deinit();

        const now_ts = Io.Timestamp.now(io, .real);
        const created_sec: i64 = @intCast(@divFloor(now_ts.nanoseconds, std.time.ns_per_s));

        self.* = .{
            .allocator = allocator,
            .io = io,
            .config = eff_config,
            .device = device,
            .backend = .{ .q38p = engine },
            .tokenizer = tokenizer,
            .vocab_table = vocab_table,
            .schema_cache = json_mask.CompiledSchemaCache.init(allocator),
            .vision_cache = vision_cache_mod.VisionEmbedCache.init(allocator),
            .specials = template.SpecialTokenIds.detect(tokenizer),
            .think_open_token_id = tokenizer.lookupTokenId("<think>"),
            .think_close_token_id = tokenizer.lookupTokenId("</think>"),
            .created_ts = created_sec,
            .auth = auth_state,
            .metrics = metrics_mod.MetricsRegistry.init(eff_config.enable_metrics),
            .response_store = responses_mod.ResponseStore.init(allocator),
        };
        return self;
    }

    pub fn initQwen4(
        allocator: std.mem.Allocator,
        io: Io,
        device: *metal.Device,
        engine: *q4_backend.Qwen4ServeEngine,
        tokenizer: *const model.Tokenizer,
        config: ServerConfig,
    ) !*RefractServer {
        return initQwen4WithVocabTable(allocator, io, device, engine, tokenizer, null, config);
    }

    pub fn initQwen4WithVocabTable(
        allocator: std.mem.Allocator,
        io: Io,
        device: *metal.Device,
        engine: *q4_backend.Qwen4ServeEngine,
        tokenizer: *const model.Tokenizer,
        prebuilt_vocab_table: ?json_mask.VocabByteTable,
        config: ServerConfig,
    ) !*RefractServer {
        const self = try allocator.create(RefractServer);
        errdefer allocator.destroy(self);

        var eff_config = config;
        eff_config.max_context_tokens = @min(config.max_context_tokens, engine.maxContextTokens());

        var auth_state = try auth_mod.AuthState.initFromConfig(allocator, Io.Dir.cwd(), io, eff_config.auth);
        errdefer auth_state.deinit();

        var vocab_table = if (prebuilt_vocab_table) |vt| vt else try json_mask.VocabByteTable.init(allocator, tokenizer);
        errdefer vocab_table.deinit();

        const now_ts = Io.Timestamp.now(io, .real);
        const created_sec: i64 = @intCast(@divFloor(now_ts.nanoseconds, std.time.ns_per_s));

        self.* = .{
            .allocator = allocator,
            .io = io,
            .config = eff_config,
            .device = device,
            .backend = .{ .qwen4 = engine },
            .tokenizer = tokenizer,
            .vocab_table = vocab_table,
            .schema_cache = json_mask.CompiledSchemaCache.init(allocator),
            .vision_cache = vision_cache_mod.VisionEmbedCache.init(allocator),
            .specials = template.SpecialTokenIds.detect(tokenizer),
            .think_open_token_id = tokenizer.lookupTokenId("<think>"),
            .think_close_token_id = tokenizer.lookupTokenId("</think>"),
            .created_ts = created_sec,
            .auth = auth_state,
            .metrics = metrics_mod.MetricsRegistry.init(eff_config.enable_metrics),
            .response_store = responses_mod.ResponseStore.init(allocator),
        };
        return self;
    }

    pub fn initMuse(
        allocator: std.mem.Allocator,
        io: Io,
        device: *metal.Device,
        engine: *muse_backend.MuseServeEngine,
        tokenizer: *const model.Tokenizer,
        config: ServerConfig,
    ) !*RefractServer {
        const self = try allocator.create(RefractServer);
        errdefer allocator.destroy(self);

        var eff_config = config;
        eff_config.max_context_tokens = @min(config.max_context_tokens, engine.maxContextTokens());

        var auth_state = try auth_mod.AuthState.initFromConfig(allocator, Io.Dir.cwd(), io, eff_config.auth);
        errdefer auth_state.deinit();

        var vocab_table = try json_mask.VocabByteTable.init(allocator, tokenizer);
        errdefer vocab_table.deinit();

        const now_ts = Io.Timestamp.now(io, .real);
        const created_sec: i64 = @intCast(@divFloor(now_ts.nanoseconds, std.time.ns_per_s));

        self.* = .{
            .allocator = allocator,
            .io = io,
            .config = eff_config,
            .device = device,
            .backend = .{ .muse = engine },
            .tokenizer = tokenizer,
            .vocab_table = vocab_table,
            .schema_cache = json_mask.CompiledSchemaCache.init(allocator),
            .vision_cache = vision_cache_mod.VisionEmbedCache.init(allocator),
            .specials = template.SpecialTokenIds.detect(tokenizer),
            .think_open_token_id = tokenizer.lookupTokenId("<think>"),
            .think_close_token_id = tokenizer.lookupTokenId("</think>"),
            .created_ts = created_sec,
            .auth = auth_state,
            .metrics = metrics_mod.MetricsRegistry.init(eff_config.enable_metrics),
            .response_store = responses_mod.ResponseStore.init(allocator),
        };
        return self;
    }

    pub fn initInkling2(
        allocator: std.mem.Allocator,
        io: Io,
        device: *metal.Device,
        engine: *inkling2_backend.Inkling2ServeEngine,
        tokenizer: *const model.Tokenizer,
        config: ServerConfig,
    ) !*RefractServer {
        const self = try allocator.create(RefractServer);
        errdefer allocator.destroy(self);

        var eff_config = config;
        eff_config.max_context_tokens = @min(config.max_context_tokens, engine.maxContextTokens());

        var auth_state = try auth_mod.AuthState.initFromConfig(allocator, Io.Dir.cwd(), io, eff_config.auth);
        errdefer auth_state.deinit();

        var vocab_table = try json_mask.VocabByteTable.init(allocator, tokenizer);
        errdefer vocab_table.deinit();

        const now_ts = Io.Timestamp.now(io, .real);
        const created_sec: i64 = @intCast(@divFloor(now_ts.nanoseconds, std.time.ns_per_s));

        self.* = .{
            .allocator = allocator,
            .io = io,
            .config = eff_config,
            .device = device,
            .backend = .{ .inkling2 = engine },
            .tokenizer = tokenizer,
            .vocab_table = vocab_table,
            .schema_cache = json_mask.CompiledSchemaCache.init(allocator),
            .vision_cache = vision_cache_mod.VisionEmbedCache.init(allocator),
            .specials = template.SpecialTokenIds.detect(tokenizer),
            .inkling_ctrl = inkling2_backend.InklingControlTokens.detect(tokenizer),
            .think_open_token_id = tokenizer.lookupTokenId("<think>"),
            .think_close_token_id = tokenizer.lookupTokenId("</think>"),
            .created_ts = created_sec,
            .auth = auth_state,
            .metrics = metrics_mod.MetricsRegistry.init(eff_config.enable_metrics),
            .response_store = responses_mod.ResponseStore.init(allocator),
        };
        return self;
    }

    pub fn deinit(self: *RefractServer) void {
        self.stop();
        self.response_store.deinit();
        self.auth.deinit();
        self.vision_cache.deinit();
        self.schema_cache.deinit();
        self.vocab_table.deinit();
        self.inbox.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    pub fn boundPort(self: *const RefractServer) u16 {
        return self.bound_port;
    }

    pub fn healthSnapshot(self: *RefractServer) HealthSnapshot {
        self.stats_mutex.lockUncancelable(self.io);
        defer self.stats_mutex.unlock(self.io);
        return self.health;
    }

    /// Binds the TCP listening socket and spawns the dedicated GPU worker thread.
    pub fn bindAndStartWorker(self: *RefractServer) !void {
        const addr = try Io.net.IpAddress.parse(self.config.host, self.config.port);
        var srv = try addr.listen(self.io, .{
            .reuse_address = true,
            .mode = .stream,
            .protocol = .tcp,
        });
        errdefer srv.deinit(self.io);

        self.bound_port = srv.socket.address.getPort();
        self.net_server = srv;
        self.stopping.store(false, .release);
        self.listening.store(true, .release);

        self.worker_thread = try std.Thread.spawn(.{}, gpuWorkerMain, .{self});
    }

    /// Starts the accept loop on a background thread (ideal for in-process E2E tests).
    pub fn startBackground(self: *RefractServer) !void {
        try self.bindAndStartWorker();
        self.accept_thread = try std.Thread.spawn(.{}, acceptLoopMain, .{self});
    }

    /// Runs the blocking accept loop on the current thread until `stop()` or signal.
    pub fn runBlocking(self: *RefractServer) !void {
        try self.bindAndStartWorker();
        self.acceptLoopMain();
        self.stop();
    }

    /// Cleanly stops accepting new connections, cancels any pending/in-flight jobs,
    /// joins all HTTP connection threads and the GPU worker thread, and releases
    /// all GPU buffers so `device.accounting.live_buffer_count == 0`.
    pub fn stop(self: *RefractServer) void {
        const was_stopping = self.stopping.swap(true, .acq_rel);
        if (!was_stopping and self.listening.load(.acquire)) {
            self.pokeAcceptSocket();
        }

        if (self.accept_thread) |t| {
            t.join();
            self.accept_thread = null;
        }

        if (self.net_server) |*srv| {
            srv.deinit(self.io);
            self.net_server = null;
        }
        self.listening.store(false, .release);

        self.worker_mutex.lockUncancelable(self.io);
        self.worker_cond.broadcast(self.io);
        self.worker_mutex.unlock(self.io);

        if (self.worker_thread) |t| {
            t.join();
            self.worker_thread = null;
        }

        self.conn_mutex.lockUncancelable(self.io);
        while (self.active_conns > 0) {
            self.conn_cond.waitUncancelable(self.io, &self.conn_mutex);
        }
        self.conn_mutex.unlock(self.io);
    }

    fn pokeAcceptSocket(self: *RefractServer) void {
        if (self.bound_port == 0) return;
        const poke_host = if (std.mem.eql(u8, self.config.host, "0.0.0.0"))
            "127.0.0.1"
        else if (std.mem.eql(u8, self.config.host, "::"))
            "::1"
        else
            self.config.host;
        const addr = Io.net.IpAddress.parse(poke_host, self.bound_port) catch return;
        const stream = addr.connect(self.io, .{ .mode = .stream, .protocol = .tcp }) catch return;
        stream.close(self.io);
    }

    fn acceptLoopMain(self: *RefractServer) void {
        while (!self.stopping.load(.acquire) and !signalStopRequested()) {
            const srv = if (self.net_server) |*s| s else break;
            const stream = srv.accept(self.io) catch {
                if (self.stopping.load(.acquire) or signalStopRequested()) break;
                continue;
            };
            if (self.stopping.load(.acquire) or signalStopRequested()) {
                stream.close(self.io);
                break;
            }
            const opt_one: c_int = 1;
            _ = std.c.setsockopt(
                stream.socket.handle,
                std.posix.IPPROTO.TCP,
                std.posix.TCP.NODELAY,
                &opt_one,
                @sizeOf(c_int),
            );
            if (@hasDecl(std.posix.SO, "NOSIGPIPE")) {
                _ = std.c.setsockopt(
                    stream.socket.handle,
                    std.posix.SOL.SOCKET,
                    std.posix.SO.NOSIGPIPE,
                    &opt_one,
                    @sizeOf(c_int),
                );
            }
            const rcv_tv = std.c.timeval{ .sec = DEFAULT_CLIENT_RECV_TIMEOUT_SEC, .usec = 0 };
            _ = std.c.setsockopt(
                stream.socket.handle,
                std.posix.SOL.SOCKET,
                std.posix.SO.RCVTIMEO,
                &rcv_tv,
                @sizeOf(std.c.timeval),
            );

            const max_conns = self.config.effectiveMaxConnections();
            self.conn_mutex.lockUncancelable(self.io);
            const at_conn_cap = self.active_conns >= max_conns;
            if (!at_conn_cap) {
                self.active_conns += 1;
                _ = self.pending_accept_handshakes.fetchAdd(1, .acq_rel);
            }
            self.conn_mutex.unlock(self.io);
            if (at_conn_cap) {
                self.metrics.recordHttpStatus(503);
                var err_buf: [512]u8 = undefined;
                var sw = stream.writer(self.io, &err_buf);
                writeRawHttpError(&sw.interface, .service_unavailable, "Too many concurrent connections") catch {};
                stream.close(self.io);
                continue;
            }

            const ctx = self.allocator.create(ConnCtx) catch {
                self.conn_mutex.lockUncancelable(self.io);
                self.active_conns -= 1;
                _ = self.pending_accept_handshakes.fetchSub(1, .acq_rel);
                if (self.active_conns == 0) self.conn_cond.broadcast(self.io);
                self.conn_mutex.unlock(self.io);
                stream.close(self.io);
                continue;
            };
            ctx.* = .{ .server = self, .stream = stream };

            const t = std.Thread.spawn(.{}, handleConnectionThread, .{ctx}) catch {
                self.conn_mutex.lockUncancelable(self.io);
                self.active_conns -= 1;
                _ = self.pending_accept_handshakes.fetchSub(1, .acq_rel);
                if (self.active_conns == 0) self.conn_cond.broadcast(self.io);
                self.conn_mutex.unlock(self.io);
                stream.close(self.io);
                self.allocator.destroy(ctx);
                continue;
            };
            t.detach();
        }
        if (signalStopRequested()) {
            self.stopping.store(true, .release);
        }
    }

    const ConnCtx = struct {
        server: *RefractServer,
        stream: Io.net.Stream,
    };

    fn handleConnectionThread(ctx: *ConnCtx) void {
        const self = ctx.server;
        const stream = ctx.stream;
        self.allocator.destroy(ctx);
        var handshake_counted = true;
        defer {
            if (handshake_counted) {
                _ = self.pending_accept_handshakes.fetchSub(1, .acq_rel);
                handshake_counted = false;
            }
            stream.close(self.io);
            self.conn_mutex.lockUncancelable(self.io);
            self.active_conns -= 1;
            if (self.active_conns == 0) self.conn_cond.broadcast(self.io);
            self.conn_mutex.unlock(self.io);
        }

        const is_loopback = auth_mod.isLoopbackAddress(stream.socket.address);

        var read_buf: [16384]u8 = undefined;
        var write_buf: [16384]u8 = undefined;
        var stream_reader = stream.reader(self.io, &read_buf);
        var stream_writer = stream.writer(self.io, &write_buf);

        var http_server = http.Server.init(&stream_reader.interface, &stream_writer.interface);

        while (!self.stopping.load(.acquire)) {
            var request = http_server.receiveHead() catch |err| switch (err) {
                error.HttpConnectionClosing => break,
                error.HttpHeadersOversize => {
                    self.metrics.recordHttpStatus(431);
                    writeRawHttpError(&stream_writer.interface, .request_header_fields_too_large, "HTTP headers too large") catch {};
                    break;
                },
                error.HttpHeadersInvalid, error.HttpRequestTruncated => {
                    self.metrics.recordHttpStatus(400);
                    writeRawHttpError(&stream_writer.interface, .bad_request, "Malformed HTTP request") catch {};
                    break;
                },
                else => break,
            };

            const req_path = std.mem.sliceTo(request.head.target, '?');
            const is_gen_req = (request.head.method == .POST) and
                (std.mem.eql(u8, req_path, "/v1/chat/completions") or
                    std.mem.eql(u8, req_path, "/v1/completions") or
                    std.mem.eql(u8, req_path, "/v1/responses") or
                    std.mem.eql(u8, req_path, "/v1/messages"));
            if (is_gen_req) {
                _ = self.active_gen_reqs_atomic.fetchAdd(1, .acq_rel);
            }
            defer if (is_gen_req) {
                _ = self.active_gen_reqs_atomic.fetchSub(1, .acq_rel);
            };
            if (handshake_counted) {
                _ = self.pending_accept_handshakes.fetchSub(1, .acq_rel);
                handshake_counted = false;
            }

            const keep_alive = self.handleHttpRequest(&request, stream, is_loopback) catch false;
            if (!keep_alive) break;
        }
    }

    /// Graceful close-delimited TCP FIN EOF drain: signals write-side EOF (`SHUT_WR`)
    /// and waits briefly for peer close so macOS clients do not hit `ECONNRESET`.
    fn gracefulSseEofDrain(self: *const RefractServer, stream: Io.net.Stream) void {
        stream.shutdown(self.io, .send) catch return;
        const timeout_ms: i32 = @intCast(@min(self.config.eof_drain_timeout_ms, 500));
        if (timeout_ms <= 0) return;

        var pfds = [_]std.posix.pollfd{.{
            .fd = stream.socket.handle,
            .events = std.posix.POLL.IN,
            .revents = 0,
        }};
        const ready = std.posix.poll(&pfds, timeout_ms) catch return;
        if (ready > 0 and (pfds[0].revents & std.posix.POLL.IN) != 0) {
            var drain_buf: [64]u8 = undefined;
            var bufs = [_][]u8{&drain_buf};
            _ = stream.readWithControl(self.io, &bufs, &.{}) catch {};
        }
    }

    fn writeRawHttpError(out: *Io.Writer, status: http.Status, msg: []const u8) !void {
        const safe_msg = truncateUtf8Boundary(msg, MAX_ERROR_MESSAGE_BYTES);
        var body_buf: [1024]u8 = undefined;
        const body = std.fmt.bufPrint(
            &body_buf,
            "{{\"error\":{{\"message\":\"{s}\",\"type\":\"invalid_request_error\",\"code\":null}}}}",
            .{safe_msg},
        ) catch "{\"error\":{\"message\":\"Bad request\",\"type\":\"invalid_request_error\",\"code\":null}}";
        const phrase = status.phrase() orelse "Error";
        try out.print(
            "HTTP/1.1 {d} {s}\r\ncontent-type: application/json\r\ncontent-length: {d}\r\nconnection: close\r\n\r\n{s}",
            .{ @backingInt(status), phrase, body.len, body },
        );
        try out.flush();
    }

    fn sendJsonResponse(
        self: *RefractServer,
        request: *http.Server.Request,
        status: http.Status,
        body: []const u8,
        keep_alive: bool,
        extra: []const http.Header,
    ) bool {
        self.metrics.recordHttpStatus(@backingInt(status));
        var header_storage: [8]http.Header = undefined;
        const base = [_]http.Header{
            .{ .name = "content-type", .value = "application/json" },
            .{ .name = "access-control-allow-origin", .value = "*" },
            .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
            .{ .name = "access-control-allow-headers", .value = "Content-Type, Authorization, x-api-key, anthropic-version" },
        };
        var count: usize = base.len;
        @memcpy(header_storage[0..base.len], &base);
        for (extra) |h| {
            if (count >= header_storage.len) break;
            header_storage[count] = h;
            count += 1;
        }
        request.respond(body, .{
            .status = status,
            .keep_alive = keep_alive,
            .extra_headers = header_storage[0..count],
        }) catch return false;
        return keep_alive and request.head.keep_alive;
    }

    fn sendErrorJsonWithCode(
        self: *RefractServer,
        request: *http.Server.Request,
        status: http.Status,
        err_type: []const u8,
        code: ?[]const u8,
        message: []const u8,
        extra_headers: []const http.Header,
    ) bool {
        const safe_msg = truncateUtf8Boundary(message, MAX_ERROR_MESSAGE_BYTES);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);
        out.appendSlice(self.allocator, "{\"error\":{\"message\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, safe_msg) catch return false;
        out.appendSlice(self.allocator, ",\"type\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, err_type) catch return false;
        out.appendSlice(self.allocator, ",\"code\":") catch return false;
        if (code) |c| {
            template.appendJsonQuotedString(&out, self.allocator, c) catch return false;
        } else {
            out.appendSlice(self.allocator, "null") catch return false;
        }
        out.appendSlice(self.allocator, "}}") catch return false;
        return self.sendJsonResponse(request, status, out.items, status != .payload_too_large, extra_headers);
    }

    fn sendErrorJson(
        self: *RefractServer,
        request: *http.Server.Request,
        status: http.Status,
        err_type: []const u8,
        message: []const u8,
    ) bool {
        return self.sendErrorJsonWithCode(request, status, err_type, null, message, &.{});
    }

    fn logAndFormatTemplateRenderError(
        buf: []u8,
        endpoint: []const u8,
        prefix: []const u8,
        err: anyerror,
        diag: *const jinja.Diagnostic,
    ) []const u8 {
        if (diag.message.len > 0) {
            std.log.warn("[refract serve] {s} chat template render failed: {s} (line {d}, col {d}: {s})", .{
                endpoint,
                @errorName(err),
                diag.line,
                diag.col,
                diag.message,
            });
            if (err == error.TemplateRaised) {
                return std.fmt.bufPrint(buf, "{s}: {s}", .{ prefix, diag.message }) catch prefix;
            }
        } else {
            std.log.warn("[refract serve] {s} chat template render failed: {s}", .{
                endpoint,
                @errorName(err),
            });
        }
        return std.fmt.bufPrint(buf, "{s} ({s})", .{ prefix, @errorName(err) }) catch prefix;
    }

    fn sendContextLengthExceededError(
        self: *RefractServer,
        request: *http.Server.Request,
        prompt_tokens: usize,
    ) bool {
        var msg_buf: [256]u8 = undefined;
        const msg = std.fmt.bufPrint(
            &msg_buf,
            "This model's maximum context length is {d} tokens. However, your messages resulted in {d} tokens.",
            .{ self.config.max_context_tokens, prompt_tokens },
        ) catch "This model's maximum context length was exceeded.";
        return self.sendErrorJsonWithCode(
            request,
            .bad_request,
            "invalid_request_error",
            "context_length_exceeded",
            msg,
            &.{},
        );
    }

    fn sendAnthropicErrorJson(
        self: *RefractServer,
        request: *http.Server.Request,
        status: http.Status,
        err_type: []const u8,
        message: []const u8,
        extra_headers: []const http.Header,
    ) bool {
        const safe_msg = truncateUtf8Boundary(message, MAX_ERROR_MESSAGE_BYTES);
        const body = messages_mod.buildAnthropicErrorJson(self.allocator, err_type, safe_msg) catch return false;
        defer self.allocator.free(body);
        return self.sendJsonResponse(request, status, body, status != .payload_too_large, extra_headers);
    }

    fn findAuthHeader(request: *const http.Server.Request) ?[]const u8 {
        var it = request.iterateHeaders();
        while (it.next()) |h| {
            if (std.ascii.eqlIgnoreCase(h.name, "authorization")) {
                return h.value;
            }
        }
        return null;
    }

    fn findApiKeyHeader(request: *const http.Server.Request) ?[]const u8 {
        var it = request.iterateHeaders();
        while (it.next()) |h| {
            if (std.ascii.eqlIgnoreCase(h.name, "x-api-key")) {
                return h.value;
            }
        }
        return null;
    }

    fn readRequestBodyBounded(self: *RefractServer, request: *http.Server.Request) ![]u8 {
        if (request.head.content_length) |cl| {
            if (cl > self.config.max_body_bytes) return error.PayloadTooLarge;
        }
        var transfer_buf: [8192]u8 = undefined;
        const body_reader = request.readerExpectContinue(&transfer_buf) catch return error.ReadBodyFailed;

        if (request.head.content_length) |cl_u64| {
            const cl: usize = @intCast(cl_u64);
            if (cl == 0) return try self.allocator.alloc(u8, 0);
            const buf = try self.allocator.alloc(u8, cl);
            errdefer self.allocator.free(buf);
            var filled: usize = 0;
            while (filled < cl) {
                const n = body_reader.readSliceShort(buf[filled..]) catch return error.ReadBodyFailed;
                if (n == 0) break;
                filled += n;
            }
            if (filled == cl) return buf;
            return self.allocator.realloc(buf, filled);
        }

        var body: std.ArrayList(u8) = .empty;
        errdefer body.deinit(self.allocator);

        var chunk: [8192]u8 = undefined;
        while (true) {
            const n = body_reader.readSliceShort(&chunk) catch return error.ReadBodyFailed;
            if (n == 0) break;
            if (body.items.len > self.config.max_body_bytes or n > self.config.max_body_bytes - body.items.len) {
                return error.PayloadTooLarge;
            }
            try body.appendSlice(self.allocator, chunk[0..n]);
        }
        return body.toOwnedSlice(self.allocator);
    }

    fn handleHttpRequest(
        self: *RefractServer,
        request: *http.Server.Request,
        stream: Io.net.Stream,
        is_loopback: bool,
    ) !bool {
        const method = request.head.method;
        const raw_target = request.head.target;
        const path = std.mem.sliceTo(raw_target, '?');

        if (method == .OPTIONS) {
            const headers = [_]http.Header{
                .{ .name = "access-control-allow-origin", .value = "*" },
                .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
                .{ .name = "access-control-allow-headers", .value = "Content-Type, Authorization, x-api-key, anthropic-version" },
            };
            request.respond("", .{
                .status = .no_content,
                .keep_alive = true,
                .extra_headers = &headers,
            }) catch return false;
            return request.head.keep_alive;
        }

        // Validate route existence BEFORE auth/body reads on unknown endpoints?
        // Auth first for known protected endpoints; `/health` and `OPTIONS` are always open.
        if (std.mem.eql(u8, path, "/health")) {
            if (method != .GET) {
                return self.sendErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use GET /health");
            }
            return self.handleHealth(request);
        }

        // Enforce Bearer / x-api-key auth on all other endpoints (loopback exempt unless `--api-key-strict`).
        const is_anthropic = std.mem.startsWith(u8, path, "/v1/messages");
        const auth_hdr = findAuthHeader(request);
        const api_key_hdr = findApiKeyHeader(request);
        if (!self.auth.authorizeWithApiKey(method, path, is_loopback, auth_hdr, api_key_hdr)) {
            if (is_anthropic) {
                return self.sendAnthropicErrorJson(
                    request,
                    .unauthorized,
                    "authentication_error",
                    "Invalid or missing API key",
                    &.{},
                );
            }
            const hdrs = [_]http.Header{.{ .name = "www-authenticate", .value = "Bearer" }};
            return self.sendErrorJsonWithCode(
                request,
                .unauthorized,
                "authentication_error",
                "invalid_api_key",
                "Invalid or missing API key",
                &hdrs,
            );
        }

        if (std.mem.eql(u8, path, "/metrics")) {
            if (method != .GET) {
                return self.sendErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use GET /metrics");
            }
            return self.handleMetrics(request);
        }

        if (std.mem.eql(u8, path, "/v1/models")) {
            if (method != .GET) {
                return self.sendErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use GET /v1/models");
            }
            return self.handleModels(request);
        }

        if (std.mem.startsWith(u8, path, "/v1/models/")) {
            if (method != .GET) {
                return self.sendErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use GET /v1/models/<id>");
            }
            return self.handleModelById(request, path["/v1/models/".len..]);
        }

        if (std.mem.eql(u8, path, "/v1/tokenize") or std.mem.eql(u8, path, "/tokenize")) {
            if (method != .POST) {
                return self.sendErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use POST /v1/tokenize");
            }
            return self.handleTokenize(request);
        }

        if (std.mem.eql(u8, path, "/v1/detokenize") or std.mem.eql(u8, path, "/detokenize")) {
            if (method != .POST) {
                return self.sendErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use POST /v1/detokenize");
            }
            return self.handleDetokenize(request);
        }

        if (std.mem.eql(u8, path, "/v1/completions")) {
            if (method != .POST) {
                return self.sendErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use POST /v1/completions");
            }
            return self.handleCompletions(request, stream);
        }

        if (std.mem.eql(u8, path, "/v1/chat/completions")) {
            if (method != .POST) {
                return self.sendErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use POST /v1/chat/completions");
            }
            return self.handleChatCompletions(request, stream);
        }

        if (std.mem.eql(u8, path, "/v1/responses")) {
            if (method != .POST) {
                return self.sendErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use POST /v1/responses");
            }
            return self.handleResponses(request, stream);
        }

        if (std.mem.eql(u8, path, "/v1/messages")) {
            if (method != .POST) {
                return self.sendAnthropicErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use POST /v1/messages", &.{});
            }
            return self.handleMessages(request, stream);
        }

        if (std.mem.eql(u8, path, "/v1/messages/count_tokens")) {
            if (method != .POST) {
                return self.sendAnthropicErrorJson(request, .method_not_allowed, "invalid_request_error", "Method not allowed; use POST /v1/messages/count_tokens", &.{});
            }
            return self.handleMessagesCountTokens(request);
        }

        return self.sendErrorJson(request, .not_found, "invalid_request_error", "Unknown endpoint");
    }

    fn handleHealth(self: *RefractServer, request: *http.Server.Request) bool {
        const snap = self.healthSnapshot();
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);

        const quant_name: []const u8 = switch (self.backend) {
            .rfrt => |r| r.weights.precision.name(),
            .q38p => |eng| eng.quantName(),
            .qwen4 => |eng| eng.quantName(),
            .muse => |eng| eng.quantName(),
            .inkling2 => |eng| eng.quantName(),
        };
        const kv_quant_name: []const u8 = switch (self.backend) {
            .rfrt => self.config.kv_precision.name(),
            .q38p => |eng| eng.kvQuantName(),
            .qwen4 => |eng| eng.kvQuantName(),
            .muse => |eng| eng.kvQuantName(),
            .inkling2 => |eng| eng.kvQuantName(),
        };
        out.appendSlice(self.allocator, "{\"status\":\"ok\",\"model\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, self.config.model_id) catch return false;
        out.appendSlice(self.allocator, ",\"quant\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, quant_name) catch return false;
        out.appendSlice(self.allocator, ",\"kv_quant\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, kv_quant_name) catch return false;
        var num_buf: [256]u8 = undefined;
        const tail = std.fmt.bufPrint(
            &num_buf,
            ",\"active_requests\":{d},\"queued_requests\":{d},\"prefix_cache_entries\":{d},\"prefix_cache_hits\":{d},\"cached_prompt_tokens\":{d}}}",
            .{
                snap.active_requests,
                snap.queued_requests,
                snap.prefix_cache_entries,
                snap.prefix_cache_hits,
                snap.cached_prompt_tokens,
            },
        ) catch return false;
        out.appendSlice(self.allocator, tail) catch return false;
        return self.sendJsonResponse(request, .ok, out.items, true, &.{});
    }

    fn handleMetrics(self: *RefractServer, request: *http.Server.Request) bool {
        if (!self.metrics.enabled) {
            return self.sendErrorJson(request, .not_found, "invalid_request_error", "Metrics endpoint is disabled");
        }
        const h = self.healthSnapshot();
        const snap = metrics_mod.RuntimeSnapshot{
            .active_requests = h.active_requests,
            .queued_requests = h.queued_requests,
            .prefix_cache_entries = h.prefix_cache_entries,
            .prefix_cache_hits = h.prefix_cache_hits,
            .prefix_cache_misses = h.prefix_cache_misses,
            .prefix_cache_evictions = h.prefix_cache_evictions,
            .prefix_cache_gpu_bytes = h.prefix_cache_gpu_bytes,
            .spec_proposed = h.spec_proposed,
            .spec_accepted = h.spec_accepted,
            .guest_requests = h.guest_requests,
            .gpu_driver_allocated_bytes = self.device.driverCurrentAllocatedBytes(),
            .gpu_tracked_allocated_bytes = self.device.accounting.totalAllocatedBytes(),
            .gpu_live_buffers = self.device.accounting.live_buffer_count,
        };
        const prom_text = self.metrics.renderPrometheus(self.allocator, self.config.model_id, snap) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Failed to render metrics");
        };
        defer self.allocator.free(prom_text);

        const headers = [_]http.Header{
            .{ .name = "content-type", .value = "text/plain; version=0.0.4; charset=utf-8" },
            .{ .name = "cache-control", .value = "no-cache" },
            .{ .name = "access-control-allow-origin", .value = "*" },
        };
        request.respond(prom_text, .{
            .status = .ok,
            .keep_alive = true,
            .extra_headers = &headers,
        }) catch return false;
        return request.head.keep_alive;
    }

    fn handleModels(self: *RefractServer, request: *http.Server.Request) bool {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);

        out.appendSlice(self.allocator, "{\"object\":\"list\",\"data\":[{\"id\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, self.config.model_id) catch return false;
        var num_buf: [192]u8 = undefined;
        const tail = std.fmt.bufPrint(
            &num_buf,
            ",\"object\":\"model\",\"created\":{d},\"owned_by\":\"refract\",\"context_length\":{d},\"max_model_len\":{d}}}]}}",
            .{ self.created_ts, self.config.max_context_tokens, self.config.max_context_tokens },
        ) catch return false;
        out.appendSlice(self.allocator, tail) catch return false;
        return self.sendJsonResponse(request, .ok, out.items, true, &.{});
    }

    fn handleModelById(self: *RefractServer, request: *http.Server.Request, requested_id: []const u8) bool {
        if (!std.mem.eql(u8, requested_id, self.config.model_id)) {
            return self.sendErrorJson(request, .not_found, "invalid_request_error", "Model not found");
        }
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);

        out.appendSlice(self.allocator, "{\"id\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, self.config.model_id) catch return false;
        var num_buf: [192]u8 = undefined;
        const tail = std.fmt.bufPrint(
            &num_buf,
            ",\"object\":\"model\",\"created\":{d},\"owned_by\":\"refract\",\"context_length\":{d},\"max_model_len\":{d}}}",
            .{ self.created_ts, self.config.max_context_tokens, self.config.max_context_tokens },
        ) catch return false;
        out.appendSlice(self.allocator, tail) catch return false;
        return self.sendJsonResponse(request, .ok, out.items, true, &.{});
    }

    fn handleTokenize(self: *RefractServer, request: *http.Server.Request) bool {
        const body = self.readRequestBodyBounded(request) catch |err| switch (err) {
            error.PayloadTooLarge => return self.sendErrorJson(request, .payload_too_large, "invalid_request_error", "Request body exceeds maximum size limit"),
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to read request body"),
        };
        defer self.allocator.free(body);

        if (!validateJsonDepth(body, MAX_JSON_BODY_DEPTH)) {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "JSON nesting depth exceeds maximum allowed limit");
        }

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, body, .{}) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid JSON request body");
        };
        defer parsed.deinit();

        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Request body must be a JSON object"),
        };

        var token_ids: []u32 = &.{};
        defer if (token_ids.len > 0) self.allocator.free(token_ids);

        if (obj.get("text")) |tv| {
            const text = switch (tv) {
                .string => |s| s,
                else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Field 'text' must be a string"),
            };
            token_ids = self.tokenizer.encode(self.allocator, text) catch {
                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to tokenize text");
            };
        } else if (obj.get("messages") != null) {
            var arena_state = std.heap.ArenaAllocator.init(self.allocator);
            defer arena_state.deinit();
            const req_arena = arena_state.allocator();

            const messages = parseChatMessages(req_arena, obj) catch {
                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'messages' array");
            };
            const tools = parseToolsWithOptions(req_arena, obj, self.config.chat_template == null) catch {
                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'tools' definition");
            };
            const tool_choice = parseToolChoice(obj) catch {
                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'tool_choice' parameter");
            };
            const tmpl_opts = parseTemplateOptions(obj) catch {
                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid template options");
            };
            var add_gen_prompt = true;
            if (obj.get("add_generation_prompt")) |agp| {
                if (agp == .bool) add_gen_prompt = agp.bool;
            }

            if (self.backend == .inkling2) {
                const eng = self.backend.inkling2;
                const eff_effort: ?[]const u8 = if (tmpl_opts.enable_thinking == false)
                    "none"
                else
                    tmpl_opts.reasoning_effort orelse eng.config.default_reasoning_effort;
                const prompt_text = inkling2.chat_format.formatMessages(self.allocator, messages, .{
                    .tools = if (tool_choice == .none) &.{} else tools,
                    .reasoning_effort = eff_effort,
                }) catch {
                    return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to render Inkling chat prompt");
                };
                defer self.allocator.free(prompt_text);
                token_ids = self.tokenizer.encode(self.allocator, prompt_text) catch {
                    return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to tokenize rendered prompt");
                };
            } else {
                var diag: jinja.Diagnostic = .{};
                defer diag.deinit(self.allocator);
                var formatted = template.renderChatPrompt(self.allocator, messages, tools, tool_choice, .{
                    .chat_template = self.config.chat_template,
                    .enable_thinking = tmpl_opts.enable_thinking,
                    .reasoning_effort = tmpl_opts.reasoning_effort,
                    .preserve_thinking = tmpl_opts.preserve_thinking,
                    .add_generation_prompt = add_gen_prompt,
                    .diagnostic = &diag,
                }) catch |err| {
                    var err_buf: [MAX_ERROR_MESSAGE_BYTES]u8 = undefined;
                    const msg = logAndFormatTemplateRenderError(&err_buf, "/v1/tokenize", "Failed to render chat prompt", err, &diag);
                    return self.sendErrorJson(request, .bad_request, "invalid_request_error", msg);
                };
                defer formatted.deinit(self.allocator);

                token_ids = self.tokenizer.encodeWithSpans(self.allocator, formatted.text, formatted.spans, .{}) catch {
                    return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to tokenize rendered prompt");
                };
            }
        } else {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Provide either 'text' or 'messages'");
        }

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);
        out.appendSlice(self.allocator, "{\"tokens\":[") catch return false;
        var nbuf: [24]u8 = undefined;
        for (token_ids, 0..) |tid, i| {
            if (i > 0) out.append(self.allocator, ',') catch return false;
            const s = std.fmt.bufPrint(&nbuf, "{d}", .{tid}) catch return false;
            out.appendSlice(self.allocator, s) catch return false;
        }
        const tail = std.fmt.bufPrint(&nbuf, "],\"count\":{d}}}", .{token_ids.len}) catch return false;
        out.appendSlice(self.allocator, tail) catch return false;
        return self.sendJsonResponse(request, .ok, out.items, true, &.{});
    }

    fn handleDetokenize(self: *RefractServer, request: *http.Server.Request) bool {
        const body = self.readRequestBodyBounded(request) catch |err| switch (err) {
            error.PayloadTooLarge => return self.sendErrorJson(request, .payload_too_large, "invalid_request_error", "Request body exceeds maximum size limit"),
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to read request body"),
        };
        defer self.allocator.free(body);

        if (!validateJsonDepth(body, MAX_JSON_BODY_DEPTH)) {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "JSON nesting depth exceeds maximum allowed limit");
        }

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, body, .{}) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid JSON request body");
        };
        defer parsed.deinit();

        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Request body must be a JSON object"),
        };

        const tv = obj.get("tokens") orelse {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Missing required field 'tokens'");
        };
        const arr = switch (tv) {
            .array => |a| a,
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Field 'tokens' must be an array of integers"),
        };

        var skip_special = false;
        if (obj.get("skip_special_tokens")) |sv| {
            switch (sv) {
                .null => {},
                .bool => |b| skip_special = b,
                else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Field 'skip_special_tokens' must be a boolean"),
            }
        }

        const vocab_size = self.tokenizer.vocabSize();
        const ids = self.allocator.alloc(u32, arr.items.len) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        defer self.allocator.free(ids);

        for (arr.items, 0..) |item, i| {
            const val = switch (item) {
                .integer => |n| n,
                else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Token IDs must be integers"),
            };
            if (val < 0 or val >= vocab_size) {
                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Token ID out of tokenizer vocabulary range");
            }
            ids[i] = @intCast(val);
        }

        const text = self.tokenizer.decodeWithOptions(self.allocator, ids, .{ .skip_special_tokens = skip_special }) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to detokenize token IDs");
        };
        defer self.allocator.free(text);

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);
        out.appendSlice(self.allocator, "{\"text\":") catch return false;
        template.appendJsonQuotedString(&out, self.allocator, text) catch return false;
        out.append(self.allocator, '}') catch return false;
        return self.sendJsonResponse(request, .ok, out.items, true, &.{});
    }

    fn validateSupportedRequestFields(obj: std.json.ObjectMap) ?[]const u8 {
        if (obj.get("n")) |nv| {
            switch (nv) {
                .null => {},
                .integer => |n| {
                    if (n != 1) return "Unsupported field value: 'n' only supports n=1";
                },
                else => return "Invalid field 'n': expected integer 1",
            }
        }
        if (obj.get("best_of")) |bv| {
            switch (bv) {
                .null => {},
                .integer => |n| {
                    if (n != 1) return "Unsupported field value: 'best_of' only supports best_of=1";
                },
                else => return "Invalid field 'best_of': expected integer 1",
            }
        }
        if (obj.get("logit_bias")) |lb| {
            if (lb != .null) {
                return "Unsupported field: 'logit_bias' is not supported";
            }
        }
        return null;
    }

    fn parseStreamOptions(obj: std.json.ObjectMap) !bool {
        const sv = obj.get("stream_options") orelse return false;
        switch (sv) {
            .null => return false,
            .object => |so| {
                const iv = so.get("include_usage") orelse return false;
                return switch (iv) {
                    .null => false,
                    .bool => |b| b,
                    else => return error.InvalidStreamOptions,
                };
            },
            else => return error.InvalidStreamOptions,
        }
    }

    pub const ParsedTemplateOpts = struct {
        enable_thinking: ?bool = null,
        reasoning_effort: ?[]const u8 = null,
        preserve_thinking: ?bool = null,
    };

    fn flushSse(bw: *http.BodyWriter) !void {
        try bw.writer.flush();
        if (!bw.isEliding()) {
            switch (bw.state) {
                .chunk_len => |len| if (len == 2) {
                    try bw.http_protocol_output.writeAll("\r\n");
                    bw.state = .{ .chunk_len = 0 };
                },
                else => {},
            }
        }
        try bw.flush();
    }

    /// Writes and flushes one SSE event payload into `bw.http_protocol_output` in a single
    /// buffered write (chunk header + payload + `\r\n` trailer) with one flush syscall,
    /// avoiding the double-buffer copy and separate `\r\n` write of `BodyWriter.writer.flush()`.
    fn writeAndFlushSse(bw: *http.BodyWriter, data: []const u8) !void {
        if (data.len == 0) return;
        if (!bw.isEliding() and bw.writer.end == 0) {
            switch (bw.state) {
                .chunk_len => |len| if (len == 0 and data.len <= std.math.maxInt(u32)) {
                    var hdr_buf: [16]u8 = undefined;
                    const hdr = std.fmt.bufPrint(&hdr_buf, "{x}\r\n", .{data.len}) catch unreachable;
                    var vecs = [_][]const u8{ hdr, data, "\r\n" };
                    try bw.http_protocol_output.writeVecAll(&vecs);
                    try bw.http_protocol_output.flush();
                    return;
                },
                else => {},
            }
        }
        try bw.writer.writeAll(data);
        try flushSse(bw);
    }

    fn normalizeEffortValue(val: std.json.Value) !?[]const u8 {
        return switch (val) {
            .null => null,
            .string => |s| blk: {
                const trimmed = std.mem.trim(u8, s, " \t\r\n");
                if (trimmed.len == 0) break :blk null;
                if (std.ascii.eqlIgnoreCase(trimmed, "disabled")) break :blk "off";
                break :blk trimmed;
            },
            .integer => |n| if (n <= 0) "off" else null,
            .float => |f| if (f <= 0.0) "off" else null,
            else => return error.InvalidTemplateOption,
        };
    }

    pub fn parseTemplateOptions(obj: std.json.ObjectMap) !ParsedTemplateOpts {
        var opts = ParsedTemplateOpts{};
        if (obj.get("enable_thinking")) |v| {
            switch (v) {
                .null => {},
                .bool => |b| opts.enable_thinking = b,
                else => return error.InvalidTemplateOption,
            }
        }
        if (obj.get("reasoning_effort")) |v| {
            if (try normalizeEffortValue(v)) |eff| opts.reasoning_effort = eff;
        }
        if (opts.reasoning_effort == null) {
            if (obj.get("reasoning")) |rv| {
                switch (rv) {
                    .null => {},
                    .object => |ro| {
                        if (ro.get("effort")) |ev| {
                            if (try normalizeEffortValue(ev)) |eff| opts.reasoning_effort = eff;
                        }
                    },
                    else => return error.InvalidTemplateOption,
                }
            }
        }
        if (obj.get("thinking")) |tv| {
            switch (tv) {
                .null => {},
                .object => |to| {
                    if (to.get("type")) |type_v| {
                        switch (type_v) {
                            .null => {},
                            .string => |s| {
                                if (std.ascii.eqlIgnoreCase(s, "disabled")) {
                                    if (opts.enable_thinking == null) opts.enable_thinking = false;
                                    if (opts.reasoning_effort == null) opts.reasoning_effort = "off";
                                } else if (std.ascii.eqlIgnoreCase(s, "enabled")) {
                                    if (opts.enable_thinking == null) opts.enable_thinking = true;
                                } else {
                                    return error.InvalidTemplateOption;
                                }
                            },
                            else => return error.InvalidTemplateOption,
                        }
                    }
                },
                else => return error.InvalidTemplateOption,
            }
        }
        if (obj.get("preserve_thinking")) |v| {
            switch (v) {
                .null => {},
                .bool => |b| opts.preserve_thinking = b,
                else => return error.InvalidTemplateOption,
            }
        }
        if (obj.get("chat_template_kwargs")) |kv| {
            switch (kv) {
                .null => {},
                .object => |ko| {
                    if (opts.enable_thinking == null) {
                        if (ko.get("enable_thinking")) |v| {
                            switch (v) {
                                .null => {},
                                .bool => |b| opts.enable_thinking = b,
                                else => return error.InvalidTemplateOption,
                            }
                        }
                    }
                    if (opts.reasoning_effort == null) {
                        if (ko.get("reasoning_effort")) |v| {
                            if (try normalizeEffortValue(v)) |eff| opts.reasoning_effort = eff;
                        }
                    }
                    if (opts.preserve_thinking == null) {
                        if (ko.get("preserve_thinking")) |v| {
                            switch (v) {
                                .null => {},
                                .bool => |b| opts.preserve_thinking = b,
                                else => return error.InvalidTemplateOption,
                            }
                        }
                    }
                },
                else => return error.InvalidTemplateOption,
            }
        }
        return opts;
    }

    fn parseThinkingBudget(obj: std.json.ObjectMap) !?usize {
        const val = obj.get("thinking_budget_tokens") orelse blk: {
            if (obj.get("chat_template_kwargs")) |kv| {
                if (kv == .object) {
                    if (kv.object.get("thinking_budget_tokens")) |v| {
                        break :blk v;
                    }
                }
            }
            return null;
        };
        return switch (val) {
            .null => null,
            .integer => |n| {
                if (n < 0 or n > MAX_ALLOWED_MAX_TOKENS) return error.InvalidThinkingBudget;
                return @intCast(n);
            },
            else => return error.InvalidThinkingBudget,
        };
    }

    fn normalizeInklingEffort(
        enable_thinking: ?bool,
        effort: ?[]const u8,
        default_effort: ?[]const u8,
    ) ?[]const u8 {
        if (enable_thinking == false) return "none";
        const raw = effort orelse default_effort;
        if (raw) |r| {
            if (std.ascii.eqlIgnoreCase(r, "off") or
                std.ascii.eqlIgnoreCase(r, "disabled") or
                std.ascii.eqlIgnoreCase(r, "none") or
                std.mem.eql(u8, r, "0"))
            {
                return "none";
            }
            return r;
        }
        return null;
    }

    const ParsedSamplingParams = struct {
        sampling: generation.SamplingConfig,
        max_tokens: usize,
        min_tokens: usize,
        ignore_eos: bool,
        stream: bool,
        logprobs: bool,
        top_logprobs: u8,
    };

    pub fn parseSamplingParams(
        obj: std.json.ObjectMap,
    ) !ParsedSamplingParams {
        return parseSamplingParamsWithOptions(obj, false);
    }

    pub fn parseSamplingParamsWithOptions(
        obj: std.json.ObjectMap,
        allow_int_logprobs: bool,
    ) !ParsedSamplingParams {
        var temp: f32 = 0.0;
        var temp_set = false;
        if (obj.get("temperature")) |tv| {
            switch (tv) {
                .null => {},
                .float => |f| {
                    temp = @floatCast(f);
                    temp_set = true;
                },
                .integer => |n| {
                    temp = @floatFromInt(n);
                    temp_set = true;
                },
                else => return error.InvalidSamplingParam,
            }
            if (!std.math.isFinite(temp) or temp < 0.0) return error.InvalidSamplingParam;
        }

        var top_p: ?f32 = null;
        if (obj.get("top_p")) |pv| {
            switch (pv) {
                .null => {},
                .float => |f| top_p = @floatCast(f),
                .integer => |n| top_p = @floatFromInt(n),
                else => return error.InvalidSamplingParam,
            }
            if (top_p) |p| {
                if (!std.math.isFinite(p) or p <= 0.0 or p > 1.0) return error.InvalidSamplingParam;
            }
        }

        var top_k: ?usize = null;
        if (obj.get("top_k")) |kv| {
            switch (kv) {
                .null => {},
                .integer => |n| {
                    if (n < 0) return error.InvalidSamplingParam;
                    if (n > 0) {
                        top_k = std.math.cast(usize, n) orelse return error.InvalidSamplingParam;
                    }
                },
                else => return error.InvalidSamplingParam,
            }
        }

        var min_p: f32 = 0.0;
        if (obj.get("min_p")) |mpv| {
            switch (mpv) {
                .null => {},
                .float => |f| min_p = @floatCast(f),
                .integer => |n| min_p = @floatFromInt(n),
                else => return error.InvalidSamplingParam,
            }
            if (!std.math.isFinite(min_p) or min_p < 0.0 or min_p > 1.0) return error.InvalidSamplingParam;
        }

        var repetition_penalty: f32 = 1.0;
        const rep_val_opt = blk: {
            if (obj.get("repetition_penalty")) |v| {
                if (v != .null) break :blk v;
            }
            break :blk obj.get("repeat_penalty");
        };
        if (rep_val_opt) |rpv| {
            switch (rpv) {
                .null => {},
                .float => |f| repetition_penalty = @floatCast(f),
                .integer => |n| repetition_penalty = @floatFromInt(n),
                else => return error.InvalidSamplingParam,
            }
            if (!std.math.isFinite(repetition_penalty) or repetition_penalty <= 0.0) return error.InvalidSamplingParam;
        }

        var presence_penalty: f32 = 0.0;
        if (obj.get("presence_penalty")) |ppv| {
            switch (ppv) {
                .null => {},
                .float => |f| presence_penalty = @floatCast(f),
                .integer => |n| presence_penalty = @floatFromInt(n),
                else => return error.InvalidSamplingParam,
            }
            if (!std.math.isFinite(presence_penalty) or presence_penalty < -2.0 or presence_penalty > 2.0) return error.InvalidSamplingParam;
        }

        var frequency_penalty: f32 = 0.0;
        if (obj.get("frequency_penalty")) |fpv| {
            switch (fpv) {
                .null => {},
                .float => |f| frequency_penalty = @floatCast(f),
                .integer => |n| frequency_penalty = @floatFromInt(n),
                else => return error.InvalidSamplingParam,
            }
            if (!std.math.isFinite(frequency_penalty) or frequency_penalty < -2.0 or frequency_penalty > 2.0) return error.InvalidSamplingParam;
        }

        var logprobs = false;
        var top_logprobs: u8 = 0;
        if (obj.get("logprobs")) |lpv| {
            switch (lpv) {
                .null => {},
                .bool => |b| logprobs = b,
                .integer => |n| {
                    if (!allow_int_logprobs or n < 0 or n > generation.MAX_TOP_LOGPROBS) return error.InvalidSamplingParam;
                    logprobs = true;
                    top_logprobs = @intCast(n);
                },
                else => return error.InvalidSamplingParam,
            }
        }

        if (obj.get("top_logprobs")) |tlpv| {
            switch (tlpv) {
                .null => {},
                .integer => |n| {
                    if (n < 0 or n > generation.MAX_TOP_LOGPROBS) return error.InvalidSamplingParam;
                    if (!logprobs) return error.InvalidSamplingParam;
                    top_logprobs = @intCast(n);
                },
                else => return error.InvalidSamplingParam,
            }
        }

        var seed: u64 = 0;
        if (obj.get("seed")) |sv| {
            switch (sv) {
                .null => {},
                .integer => |n| {
                    seed = @bitCast(n);
                },
                else => return error.InvalidSamplingParam,
            }
        }

        var max_tokens: usize = DEFAULT_MAX_TOKENS;
        const max_tok_val = obj.get("max_completion_tokens") orelse obj.get("max_tokens");
        if (max_tok_val) |mv| {
            switch (mv) {
                .null => {},
                .integer => |n| {
                    if (n < 0 or n > MAX_ALLOWED_MAX_TOKENS) return error.InvalidSamplingParam;
                    max_tokens = @intCast(n);
                },
                else => return error.InvalidSamplingParam,
            }
        }

        var min_tokens: usize = 0;
        if (obj.get("min_tokens")) |mtv| {
            switch (mtv) {
                .null => {},
                .integer => |n| {
                    if (n < 0 or n > MAX_ALLOWED_MAX_TOKENS) return error.InvalidSamplingParam;
                    min_tokens = @intCast(n);
                },
                else => return error.InvalidSamplingParam,
            }
        }

        var ignore_eos = false;
        if (obj.get("ignore_eos")) |iev| {
            switch (iev) {
                .null => {},
                .bool => |b| ignore_eos = b,
                else => return error.InvalidSamplingParam,
            }
        }

        var stream = false;
        if (obj.get("stream")) |stv| {
            switch (stv) {
                .null => {},
                .bool => |b| stream = b,
                else => return error.InvalidSamplingParam,
            }
        }

        const explicit_greedy = temp_set and temp == 0.0;
        const use_stochastic = !explicit_greedy and ((temp_set and temp > 0.0) or (top_k != null) or (top_p != null and top_p.? < 1.0) or (min_p > 0.0));
        const sampling: generation.SamplingConfig = if (!use_stochastic) .{
            .mode = .greedy,
            .seed = seed,
            .min_p = min_p,
            .repetition_penalty = repetition_penalty,
            .presence_penalty = presence_penalty,
            .frequency_penalty = frequency_penalty,
        } else .{
            .mode = .stochastic,
            .seed = seed,
            .temperature = if (temp > 0.0) temp else 1.0,
            .top_k = top_k,
            .top_p = top_p orelse 1.0,
            .min_p = min_p,
            .repetition_penalty = repetition_penalty,
            .presence_penalty = presence_penalty,
            .frequency_penalty = frequency_penalty,
        };
        sampling.validate() catch return error.InvalidSamplingParam;

        return .{
            .sampling = sampling,
            .max_tokens = max_tokens,
            .min_tokens = min_tokens,
            .ignore_eos = ignore_eos,
            .stream = stream,
            .logprobs = logprobs,
            .top_logprobs = top_logprobs,
        };
    }

    pub fn parseStopTokenIds(allocator: std.mem.Allocator, obj: std.json.ObjectMap) ![]u32 {
        const val = obj.get("stop_token_ids") orelse return &.{};
        switch (val) {
            .null => return &.{},
            .array => |arr| {
                var list: std.ArrayList(u32) = .empty;
                errdefer list.deinit(allocator);
                for (arr.items) |item| {
                    switch (item) {
                        .integer => |n| {
                            if (n < 0 or n > std.math.maxInt(u32)) return error.InvalidStopTokenIds;
                            try list.append(allocator, @intCast(n));
                        },
                        else => return error.InvalidStopTokenIds,
                    }
                }
                return list.toOwnedSlice(allocator);
            },
            else => return error.InvalidStopTokenIds,
        }
    }

    fn shouldStopOnToken(
        self: *const RefractServer,
        job: *const GenerationJob,
        tok: u32,
        seen_before: usize,
        is_chat: bool,
    ) bool {
        if (seen_before < job.session_config.min_tokens) return false;
        for (job.session_config.stop_token_ids) |st| {
            if (tok == st) return true;
        }
        if (job.session_config.ignore_eos) return false;
        if (self.backend == .inkling2) {
            if (is_chat) return false; // InklingStreamParser handles end_sampling/end_message cleanly with flushing.
            if (self.inkling_ctrl.primaryStopTokenId()) |st| if (tok == st) return true;
            if (self.tokenizer.eosId()) |eos| if (tok == eos) return true;
            return false;
        }
        if (is_chat) {
            return self.specials.isStopTokenId(tok);
        }
        if (self.tokenizer.eosId()) |eos| {
            if (tok == eos) return true;
        }
        return false;
    }

    fn parseStopSequences(allocator: std.mem.Allocator, obj: std.json.ObjectMap) ![][]const u8 {
        const val = obj.get("stop") orelse return &.{};
        switch (val) {
            .null => return &.{},
            .string => |s| {
                if (s.len == 0) return &.{};
                const out = try allocator.alloc([]const u8, 1);
                out[0] = s;
                return out;
            },
            .array => |arr| {
                var list: std.ArrayList([]const u8) = .empty;
                errdefer list.deinit(allocator);
                for (arr.items) |item| {
                    switch (item) {
                        .string => |s| if (s.len > 0) try list.append(allocator, s),
                        else => return error.InvalidStopSequence,
                    }
                }
                return list.toOwnedSlice(allocator);
            },
            else => return error.InvalidStopSequence,
        }
    }

    fn submitJob(self: *RefractServer, job: *GenerationJob) !void {
        self.worker_mutex.lockUncancelable(self.io);
        defer self.worker_mutex.unlock(self.io);
        if (self.stopping.load(.acquire)) return error.ServerShuttingDown;

        const queued_now = self.inbox.items.len + self.worker_pending_count.load(.acquire);
        if (queued_now >= self.config.effectiveMaxQueuedRequests()) {
            return error.QueueFull;
        }

        job.job_id = self.next_job_id;
        self.next_job_id += 1;
        try self.inbox.append(self.allocator, job);
        self.inbox_len_atomic.store(self.inbox.items.len, .release);
        self.worker_cond.signal(self.io);
    }

    fn notifyCancel(self: *RefractServer, job: *GenerationJob) void {
        job.cancel_requested.store(true, .release);
        self.worker_mutex.lockUncancelable(self.io);
        self.worker_cond.signal(self.io);
        self.worker_mutex.unlock(self.io);
    }

    fn monotonicNs(self: *const RefractServer) i96 {
        return Io.Timestamp.now(self.io, .awake).nanoseconds;
    }

    fn elapsedMsSince(self: *const RefractServer, start_ns: i96) u64 {
        return elapsedMsBetween(self.monotonicNs(), start_ns);
    }

    inline fn elapsedMsBetween(now_ns: i96, start_ns: i96) u64 {
        if (now_ns <= start_ns) return 0;
        return @intCast(@divTrunc(now_ns - start_ns, std.time.ns_per_ms));
    }

    /// Zero-allocation `/v1/completions` token decode equivalent to
    /// `decodeWithOptions(&.{tok}, .{ .skip_special_tokens = true })`.
    inline fn completionTokenBytes(self: *const RefractServer, tok: u32) ?[]const u8 {
        if (tok >= self.vocab_table.vocab_size) return null;
        if (self.vocab_table.flags[tok].is_special) return "";
        return self.vocab_table.tokenBytes(tok);
    }

    fn handleCompletions(self: *RefractServer, request: *http.Server.Request, stream: Io.net.Stream) bool {
        const start_ns = self.monotonicNs();
        const body = self.readRequestBodyBounded(request) catch |err| switch (err) {
            error.PayloadTooLarge => return self.sendErrorJson(request, .payload_too_large, "invalid_request_error", "Request body exceeds maximum size limit"),
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to read request body"),
        };
        defer self.allocator.free(body);

        if (!validateJsonDepth(body, MAX_JSON_BODY_DEPTH)) {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "JSON nesting depth exceeds maximum allowed limit");
        }

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, body, .{}) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid JSON request body");
        };
        defer parsed.deinit();

        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Request body must be a JSON object"),
        };

        if (validateSupportedRequestFields(obj)) |err_msg| {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", err_msg);
        }

        const prompt_val = obj.get("prompt") orelse {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Missing required field 'prompt'");
        };
        const prompt_text: []const u8 = switch (prompt_val) {
            .string => |s| s,
            .array => |arr| if (arr.items.len > 0 and arr.items[0] == .string) arr.items[0].string else {
                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Field 'prompt' must be a string");
            },
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Field 'prompt' must be a string"),
        };

        const params = parseSamplingParamsWithOptions(obj, true) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid sampling or generation parameters");
        };
        const include_usage = parseStreamOptions(obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'stream_options' parameter");
        };
        const user_stops = parseStopSequences(self.allocator, obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'stop' parameter");
        };
        defer if (user_stops.len > 0) self.allocator.free(user_stops);

        const stop_token_ids = parseStopTokenIds(self.allocator, obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'stop_token_ids' parameter");
        };
        var stop_ids_transferred = false;
        defer if (!stop_ids_transferred and stop_token_ids.len > 0) self.allocator.free(stop_token_ids);

        const prompt_ids = self.tokenizer.encode(self.allocator, prompt_text) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to tokenize prompt");
        };
        if (prompt_ids.len == 0) {
            self.allocator.free(prompt_ids);
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Prompt must contain at least one token");
        }
        if (prompt_ids.len > self.config.max_context_tokens) {
            const prompt_len = prompt_ids.len;
            self.allocator.free(prompt_ids);
            return self.sendContextLengthExceededError(request, prompt_len);
        }

        const req_ctx = @max(prompt_ids.len + params.max_tokens + 16, self.config.max_context_tokens);
        const mode: generation.GenerationMode = switch (self.backend) {
            .rfrt => |r| if (r.weights.config.num_levels == 1 and r.weights.config.d_0_enc != r.weights.config.d0Dec())
                .hier_gen
            else
                .rec_gen,
            .q38p, .qwen4, .muse, .inkling2 => .rec_gen,
        };

        const job = self.allocator.create(GenerationJob) catch {
            self.allocator.free(prompt_ids);
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        job.* = .{
            .allocator = self.allocator,
            .io = self.io,
            .job_id = 0,
            .prompt = prompt_ids,
            .max_new_tokens = params.max_tokens,
            .prompt_tokens = prompt_ids.len,
            .stop_token_ids = stop_token_ids,
            .session_config = .{
                .mode = mode,
                .max_context_tokens = req_ctx,
                .eos_token_id = self.tokenizer.eosId(),
                .ignore_eos = params.ignore_eos,
                .min_tokens = params.min_tokens,
                .stop_token_ids = stop_token_ids,
                .retain_encoder_for_multiturn = self.config.retain_encoder_for_multiturn,
                .sparse_recall_top_k_override = self.config.sparse_recall_top_k_override,
                .sampling = params.sampling,
                .return_logprobs = params.logprobs,
                .top_logprobs = params.top_logprobs,
            },
        };
        stop_ids_transferred = true;
        var submitted = false;
        defer {
            if (submitted) {
                self.notifyCancel(job);
                job.waitUntilDone();
            }
            job.deinit();
            self.allocator.destroy(job);
        }

        self.submitJob(job) catch |err| switch (err) {
            error.QueueFull => {
                const hdrs = [_]http.Header{.{ .name = "retry-after", .value = "1" }};
                return self.sendErrorJsonWithCode(
                    request,
                    .service_unavailable,
                    "server_error",
                    "server_overloaded",
                    "Server request queue is saturated; please retry shortly",
                    &hdrs,
                );
            },
            else => return self.sendErrorJson(request, .service_unavailable, "server_error", "Server is shutting down"),
        };
        submitted = true;

        var parser = tool_parser.StreamParser.initWithOptions(self.allocator, .{
            .user_stops = user_stops,
            .include_chat_stops = false,
            .parse_tool_calls = false,
            .parse_reasoning = false,
            .enable_repetition_guard = true,
        }) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        defer parser.deinit();

        const resp_num = self.next_resp_id.fetchAdd(1, .acq_rel);
        var id_buf: [48]u8 = undefined;
        const resp_id = std.fmt.bufPrint(&id_buf, "cmpl-refract-{d}", .{resp_num}) catch "cmpl-refract";

        if (params.stream) {
            return self.streamCompletionSse(request, stream, job, &parser, resp_id, include_usage, params.logprobs, start_ns);
        }

        var full_text: std.ArrayList(u8) = .empty;
        defer full_text.deinit(self.allocator);
        var content_logprobs: std.ArrayList(generation.TokenLogprob) = .empty;
        defer content_logprobs.deinit(self.allocator);
        var pending_lps: std.ArrayList(generation.TokenLogprob) = .empty;
        defer pending_lps.deinit(self.allocator);

        var hit_stop_token = false;
        var seen_tokens: usize = 0;
        var timed_out = false;
        var last_token_ns = self.monotonicNs();
        const stall_limit_ms = self.config.stall_timeout_ms;
        var ev_buf: [64]JobTokenEvent = undefined;

        while (true) {
            const now_ns = self.monotonicNs();
            const elapsed_since_tok = elapsedMsBetween(now_ns, last_token_ns);
            if (stall_limit_ms > 0 and elapsed_since_tok >= stall_limit_ms) {
                timed_out = true;
                self.metrics.recordTimedOut();
                self.notifyCancel(job);
                break;
            }
            const wait_ms: u64 = if (stall_limit_ms > 0) @min(stall_limit_ms - elapsed_since_tok, 1_000) else 1_000;
            switch (job.drainTokensTimeout(wait_ms, &ev_buf)) {
                .timeout => continue,
                .done => break,
                .tokens => |count| {
                    last_token_ns = self.monotonicNs();
                    var stop_loop = false;
                    for (ev_buf[0..count]) |ev| {
                        const tok = ev.token;
                        if (self.shouldStopOnToken(job, tok, seen_tokens, false)) {
                            hit_stop_token = true;
                            self.notifyCancel(job);
                            stop_loop = true;
                            break;
                        }
                        seen_tokens += 1;
                        const raw = self.completionTokenBytes(tok) orelse continue;

                        const delta = parser.pushTokenBytesBorrowed(raw) catch {
                            stop_loop = true;
                            break;
                        };
                        if (delta.content.len > 0) {
                            full_text.appendSlice(self.allocator, delta.content) catch {
                                stop_loop = true;
                                break;
                            };
                            if (params.logprobs) {
                                if (pending_lps.items.len > 0) {
                                    content_logprobs.appendSlice(self.allocator, pending_lps.items) catch {
                                        stop_loop = true;
                                        break;
                                    };
                                    pending_lps.clearRetainingCapacity();
                                }
                                if (ev.logprob) |lp| {
                                    content_logprobs.append(self.allocator, lp) catch {
                                        stop_loop = true;
                                        break;
                                    };
                                }
                            }
                        } else if (params.logprobs and !delta.stopped and raw.len > 0) {
                            if (ev.logprob) |lp| {
                                pending_lps.append(self.allocator, lp) catch {
                                    stop_loop = true;
                                    break;
                                };
                            }
                        }
                        if (delta.stopped) {
                            self.notifyCancel(job);
                            stop_loop = true;
                            break;
                        }
                    }
                    if (stop_loop) break;
                },
            }
        }
        job.waitUntilDone();

        if (timed_out) {
            return self.sendErrorJson(request, .gateway_timeout, "server_error", "Generation stalled past timeout");
        }
        if (job.failed) {
            const err_type: []const u8 = if (job.error_status == .bad_request) "invalid_request_error" else "server_error";
            return self.sendErrorJsonWithCode(request, job.error_status, err_type, job.error_code, job.error_message, &.{});
        }

        const final_delta = parser.finishBorrowed() catch return false;
        if (final_delta.content.len > 0) {
            full_text.appendSlice(self.allocator, final_delta.content) catch return false;
            if (params.logprobs and pending_lps.items.len > 0) {
                content_logprobs.appendSlice(self.allocator, pending_lps.items) catch return false;
                pending_lps.clearRetainingCapacity();
            }
        }
        if (parser.wasRepetitionStopped()) self.metrics.recordRepetitionStopped();

        const finish_reason: []const u8 = if (hit_stop_token or parser.isStopped() or job.stop_reason == .eos) "stop" else "length";
        const resp_json = self.buildCompletionJson(
            resp_id,
            full_text.items,
            if (params.logprobs) content_logprobs.items else null,
            finish_reason,
            job.prompt_tokens,
            job.completion_tokens,
            job.cached_prompt_tokens,
        ) catch return false;
        defer self.allocator.free(resp_json);

        self.metrics.recordGenerationComplete(
            self.elapsedMsSince(start_ns),
            job.prompt_tokens,
            job.cached_prompt_tokens,
            job.completion_tokens,
            0,
            0,
        );
        return self.sendJsonResponse(request, .ok, resp_json, true, &.{});
    }

    fn streamCompletionSse(
        self: *RefractServer,
        request: *http.Server.Request,
        stream: Io.net.Stream,
        job: *GenerationJob,
        parser: *tool_parser.StreamParser,
        resp_id: []const u8,
        include_usage: bool,
        return_logprobs: bool,
        start_ns: i96,
    ) bool {
        const keep_alive = request.head.keep_alive;
        const headers = [_]http.Header{
            .{ .name = "content-type", .value = "text/event-stream; charset=utf-8" },
            .{ .name = "cache-control", .value = "no-cache" },
            .{ .name = "x-accel-buffering", .value = "no" },
            .{ .name = "access-control-allow-origin", .value = "*" },
        };
        var body_buf: [16384]u8 = undefined;
        var bw = request.respondStreaming(&body_buf, .{
            .respond_options = .{
                .status = .ok,
                .keep_alive = keep_alive,
                .extra_headers = &headers,
            },
        }) catch {
            self.notifyCancel(job);
            return false;
        };
        self.metrics.recordHttpStatus(200);
        bw.flush() catch {
            self.metrics.recordCancelled();
            self.notifyCancel(job);
            return false;
        };

        var chunk_buf: std.ArrayList(u8) = .empty;
        defer chunk_buf.deinit(self.allocator);
        chunk_buf.ensureTotalCapacity(self.allocator, 2048) catch {};
        var pending_lps: std.ArrayList(generation.TokenLogprob) = .empty;
        defer pending_lps.deinit(self.allocator);
        var chunk_lps: std.ArrayList(generation.TokenLogprob) = .empty;
        defer chunk_lps.deinit(self.allocator);

        var sse_prefix_buf: std.ArrayList(u8) = .empty;
        defer sse_prefix_buf.deinit(self.allocator);
        self.buildCompletionSsePrefix(&sse_prefix_buf, resp_id) catch return false;
        const sse_prefix = sse_prefix_buf.items;

        var hit_stop_token = false;
        var seen_tokens: usize = 0;
        var text_offset: usize = 0;
        var now_ns = self.monotonicNs();
        var last_write_ns = now_ns;
        var last_token_ns = now_ns;
        const keepalive_ms = self.config.keepalive_interval_ms;
        const stall_limit_ms = self.config.stall_timeout_ms;
        var ev_buf: [64]JobTokenEvent = undefined;

        while (true) {
            const since_tok = elapsedMsBetween(now_ns, last_token_ns);
            if (stall_limit_ms > 0 and since_tok >= stall_limit_ms) {
                self.metrics.recordTimedOut();
                self.notifyCancel(job);
                break;
            }
            var since_write = elapsedMsBetween(now_ns, last_write_ns);
            if (keepalive_ms > 0 and since_write >= keepalive_ms) {
                writeAndFlushSse(&bw, ": keepalive\n\n") catch {
                    self.metrics.recordCancelled();
                    self.notifyCancel(job);
                    return false;
                };
                self.metrics.recordSseKeepalive();
                now_ns = self.monotonicNs();
                last_write_ns = now_ns;
                since_write = 0;
            }

            var wait_ms: u64 = 1_000;
            if (keepalive_ms > 0) {
                const rem_ka = keepalive_ms -| since_write;
                wait_ms = @min(wait_ms, @max(@as(u64, 1), rem_ka));
            }
            if (stall_limit_ms > 0) {
                const rem_st = stall_limit_ms -| since_tok;
                wait_ms = @min(wait_ms, @max(@as(u64, 1), rem_st));
            }

            switch (job.drainTokensTimeout(wait_ms, &ev_buf)) {
                .timeout => {
                    now_ns = self.monotonicNs();
                    continue;
                },
                .done => break,
                .tokens => |count| {
                    now_ns = self.monotonicNs();
                    last_token_ns = now_ns;
                    chunk_buf.clearRetainingCapacity();
                    var stop_loop = false;
                    var cancel_on_stop = false;

                    for (ev_buf[0..count]) |ev| {
                        const tok = ev.token;
                        if (self.shouldStopOnToken(job, tok, seen_tokens, false)) {
                            hit_stop_token = true;
                            cancel_on_stop = true;
                            stop_loop = true;
                            break;
                        }
                        seen_tokens += 1;
                        const raw = self.completionTokenBytes(tok) orelse continue;

                        const delta = parser.pushTokenBytesBorrowed(raw) catch {
                            stop_loop = true;
                            break;
                        };
                        if (delta.content.len > 0) {
                            chunk_lps.clearRetainingCapacity();
                            if (return_logprobs) {
                                if (pending_lps.items.len > 0) {
                                    chunk_lps.appendSlice(self.allocator, pending_lps.items) catch {
                                        stop_loop = true;
                                        break;
                                    };
                                    pending_lps.clearRetainingCapacity();
                                }
                                if (ev.logprob) |lp| {
                                    chunk_lps.append(self.allocator, lp) catch {
                                        stop_loop = true;
                                        break;
                                    };
                                }
                            }
                            const lp_slice: ?[]const generation.TokenLogprob = if (return_logprobs and chunk_lps.items.len > 0) chunk_lps.items else null;
                            self.appendCompletionSseChunkWithPrefix(&chunk_buf, sse_prefix, delta.content, lp_slice, text_offset, null, null) catch {
                                stop_loop = true;
                                break;
                            };
                            text_offset += delta.content.len;
                        } else if (return_logprobs and !delta.stopped and raw.len > 0) {
                            if (ev.logprob) |lp| {
                                pending_lps.append(self.allocator, lp) catch {
                                    stop_loop = true;
                                    break;
                                };
                            }
                        }
                        if (delta.stopped) {
                            cancel_on_stop = true;
                            stop_loop = true;
                            break;
                        }
                    }

                    if (chunk_buf.items.len > 0) {
                        writeAndFlushSse(&bw, chunk_buf.items) catch {
                            self.metrics.recordCancelled();
                            self.notifyCancel(job);
                            return false;
                        };
                        last_write_ns = now_ns;
                    }
                    if (cancel_on_stop) self.notifyCancel(job);
                    if (stop_loop) break;
                },
            }
        }
        job.waitUntilDone();

        const final_delta = parser.finishBorrowed() catch return false;
        if (final_delta.content.len > 0) {
            chunk_buf.clearRetainingCapacity();
            const lp_slice: ?[]const generation.TokenLogprob = if (return_logprobs and pending_lps.items.len > 0) pending_lps.items else null;
            self.appendCompletionSseChunkWithPrefix(&chunk_buf, sse_prefix, final_delta.content, lp_slice, text_offset, null, null) catch return false;
            text_offset += final_delta.content.len;
            writeAndFlushSse(&bw, chunk_buf.items) catch return false;
        }
        if (parser.wasRepetitionStopped()) self.metrics.recordRepetitionStopped();

        const finish_reason: []const u8 = if (hit_stop_token or parser.isStopped() or job.stop_reason == .eos) "stop" else "length";
        chunk_buf.clearRetainingCapacity();
        self.appendCompletionSseChunkWithPrefix(&chunk_buf, sse_prefix, "", null, text_offset, finish_reason, null) catch return false;
        bw.writer.writeAll(chunk_buf.items) catch return false;

        if (include_usage) {
            chunk_buf.clearRetainingCapacity();
            self.appendSseUsageChunk(&chunk_buf, "text_completion", resp_id, .{
                .prompt = job.prompt_tokens,
                .completion = job.completion_tokens,
                .cached = job.cached_prompt_tokens,
                .reasoning = 0,
            }) catch return false;
            bw.writer.writeAll(chunk_buf.items) catch return false;
        }

        bw.writer.writeAll("data: [DONE]\n\n") catch return false;
        bw.end() catch return false;
        if (!keep_alive) self.gracefulSseEofDrain(stream);

        self.metrics.recordGenerationComplete(
            self.elapsedMsSince(start_ns),
            job.prompt_tokens,
            job.cached_prompt_tokens,
            job.completion_tokens,
            0,
            0,
        );
        return keep_alive;
    }

    const UsageInfo = struct {
        prompt: usize,
        completion: usize,
        cached: usize,
        reasoning: usize = 0,
    };

    fn appendUsageJson(out: *std.ArrayList(u8), allocator: std.mem.Allocator, u: UsageInfo) !void {
        var buf: [320]u8 = undefined;
        const s = std.fmt.bufPrint(
            &buf,
            "{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{d}}}}}",
            .{ u.prompt, u.completion, u.prompt + u.completion, u.cached, u.reasoning },
        ) catch unreachable;
        try out.appendSlice(allocator, s);
    }

    fn appendSseUsageChunk(
        self: *RefractServer,
        out: *std.ArrayList(u8),
        object_kind: []const u8,
        resp_id: []const u8,
        usage: UsageInfo,
    ) !void {
        try out.appendSlice(self.allocator, "data: {\"id\":");
        try template.appendJsonQuotedString(out, self.allocator, resp_id);
        try out.appendSlice(self.allocator, ",\"object\":");
        try template.appendJsonQuotedString(out, self.allocator, object_kind);
        var hdr: [64]u8 = undefined;
        const h = std.fmt.bufPrint(&hdr, ",\"created\":{d},\"model\":", .{self.created_ts}) catch unreachable;
        try out.appendSlice(self.allocator, h);
        try template.appendJsonQuotedString(out, self.allocator, self.config.model_id);
        try out.appendSlice(self.allocator, ",\"choices\":[],\"usage\":");
        try appendUsageJson(out, self.allocator, usage);
        try out.appendSlice(self.allocator, "}\n\n");
    }

    fn tokenRawBytes(self: *const RefractServer, token_id: u32) []const u8 {
        if (token_id < self.vocab_table.vocab_size) {
            return self.vocab_table.tokenBytes(token_id);
        }
        return "";
    }

    fn appendJsonSafeTokenString(
        out: *std.ArrayList(u8),
        allocator: std.mem.Allocator,
        raw: []const u8,
    ) !void {
        if (std.unicode.utf8ValidateSlice(raw)) {
            return template.appendJsonQuotedString(out, allocator, raw);
        }
        try out.append(allocator, '"');
        var i: usize = 0;
        while (i < raw.len) {
            const seq_len = std.unicode.utf8ByteSequenceLength(raw[i]) catch 0;
            if (seq_len > 0 and i + seq_len <= raw.len and std.unicode.utf8ValidateSlice(raw[i .. i + seq_len])) {
                if (seq_len == 1) {
                    const b = raw[i];
                    switch (b) {
                        '"' => try out.appendSlice(allocator, "\\\""),
                        '\\' => try out.appendSlice(allocator, "\\\\"),
                        '\x08' => try out.appendSlice(allocator, "\\b"),
                        '\x0c' => try out.appendSlice(allocator, "\\f"),
                        '\n' => try out.appendSlice(allocator, "\\n"),
                        '\r' => try out.appendSlice(allocator, "\\r"),
                        '\t' => try out.appendSlice(allocator, "\\t"),
                        0x00...0x07, 0x0b, 0x0e...0x1f => {
                            var esc: [6]u8 = undefined;
                            const hex = "0123456789abcdef";
                            esc[0] = '\\';
                            esc[1] = 'u';
                            esc[2] = '0';
                            esc[3] = '0';
                            esc[4] = hex[(b >> 4) & 0x0f];
                            esc[5] = hex[b & 0x0f];
                            try out.appendSlice(allocator, &esc);
                        },
                        else => try out.append(allocator, b),
                    }
                } else {
                    try out.appendSlice(allocator, raw[i .. i + seq_len]);
                }
                i += seq_len;
            } else {
                try out.appendSlice(allocator, "\\ufffd");
                i += 1;
            }
        }
        try out.append(allocator, '"');
    }

    fn appendBytesArrayJson(out: *std.ArrayList(u8), allocator: std.mem.Allocator, raw: []const u8) !void {
        try out.append(allocator, '[');
        var buf: [8]u8 = undefined;
        for (raw, 0..) |b, i| {
            if (i > 0) try out.append(allocator, ',');
            const s = std.fmt.bufPrint(&buf, "{d}", .{b}) catch unreachable;
            try out.appendSlice(allocator, s);
        }
        try out.append(allocator, ']');
    }

    fn appendLogprobFloat(out: *std.ArrayList(u8), allocator: std.mem.Allocator, val: f32) !void {
        const clean: f32 = if (!std.math.isFinite(val)) -9999.0 else if (val == 0.0) 0.0 else val;
        var buf: [32]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, "{d:.6}", .{clean}) catch "-9999.000000";
        try out.appendSlice(allocator, s);
    }

    fn appendTokenLogprobEntryJson(
        self: *const RefractServer,
        out: *std.ArrayList(u8),
        lp: generation.TokenLogprob,
    ) !void {
        const raw = self.tokenRawBytes(lp.token);
        try out.appendSlice(self.allocator, "{\"token\":");
        try appendJsonSafeTokenString(out, self.allocator, raw);
        try out.appendSlice(self.allocator, ",\"logprob\":");
        try appendLogprobFloat(out, self.allocator, lp.logprob);
        try out.appendSlice(self.allocator, ",\"bytes\":");
        try appendBytesArrayJson(out, self.allocator, raw);
        try out.appendSlice(self.allocator, ",\"top_logprobs\":[");
        for (lp.topSlice(), 0..) |top_e, idx| {
            if (idx > 0) try out.append(self.allocator, ',');
            const top_raw = self.tokenRawBytes(top_e.token);
            try out.appendSlice(self.allocator, "{\"token\":");
            try appendJsonSafeTokenString(out, self.allocator, top_raw);
            try out.appendSlice(self.allocator, ",\"logprob\":");
            try appendLogprobFloat(out, self.allocator, top_e.logprob);
            try out.appendSlice(self.allocator, ",\"bytes\":");
            try appendBytesArrayJson(out, self.allocator, top_raw);
            try out.append(self.allocator, '}');
        }
        try out.appendSlice(self.allocator, "]}");
    }

    fn appendLogprobsContentObjectJson(
        self: *const RefractServer,
        out: *std.ArrayList(u8),
        entries: []const generation.TokenLogprob,
    ) !void {
        try out.appendSlice(self.allocator, "{\"content\":[");
        for (entries, 0..) |lp, idx| {
            if (idx > 0) try out.append(self.allocator, ',');
            try self.appendTokenLogprobEntryJson(out, lp);
        }
        try out.appendSlice(self.allocator, "]}");
    }

    /// Formats OpenAI legacy `/v1/completions` `choices[0].logprobs` object:
    /// `{"tokens":[...],"token_logprobs":[...],"top_logprobs":[{...}],"text_offset":[...]}`.
    fn appendLegacyCompletionLogprobsJson(
        self: *const RefractServer,
        out: *std.ArrayList(u8),
        entries: []const generation.TokenLogprob,
        base_text_offset: usize,
    ) !void {
        try out.appendSlice(self.allocator, "{\"tokens\":[");
        for (entries, 0..) |lp, idx| {
            if (idx > 0) try out.append(self.allocator, ',');
            try appendJsonSafeTokenString(out, self.allocator, self.tokenRawBytes(lp.token));
        }
        try out.appendSlice(self.allocator, "],\"token_logprobs\":[");
        for (entries, 0..) |lp, idx| {
            if (idx > 0) try out.append(self.allocator, ',');
            try appendLogprobFloat(out, self.allocator, lp.logprob);
        }
        try out.appendSlice(self.allocator, "],\"top_logprobs\":[");
        for (entries, 0..) |lp, idx| {
            if (idx > 0) try out.append(self.allocator, ',');
            try out.append(self.allocator, '{');
            const tops = lp.topSlice();
            for (tops, 0..) |top_e, tidx| {
                if (tidx > 0) try out.append(self.allocator, ',');
                try appendJsonSafeTokenString(out, self.allocator, self.tokenRawBytes(top_e.token));
                try out.append(self.allocator, ':');
                try appendLogprobFloat(out, self.allocator, top_e.logprob);
            }
            try out.append(self.allocator, '}');
        }
        try out.appendSlice(self.allocator, "],\"text_offset\":[");
        var off = base_text_offset;
        var off_buf: [24]u8 = undefined;
        for (entries, 0..) |lp, idx| {
            if (idx > 0) try out.append(self.allocator, ',');
            const s = std.fmt.bufPrint(&off_buf, "{d}", .{off}) catch unreachable;
            try out.appendSlice(self.allocator, s);
            off += self.tokenRawBytes(lp.token).len;
        }
        try out.appendSlice(self.allocator, "]}");
    }

    fn buildCompletionJson(
        self: *RefractServer,
        resp_id: []const u8,
        text: []const u8,
        logprobs_content: ?[]const generation.TokenLogprob,
        finish_reason: []const u8,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
    ) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.allocator);

        try out.appendSlice(self.allocator, "{\"id\":");
        try template.appendJsonQuotedString(&out, self.allocator, resp_id);
        var hdr: [96]u8 = undefined;
        const h = std.fmt.bufPrint(&hdr, ",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{self.created_ts}) catch unreachable;
        try out.appendSlice(self.allocator, h);
        try template.appendJsonQuotedString(&out, self.allocator, self.config.model_id);
        try out.appendSlice(self.allocator, ",\"choices\":[{\"index\":0,\"text\":");
        try template.appendJsonQuotedString(&out, self.allocator, text);
        try out.appendSlice(self.allocator, ",\"logprobs\":");
        if (logprobs_content) |lps| {
            try self.appendLegacyCompletionLogprobsJson(&out, lps, 0);
        } else {
            try out.appendSlice(self.allocator, "null");
        }
        try out.appendSlice(self.allocator, ",\"finish_reason\":");
        try template.appendJsonQuotedString(&out, self.allocator, finish_reason);
        try out.appendSlice(self.allocator, "}],\"usage\":");
        try appendUsageJson(&out, self.allocator, .{
            .prompt = prompt_tokens,
            .completion = completion_tokens,
            .cached = cached_tokens,
        });
        try out.append(self.allocator, '}');
        return out.toOwnedSlice(self.allocator);
    }

    fn buildCompletionSsePrefix(
        self: *RefractServer,
        out: *std.ArrayList(u8),
        resp_id: []const u8,
    ) !void {
        try out.appendSlice(self.allocator, "data: {\"id\":");
        try template.appendJsonQuotedString(out, self.allocator, resp_id);
        var hdr: [96]u8 = undefined;
        const h = std.fmt.bufPrint(&hdr, ",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{self.created_ts}) catch unreachable;
        try out.appendSlice(self.allocator, h);
        try template.appendJsonQuotedString(out, self.allocator, self.config.model_id);
        try out.appendSlice(self.allocator, ",\"choices\":[{\"index\":0,\"text\":");
    }

    fn appendCompletionSseChunkWithPrefix(
        self: *RefractServer,
        out: *std.ArrayList(u8),
        prefix: []const u8,
        text: []const u8,
        logprobs_content: ?[]const generation.TokenLogprob,
        base_text_offset: usize,
        finish_reason: ?[]const u8,
        usage: ?UsageInfo,
    ) !void {
        try out.appendSlice(self.allocator, prefix);
        try template.appendJsonQuotedString(out, self.allocator, text);
        try out.appendSlice(self.allocator, ",\"logprobs\":");
        if (logprobs_content) |lps| {
            try self.appendLegacyCompletionLogprobsJson(out, lps, base_text_offset);
        } else {
            try out.appendSlice(self.allocator, "null");
        }
        try out.appendSlice(self.allocator, ",\"finish_reason\":");
        if (finish_reason) |fr| {
            try template.appendJsonQuotedString(out, self.allocator, fr);
        } else {
            try out.appendSlice(self.allocator, "null");
        }
        try out.appendSlice(self.allocator, "}]");
        if (usage) |u| {
            try out.appendSlice(self.allocator, ",\"usage\":");
            try appendUsageJson(out, self.allocator, u);
        }
        try out.appendSlice(self.allocator, "}\n\n");
    }

    const ParsedResponseFormat = union(enum) {
        text,
        json_object,
        json_schema: struct {
            raw_json: []const u8,
            object: std.json.ObjectMap,
        },
    };

    fn handleChatCompletions(self: *RefractServer, request: *http.Server.Request, stream: Io.net.Stream) bool {
        const start_ns = self.monotonicNs();
        const body = self.readRequestBodyBounded(request) catch |err| switch (err) {
            error.PayloadTooLarge => return self.sendErrorJson(request, .payload_too_large, "invalid_request_error", "Request body exceeds maximum size limit"),
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to read request body"),
        };
        defer self.allocator.free(body);

        if (!validateJsonDepth(body, MAX_JSON_BODY_DEPTH)) {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "JSON nesting depth exceeds maximum allowed limit");
        }

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, body, .{}) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid JSON request body");
        };
        defer parsed.deinit();

        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Request body must be a JSON object"),
        };

        if (validateSupportedRequestFields(obj)) |err_msg| {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", err_msg);
        }

        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const req_arena = arena_state.allocator();

        const messages = parseChatMessages(req_arena, obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Missing or invalid 'messages' array");
        };
        if (messages.len == 0) {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "'messages' must contain at least one message");
        }

        const tool_choice = parseToolChoice(obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'tool_choice' parameter");
        };
        const response_format = parseResponseFormatExtended(req_arena, obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'response_format' parameter");
        };
        const need_serialized_tools = (self.config.chat_template == null);
        const tools = parseToolsWithOptions(req_arena, obj, need_serialized_tools) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'tools' definition");
        };
        const params = parseSamplingParams(obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid sampling or generation parameters");
        };
        const include_usage = parseStreamOptions(obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'stream_options' parameter");
        };
        const tmpl_opts = parseTemplateOptions(obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid thinking or template parameters");
        };
        const thinking_budget_opt = parseThinkingBudget(obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'thinking_budget_tokens' parameter");
        };
        const user_stops = parseStopSequences(req_arena, obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'stop' parameter");
        };
        const stop_token_ids = parseStopTokenIds(self.allocator, obj) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid 'stop_token_ids' parameter");
        };
        var stop_ids_transferred = false;
        defer if (!stop_ids_transferred and stop_token_ids.len > 0) self.allocator.free(stop_token_ids);

        // Render prompt: Inkling-2 uses native structured control-token formatting; other backends use Jinja2 / ChatML.
        var formatted: template.FormattedPrompt = .{
            .text = &.{},
            .spans = &.{},
            .image_data_uris = &.{},
            .prompt_opened_think = false,
        };
        var has_formatted = false;
        defer if (has_formatted) formatted.deinit(self.allocator);

        var prompt_ids: []u32 = &.{};
        var prompt_transferred = false;
        defer if (!prompt_transferred and prompt_ids.len > 0) self.allocator.free(prompt_ids);

        var inkling_prefill_mode: inkling2_backend.AssistantPrefillMode = .none;
        var inkling_image_embeds: ?[]f32 = null;
        var inkling_embeds_transferred = false;
        defer if (!inkling_embeds_transferred) {
            if (inkling_image_embeds) |e| if (e.len > 0) self.allocator.free(e);
        };
        var inkling_image_hash: u64 = 0;

        if (self.backend == .inkling2) {
            const eng = self.backend.inkling2;
            const eff_effort = normalizeInklingEffort(tmpl_opts.enable_thinking, tmpl_opts.reasoning_effort, eng.config.default_reasoning_effort);
            const eff_tools: []const template.ToolDefinition = if (tool_choice == .none) &.{} else tools;
            const prompt_text = inkling2_backend.formatMessagesWithPrefill(self.allocator, messages, .{
                .tools = eff_tools,
                .reasoning_effort = eff_effort,
            }, null) catch {
                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to format Inkling chat prompt");
            };
            defer self.allocator.free(prompt_text);

            var img_uris: std.ArrayList([]const u8) = .empty;
            defer img_uris.deinit(req_arena);
            for (messages) |m| {
                for (m.parts) |p| switch (p) {
                    .image_url => |u| img_uris.append(req_arena, u) catch {
                        return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                    },
                    .text => {},
                };
            }

            var enc_imgs = if (img_uris.items.len > 0)
                eng.encodeRequestImages(self.io, self.allocator, &self.vision_cache, img_uris.items) catch |err| switch (err) {
                    error.VisionNotLoaded => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Model checkpoint does not include a vision encoder"),
                    error.UnsupportedImageUri => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid or unsupported image_url"),
                    else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to encode multimodal image"),
                }
            else
                inkling2_backend.EncodedInklingImages{};
            defer enc_imgs.deinit(self.allocator);

            const base_ids = inkling2.chat_format.encodeWithImageExpansion(
                self.allocator,
                self.tokenizer,
                prompt_text,
                eng.modelConfig().image_token_id,
                enc_imgs.counts,
            ) catch {
                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to tokenize Inkling chat prompt");
            };
            inkling_prefill_mode = if (response_format != .text)
                .text
            else
                inkling2_backend.resolveAssistantPrefillMode(self.inkling_ctrl, eff_tools.len, eff_effort, false);
            prompt_ids = inkling2_backend.appendAssistantPrefillTokens(
                self.allocator,
                base_ids,
                self.inkling_ctrl,
                inkling_prefill_mode,
            ) catch {
                self.allocator.free(base_ids);
                return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
            };
            inkling_image_embeds = enc_imgs.embeds;
            enc_imgs.embeds = null;
            inkling_image_hash = enc_imgs.image_hash;
        } else {
            var diag: jinja.Diagnostic = .{};
            defer diag.deinit(self.allocator);
            formatted = template.renderChatPrompt(self.allocator, messages, tools, tool_choice, .{
                .chat_template = self.config.chat_template,
                .enable_thinking = tmpl_opts.enable_thinking,
                .reasoning_effort = tmpl_opts.reasoning_effort,
                .preserve_thinking = tmpl_opts.preserve_thinking,
                .add_generation_prompt = true,
                .diagnostic = &diag,
            }) catch |err| {
                var err_buf: [MAX_ERROR_MESSAGE_BYTES]u8 = undefined;
                const msg = logAndFormatTemplateRenderError(&err_buf, "/v1/chat/completions", "Failed to format chat prompt", err, &diag);
                return self.sendErrorJson(request, .bad_request, "invalid_request_error", msg);
            };
            has_formatted = true;

            // Span-provenance tokenization: untrusted user/tool content can NEVER inject special control tokens!
            prompt_ids = self.tokenizer.encodeWithSpans(self.allocator, formatted.text, formatted.spans, .{}) catch {
                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to tokenize formatted chat prompt");
            };
        }

        // Optional multimodal image decoding via native Apple ImageIO.
        var img_tensors: std.ArrayList(core.HostTensor) = .empty;
        defer {
            for (img_tensors.items) |*t| t.deinit();
            img_tensors.deinit(self.allocator);
        }
        var segments: std.ArrayList(vision.PromptSegment) = .empty;
        defer segments.deinit(self.allocator);
        var q38p_imgs: std.ArrayList(qwen38.PreprocessedImage) = .empty;
        defer {
            for (q38p_imgs.items) |*qi| qi.deinit();
            q38p_imgs.deinit(self.allocator);
        }
        var q38p_preencoded: std.ArrayList(qwen38.EncodedImageResult) = .empty;
        defer {
            for (q38p_preencoded.items) |*qe| qe.deinit();
            q38p_preencoded.deinit(self.allocator);
        }
        var muse_imgs: std.ArrayList(muse.MusePreprocessedImage) = .empty;
        defer {
            for (muse_imgs.items) |*mi| mi.deinit();
            muse_imgs.deinit(self.allocator);
        }
        var muse_preencoded: std.ArrayList(?[]f32) = .empty;
        defer {
            for (muse_preencoded.items) |me_opt| {
                if (me_opt) |me| self.allocator.free(me);
            }
            muse_preencoded.deinit(self.allocator);
        }
        var muse_preencoded_views: std.ArrayList(?[]const f32) = .empty;
        defer muse_preencoded_views.deinit(self.allocator);
        var img_cache_keys: std.ArrayList(?vision_cache_mod.VisionCacheKey) = .empty;
        defer img_cache_keys.deinit(self.allocator);
        var extra_visual_ctx: usize = 0;

        if (formatted.image_data_uris.len > 0) {
            switch (self.backend) {
                .rfrt => |rfrt| {
                    const vw = if (rfrt.weights.vision_tower_group) |*vg| vg else {
                        return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Model does not support multimodal image inputs");
                    };
                    const vh = &vw.config;
                    const vtok_per_img: usize = @intCast(vh.numVisualTokens() catch {
                        return self.sendErrorJson(request, .internal_server_error, "server_error", "Invalid vision config");
                    });
                    const inj_lvl: usize = @intCast(vh.injection_level.resolve(@intCast(rfrt.weights.config.num_levels)) catch {
                        return self.sendErrorJson(request, .internal_server_error, "server_error", "Invalid vision injection level");
                    });
                    var inj_stride: usize = 1;
                    for (0..inj_lvl) |lvl| inj_stride *= rfrt.weights.config.chunk_sizes[lvl];

                    for (formatted.image_data_uris) |uri| {
                        const raw_img = template.decodeBase64DataUri(self.allocator, uri) catch {
                            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid or unsupported image_url (expected base64 data URI)");
                        };
                        defer self.allocator.free(raw_img);

                        var rgba = vision.decodeMemory(raw_img, vision.image_io.DEFAULT_MAX_DIM) catch {
                            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to decode base64 image via Apple ImageIO");
                        };
                        defer rgba.deinit();

                        var resized = vision.resizeRgba8Bilinear(self.allocator, rgba.view(), vh.image_size, vh.image_size) catch {
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Failed to resize image");
                        };
                        defer resized.deinit();

                        var norm = vision.normalizeToPlanarChw(self.allocator, resized.view(), vh.image_mean, vh.image_std) catch {
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Failed to normalize image");
                        };
                        img_tensors.append(self.allocator, norm) catch {
                            norm.deinit();
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                    }
                    extra_visual_ctx = formatted.image_data_uris.len * vtok_per_img * inj_stride;
                },
                .q38p => |eng| {
                    if (!eng.hasVision()) {
                        return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Model checkpoint does not include a vision encoder");
                    }
                    const vis_meta = eng.visionConfig().?;
                    const resize_opts = eng.smartResizeOptions();
                    const cfg = eng.modelConfig();

                    var total_vis_tokens: usize = 0;
                    for (formatted.image_data_uris) |uri| {
                        const trimmed = std.mem.trim(u8, uri, " \t\r\n");
                        const key_opt = vision_cache_mod.VisionCacheKey.fromUri(self.io, trimmed);
                        if (key_opt) |ck| {
                            if (self.vision_cache.lookup(self.io, self.allocator, ck) catch null) |hit| {
                                const sentinel = qwen38.PreprocessedImage{
                                    .allocator = self.allocator,
                                    .patches = &.{},
                                    .resized_height = 0,
                                    .resized_width = 0,
                                    .grid_t = hit.grid_t,
                                    .grid_h = hit.grid_h_merged,
                                    .grid_w = hit.grid_w_merged,
                                    .grid_h_merged = hit.grid_h_merged,
                                    .grid_w_merged = hit.grid_w_merged,
                                    .num_patches = 0,
                                    .num_tokens = hit.num_tokens,
                                    .patch_dim = 0,
                                };
                                const enc = qwen38.EncodedImageResult{
                                    .allocator = self.allocator,
                                    .embeddings = hit.embeddings,
                                    .grid_t = hit.grid_t,
                                    .grid_h_merged = hit.grid_h_merged,
                                    .grid_w_merged = hit.grid_w_merged,
                                    .num_tokens = hit.num_tokens,
                                    .out_hidden_size = hit.out_hidden_size,
                                };
                                q38p_imgs.append(self.allocator, sentinel) catch {
                                    self.allocator.free(hit.embeddings);
                                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                                };
                                q38p_preencoded.append(self.allocator, enc) catch {
                                    self.allocator.free(hit.embeddings);
                                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                                };
                                img_cache_keys.append(self.allocator, null) catch {
                                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                                };
                                total_vis_tokens += hit.num_tokens;
                                continue;
                            }
                        }
                        var pre: qwen38.PreprocessedImage = undefined;
                        if (trimmed.len >= 5 and std.ascii.startsWithIgnoreCase(trimmed, "data:")) {
                            const raw_img = template.decodeBase64DataUri(self.allocator, trimmed) catch {
                                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid or unsupported image_url (expected base64 data URI)");
                            };
                            defer self.allocator.free(raw_img);
                            pre = qwen38.preprocessImageBytesForQwen38(self.allocator, raw_img, vis_meta, resize_opts) catch {
                                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to decode base64 image via Apple ImageIO");
                            };
                        } else if (trimmed.len > 0 and trimmed[0] == '/') {
                            pre = qwen38.preprocessImageFileForQwen38(self.allocator, trimmed, vis_meta, resize_opts) catch {
                                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to decode local image path via Apple ImageIO");
                            };
                        } else {
                            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid or unsupported image_url (expected base64 data URI or local image path)");
                        }
                        total_vis_tokens += pre.num_tokens;
                        q38p_imgs.append(self.allocator, pre) catch {
                            pre.deinit();
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                        q38p_preencoded.append(self.allocator, .{
                            .allocator = self.allocator,
                            .embeddings = &.{},
                            .grid_t = 0,
                            .grid_h_merged = 0,
                            .grid_w_merged = 0,
                            .num_tokens = 0,
                            .out_hidden_size = 0,
                        }) catch {
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                        img_cache_keys.append(self.allocator, key_opt) catch {
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                    }

                    // Verify `<|image_pad|>` placeholders rendered by the Jinja2 template (or prepend cleanly
                    // when serving without a multimodal chat template, e.g. ChatML fallback).
                    var placeholder_count: usize = 0;
                    for (prompt_ids) |tid| {
                        if (tid == cfg.image_token_id) placeholder_count += 1;
                    }
                    if (placeholder_count == 0) {
                        const use_vis_delims = cfg.vision_start_token_id < cfg.vocab_size and
                            cfg.vision_end_token_id < cfg.vocab_size and
                            (cfg.vision_start_token_id != 0 or cfg.vision_end_token_id != 0);
                        const per_img_markers: usize = if (use_vis_delims) 3 else 1;
                        const prefix_len = q38p_imgs.items.len * per_img_markers;
                        const new_prompt = self.allocator.alloc(u32, prefix_len + prompt_ids.len) catch {
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                        var pos: usize = 0;
                        for (0..q38p_imgs.items.len) |_| {
                            if (use_vis_delims) {
                                new_prompt[pos] = cfg.vision_start_token_id;
                                new_prompt[pos + 1] = cfg.image_token_id;
                                new_prompt[pos + 2] = cfg.vision_end_token_id;
                                pos += 3;
                            } else {
                                new_prompt[pos] = cfg.image_token_id;
                                pos += 1;
                            }
                        }
                        @memcpy(new_prompt[pos..], prompt_ids);
                        self.allocator.free(prompt_ids);
                        prompt_ids = new_prompt;
                    } else if (placeholder_count != q38p_imgs.items.len) {
                        return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Image count does not match <|image_pad|> placeholders in prompt");
                    }

                    extra_visual_ctx = total_vis_tokens -| q38p_imgs.items.len;
                },
                .qwen4 => |eng| {
                    if (!eng.hasVision()) {
                        return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Model checkpoint does not include a vision encoder");
                    }
                    const vis_meta = eng.visionConfig().?;
                    const resize_opts = eng.smartResizeOptions();
                    const cfg = eng.modelConfig();

                    var total_vis_tokens: usize = 0;
                    for (formatted.image_data_uris) |uri| {
                        const trimmed = std.mem.trim(u8, uri, " \t\r\n");
                        const key_opt = vision_cache_mod.VisionCacheKey.fromUri(self.io, trimmed);
                        if (key_opt) |ck| {
                            if (self.vision_cache.lookup(self.io, self.allocator, ck) catch null) |hit| {
                                const sentinel = qwen38.PreprocessedImage{
                                    .allocator = self.allocator,
                                    .patches = &.{},
                                    .resized_height = 0,
                                    .resized_width = 0,
                                    .grid_t = hit.grid_t,
                                    .grid_h = hit.grid_h_merged,
                                    .grid_w = hit.grid_w_merged,
                                    .grid_h_merged = hit.grid_h_merged,
                                    .grid_w_merged = hit.grid_w_merged,
                                    .num_patches = 0,
                                    .num_tokens = hit.num_tokens,
                                    .patch_dim = 0,
                                };
                                const enc = qwen38.EncodedImageResult{
                                    .allocator = self.allocator,
                                    .embeddings = hit.embeddings,
                                    .grid_t = hit.grid_t,
                                    .grid_h_merged = hit.grid_h_merged,
                                    .grid_w_merged = hit.grid_w_merged,
                                    .num_tokens = hit.num_tokens,
                                    .out_hidden_size = hit.out_hidden_size,
                                };
                                q38p_imgs.append(self.allocator, sentinel) catch {
                                    self.allocator.free(hit.embeddings);
                                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                                };
                                q38p_preencoded.append(self.allocator, enc) catch {
                                    self.allocator.free(hit.embeddings);
                                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                                };
                                img_cache_keys.append(self.allocator, null) catch {
                                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                                };
                                total_vis_tokens += hit.num_tokens;
                                continue;
                            }
                        }
                        var pre: qwen38.PreprocessedImage = undefined;
                        if (trimmed.len >= 5 and std.ascii.startsWithIgnoreCase(trimmed, "data:")) {
                            const raw_img = template.decodeBase64DataUri(self.allocator, trimmed) catch {
                                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid or unsupported image_url (expected base64 data URI)");
                            };
                            defer self.allocator.free(raw_img);
                            pre = qwen38.preprocessImageBytesForQwen38(self.allocator, raw_img, vis_meta, resize_opts) catch {
                                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to decode base64 image via Apple ImageIO");
                            };
                        } else if (trimmed.len > 0 and trimmed[0] == '/') {
                            pre = qwen38.preprocessImageFileForQwen38(self.allocator, trimmed, vis_meta, resize_opts) catch {
                                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to decode local image path via Apple ImageIO");
                            };
                        } else {
                            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid or unsupported image_url (expected base64 data URI or local image path)");
                        }
                        total_vis_tokens += pre.num_tokens;
                        q38p_imgs.append(self.allocator, pre) catch {
                            pre.deinit();
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                        q38p_preencoded.append(self.allocator, .{
                            .allocator = self.allocator,
                            .embeddings = &.{},
                            .grid_t = 0,
                            .grid_h_merged = 0,
                            .grid_w_merged = 0,
                            .num_tokens = 0,
                            .out_hidden_size = 0,
                        }) catch {
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                        img_cache_keys.append(self.allocator, key_opt) catch {
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                    }

                    var placeholder_count: usize = 0;
                    for (prompt_ids) |tid| {
                        if (tid == cfg.image_token_id) placeholder_count += 1;
                    }
                    if (placeholder_count == 0) {
                        const use_vis_delims = cfg.vision_start_token_id < cfg.vocab_size and
                            cfg.vision_end_token_id < cfg.vocab_size and
                            (cfg.vision_start_token_id != 0 or cfg.vision_end_token_id != 0);
                        const per_img_markers: usize = if (use_vis_delims) 3 else 1;
                        const prefix_len = q38p_imgs.items.len * per_img_markers;
                        const new_prompt = self.allocator.alloc(u32, prefix_len + prompt_ids.len) catch {
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                        var pos: usize = 0;
                        for (0..q38p_imgs.items.len) |_| {
                            if (use_vis_delims) {
                                new_prompt[pos] = cfg.vision_start_token_id;
                                new_prompt[pos + 1] = cfg.image_token_id;
                                new_prompt[pos + 2] = cfg.vision_end_token_id;
                                pos += 3;
                            } else {
                                new_prompt[pos] = cfg.image_token_id;
                                pos += 1;
                            }
                        }
                        @memcpy(new_prompt[pos..], prompt_ids);
                        self.allocator.free(prompt_ids);
                        prompt_ids = new_prompt;
                    } else if (placeholder_count != q38p_imgs.items.len) {
                        return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Image count does not match <|image_pad|> placeholders in prompt");
                    }

                    extra_visual_ctx = total_vis_tokens -| q38p_imgs.items.len;
                },
                .muse => |eng| {
                    if (!eng.hasVision()) {
                        return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Model checkpoint does not include a vision encoder");
                    }
                    const cfg = eng.modelConfig();
                    for (formatted.image_data_uris) |uri| {
                        const trimmed = std.mem.trim(u8, uri, " \t\r\n");
                        const key_opt = vision_cache_mod.VisionCacheKey.fromUri(self.io, trimmed);
                        if (key_opt) |ck| {
                            if (self.vision_cache.lookup(self.io, self.allocator, ck) catch null) |hit| {
                                const sentinel = muse.MusePreprocessedImage{
                                    .allocator = self.allocator,
                                    .patches = &.{},
                                    .resized_height = 0,
                                    .resized_width = 0,
                                    .gh = hit.grid_h_merged,
                                    .gw = hit.grid_w_merged,
                                    .gh_merged = hit.grid_h_merged,
                                    .gw_merged = hit.grid_w_merged,
                                    .num_patches = 0,
                                    .num_tokens = hit.num_tokens,
                                    .patch_in = 0,
                                };
                                muse_imgs.append(self.allocator, sentinel) catch {
                                    self.allocator.free(hit.embeddings);
                                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                                };
                                muse_preencoded.append(self.allocator, hit.embeddings) catch {
                                    self.allocator.free(hit.embeddings);
                                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                                };
                                muse_preencoded_views.append(self.allocator, hit.embeddings) catch {
                                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                                };
                                img_cache_keys.append(self.allocator, null) catch {
                                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                                };
                                continue;
                            }
                        }
                        var pre: muse.MusePreprocessedImage = undefined;
                        if (trimmed.len >= 5 and std.ascii.startsWithIgnoreCase(trimmed, "data:")) {
                            const raw_img = template.decodeBase64DataUri(self.allocator, trimmed) catch {
                                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid or unsupported image_url (expected base64 data URI)");
                            };
                            defer self.allocator.free(raw_img);
                            pre = muse.vision.preprocessImageBytesForMuse(self.allocator, raw_img, &cfg.vision_config) catch {
                                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to decode base64 image via Apple ImageIO");
                            };
                        } else if (trimmed.len > 0 and trimmed[0] == '/') {
                            pre = muse.vision.preprocessImageFileForMuse(self.allocator, trimmed, &cfg.vision_config) catch {
                                return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to decode local image path via Apple ImageIO");
                            };
                        } else {
                            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid or unsupported image_url (expected base64 data URI or local image path)");
                        }
                        muse_imgs.append(self.allocator, pre) catch {
                            pre.deinit();
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                        muse_preencoded.append(self.allocator, null) catch {
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                        muse_preencoded_views.append(self.allocator, null) catch {
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                        img_cache_keys.append(self.allocator, key_opt) catch {
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                    }

                    // Expand each single `<|patch|>` (`image_token_id`) placeholder into
                    // `<|image_start|>` + `pre.num_tokens` * `<|patch|>` + `<|image_end|>`
                    var expanded: std.ArrayList(u32) = .empty;
                    errdefer expanded.deinit(self.allocator);
                    var img_idx: usize = 0;
                    for (prompt_ids) |tid| {
                        if (tid == cfg.image_token_id and img_idx < muse_imgs.items.len) {
                            expanded.append(self.allocator, cfg.image_start_token_id) catch return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                            for (0..muse_imgs.items[img_idx].num_tokens) |_| {
                                expanded.append(self.allocator, cfg.image_token_id) catch return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                            }
                            expanded.append(self.allocator, cfg.image_end_token_id) catch return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                            img_idx += 1;
                        } else {
                            expanded.append(self.allocator, tid) catch return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        }
                    }
                    // If prompt had no placeholders at all, prepend all images
                    if (img_idx == 0 and muse_imgs.items.len > 0) {
                        var pref: std.ArrayList(u32) = .empty;
                        errdefer pref.deinit(self.allocator);
                        for (muse_imgs.items) |*mi| {
                            pref.append(self.allocator, cfg.image_start_token_id) catch return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                            for (0..mi.num_tokens) |_| {
                                pref.append(self.allocator, cfg.image_token_id) catch return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                            }
                            pref.append(self.allocator, cfg.image_end_token_id) catch return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        }
                        pref.appendSlice(self.allocator, expanded.items) catch return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        expanded.deinit(self.allocator);
                        expanded = pref;
                    }
                    self.allocator.free(prompt_ids);
                    prompt_ids = expanded.toOwnedSlice(self.allocator) catch return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                },
                .inkling2 => {},
            }
        }

        const total_prompt_len = prompt_ids.len + extra_visual_ctx;
        if (total_prompt_len == 0) {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Prompt must contain at least one token");
        }
        if (total_prompt_len > self.config.max_context_tokens) {
            return self.sendContextLengthExceededError(request, total_prompt_len);
        }

        const owned_img_tensors = img_tensors.toOwnedSlice(self.allocator) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        var imgs_transferred = false;
        defer if (!imgs_transferred) {
            for (owned_img_tensors) |*it| it.deinit();
            if (owned_img_tensors.len > 0) self.allocator.free(owned_img_tensors);
        };

        if (owned_img_tensors.len > 0) {
            for (owned_img_tensors) |*t| {
                segments.append(self.allocator, .{ .image = .{ .tiles_nchw = t } }) catch {
                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                };
            }
            if (prompt_ids.len > 0) {
                segments.append(self.allocator, .{ .text = prompt_ids }) catch {
                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                };
            }
        }
        const owned_segments = segments.toOwnedSlice(self.allocator) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        var segs_transferred = false;
        defer if (!segs_transferred and owned_segments.len > 0) self.allocator.free(owned_segments);

        const owned_q38p_imgs = q38p_imgs.toOwnedSlice(self.allocator) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        var q38p_imgs_transferred = false;
        defer if (!q38p_imgs_transferred) {
            for (owned_q38p_imgs) |*qi| qi.deinit();
            if (owned_q38p_imgs.len > 0) self.allocator.free(owned_q38p_imgs);
        };

        const owned_q38p_preencoded = q38p_preencoded.toOwnedSlice(self.allocator) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        var q38p_preencoded_transferred = false;
        defer if (!q38p_preencoded_transferred) {
            for (owned_q38p_preencoded) |*qe| qe.deinit();
            if (owned_q38p_preencoded.len > 0) self.allocator.free(owned_q38p_preencoded);
        };

        const owned_muse_imgs = muse_imgs.toOwnedSlice(self.allocator) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        var muse_imgs_transferred = false;
        defer if (!muse_imgs_transferred) {
            for (owned_muse_imgs) |*mi| mi.deinit();
            if (owned_muse_imgs.len > 0) self.allocator.free(owned_muse_imgs);
        };

        const owned_muse_preencoded = muse_preencoded.toOwnedSlice(self.allocator) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        var muse_preencoded_transferred = false;
        defer if (!muse_preencoded_transferred) {
            for (owned_muse_preencoded) |me_opt| {
                if (me_opt) |me| self.allocator.free(me);
            }
            if (owned_muse_preencoded.len > 0) self.allocator.free(owned_muse_preencoded);
        };

        const owned_muse_preencoded_views = muse_preencoded_views.toOwnedSlice(self.allocator) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        var muse_preencoded_views_transferred = false;
        defer if (!muse_preencoded_views_transferred and owned_muse_preencoded_views.len > 0) self.allocator.free(owned_muse_preencoded_views);

        const owned_img_cache_keys = img_cache_keys.toOwnedSlice(self.allocator) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        var img_cache_keys_transferred = false;
        defer if (!img_cache_keys_transferred and owned_img_cache_keys.len > 0) self.allocator.free(owned_img_cache_keys);

        // Configure optional constrained JSON / JSON Schema / tool-call logit mask.
        const parse_tools_enabled = tools.len > 0 and tool_choice != .none;
        const allow_think_prefix = tmpl_opts.enable_thinking == true;

        var maybe_mask: ?json_mask.ConstrainedJsonMask = null;
        var mask_transferred = false;
        defer if (!mask_transferred) {
            if (maybe_mask) |*m| m.deinit();
        };

        var cached_tool_schemas: std.ArrayList(*json_mask.CachedCompiledSchema) = .empty;
        defer {
            for (cached_tool_schemas.items) |cs| cs.release();
            cached_tool_schemas.deinit(self.allocator);
        }

        const xml_tool_template = (self.backend == .inkling2) or (if (self.config.chat_template) |ct| ct.usesXmlToolCalls() else false);
        const need_tool_mask_schemas = (response_format == .text) and parse_tools_enabled and !xml_tool_template;

        const tool_specs = req_arena.alloc(json_mask.ToolConstraintSpec, tools.len) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        const declared_tool_names = req_arena.alloc([]const u8, tools.len) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        for (tools, 0..) |t, i| {
            var cached_arg: ?*json_mask.CachedCompiledSchema = null;
            if (need_tool_mask_schemas) {
                if (t.parameters_value) |pv| {
                    if (pv == .object and pv.object.count() > 0) {
                        var key_buf: std.ArrayList(u8) = .empty;
                        tool_parser.serializeJsonValue(&key_buf, req_arena, pv) catch {
                            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                        };
                        if (self.schema_cache.getOrCompileJsonValue(self.io, key_buf.items, pv.object, true)) |cs| {
                            cached_tool_schemas.append(self.allocator, cs) catch {
                                cs.release();
                                return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                            };
                            cached_arg = cs;
                        } else |err| switch (err) {
                            error.OutOfMemory => return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory"),
                            else => {},
                        }
                    }
                } else {
                    const trimmed = std.mem.trim(u8, t.parameters_json, " \t\r\n");
                    if (trimmed.len > 2 and !std.mem.eql(u8, trimmed, "{}")) {
                        if (self.schema_cache.getOrCompileJson(self.io, trimmed, true)) |cs| {
                            cached_tool_schemas.append(self.allocator, cs) catch {
                                cs.release();
                                return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                            };
                            cached_arg = cs;
                        } else |err| switch (err) {
                            error.OutOfMemory => return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory"),
                            else => {},
                        }
                    }
                }
            }
            tool_specs[i] = .{
                .name = t.name,
                .parameters_json = if (cached_arg != null) null else t.parameters_json,
                .cached_args_schema = cached_arg,
            };
            declared_tool_names[i] = t.name;
        }

        switch (response_format) {
            .json_object => {
                maybe_mask = json_mask.ConstrainedJsonMask.initWithOptions(
                    self.allocator,
                    &self.vocab_table,
                    .json_object,
                    .{
                        .prompt_opened_think = formatted.prompt_opened_think,
                        .allow_think_prefix = allow_think_prefix,
                    },
                    params.max_tokens,
                ) catch {
                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Failed to initialize JSON mask");
                };
            },
            .json_schema => |schema_info| {
                const cached_root = self.schema_cache.getOrCompileJsonValue(
                    self.io,
                    schema_info.raw_json,
                    schema_info.object,
                    false,
                ) catch |err| switch (err) {
                    error.InvalidSchemaJson => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid JSON Schema in response_format"),
                    else => return self.sendErrorJson(request, .internal_server_error, "server_error", "Failed to compile JSON Schema"),
                };
                defer cached_root.release();
                maybe_mask = json_mask.ConstrainedJsonMask.initWithOptions(
                    self.allocator,
                    &self.vocab_table,
                    .json_schema,
                    .{
                        .cached_root_schema = cached_root,
                        .prompt_opened_think = formatted.prompt_opened_think,
                        .allow_think_prefix = allow_think_prefix,
                    },
                    params.max_tokens,
                ) catch |err| switch (err) {
                    error.InvalidSchemaJson => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid JSON Schema in response_format"),
                    else => return self.sendErrorJson(request, .internal_server_error, "server_error", "Failed to compile JSON Schema"),
                };
            },
            .text => {
                if (parse_tools_enabled and !xml_tool_template) {
                    switch (tool_choice) {
                        .required => {
                            maybe_mask = json_mask.ConstrainedJsonMask.initWithOptions(
                                self.allocator,
                                &self.vocab_table,
                                .tool_call_required,
                                .{
                                    .tools = tool_specs,
                                    .prompt_opened_think = formatted.prompt_opened_think,
                                    .allow_think_prefix = allow_think_prefix,
                                },
                                params.max_tokens,
                            ) catch {
                                return self.sendErrorJson(request, .internal_server_error, "server_error", "Failed to initialize tool constraint mask");
                            };
                        },
                        .function => |fn_name| {
                            var single_spec = [1]json_mask.ToolConstraintSpec{.{ .name = fn_name, .parameters_json = null }};
                            for (tool_specs) |ts| {
                                if (std.mem.eql(u8, ts.name, fn_name)) {
                                    single_spec[0] = ts;
                                    break;
                                }
                            }
                            maybe_mask = json_mask.ConstrainedJsonMask.initWithOptions(
                                self.allocator,
                                &self.vocab_table,
                                .tool_call_required,
                                .{
                                    .tools = &single_spec,
                                    .prompt_opened_think = formatted.prompt_opened_think,
                                    .allow_think_prefix = allow_think_prefix,
                                },
                                params.max_tokens,
                            ) catch {
                                return self.sendErrorJson(request, .internal_server_error, "server_error", "Failed to initialize named tool constraint mask");
                            };
                        },
                        .auto => {
                            maybe_mask = json_mask.ConstrainedJsonMask.initWithOptions(
                                self.allocator,
                                &self.vocab_table,
                                .tool_call_auto,
                                .{
                                    .tools = tool_specs,
                                    .prompt_opened_think = formatted.prompt_opened_think,
                                    .allow_think_prefix = allow_think_prefix,
                                },
                                params.max_tokens,
                            ) catch {
                                return self.sendErrorJson(request, .internal_server_error, "server_error", "Failed to initialize auto tool constraint mask");
                            };
                        },
                        .none => {},
                    }
                }
            },
        }

        const req_ctx = @max(total_prompt_len + params.max_tokens + 16, self.config.max_context_tokens);
        const mode: generation.GenerationMode = switch (self.backend) {
            .rfrt => |r| if (r.weights.config.num_levels == 1 and r.weights.config.d_0_enc != r.weights.config.d0Dec())
                .hier_gen
            else
                .rec_gen,
            .q38p, .qwen4, .muse, .inkling2 => .rec_gen,
        };

        var think_close_tokens: []u32 = &.{};
        var think_close_transferred = false;
        defer if (!think_close_transferred and think_close_tokens.len > 0) self.allocator.free(think_close_tokens);
        var maybe_think_budget: ?q38p_backend.ThinkBudgetConfig = null;
        if (thinking_budget_opt) |budget| {
            if (self.tokenizer.encode(self.allocator, "</think>\n")) |ctoks| {
                if (ctoks.len > 0) {
                    think_close_tokens = ctoks;
                    maybe_think_budget = .{
                        .max_thinking_tokens = budget,
                        .prompt_opened_think = formatted.prompt_opened_think,
                        .think_open_token_id = self.think_open_token_id,
                        .think_close_token_id = self.think_close_token_id,
                        .close_tokens = ctoks,
                    };
                } else {
                    self.allocator.free(ctoks);
                }
            } else |_| {}
        }

        var shadow_prompt_tail: []u8 = &.{};
        var shadow_tail_transferred = false;
        defer if (!shadow_tail_transferred and shadow_prompt_tail.len > 0) self.allocator.free(shadow_prompt_tail);
        if (self.backend == .qwen4) {
            const q4_eng = self.backend.qwen4;
            if ((q4_eng.config.draft_mode == .suffix or q4_eng.config.draft_mode == .cascade) and formatted.text.len > 0) {
                const max_shadow_bytes: usize = 4096;
                var tail = formatted.text;
                if (tail.len > max_shadow_bytes) {
                    tail = tail[tail.len - max_shadow_bytes ..];
                    if (std.mem.indexOfScalar(u8, tail, '\n')) |nl| {
                        if (nl + 1 < tail.len) tail = tail[nl + 1 ..];
                    }
                }
                shadow_prompt_tail = self.allocator.dupe(u8, tail) catch &.{};
            }
        }

        const job = self.allocator.create(GenerationJob) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        job.* = .{
            .allocator = self.allocator,
            .io = self.io,
            .job_id = 0,
            .prompt = prompt_ids,
            .max_new_tokens = params.max_tokens,
            .prompt_tokens = total_prompt_len,
            .mask = maybe_mask,
            .think_budget = maybe_think_budget,
            .think_open_token_id = self.think_open_token_id,
            .think_close_tokens = think_close_tokens,
            .stop_token_ids = stop_token_ids,
            .image_tensors = owned_img_tensors,
            .multimodal_segments = owned_segments,
            .q38p_images = owned_q38p_imgs,
            .q38p_preencoded = owned_q38p_preencoded,
            .muse_images = owned_muse_imgs,
            .muse_preencoded = owned_muse_preencoded,
            .muse_preencoded_views = owned_muse_preencoded_views,
            .image_cache_keys = owned_img_cache_keys,
            .inkling2_image_embeds = inkling_image_embeds,
            .inkling2_image_hash = inkling_image_hash,
            .shadow_prompt_tail = shadow_prompt_tail,
            .session_config = .{
                .mode = mode,
                .max_context_tokens = req_ctx,
                .eos_token_id = if (self.backend == .inkling2) self.inkling_ctrl.primaryStopTokenId() else self.specials.primaryStopTokenId(),
                .ignore_eos = params.ignore_eos,
                .min_tokens = params.min_tokens,
                .stop_token_ids = stop_token_ids,
                .retain_encoder_for_multiturn = self.config.retain_encoder_for_multiturn,
                .sparse_recall_top_k_override = self.config.sparse_recall_top_k_override,
                .sampling = params.sampling,
                .return_logprobs = params.logprobs,
                .top_logprobs = params.top_logprobs,
            },
        };
        prompt_transferred = true;
        imgs_transferred = true;
        segs_transferred = true;
        q38p_imgs_transferred = true;
        q38p_preencoded_transferred = true;
        muse_imgs_transferred = true;
        muse_preencoded_transferred = true;
        muse_preencoded_views_transferred = true;
        img_cache_keys_transferred = true;
        inkling_embeds_transferred = true;
        mask_transferred = true;
        think_close_transferred = true;
        shadow_tail_transferred = true;
        stop_ids_transferred = true;

        var submitted = false;
        defer {
            if (submitted) {
                self.notifyCancel(job);
                job.waitUntilDone();
            }
            job.deinit();
            self.allocator.destroy(job);
        }

        self.submitJob(job) catch |err| switch (err) {
            error.QueueFull => {
                const hdrs = [_]http.Header{.{ .name = "retry-after", .value = "1" }};
                return self.sendErrorJsonWithCode(
                    request,
                    .service_unavailable,
                    "server_error",
                    "server_overloaded",
                    "Server request queue is saturated; please retry shortly",
                    &hdrs,
                );
            },
            else => return self.sendErrorJson(request, .service_unavailable, "server_error", "Server is shutting down"),
        };
        submitted = true;

        const resp_num = self.next_resp_id.fetchAdd(1, .acq_rel);
        var id_buf: [48]u8 = undefined;
        const resp_id = std.fmt.bufPrint(&id_buf, "chatcmpl-refract-{d}", .{resp_num}) catch "chatcmpl-refract";
        var call_prefix_buf: [32]u8 = undefined;
        const call_prefix = std.fmt.bufPrint(&call_prefix_buf, "call_{d}_", .{resp_num}) catch "call_";

        // Seed `in_think_block` strictly from `formatted.prompt_opened_think` (NEVER from request `enable_thinking`).
        var parser: UnifiedStreamParser = if (self.backend == .inkling2)
            .{ .inkling = inkling2_backend.InklingStreamParser.init(self.allocator, self.tokenizer, self.inkling_ctrl, .{
                .stop_sequences = user_stops,
                .prefill_mode = inkling_prefill_mode,
                .ignore_eos = params.ignore_eos,
                .min_tokens = params.min_tokens,
                .call_id_prefix = call_prefix,
            }) }
        else
            .{ .generic = tool_parser.StreamParser.initWithOptions(self.allocator, .{
                .user_stops = user_stops,
                .include_chat_stops = true,
                .parse_tool_calls = parse_tools_enabled,
                .declared_tools = if (parse_tools_enabled) declared_tool_names else &.{},
                .tool_schemas = if (parse_tools_enabled) tools else &.{},
                .prompt_opened_think = formatted.prompt_opened_think,
                .parse_reasoning = true,
                .enable_repetition_guard = true,
                .call_id_prefix = call_prefix,
            }) catch {
                return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
            } };
        defer parser.deinit();

        if (params.stream) {
            return self.streamChatSse(request, stream, job, &parser, resp_id, include_usage, params.logprobs, start_ns);
        }

        var full_content: std.ArrayList(u8) = .empty;
        defer full_content.deinit(self.allocator);
        var full_reasoning: std.ArrayList(u8) = .empty;
        defer full_reasoning.deinit(self.allocator);
        var all_calls: std.ArrayList(tool_parser.ParsedToolCall) = .empty;
        defer {
            for (all_calls.items) |*tc| tc.deinit(self.allocator);
            all_calls.deinit(self.allocator);
        }
        var content_logprobs: std.ArrayList(generation.TokenLogprob) = .empty;
        defer content_logprobs.deinit(self.allocator);
        var pending_lps: std.ArrayList(generation.TokenLogprob) = .empty;
        defer pending_lps.deinit(self.allocator);

        var hit_stop_token = false;
        var seen_tokens: usize = 0;
        var timed_out = false;
        var last_token_ns = self.monotonicNs();
        const stall_limit_ms = self.config.stall_timeout_ms;
        var ev_buf: [64]JobTokenEvent = undefined;

        while (true) {
            const now_ns = self.monotonicNs();
            const elapsed_since_tok = elapsedMsBetween(now_ns, last_token_ns);
            if (stall_limit_ms > 0 and elapsed_since_tok >= stall_limit_ms) {
                timed_out = true;
                self.metrics.recordTimedOut();
                self.notifyCancel(job);
                break;
            }
            const wait_ms: u64 = if (stall_limit_ms > 0) @min(stall_limit_ms - elapsed_since_tok, 1_000) else 1_000;
            switch (job.drainTokensTimeout(wait_ms, &ev_buf)) {
                .timeout => continue,
                .done => break,
                .tokens => |count| {
                    last_token_ns = self.monotonicNs();
                    var stop_loop = false;
                    for (ev_buf[0..count]) |ev| {
                        const tok = ev.token;
                        if (self.shouldStopOnToken(job, tok, seen_tokens, true)) {
                            hit_stop_token = true;
                            self.notifyCancel(job);
                            stop_loop = true;
                            break;
                        }
                        seen_tokens += 1;
                        const started_in_think = parser.isInThinkBlock();
                        const delta = parser.pushTokenBorrowed(self, tok) catch {
                            stop_loop = true;
                            break;
                        };
                        const raw_non_empty = tok < self.vocab_table.vocab_size and self.vocab_table.tokenBytes(tok).len > 0;
                        const tok_emits_content_lp = (self.backend != .inkling2) or
                            (!self.inkling_ctrl.isControl(tok) and !self.tokenizer.isSpecialId(tok) and parser.isInContentPhase());
                        if (delta.reasoning_content.len > 0) {
                            full_reasoning.appendSlice(self.allocator, delta.reasoning_content) catch {
                                stop_loop = true;
                                break;
                            };
                            pending_lps.clearRetainingCapacity();
                        }
                        if (delta.content.len > 0) {
                            full_content.appendSlice(self.allocator, delta.content) catch {
                                stop_loop = true;
                                break;
                            };
                            if (params.logprobs) {
                                if (pending_lps.items.len > 0) {
                                    content_logprobs.appendSlice(self.allocator, pending_lps.items) catch {
                                        stop_loop = true;
                                        break;
                                    };
                                    pending_lps.clearRetainingCapacity();
                                }
                                if (tok_emits_content_lp) {
                                    if (ev.logprob) |lp| {
                                        content_logprobs.append(self.allocator, lp) catch {
                                            stop_loop = true;
                                            break;
                                        };
                                    }
                                }
                            }
                        } else if (delta.reasoning_content.len > 0 or delta.tool_calls.len > 0 or parser.isInThinkBlock() or parser.isInToolCall() or started_in_think or !tok_emits_content_lp) {
                            pending_lps.clearRetainingCapacity();
                        } else if (params.logprobs and !delta.stopped and raw_non_empty) {
                            if (ev.logprob) |lp| {
                                pending_lps.append(self.allocator, lp) catch {
                                    stop_loop = true;
                                    break;
                                };
                            }
                        }
                        for (delta.tool_calls) |tc| {
                            const dup_tc = dupParsedToolCall(self.allocator, tc) catch {
                                stop_loop = true;
                                break;
                            };
                            all_calls.append(self.allocator, dup_tc) catch {
                                stop_loop = true;
                                break;
                            };
                        }
                        if (stop_loop) break;
                        if (delta.stopped) {
                            self.notifyCancel(job);
                            stop_loop = true;
                            break;
                        }
                    }
                    if (stop_loop) break;
                },
            }
        }
        job.waitUntilDone();

        if (timed_out) {
            return self.sendErrorJson(request, .gateway_timeout, "server_error", "Generation stalled past timeout");
        }
        if (job.failed) {
            const err_type: []const u8 = if (job.error_status == .bad_request) "invalid_request_error" else "server_error";
            return self.sendErrorJsonWithCode(request, job.error_status, err_type, job.error_code, job.error_message, &.{});
        }

        const final_delta = parser.finishBorrowed() catch return false;
        if (final_delta.reasoning_content.len > 0) {
            full_reasoning.appendSlice(self.allocator, final_delta.reasoning_content) catch return false;
        }
        if (final_delta.content.len > 0) {
            full_content.appendSlice(self.allocator, final_delta.content) catch return false;
            if (params.logprobs and pending_lps.items.len > 0) {
                content_logprobs.appendSlice(self.allocator, pending_lps.items) catch return false;
                pending_lps.clearRetainingCapacity();
            }
        }
        for (final_delta.tool_calls) |tc| {
            const dup_tc = dupParsedToolCall(self.allocator, tc) catch return false;
            all_calls.append(self.allocator, dup_tc) catch return false;
        }
        if (parser.wasRepetitionStopped()) self.metrics.recordRepetitionStopped();

        const finish_reason: []const u8 = if (parser.wasRepetitionStopped())
            "stop"
        else if (parser.hadTruncatedToolCall())
            "length"
        else if (all_calls.items.len > 0)
            "tool_calls"
        else if (hit_stop_token or parser.isStopped() or job.stop_reason == .eos)
            "stop"
        else
            "length";

        const reasoning_toks = parser.reasoningTokenCount();
        const resp_json = self.buildChatCompletionJson(
            resp_id,
            full_content.items,
            full_reasoning.items,
            all_calls.items,
            if (params.logprobs) content_logprobs.items else null,
            finish_reason,
            .{
                .prompt = job.prompt_tokens,
                .completion = job.completion_tokens,
                .cached = job.cached_prompt_tokens,
                .reasoning = reasoning_toks,
            },
        ) catch return false;
        defer self.allocator.free(resp_json);

        self.metrics.recordGenerationComplete(
            self.elapsedMsSince(start_ns),
            job.prompt_tokens,
            job.cached_prompt_tokens,
            job.completion_tokens,
            reasoning_toks,
            all_calls.items.len,
        );
        return self.sendJsonResponse(request, .ok, resp_json, true, &.{});
    }

    fn streamChatSse(
        self: *RefractServer,
        request: *http.Server.Request,
        stream: Io.net.Stream,
        job: *GenerationJob,
        parser: *UnifiedStreamParser,
        resp_id: []const u8,
        include_usage: bool,
        return_logprobs: bool,
        start_ns: i96,
    ) bool {
        const keep_alive = request.head.keep_alive;
        const headers = [_]http.Header{
            .{ .name = "content-type", .value = "text/event-stream; charset=utf-8" },
            .{ .name = "cache-control", .value = "no-cache" },
            .{ .name = "x-accel-buffering", .value = "no" },
            .{ .name = "access-control-allow-origin", .value = "*" },
        };
        var body_buf: [16384]u8 = undefined;
        var bw = request.respondStreaming(&body_buf, .{
            .respond_options = .{
                .status = .ok,
                .keep_alive = keep_alive,
                .extra_headers = &headers,
            },
        }) catch {
            self.notifyCancel(job);
            return false;
        };
        self.metrics.recordHttpStatus(200);
        bw.flush() catch {
            self.metrics.recordCancelled();
            self.notifyCancel(job);
            return false;
        };

        var chunk_buf: std.ArrayList(u8) = .empty;
        defer chunk_buf.deinit(self.allocator);
        chunk_buf.ensureTotalCapacity(self.allocator, 2048) catch {};
        var pending_lps: std.ArrayList(generation.TokenLogprob) = .empty;
        defer pending_lps.deinit(self.allocator);
        var chunk_lps: std.ArrayList(generation.TokenLogprob) = .empty;
        defer chunk_lps.deinit(self.allocator);

        var sse_prefix_buf: std.ArrayList(u8) = .empty;
        defer sse_prefix_buf.deinit(self.allocator);
        self.appendChatSsePrefix(&sse_prefix_buf, resp_id) catch return false;
        const sse_prefix = sse_prefix_buf.items;

        // Initial assistant role delta chunk.
        self.appendChatSseRoleChunkWithPrefix(&chunk_buf, sse_prefix) catch return false;
        writeAndFlushSse(&bw, chunk_buf.items) catch {
            self.metrics.recordCancelled();
            self.notifyCancel(job);
            return false;
        };

        var emitted_tool_idx: usize = 0;
        var hit_stop_token = false;
        var seen_tokens: usize = 0;
        var now_ns = self.monotonicNs();
        var last_write_ns = now_ns;
        var last_token_ns = now_ns;
        const keepalive_ms = self.config.keepalive_interval_ms;
        const stall_limit_ms = self.config.stall_timeout_ms;
        var ev_buf: [64]JobTokenEvent = undefined;

        while (true) {
            const since_tok = elapsedMsBetween(now_ns, last_token_ns);
            if (stall_limit_ms > 0 and since_tok >= stall_limit_ms) {
                self.metrics.recordTimedOut();
                self.notifyCancel(job);
                break;
            }
            var since_write = elapsedMsBetween(now_ns, last_write_ns);
            if (keepalive_ms > 0 and since_write >= keepalive_ms) {
                writeAndFlushSse(&bw, ": keepalive\n\n") catch {
                    self.metrics.recordCancelled();
                    self.notifyCancel(job);
                    return false;
                };
                self.metrics.recordSseKeepalive();
                now_ns = self.monotonicNs();
                last_write_ns = now_ns;
                since_write = 0;
            }

            var wait_ms: u64 = 1_000;
            if (keepalive_ms > 0) {
                const rem_ka = keepalive_ms -| since_write;
                wait_ms = @min(wait_ms, @max(@as(u64, 1), rem_ka));
            }
            if (stall_limit_ms > 0) {
                const rem_st = stall_limit_ms -| since_tok;
                wait_ms = @min(wait_ms, @max(@as(u64, 1), rem_st));
            }

            switch (job.drainTokensTimeout(wait_ms, &ev_buf)) {
                .timeout => {
                    now_ns = self.monotonicNs();
                    continue;
                },
                .done => break,
                .tokens => |count| {
                    now_ns = self.monotonicNs();
                    last_token_ns = now_ns;
                    chunk_buf.clearRetainingCapacity();
                    var stop_loop = false;
                    var cancel_on_stop = false;

                    for (ev_buf[0..count]) |ev| {
                        const tok = ev.token;
                        if (self.shouldStopOnToken(job, tok, seen_tokens, true)) {
                            hit_stop_token = true;
                            cancel_on_stop = true;
                            stop_loop = true;
                            break;
                        }
                        seen_tokens += 1;
                        const started_in_think = parser.isInThinkBlock();
                        const delta = parser.pushTokenBorrowed(self, tok) catch {
                            stop_loop = true;
                            break;
                        };
                        const raw_non_empty = tok < self.vocab_table.vocab_size and self.vocab_table.tokenBytes(tok).len > 0;
                        const tok_emits_content_lp = (self.backend != .inkling2) or
                            (!self.inkling_ctrl.isControl(tok) and !self.tokenizer.isSpecialId(tok) and parser.isInContentPhase());

                        if (delta.reasoning_content.len > 0) {
                            pending_lps.clearRetainingCapacity();
                            self.appendChatSseReasoningChunkWithPrefix(&chunk_buf, sse_prefix, delta.reasoning_content) catch {
                                stop_loop = true;
                                break;
                            };
                        }
                        if (delta.content.len > 0) {
                            chunk_lps.clearRetainingCapacity();
                            if (return_logprobs) {
                                if (pending_lps.items.len > 0) {
                                    chunk_lps.appendSlice(self.allocator, pending_lps.items) catch {
                                        stop_loop = true;
                                        break;
                                    };
                                    pending_lps.clearRetainingCapacity();
                                }
                                if (tok_emits_content_lp) {
                                    if (ev.logprob) |lp| {
                                        chunk_lps.append(self.allocator, lp) catch {
                                            stop_loop = true;
                                            break;
                                        };
                                    }
                                }
                            }
                            const lp_slice: ?[]const generation.TokenLogprob = if (return_logprobs and chunk_lps.items.len > 0) chunk_lps.items else null;
                            self.appendChatSseContentChunkWithPrefix(&chunk_buf, sse_prefix, delta.content, lp_slice) catch {
                                stop_loop = true;
                                break;
                            };
                        } else if (delta.reasoning_content.len > 0 or delta.tool_calls.len > 0 or parser.isInThinkBlock() or parser.isInToolCall() or started_in_think or !tok_emits_content_lp) {
                            pending_lps.clearRetainingCapacity();
                        } else if (return_logprobs and !delta.stopped and raw_non_empty) {
                            if (ev.logprob) |lp| {
                                pending_lps.append(self.allocator, lp) catch {
                                    stop_loop = true;
                                    break;
                                };
                            }
                        }
                        for (delta.tool_calls) |tc| {
                            self.appendChatSseToolCallChunkWithPrefix(&chunk_buf, sse_prefix, emitted_tool_idx, tc) catch {
                                stop_loop = true;
                                break;
                            };
                            emitted_tool_idx += 1;
                        }
                        if (stop_loop) break;
                        if (delta.stopped) {
                            cancel_on_stop = true;
                            stop_loop = true;
                            break;
                        }
                    }

                    if (chunk_buf.items.len > 0) {
                        writeAndFlushSse(&bw, chunk_buf.items) catch {
                            self.metrics.recordCancelled();
                            self.notifyCancel(job);
                            return false;
                        };
                        last_write_ns = now_ns;
                    }
                    if (cancel_on_stop) self.notifyCancel(job);
                    if (stop_loop) break;
                },
            }
        }
        job.waitUntilDone();

        const final_delta = parser.finishBorrowed() catch return false;
        chunk_buf.clearRetainingCapacity();
        if (final_delta.reasoning_content.len > 0) {
            self.appendChatSseReasoningChunkWithPrefix(&chunk_buf, sse_prefix, final_delta.reasoning_content) catch return false;
        }
        if (final_delta.content.len > 0) {
            const lp_slice: ?[]const generation.TokenLogprob = if (return_logprobs and pending_lps.items.len > 0) pending_lps.items else null;
            self.appendChatSseContentChunkWithPrefix(&chunk_buf, sse_prefix, final_delta.content, lp_slice) catch return false;
        }
        for (final_delta.tool_calls) |tc| {
            self.appendChatSseToolCallChunkWithPrefix(&chunk_buf, sse_prefix, emitted_tool_idx, tc) catch return false;
            emitted_tool_idx += 1;
        }
        if (chunk_buf.items.len > 0) {
            writeAndFlushSse(&bw, chunk_buf.items) catch return false;
        }
        if (parser.wasRepetitionStopped()) self.metrics.recordRepetitionStopped();

        const finish_reason: []const u8 = if (parser.wasRepetitionStopped())
            "stop"
        else if (parser.hadTruncatedToolCall())
            "length"
        else if (emitted_tool_idx > 0 or parser.hasEmittedToolCalls())
            "tool_calls"
        else if (hit_stop_token or parser.isStopped() or job.stop_reason == .eos)
            "stop"
        else
            "length";

        chunk_buf.clearRetainingCapacity();
        self.appendChatSseFinishChunkWithPrefix(&chunk_buf, sse_prefix, finish_reason) catch return false;
        bw.writer.writeAll(chunk_buf.items) catch return false;

        const reasoning_toks = parser.reasoningTokenCount();
        if (include_usage) {
            chunk_buf.clearRetainingCapacity();
            self.appendSseUsageChunk(&chunk_buf, "chat.completion.chunk", resp_id, .{
                .prompt = job.prompt_tokens,
                .completion = job.completion_tokens,
                .cached = job.cached_prompt_tokens,
                .reasoning = reasoning_toks,
            }) catch return false;
            bw.writer.writeAll(chunk_buf.items) catch return false;
        }

        bw.writer.writeAll("data: [DONE]\n\n") catch return false;
        bw.end() catch return false;
        if (!keep_alive) self.gracefulSseEofDrain(stream);

        self.metrics.recordGenerationComplete(
            self.elapsedMsSince(start_ns),
            job.prompt_tokens,
            job.cached_prompt_tokens,
            job.completion_tokens,
            reasoning_toks,
            emitted_tool_idx,
        );
        return keep_alive;
    }

    fn buildChatCompletionJson(
        self: *RefractServer,
        resp_id: []const u8,
        content: []const u8,
        reasoning_content: []const u8,
        tool_calls: []const tool_parser.ParsedToolCall,
        logprobs_content: ?[]const generation.TokenLogprob,
        finish_reason: []const u8,
        usage: UsageInfo,
    ) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.allocator);

        try out.appendSlice(self.allocator, "{\"id\":");
        try template.appendJsonQuotedString(&out, self.allocator, resp_id);
        var hdr: [96]u8 = undefined;
        const h = std.fmt.bufPrint(&hdr, ",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{self.created_ts}) catch unreachable;
        try out.appendSlice(self.allocator, h);
        try template.appendJsonQuotedString(&out, self.allocator, self.config.model_id);
        try out.appendSlice(self.allocator, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if (content.len == 0 and tool_calls.len > 0) {
            try out.appendSlice(self.allocator, "null");
        } else {
            try template.appendJsonQuotedString(&out, self.allocator, content);
        }
        if (reasoning_content.len > 0) {
            try out.appendSlice(self.allocator, ",\"reasoning_content\":");
            try template.appendJsonQuotedString(&out, self.allocator, reasoning_content);
        }
        if (tool_calls.len > 0) {
            try out.appendSlice(self.allocator, ",\"tool_calls\":[");
            for (tool_calls, 0..) |tc, idx| {
                if (idx > 0) try out.append(self.allocator, ',');
                try out.appendSlice(self.allocator, "{\"id\":");
                try template.appendJsonQuotedString(&out, self.allocator, tc.id);
                try out.appendSlice(self.allocator, ",\"type\":\"function\",\"function\":{\"name\":");
                try template.appendJsonQuotedString(&out, self.allocator, tc.name);
                try out.appendSlice(self.allocator, ",\"arguments\":");
                try template.appendJsonQuotedString(&out, self.allocator, tc.arguments);
                try out.appendSlice(self.allocator, "}}");
            }
            try out.append(self.allocator, ']');
        }
        try out.appendSlice(self.allocator, "},\"logprobs\":");
        if (logprobs_content) |lps| {
            try self.appendLogprobsContentObjectJson(&out, lps);
        } else {
            try out.appendSlice(self.allocator, "null");
        }
        try out.appendSlice(self.allocator, ",\"finish_reason\":");
        try template.appendJsonQuotedString(&out, self.allocator, finish_reason);
        try out.appendSlice(self.allocator, "}],\"usage\":");
        try appendUsageJson(&out, self.allocator, usage);
        try out.append(self.allocator, '}');
        return out.toOwnedSlice(self.allocator);
    }

    fn appendChatSsePrefix(self: *RefractServer, out: *std.ArrayList(u8), resp_id: []const u8) !void {
        try out.appendSlice(self.allocator, "data: {\"id\":");
        try template.appendJsonQuotedString(out, self.allocator, resp_id);
        var hdr: [128]u8 = undefined;
        const h = std.fmt.bufPrint(&hdr, ",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{self.created_ts}) catch unreachable;
        try out.appendSlice(self.allocator, h);
        try template.appendJsonQuotedString(out, self.allocator, self.config.model_id);
        try out.appendSlice(self.allocator, ",\"choices\":[{\"index\":0,\"delta\":");
    }

    fn appendChatSseRoleChunkWithPrefix(self: *RefractServer, out: *std.ArrayList(u8), prefix: []const u8) !void {
        try out.appendSlice(self.allocator, prefix);
        try out.appendSlice(self.allocator, "{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
    }

    fn appendChatSseContentChunkWithPrefix(
        self: *RefractServer,
        out: *std.ArrayList(u8),
        prefix: []const u8,
        delta: []const u8,
        logprobs_content: ?[]const generation.TokenLogprob,
    ) !void {
        try out.appendSlice(self.allocator, prefix);
        try out.appendSlice(self.allocator, "{\"content\":");
        try template.appendJsonQuotedString(out, self.allocator, delta);
        if (logprobs_content) |lps| {
            try out.appendSlice(self.allocator, "},\"logprobs\":");
            try self.appendLogprobsContentObjectJson(out, lps);
            try out.appendSlice(self.allocator, ",\"finish_reason\":null}]}\n\n");
        } else {
            try out.appendSlice(self.allocator, "},\"finish_reason\":null}]}\n\n");
        }
    }

    fn appendChatSseReasoningChunkWithPrefix(self: *RefractServer, out: *std.ArrayList(u8), prefix: []const u8, delta: []const u8) !void {
        try out.appendSlice(self.allocator, prefix);
        try out.appendSlice(self.allocator, "{\"reasoning_content\":");
        try template.appendJsonQuotedString(out, self.allocator, delta);
        try out.appendSlice(self.allocator, "},\"finish_reason\":null}]}\n\n");
    }

    fn appendChatSseToolCallChunkWithPrefix(
        self: *RefractServer,
        out: *std.ArrayList(u8),
        prefix: []const u8,
        idx: usize,
        tc: tool_parser.ParsedToolCall,
    ) !void {
        try out.appendSlice(self.allocator, prefix);
        var idx_buf: [48]u8 = undefined;
        const idx_s = std.fmt.bufPrint(&idx_buf, "{{\"tool_calls\":[{{\"index\":{d},\"id\":", .{idx}) catch unreachable;
        try out.appendSlice(self.allocator, idx_s);
        try template.appendJsonQuotedString(out, self.allocator, tc.id);
        try out.appendSlice(self.allocator, ",\"type\":\"function\",\"function\":{\"name\":");
        try template.appendJsonQuotedString(out, self.allocator, tc.name);
        try out.appendSlice(self.allocator, ",\"arguments\":");
        try template.appendJsonQuotedString(out, self.allocator, tc.arguments);
        try out.appendSlice(self.allocator, "}}]},\"finish_reason\":null}]}\n\n");
    }

    fn appendChatSseFinishChunkWithPrefix(
        self: *RefractServer,
        out: *std.ArrayList(u8),
        prefix: []const u8,
        finish_reason: []const u8,
    ) !void {
        try out.appendSlice(self.allocator, prefix);
        try out.appendSlice(self.allocator, "{},\"finish_reason\":");
        try template.appendJsonQuotedString(out, self.allocator, finish_reason);
        try out.appendSlice(self.allocator, "}]}\n\n");
    }

    const PreparedStructuredPrompt = struct {
        prompt_ids: []u32 = &.{},
        prompt_opened_think: bool = false,
        inkling_prefill_mode: inkling2_backend.AssistantPrefillMode = .none,
        inkling_image_embeds: ?[]f32 = null,
        inkling_image_hash: u64 = 0,
        image_tensors: []core.HostTensor = &.{},
        multimodal_segments: []vision.PromptSegment = &.{},
        q38p_images: []qwen38.PreprocessedImage = &.{},
        q38p_preencoded: []qwen38.EncodedImageResult = &.{},
        muse_images: []muse.MusePreprocessedImage = &.{},
        muse_preencoded: []?[]f32 = &.{},
        muse_preencoded_views: []?[]const f32 = &.{},
        image_cache_keys: []?vision_cache_mod.VisionCacheKey = &.{},
        shadow_prompt_tail: []u8 = &.{},
        total_prompt_len: usize = 0,

        fn deinit(self: *PreparedStructuredPrompt, allocator: std.mem.Allocator) void {
            if (self.prompt_ids.len > 0) allocator.free(self.prompt_ids);
            if (self.inkling_image_embeds) |e| if (e.len > 0) allocator.free(e);
            if (self.multimodal_segments.len > 0) allocator.free(self.multimodal_segments);
            for (self.image_tensors) |*t| t.deinit();
            if (self.image_tensors.len > 0) allocator.free(self.image_tensors);
            for (self.q38p_images) |*qi| qi.deinit();
            if (self.q38p_images.len > 0) allocator.free(self.q38p_images);
            for (self.q38p_preencoded) |*qe| qe.deinit();
            if (self.q38p_preencoded.len > 0) allocator.free(self.q38p_preencoded);
            for (self.muse_images) |*mi| mi.deinit();
            if (self.muse_images.len > 0) allocator.free(self.muse_images);
            for (self.muse_preencoded) |me_opt| {
                if (me_opt) |me| allocator.free(me);
            }
            if (self.muse_preencoded.len > 0) allocator.free(self.muse_preencoded);
            if (self.muse_preencoded_views.len > 0) allocator.free(self.muse_preencoded_views);
            if (self.image_cache_keys.len > 0) allocator.free(self.image_cache_keys);
            if (self.shadow_prompt_tail.len > 0) allocator.free(self.shadow_prompt_tail);
            self.* = .{};
        }
    };

    const PreparePromptError = error{
        FormatFailed,
        TokenizeFailed,
        VisionNotSupported,
        InvalidImage,
        EmptyPrompt,
        OutOfMemory,
    };

    fn defaultReasoningEffort(self: *const RefractServer) ?[]const u8 {
        return switch (self.backend) {
            .inkling2 => |eng| eng.config.default_reasoning_effort,
            else => null,
        };
    }

    fn prepareStructuredPrompt(
        self: *RefractServer,
        messages: []const template.ChatMessage,
        image_uris: []const []const u8,
        tools: []const template.ToolDefinition,
        tool_choice: template.ToolChoice,
        enable_thinking: ?bool,
        reasoning_effort: ?[]const u8,
        assistant_prefill: ?[]const u8,
        force_text_prefill: bool,
    ) PreparePromptError!PreparedStructuredPrompt {
        var prep = PreparedStructuredPrompt{};
        errdefer prep.deinit(self.allocator);

        if (self.backend == .inkling2) {
            const eng = self.backend.inkling2;
            const eff_effort = normalizeInklingEffort(enable_thinking, reasoning_effort, eng.config.default_reasoning_effort);
            const eff_tools: []const template.ToolDefinition = if (tool_choice == .none) &.{} else tools;
            const prompt_text = inkling2_backend.formatMessagesWithPrefill(self.allocator, messages, .{
                .tools = eff_tools,
                .reasoning_effort = eff_effort,
            }, assistant_prefill) catch return error.OutOfMemory;
            defer self.allocator.free(prompt_text);

            var enc_imgs = if (image_uris.len > 0)
                eng.encodeRequestImages(self.io, self.allocator, &self.vision_cache, image_uris) catch |err| return switch (err) {
                    error.OutOfMemory => error.OutOfMemory,
                    error.VisionNotLoaded => error.VisionNotSupported,
                    else => error.InvalidImage,
                }
            else
                inkling2_backend.EncodedInklingImages{};
            defer enc_imgs.deinit(self.allocator);

            const base_ids = inkling2.chat_format.encodeWithImageExpansion(
                self.allocator,
                self.tokenizer,
                prompt_text,
                eng.modelConfig().image_token_id,
                enc_imgs.counts,
            ) catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.TokenizeFailed,
            };
            if (assistant_prefill != null) {
                prep.inkling_prefill_mode = .text;
                prep.prompt_ids = base_ids;
            } else {
                prep.inkling_prefill_mode = if (force_text_prefill)
                    .text
                else
                    inkling2_backend.resolveAssistantPrefillMode(self.inkling_ctrl, eff_tools.len, eff_effort, false);
                prep.prompt_ids = inkling2_backend.appendAssistantPrefillTokens(
                    self.allocator,
                    base_ids,
                    self.inkling_ctrl,
                    prep.inkling_prefill_mode,
                ) catch {
                    self.allocator.free(base_ids);
                    return error.OutOfMemory;
                };
            }
            prep.inkling_image_embeds = enc_imgs.embeds;
            enc_imgs.embeds = null;
            prep.inkling_image_hash = enc_imgs.image_hash;
            prep.total_prompt_len = prep.prompt_ids.len;
            if (prep.total_prompt_len == 0) return error.EmptyPrompt;
            return prep;
        }

        // Non-Inkling Refract backends (.rfrt, .q38p, .qwen4, .muse)
        var diag: jinja.Diagnostic = .{};
        defer diag.deinit(self.allocator);
        var formatted = template.renderChatPrompt(self.allocator, messages, tools, tool_choice, .{
            .chat_template = self.config.chat_template,
            .enable_thinking = enable_thinking,
            .reasoning_effort = reasoning_effort,
            .add_generation_prompt = true,
            .diagnostic = &diag,
        }) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.FormatFailed,
        };
        defer formatted.deinit(self.allocator);
        prep.prompt_opened_think = formatted.prompt_opened_think;

        var base_ids = self.tokenizer.encodeWithSpans(self.allocator, formatted.text, formatted.spans, .{}) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.TokenizeFailed,
        };
        if (assistant_prefill) |pf| {
            if (pf.len > 0) {
                const pf_ids = self.tokenizer.encode(self.allocator, pf) catch |err| {
                    self.allocator.free(base_ids);
                    return switch (err) {
                        error.OutOfMemory => error.OutOfMemory,
                        else => error.TokenizeFailed,
                    };
                };
                defer self.allocator.free(pf_ids);
                const merged = self.allocator.alloc(u32, base_ids.len + pf_ids.len) catch {
                    self.allocator.free(base_ids);
                    return error.OutOfMemory;
                };
                @memcpy(merged[0..base_ids.len], base_ids);
                @memcpy(merged[base_ids.len..], pf_ids);
                self.allocator.free(base_ids);
                base_ids = merged;
            }
        }
        prep.prompt_ids = base_ids;

        const all_uris: []const []const u8 = if (formatted.image_data_uris.len > 0)
            formatted.image_data_uris
        else
            image_uris;

        var extra_visual_ctx: usize = 0;
        if (all_uris.len > 0) {
            switch (self.backend) {
                .rfrt => |rfrt| {
                    const vw = if (rfrt.weights.vision_tower_group) |*vg| vg else return error.VisionNotSupported;
                    const vh = &vw.config;
                    const vtok_per_img: usize = @intCast(vh.numVisualTokens() catch return error.InvalidImage);
                    const inj_lvl: usize = @intCast(vh.injection_level.resolve(@intCast(rfrt.weights.config.num_levels)) catch return error.InvalidImage);
                    var inj_stride: usize = 1;
                    for (0..inj_lvl) |lvl| inj_stride *= rfrt.weights.config.chunk_sizes[lvl];

                    var img_tensors: std.ArrayList(core.HostTensor) = .empty;
                    errdefer {
                        for (img_tensors.items) |*t| t.deinit();
                        img_tensors.deinit(self.allocator);
                    }
                    for (all_uris) |uri| {
                        const raw_img = template.decodeBase64DataUri(self.allocator, uri) catch return error.InvalidImage;
                        defer self.allocator.free(raw_img);
                        var rgba = vision.decodeMemory(raw_img, vision.image_io.DEFAULT_MAX_DIM) catch return error.InvalidImage;
                        defer rgba.deinit();
                        var resized = vision.resizeRgba8Bilinear(self.allocator, rgba.view(), vh.image_size, vh.image_size) catch return error.InvalidImage;
                        defer resized.deinit();
                        var norm = vision.normalizeToPlanarChw(self.allocator, resized.view(), vh.image_mean, vh.image_std) catch return error.InvalidImage;
                        img_tensors.append(self.allocator, norm) catch {
                            norm.deinit();
                            return error.OutOfMemory;
                        };
                    }
                    prep.image_tensors = try img_tensors.toOwnedSlice(self.allocator);
                    var segs: std.ArrayList(vision.PromptSegment) = .empty;
                    errdefer segs.deinit(self.allocator);
                    for (prep.image_tensors) |*t| try segs.append(self.allocator, .{ .image = .{ .tiles_nchw = t } });
                    if (prep.prompt_ids.len > 0) try segs.append(self.allocator, .{ .text = prep.prompt_ids });
                    prep.multimodal_segments = try segs.toOwnedSlice(self.allocator);
                    extra_visual_ctx = all_uris.len * vtok_per_img * inj_stride;
                },
                .q38p, .qwen4 => {
                    const has_vis = switch (self.backend) {
                        .q38p => |eng| eng.hasVision(),
                        .qwen4 => |eng| eng.hasVision(),
                        else => unreachable,
                    };
                    if (!has_vis) return error.VisionNotSupported;
                    const vis_meta = switch (self.backend) {
                        .q38p => |eng| eng.visionConfig().?,
                        .qwen4 => |eng| eng.visionConfig().?,
                        else => unreachable,
                    };
                    const resize_opts = switch (self.backend) {
                        .q38p => |eng| eng.smartResizeOptions(),
                        .qwen4 => |eng| eng.smartResizeOptions(),
                        else => unreachable,
                    };
                    const img_tok_id: u32 = switch (self.backend) {
                        .q38p => |eng| eng.modelConfig().image_token_id,
                        .qwen4 => |eng| eng.modelConfig().image_token_id,
                        else => unreachable,
                    };
                    const vis_start_id: u32 = switch (self.backend) {
                        .q38p => |eng| eng.modelConfig().vision_start_token_id,
                        .qwen4 => |eng| eng.modelConfig().vision_start_token_id,
                        else => unreachable,
                    };
                    const vis_end_id: u32 = switch (self.backend) {
                        .q38p => |eng| eng.modelConfig().vision_end_token_id,
                        .qwen4 => |eng| eng.modelConfig().vision_end_token_id,
                        else => unreachable,
                    };
                    const vocab_sz: usize = switch (self.backend) {
                        .q38p => |eng| eng.modelConfig().vocab_size,
                        .qwen4 => |eng| eng.modelConfig().vocab_size,
                        else => unreachable,
                    };

                    var q_imgs: std.ArrayList(qwen38.PreprocessedImage) = .empty;
                    errdefer {
                        for (q_imgs.items) |*qi| qi.deinit();
                        q_imgs.deinit(self.allocator);
                    }
                    var q_pre: std.ArrayList(qwen38.EncodedImageResult) = .empty;
                    errdefer {
                        for (q_pre.items) |*qe| qe.deinit();
                        q_pre.deinit(self.allocator);
                    }
                    var keys: std.ArrayList(?vision_cache_mod.VisionCacheKey) = .empty;
                    errdefer keys.deinit(self.allocator);

                    var total_vis_tokens: usize = 0;
                    for (all_uris) |uri| {
                        const trimmed = std.mem.trim(u8, uri, " \t\r\n");
                        const key_opt = vision_cache_mod.VisionCacheKey.fromUri(self.io, trimmed);
                        var pre: qwen38.PreprocessedImage = undefined;
                        if (trimmed.len >= 5 and std.ascii.startsWithIgnoreCase(trimmed, "data:")) {
                            const raw_img = template.decodeBase64DataUri(self.allocator, trimmed) catch return error.InvalidImage;
                            defer self.allocator.free(raw_img);
                            pre = qwen38.preprocessImageBytesForQwen38(self.allocator, raw_img, vis_meta, resize_opts) catch return error.InvalidImage;
                        } else if (trimmed.len > 0 and trimmed[0] == '/') {
                            pre = qwen38.preprocessImageFileForQwen38(self.allocator, trimmed, vis_meta, resize_opts) catch return error.InvalidImage;
                        } else {
                            return error.InvalidImage;
                        }
                        total_vis_tokens += pre.num_tokens;
                        q_imgs.append(self.allocator, pre) catch {
                            pre.deinit();
                            return error.OutOfMemory;
                        };
                        try q_pre.append(self.allocator, .{
                            .allocator = self.allocator,
                            .embeddings = &.{},
                            .grid_t = 0,
                            .grid_h_merged = 0,
                            .grid_w_merged = 0,
                            .num_tokens = 0,
                            .out_hidden_size = 0,
                        });
                        try keys.append(self.allocator, key_opt);
                    }

                    var placeholder_count: usize = 0;
                    for (prep.prompt_ids) |tid| if (tid == img_tok_id) {
                        placeholder_count += 1;
                    };
                    if (placeholder_count == 0) {
                        const use_vis_delims = vis_start_id < vocab_sz and vis_end_id < vocab_sz and (vis_start_id != 0 or vis_end_id != 0);
                        const per_img: usize = if (use_vis_delims) 3 else 1;
                        const new_prompt = try self.allocator.alloc(u32, q_imgs.items.len * per_img + prep.prompt_ids.len);
                        var pos: usize = 0;
                        for (0..q_imgs.items.len) |_| {
                            if (use_vis_delims) {
                                new_prompt[pos] = vis_start_id;
                                new_prompt[pos + 1] = img_tok_id;
                                new_prompt[pos + 2] = vis_end_id;
                                pos += 3;
                            } else {
                                new_prompt[pos] = img_tok_id;
                                pos += 1;
                            }
                        }
                        @memcpy(new_prompt[pos..], prep.prompt_ids);
                        self.allocator.free(prep.prompt_ids);
                        prep.prompt_ids = new_prompt;
                    }
                    prep.q38p_images = try q_imgs.toOwnedSlice(self.allocator);
                    prep.q38p_preencoded = try q_pre.toOwnedSlice(self.allocator);
                    prep.image_cache_keys = try keys.toOwnedSlice(self.allocator);
                    extra_visual_ctx = total_vis_tokens -| prep.q38p_images.len;
                },
                .muse => |eng| {
                    if (!eng.hasVision()) return error.VisionNotSupported;
                    const cfg = eng.modelConfig();
                    var m_imgs: std.ArrayList(muse.MusePreprocessedImage) = .empty;
                    errdefer {
                        for (m_imgs.items) |*mi| mi.deinit();
                        m_imgs.deinit(self.allocator);
                    }
                    var m_pre: std.ArrayList(?[]f32) = .empty;
                    errdefer m_pre.deinit(self.allocator);
                    var m_views: std.ArrayList(?[]const f32) = .empty;
                    errdefer m_views.deinit(self.allocator);
                    var keys: std.ArrayList(?vision_cache_mod.VisionCacheKey) = .empty;
                    errdefer keys.deinit(self.allocator);

                    for (all_uris) |uri| {
                        const trimmed = std.mem.trim(u8, uri, " \t\r\n");
                        const key_opt = vision_cache_mod.VisionCacheKey.fromUri(self.io, trimmed);
                        var pre: muse.MusePreprocessedImage = undefined;
                        if (trimmed.len >= 5 and std.ascii.startsWithIgnoreCase(trimmed, "data:")) {
                            const raw_img = template.decodeBase64DataUri(self.allocator, trimmed) catch return error.InvalidImage;
                            defer self.allocator.free(raw_img);
                            pre = muse.vision.preprocessImageBytesForMuse(self.allocator, raw_img, &cfg.vision_config) catch return error.InvalidImage;
                        } else if (trimmed.len > 0 and trimmed[0] == '/') {
                            pre = muse.vision.preprocessImageFileForMuse(self.allocator, trimmed, &cfg.vision_config) catch return error.InvalidImage;
                        } else {
                            return error.InvalidImage;
                        }
                        m_imgs.append(self.allocator, pre) catch {
                            pre.deinit();
                            return error.OutOfMemory;
                        };
                        try m_pre.append(self.allocator, null);
                        try m_views.append(self.allocator, null);
                        try keys.append(self.allocator, key_opt);
                    }
                    var expanded: std.ArrayList(u32) = .empty;
                    errdefer expanded.deinit(self.allocator);
                    var img_idx: usize = 0;
                    for (prep.prompt_ids) |tid| {
                        if (tid == cfg.image_token_id and img_idx < m_imgs.items.len) {
                            try expanded.append(self.allocator, cfg.image_start_token_id);
                            for (0..m_imgs.items[img_idx].num_tokens) |_| try expanded.append(self.allocator, cfg.image_token_id);
                            try expanded.append(self.allocator, cfg.image_end_token_id);
                            img_idx += 1;
                        } else {
                            try expanded.append(self.allocator, tid);
                        }
                    }
                    if (img_idx == 0 and m_imgs.items.len > 0) {
                        var pref: std.ArrayList(u32) = .empty;
                        errdefer pref.deinit(self.allocator);
                        for (m_imgs.items) |*mi| {
                            try pref.append(self.allocator, cfg.image_start_token_id);
                            for (0..mi.num_tokens) |_| try pref.append(self.allocator, cfg.image_token_id);
                            try pref.append(self.allocator, cfg.image_end_token_id);
                        }
                        try pref.appendSlice(self.allocator, expanded.items);
                        expanded.deinit(self.allocator);
                        expanded = pref;
                    }
                    self.allocator.free(prep.prompt_ids);
                    prep.prompt_ids = try expanded.toOwnedSlice(self.allocator);
                    prep.muse_images = try m_imgs.toOwnedSlice(self.allocator);
                    prep.muse_preencoded = try m_pre.toOwnedSlice(self.allocator);
                    prep.muse_preencoded_views = try m_views.toOwnedSlice(self.allocator);
                    prep.image_cache_keys = try keys.toOwnedSlice(self.allocator);
                },
                .inkling2 => unreachable,
            }
        }

        if (self.backend == .qwen4 and formatted.text.len > 0) {
            const q4_eng = self.backend.qwen4;
            if (q4_eng.config.draft_mode == .suffix or q4_eng.config.draft_mode == .cascade) {
                var tail = formatted.text;
                if (tail.len > 4096) {
                    tail = tail[tail.len - 4096 ..];
                    if (std.mem.indexOfScalar(u8, tail, '\n')) |nl| {
                        if (nl + 1 < tail.len) tail = tail[nl + 1 ..];
                    }
                }
                prep.shadow_prompt_tail = self.allocator.dupe(u8, tail) catch &.{};
            }
        }

        prep.total_prompt_len = prep.prompt_ids.len + extra_visual_ctx;
        if (prep.total_prompt_len == 0) return error.EmptyPrompt;
        return prep;
    }

    fn currentEpochSeconds(self: *const RefractServer) i64 {
        const now_ts = Io.Timestamp.now(self.io, .real);
        return @intCast(@divFloor(now_ts.nanoseconds, std.time.ns_per_s));
    }

    fn handleResponses(self: *RefractServer, request: *http.Server.Request, stream: Io.net.Stream) bool {
        const start_ns = self.monotonicNs();
        const body = self.readRequestBodyBounded(request) catch |err| switch (err) {
            error.PayloadTooLarge => return self.sendErrorJson(request, .payload_too_large, "invalid_request_error", "Request body exceeds maximum size limit"),
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to read request body"),
        };
        defer self.allocator.free(body);

        if (!validateJsonDepth(body, MAX_JSON_BODY_DEPTH)) {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "JSON nesting depth exceeds maximum allowed limit");
        }

        var parsed_json = std.json.parseFromSlice(std.json.Value, self.allocator, body, .{}) catch {
            return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid JSON request body");
        };
        defer parsed_json.deinit();

        const obj = switch (parsed_json.value) {
            .object => |o| o,
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Request body must be a JSON object"),
        };

        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const req_arena = arena_state.allocator();

        var prior_history: ?[]template.ChatMessage = null;
        if (obj.get("previous_response_id")) |pv| {
            if (pv == .string and pv.string.len > 0) {
                prior_history = self.response_store.lookup(self.io, req_arena, pv.string) catch {
                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
                };
                if (prior_history == null) {
                    return self.sendErrorJson(request, .not_found, "invalid_request_error", "previous_response_id not found");
                }
            }
        }

        const parsed_req = responses_mod.parseResponsesRequest(
            req_arena,
            obj,
            self.defaultReasoningEffort(),
            prior_history,
        ) catch |err| switch (err) {
            error.BackgroundUnsupported => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Background responses are not supported"),
            error.OutOfMemory => return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory"),
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid /v1/responses request payload"),
        };

        const tmpl_tc = parsed_req.tool_choice.toTemplateToolChoice();
        var prep = self.prepareStructuredPrompt(
            parsed_req.messages,
            parsed_req.image_uris,
            parsed_req.tool_defs,
            tmpl_tc,
            parsed_req.enable_thinking,
            parsed_req.reasoning_effort,
            null,
            parsed_req.text_format != .text,
        ) catch |err| switch (err) {
            error.VisionNotSupported => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Model checkpoint does not include a vision encoder"),
            error.InvalidImage => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid or unsupported multimodal image"),
            error.EmptyPrompt => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Prompt must contain at least one token"),
            error.OutOfMemory => return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory"),
            else => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Failed to format or tokenize prompt"),
        };
        var prep_transferred = false;
        defer if (!prep_transferred) prep.deinit(self.allocator);

        if (prep.total_prompt_len > self.config.max_context_tokens) {
            return self.sendContextLengthExceededError(request, prep.total_prompt_len);
        }

        const stop_token_ids: []u32 = if (parsed_req.stop_token_ids.len > 0)
            self.allocator.dupe(u32, parsed_req.stop_token_ids) catch {
                return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
            }
        else
            &.{};
        var stop_ids_transferred = false;
        defer if (!stop_ids_transferred and stop_token_ids.len > 0) self.allocator.free(stop_token_ids);

        const parse_tools_enabled = parsed_req.tool_defs.len > 0 and tmpl_tc != .none;
        const allow_think_prefix = parsed_req.enable_thinking == true;

        var maybe_mask: ?json_mask.ConstrainedJsonMask = null;
        var mask_transferred = false;
        defer if (!mask_transferred) {
            if (maybe_mask) |*m| m.deinit();
        };

        switch (parsed_req.text_format) {
            .json_object => {
                maybe_mask = json_mask.ConstrainedJsonMask.initWithOptions(
                    self.allocator,
                    &self.vocab_table,
                    .json_object,
                    .{
                        .prompt_opened_think = prep.prompt_opened_think,
                        .allow_think_prefix = allow_think_prefix and self.backend != .inkling2,
                    },
                    parsed_req.max_output_tokens,
                ) catch {
                    return self.sendErrorJson(request, .internal_server_error, "server_error", "Failed to initialize JSON mask");
                };
            },
            .json_schema => |schema_info| {
                const cached_root = self.schema_cache.getOrCompileJsonValue(
                    self.io,
                    schema_info.raw_json,
                    schema_info.object,
                    false,
                ) catch |err| switch (err) {
                    error.InvalidSchemaJson => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid JSON Schema in text.format"),
                    else => return self.sendErrorJson(request, .internal_server_error, "server_error", "Failed to compile JSON Schema"),
                };
                defer cached_root.release();
                maybe_mask = json_mask.ConstrainedJsonMask.initWithOptions(
                    self.allocator,
                    &self.vocab_table,
                    .json_schema,
                    .{
                        .cached_root_schema = cached_root,
                        .prompt_opened_think = prep.prompt_opened_think,
                        .allow_think_prefix = allow_think_prefix and self.backend != .inkling2,
                    },
                    parsed_req.max_output_tokens,
                ) catch |err| switch (err) {
                    error.InvalidSchemaJson => return self.sendErrorJson(request, .bad_request, "invalid_request_error", "Invalid JSON Schema in text.format"),
                    else => return self.sendErrorJson(request, .internal_server_error, "server_error", "Failed to compile JSON Schema"),
                };
            },
            .text => {},
        }

        const req_ctx = @max(prep.total_prompt_len + parsed_req.max_output_tokens + 16, self.config.max_context_tokens);
        const mode: generation.GenerationMode = switch (self.backend) {
            .rfrt => |r| if (r.weights.config.num_levels == 1 and r.weights.config.d_0_enc != r.weights.config.d0Dec())
                .hier_gen
            else
                .rec_gen,
            .q38p, .qwen4, .muse, .inkling2 => .rec_gen,
        };

        const job = self.allocator.create(GenerationJob) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        job.* = .{
            .allocator = self.allocator,
            .io = self.io,
            .job_id = 0,
            .prompt = prep.prompt_ids,
            .max_new_tokens = parsed_req.max_output_tokens,
            .prompt_tokens = prep.total_prompt_len,
            .mask = maybe_mask,
            .think_open_token_id = self.think_open_token_id,
            .stop_token_ids = stop_token_ids,
            .image_tensors = prep.image_tensors,
            .multimodal_segments = prep.multimodal_segments,
            .q38p_images = prep.q38p_images,
            .q38p_preencoded = prep.q38p_preencoded,
            .muse_images = prep.muse_images,
            .muse_preencoded = prep.muse_preencoded,
            .muse_preencoded_views = prep.muse_preencoded_views,
            .image_cache_keys = prep.image_cache_keys,
            .inkling2_image_embeds = prep.inkling_image_embeds,
            .inkling2_image_hash = prep.inkling_image_hash,
            .inkling2_strict_determinism = parsed_req.strict_determinism,
            .shadow_prompt_tail = prep.shadow_prompt_tail,
            .session_config = .{
                .mode = mode,
                .max_context_tokens = req_ctx,
                .eos_token_id = if (self.backend == .inkling2) self.inkling_ctrl.primaryStopTokenId() else self.specials.primaryStopTokenId(),
                .ignore_eos = parsed_req.ignore_eos,
                .min_tokens = parsed_req.min_tokens,
                .stop_token_ids = stop_token_ids,
                .retain_encoder_for_multiturn = self.config.retain_encoder_for_multiturn,
                .sparse_recall_top_k_override = self.config.sparse_recall_top_k_override,
                .sampling = parsed_req.sampling,
            },
        };
        prep_transferred = true;
        mask_transferred = true;
        stop_ids_transferred = true;

        var submitted = false;
        defer {
            if (submitted) {
                self.notifyCancel(job);
                job.waitUntilDone();
            }
            job.deinit();
            self.allocator.destroy(job);
        }

        self.submitJob(job) catch |err| switch (err) {
            error.QueueFull => {
                const hdrs = [_]http.Header{.{ .name = "retry-after", .value = "1" }};
                return self.sendErrorJsonWithCode(request, .service_unavailable, "server_error", "server_overloaded", "Server request queue is saturated; please retry shortly", &hdrs);
            },
            else => return self.sendErrorJson(request, .service_unavailable, "server_error", "Server is shutting down"),
        };
        submitted = true;

        const resp_num = self.next_resp_id.fetchAdd(1, .acq_rel);
        const created_at = self.currentEpochSeconds();
        var call_prefix_buf: [32]u8 = undefined;
        const call_prefix = std.fmt.bufPrint(&call_prefix_buf, "call_{d}_", .{resp_num}) catch "call_";

        const declared_names = req_arena.alloc([]const u8, parsed_req.tool_defs.len) catch {
            return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
        };
        for (parsed_req.tool_defs, 0..) |t, i| declared_names[i] = t.name;

        var parser: UnifiedStreamParser = if (self.backend == .inkling2)
            .{ .inkling = inkling2_backend.InklingStreamParser.init(self.allocator, self.tokenizer, self.inkling_ctrl, .{
                .stop_sequences = parsed_req.stop_sequences,
                .prefill_mode = prep.inkling_prefill_mode,
                .ignore_eos = parsed_req.ignore_eos,
                .min_tokens = parsed_req.min_tokens,
                .parallel_tool_calls = parsed_req.parallel_tool_calls,
                .call_id_prefix = call_prefix,
            }) }
        else
            .{ .generic = tool_parser.StreamParser.initWithOptions(self.allocator, .{
                .user_stops = parsed_req.stop_sequences,
                .include_chat_stops = true,
                .parse_tool_calls = parse_tools_enabled,
                .declared_tools = if (parse_tools_enabled) declared_names else &.{},
                .tool_schemas = if (parse_tools_enabled) parsed_req.tool_defs else &.{},
                .prompt_opened_think = prep.prompt_opened_think,
                .parse_reasoning = true,
                .enable_repetition_guard = true,
                .call_id_prefix = call_prefix,
            }) catch {
                return self.sendErrorJson(request, .internal_server_error, "server_error", "Out of memory");
            } };
        defer parser.deinit();

        if (parsed_req.stream) {
            return self.streamResponsesSse(request, stream, job, &parser, &parsed_req, resp_num, created_at, start_ns);
        }

        var full_content: std.ArrayList(u8) = .empty;
        defer full_content.deinit(self.allocator);
        var full_reasoning: std.ArrayList(u8) = .empty;
        defer full_reasoning.deinit(self.allocator);
        var all_calls: std.ArrayList(tool_parser.ParsedToolCall) = .empty;
        defer {
            for (all_calls.items) |*tc| tc.deinit(self.allocator);
            all_calls.deinit(self.allocator);
        }

        var hit_stop_token = false;
        var seen_tokens: usize = 0;
        var timed_out = false;
        var last_token_ns = self.monotonicNs();
        const stall_limit_ms = self.config.stall_timeout_ms;
        var ev_buf: [64]JobTokenEvent = undefined;

        while (true) {
            const now_ns = self.monotonicNs();
            const elapsed_since_tok = elapsedMsBetween(now_ns, last_token_ns);
            if (stall_limit_ms > 0 and elapsed_since_tok >= stall_limit_ms) {
                timed_out = true;
                self.metrics.recordTimedOut();
                self.notifyCancel(job);
                break;
            }
            const wait_ms: u64 = if (stall_limit_ms > 0) @min(stall_limit_ms - elapsed_since_tok, 1_000) else 1_000;
            switch (job.drainTokensTimeout(wait_ms, &ev_buf)) {
                .timeout => continue,
                .done => break,
                .tokens => |count| {
                    last_token_ns = self.monotonicNs();
                    var stop_loop = false;
                    for (ev_buf[0..count]) |ev| {
                        if (self.shouldStopOnToken(job, ev.token, seen_tokens, true)) {
                            hit_stop_token = true;
                            self.notifyCancel(job);
                            stop_loop = true;
                            break;
                        }
                        seen_tokens += 1;
                        const delta = parser.pushTokenBorrowed(self, ev.token) catch {
                            stop_loop = true;
                            break;
                        };
                        if (delta.reasoning_content.len > 0) {
                            full_reasoning.appendSlice(self.allocator, delta.reasoning_content) catch {
                                stop_loop = true;
                                break;
                            };
                        }
                        if (delta.content.len > 0) {
                            full_content.appendSlice(self.allocator, delta.content) catch {
                                stop_loop = true;
                                break;
                            };
                        }
                        for (delta.tool_calls) |tc| {
                            if (!parsed_req.parallel_tool_calls and all_calls.items.len >= 1) continue;
                            const dup_tc = dupParsedToolCall(self.allocator, tc) catch {
                                stop_loop = true;
                                break;
                            };
                            all_calls.append(self.allocator, dup_tc) catch {
                                stop_loop = true;
                                break;
                            };
                        }
                        if (stop_loop) break;
                        if (delta.stopped) {
                            self.notifyCancel(job);
                            stop_loop = true;
                            break;
                        }
                    }
                    if (stop_loop) break;
                },
            }
        }
        job.waitUntilDone();

        if (timed_out) return self.sendErrorJson(request, .gateway_timeout, "server_error", "Generation stalled past timeout");
        if (job.failed) {
            const err_type: []const u8 = if (job.error_status == .bad_request) "invalid_request_error" else "server_error";
            return self.sendErrorJsonWithCode(request, job.error_status, err_type, job.error_code, job.error_message, &.{});
        }

        const final_delta = parser.finishBorrowed() catch return false;
        if (final_delta.reasoning_content.len > 0) full_reasoning.appendSlice(self.allocator, final_delta.reasoning_content) catch return false;
        if (final_delta.content.len > 0) full_content.appendSlice(self.allocator, final_delta.content) catch return false;
        for (final_delta.tool_calls) |tc| {
            if (!parsed_req.parallel_tool_calls and all_calls.items.len >= 1) continue;
            const dup_tc = dupParsedToolCall(self.allocator, tc) catch return false;
            all_calls.append(self.allocator, dup_tc) catch return false;
        }
        if (parser.wasRepetitionStopped()) self.metrics.recordRepetitionStopped();

        const is_incomplete = !(hit_stop_token or parser.isStopped() or job.stop_reason == .eos or all_calls.items.len > 0) and
            job.completion_tokens >= parsed_req.max_output_tokens;
        const status_str: []const u8 = if (is_incomplete) "incomplete" else "completed";
        const completed_at = self.currentEpochSeconds();

        var items: std.ArrayList(responses_mod.OutputItem) = .empty;
        if (full_reasoning.items.len > 0) {
            const rid = std.fmt.allocPrint(req_arena, "rs_{d}_{d}", .{ resp_num, items.items.len }) catch return false;
            items.append(req_arena, .{ .reasoning = .{ .id = rid, .text = full_reasoning.items } }) catch return false;
        }
        if (full_content.items.len > 0 or all_calls.items.len == 0) {
            const mid = std.fmt.allocPrint(req_arena, "msg_{d}_{d}", .{ resp_num, items.items.len }) catch return false;
            items.append(req_arena, .{ .message = .{ .id = mid, .status = status_str, .text = full_content.items } }) catch return false;
        }
        for (all_calls.items, 0..) |tc, ti| {
            const fcid = std.fmt.allocPrint(req_arena, "fc_{d}_{d}", .{ resp_num, ti }) catch return false;
            items.append(req_arena, .{ .function_call = .{
                .id = fcid,
                .call_id = tc.id,
                .name = tc.name,
                .arguments = tc.arguments,
                .status = "completed",
            } }) catch return false;
        }

        if (parsed_req.store) {
            var resp_id_buf: [48]u8 = undefined;
            const resp_id_str = std.fmt.bufPrint(&resp_id_buf, "resp_{d}", .{resp_num}) catch "resp_0";
            if (req_arena.alloc(template.ToolCall, all_calls.items.len)) |stored_tcs| {
                for (all_calls.items, 0..) |tc, i| {
                    stored_tcs[i] = .{ .id = tc.id, .name = tc.name, .arguments = tc.arguments };
                }
                self.response_store.put(self.io, resp_id_str, parsed_req.messages, full_content.items, full_reasoning.items, stored_tcs) catch {};
            } else |_| {}
        }

        const reasoning_toks = parser.reasoningTokenCount();
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);
        responses_mod.writeResponseObjectJson(self.allocator, &out, .{
            .req_id = resp_num,
            .created_at = created_at,
            .completed_at = if (is_incomplete) null else completed_at,
            .status = status_str,
            .incomplete_reason = if (is_incomplete) "max_output_tokens" else null,
            .model_id = self.config.model_id,
            .parsed = &parsed_req,
            .output_items = items.items,
            .output_text = full_content.items,
            .usage = .{
                .input_tokens = job.prompt_tokens,
                .output_tokens = job.completion_tokens,
                .cached_tokens = job.cached_prompt_tokens,
                .reasoning_tokens = reasoning_toks,
            },
        }) catch return false;

        self.metrics.recordGenerationComplete(
            self.elapsedMsSince(start_ns),
            job.prompt_tokens,
            job.cached_prompt_tokens,
            job.completion_tokens,
            reasoning_toks,
            all_calls.items.len,
        );
        return self.sendJsonResponse(request, .ok, out.items, true, &.{});
    }

    fn streamResponsesSse(
        self: *RefractServer,
        request: *http.Server.Request,
        stream: Io.net.Stream,
        job: *GenerationJob,
        parser: *UnifiedStreamParser,
        parsed_req: *const responses_mod.ParsedResponsesRequest,
        resp_num: u64,
        created_at: i64,
        start_ns: i96,
    ) bool {
        const keep_alive = request.head.keep_alive;
        const headers = [_]http.Header{
            .{ .name = "content-type", .value = "text/event-stream; charset=utf-8" },
            .{ .name = "cache-control", .value = "no-cache" },
            .{ .name = "x-accel-buffering", .value = "no" },
            .{ .name = "access-control-allow-origin", .value = "*" },
        };
        var body_buf: [16384]u8 = undefined;
        var bw = request.respondStreaming(&body_buf, .{
            .respond_options = .{
                .status = .ok,
                .keep_alive = keep_alive,
                .extra_headers = &headers,
            },
        }) catch {
            self.notifyCancel(job);
            return false;
        };
        self.metrics.recordHttpStatus(200);
        bw.flush() catch {
            self.metrics.recordCancelled();
            self.notifyCancel(job);
            return false;
        };

        var st = responses_mod.ResponseStreamState.init(
            self.allocator,
            &bw,
            resp_num,
            created_at,
            self.config.model_id,
            parsed_req,
        ) catch {
            self.notifyCancel(job);
            return false;
        };
        defer st.deinit();

        st.emitOpeningEvents() catch {
            self.metrics.recordCancelled();
            self.notifyCancel(job);
            return false;
        };
        if (st.write_failed) {
            self.metrics.recordCancelled();
            self.notifyCancel(job);
            return false;
        }

        var hit_stop_token = false;
        var seen_tokens: usize = 0;
        var now_ns = self.monotonicNs();
        var last_write_ns = now_ns;
        var last_token_ns = now_ns;
        const keepalive_ms = self.config.keepalive_interval_ms;
        const stall_limit_ms = self.config.stall_timeout_ms;
        var ev_buf: [64]JobTokenEvent = undefined;

        while (true) {
            const since_tok = elapsedMsBetween(now_ns, last_token_ns);
            if (stall_limit_ms > 0 and since_tok >= stall_limit_ms) {
                self.metrics.recordTimedOut();
                self.notifyCancel(job);
                break;
            }
            var since_write = elapsedMsBetween(now_ns, last_write_ns);
            if (keepalive_ms > 0 and since_write >= keepalive_ms) {
                if (!st.writeKeepalive()) {
                    self.metrics.recordCancelled();
                    self.notifyCancel(job);
                    return false;
                }
                self.metrics.recordSseKeepalive();
                now_ns = self.monotonicNs();
                last_write_ns = now_ns;
                since_write = 0;
            }

            var wait_ms: u64 = 1_000;
            if (keepalive_ms > 0) wait_ms = @min(wait_ms, @max(@as(u64, 1), keepalive_ms -| since_write));
            if (stall_limit_ms > 0) wait_ms = @min(wait_ms, @max(@as(u64, 1), stall_limit_ms -| since_tok));

            switch (job.drainTokensTimeout(wait_ms, &ev_buf)) {
                .timeout => {
                    now_ns = self.monotonicNs();
                    continue;
                },
                .done => break,
                .tokens => |count| {
                    now_ns = self.monotonicNs();
                    last_token_ns = now_ns;
                    st.beginBatch();
                    var stop_loop = false;
                    var cancel_on_stop = false;
                    for (ev_buf[0..count]) |ev| {
                        if (self.shouldStopOnToken(job, ev.token, seen_tokens, true)) {
                            hit_stop_token = true;
                            cancel_on_stop = true;
                            stop_loop = true;
                            break;
                        }
                        seen_tokens += 1;
                        const delta = parser.pushTokenBorrowed(self, ev.token) catch {
                            stop_loop = true;
                            break;
                        };
                        if (!st.pushStreamDelta(delta)) {
                            cancel_on_stop = true;
                            stop_loop = true;
                            break;
                        }
                        if (delta.stopped) {
                            cancel_on_stop = true;
                            stop_loop = true;
                            break;
                        }
                    }
                    if (!st.endBatch()) {
                        self.metrics.recordCancelled();
                        self.notifyCancel(job);
                        return false;
                    }
                    last_write_ns = now_ns;
                    if (cancel_on_stop) self.notifyCancel(job);
                    if (stop_loop) break;
                },
            }
        }
        job.waitUntilDone();

        const final_delta = parser.finishBorrowed() catch return false;
        st.beginBatch();
        _ = st.pushStreamDelta(final_delta);
        _ = st.endBatch();
        if (parser.wasRepetitionStopped()) self.metrics.recordRepetitionStopped();

        const is_incomplete = !(hit_stop_token or parser.isStopped() or job.stop_reason == .eos or st.tool_call_count > 0) and
            job.completion_tokens >= parsed_req.max_output_tokens;
        const reasoning_toks = parser.reasoningTokenCount();
        st.finish(is_incomplete, self.currentEpochSeconds(), .{
            .input_tokens = job.prompt_tokens,
            .output_tokens = job.completion_tokens,
            .cached_tokens = job.cached_prompt_tokens,
            .reasoning_tokens = reasoning_toks,
        }) catch return false;

        if (!keep_alive) self.gracefulSseEofDrain(stream);

        if (parsed_req.store and !st.write_failed) {
            var arena_st = std.heap.ArenaAllocator.init(self.allocator);
            defer arena_st.deinit();
            var resp_id_buf: [48]u8 = undefined;
            const resp_id_str = std.fmt.bufPrint(&resp_id_buf, "resp_{d}", .{resp_num}) catch "resp_0";
            const stored_tcs = st.collectStoredToolCalls(arena_st.allocator()) catch &[_]template.ToolCall{};
            self.response_store.put(self.io, resp_id_str, parsed_req.messages, st.full_text.items, st.full_reasoning.items, stored_tcs) catch {};
        }

        self.metrics.recordGenerationComplete(
            self.elapsedMsSince(start_ns),
            job.prompt_tokens,
            job.cached_prompt_tokens,
            job.completion_tokens,
            reasoning_toks,
            st.tool_call_count,
        );
        return keep_alive;
    }

    fn handleMessagesCountTokens(self: *RefractServer, request: *http.Server.Request) bool {
        const body = self.readRequestBodyBounded(request) catch |err| switch (err) {
            error.PayloadTooLarge => return self.sendAnthropicErrorJson(request, .payload_too_large, "invalid_request_error", "Request body exceeds maximum size limit", &.{}),
            else => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Failed to read request body", &.{}),
        };
        defer self.allocator.free(body);

        if (!validateJsonDepth(body, MAX_JSON_BODY_DEPTH)) {
            return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "JSON nesting depth exceeds maximum allowed limit", &.{});
        }

        var parsed_json = std.json.parseFromSlice(std.json.Value, self.allocator, body, .{}) catch {
            return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Invalid JSON request body", &.{});
        };
        defer parsed_json.deinit();

        const obj = switch (parsed_json.value) {
            .object => |o| o,
            else => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Request body must be a JSON object", &.{}),
        };

        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const req_arena = arena_state.allocator();

        const parsed_req = messages_mod.parseMessagesRequest(
            req_arena,
            obj,
            self.defaultReasoningEffort(),
            false,
        ) catch |err| switch (err) {
            error.OutOfMemory => return self.sendAnthropicErrorJson(request, .internal_server_error, "api_error", "Out of memory", &.{}),
            else => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Invalid /v1/messages/count_tokens request payload", &.{}),
        };

        var prep = self.prepareStructuredPrompt(
            parsed_req.messages,
            parsed_req.image_uris,
            parsed_req.tool_defs,
            parsed_req.tool_choice,
            parsed_req.enable_thinking,
            parsed_req.reasoning_effort,
            parsed_req.assistant_prefill,
            false,
        ) catch |err| switch (err) {
            error.VisionNotSupported => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Model checkpoint does not include a vision encoder", &.{}),
            error.InvalidImage => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Invalid or unsupported multimodal image", &.{}),
            error.OutOfMemory => return self.sendAnthropicErrorJson(request, .internal_server_error, "api_error", "Out of memory", &.{}),
            else => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Failed to count prompt tokens", &.{}),
        };
        defer prep.deinit(self.allocator);

        const resp_body = messages_mod.buildCountTokensJson(self.allocator, prep.total_prompt_len) catch return false;
        defer self.allocator.free(resp_body);
        return self.sendJsonResponse(request, .ok, resp_body, true, &.{});
    }

    fn handleMessages(self: *RefractServer, request: *http.Server.Request, stream: Io.net.Stream) bool {
        const start_ns = self.monotonicNs();
        const body = self.readRequestBodyBounded(request) catch |err| switch (err) {
            error.PayloadTooLarge => return self.sendAnthropicErrorJson(request, .payload_too_large, "invalid_request_error", "Request body exceeds maximum size limit", &.{}),
            else => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Failed to read request body", &.{}),
        };
        defer self.allocator.free(body);

        if (!validateJsonDepth(body, MAX_JSON_BODY_DEPTH)) {
            return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "JSON nesting depth exceeds maximum allowed limit", &.{});
        }

        var parsed_json = std.json.parseFromSlice(std.json.Value, self.allocator, body, .{}) catch {
            return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Invalid JSON request body", &.{});
        };
        defer parsed_json.deinit();

        const obj = switch (parsed_json.value) {
            .object => |o| o,
            else => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Request body must be a JSON object", &.{}),
        };

        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const req_arena = arena_state.allocator();

        const parsed_req = messages_mod.parseMessagesRequest(
            req_arena,
            obj,
            self.defaultReasoningEffort(),
            true,
        ) catch |err| switch (err) {
            error.MissingMaxTokens => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "max_tokens: Field required", &.{}),
            error.OutOfMemory => return self.sendAnthropicErrorJson(request, .internal_server_error, "api_error", "Out of memory", &.{}),
            else => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Invalid /v1/messages request payload", &.{}),
        };

        var prep = self.prepareStructuredPrompt(
            parsed_req.messages,
            parsed_req.image_uris,
            parsed_req.tool_defs,
            parsed_req.tool_choice,
            parsed_req.enable_thinking,
            parsed_req.reasoning_effort,
            parsed_req.assistant_prefill,
            false,
        ) catch |err| switch (err) {
            error.VisionNotSupported => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Model checkpoint does not include a vision encoder", &.{}),
            error.InvalidImage => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Invalid or unsupported multimodal image", &.{}),
            error.EmptyPrompt => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Prompt must contain at least one token", &.{}),
            error.OutOfMemory => return self.sendAnthropicErrorJson(request, .internal_server_error, "api_error", "Out of memory", &.{}),
            else => return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Failed to format or tokenize prompt", &.{}),
        };
        var prep_transferred = false;
        defer if (!prep_transferred) prep.deinit(self.allocator);

        if (prep.total_prompt_len > self.config.max_context_tokens) {
            return self.sendAnthropicErrorJson(request, .bad_request, "invalid_request_error", "Prompt exceeds model maximum context length", &.{});
        }

        const stop_token_ids: []u32 = if (parsed_req.stop_token_ids.len > 0)
            self.allocator.dupe(u32, parsed_req.stop_token_ids) catch {
                return self.sendAnthropicErrorJson(request, .internal_server_error, "api_error", "Out of memory", &.{});
            }
        else
            &.{};
        var stop_ids_transferred = false;
        defer if (!stop_ids_transferred and stop_token_ids.len > 0) self.allocator.free(stop_token_ids);

        var think_close_tokens: []u32 = &.{};
        var think_close_transferred = false;
        defer if (!think_close_transferred and think_close_tokens.len > 0) self.allocator.free(think_close_tokens);
        var maybe_think_budget: ?q38p_backend.ThinkBudgetConfig = null;
        if (self.backend != .inkling2) {
            if (parsed_req.thinking_budget_tokens) |budget| {
                if (self.tokenizer.encode(self.allocator, "</think>\n")) |ctoks| {
                    if (ctoks.len > 0) {
                        think_close_tokens = ctoks;
                        maybe_think_budget = .{
                            .max_thinking_tokens = budget,
                            .prompt_opened_think = prep.prompt_opened_think,
                            .think_open_token_id = self.think_open_token_id,
                            .think_close_token_id = self.think_close_token_id,
                            .close_tokens = ctoks,
                        };
                    } else {
                        self.allocator.free(ctoks);
                    }
                } else |_| {}
            }
        }

        const req_ctx = @max(prep.total_prompt_len + parsed_req.max_tokens + 16, self.config.max_context_tokens);
        const mode: generation.GenerationMode = switch (self.backend) {
            .rfrt => |r| if (r.weights.config.num_levels == 1 and r.weights.config.d_0_enc != r.weights.config.d0Dec())
                .hier_gen
            else
                .rec_gen,
            .q38p, .qwen4, .muse, .inkling2 => .rec_gen,
        };

        const job = self.allocator.create(GenerationJob) catch {
            return self.sendAnthropicErrorJson(request, .internal_server_error, "api_error", "Out of memory", &.{});
        };
        job.* = .{
            .allocator = self.allocator,
            .io = self.io,
            .job_id = 0,
            .prompt = prep.prompt_ids,
            .max_new_tokens = parsed_req.max_tokens,
            .prompt_tokens = prep.total_prompt_len,
            .think_budget = maybe_think_budget,
            .think_open_token_id = self.think_open_token_id,
            .think_close_tokens = think_close_tokens,
            .stop_token_ids = stop_token_ids,
            .image_tensors = prep.image_tensors,
            .multimodal_segments = prep.multimodal_segments,
            .q38p_images = prep.q38p_images,
            .q38p_preencoded = prep.q38p_preencoded,
            .muse_images = prep.muse_images,
            .muse_preencoded = prep.muse_preencoded,
            .muse_preencoded_views = prep.muse_preencoded_views,
            .image_cache_keys = prep.image_cache_keys,
            .inkling2_image_embeds = prep.inkling_image_embeds,
            .inkling2_image_hash = prep.inkling_image_hash,
            .inkling2_strict_determinism = parsed_req.strict_determinism,
            .shadow_prompt_tail = prep.shadow_prompt_tail,
            .session_config = .{
                .mode = mode,
                .max_context_tokens = req_ctx,
                .eos_token_id = if (self.backend == .inkling2) self.inkling_ctrl.primaryStopTokenId() else self.specials.primaryStopTokenId(),
                .ignore_eos = parsed_req.ignore_eos,
                .min_tokens = parsed_req.min_tokens,
                .stop_token_ids = stop_token_ids,
                .retain_encoder_for_multiturn = self.config.retain_encoder_for_multiturn,
                .sparse_recall_top_k_override = self.config.sparse_recall_top_k_override,
                .sampling = parsed_req.sampling,
            },
        };
        prep_transferred = true;
        think_close_transferred = true;
        stop_ids_transferred = true;

        var submitted = false;
        defer {
            if (submitted) {
                self.notifyCancel(job);
                job.waitUntilDone();
            }
            job.deinit();
            self.allocator.destroy(job);
        }

        self.submitJob(job) catch |err| switch (err) {
            error.QueueFull => {
                const hdrs = [_]http.Header{.{ .name = "retry-after", .value = "1" }};
                return self.sendAnthropicErrorJson(request, .service_unavailable, "overloaded_error", "Server request queue is saturated; please retry shortly", &hdrs);
            },
            else => return self.sendAnthropicErrorJson(request, .service_unavailable, "api_error", "Server is shutting down", &.{}),
        };
        submitted = true;

        const resp_num = self.next_resp_id.fetchAdd(1, .acq_rel);
        var call_prefix_buf: [32]u8 = undefined;
        const call_prefix = std.fmt.bufPrint(&call_prefix_buf, "toolu_{d}_", .{resp_num}) catch "toolu_";

        const parse_tools_enabled = parsed_req.tool_defs.len > 0 and parsed_req.tool_choice != .none;
        const declared_names = req_arena.alloc([]const u8, parsed_req.tool_defs.len) catch {
            return self.sendAnthropicErrorJson(request, .internal_server_error, "api_error", "Out of memory", &.{});
        };
        for (parsed_req.tool_defs, 0..) |t, i| declared_names[i] = t.name;

        var parser: UnifiedStreamParser = if (self.backend == .inkling2)
            .{ .inkling = inkling2_backend.InklingStreamParser.init(self.allocator, self.tokenizer, self.inkling_ctrl, .{
                .stop_sequences = parsed_req.stop_sequences,
                .prefill_mode = prep.inkling_prefill_mode,
                .ignore_eos = parsed_req.ignore_eos,
                .min_tokens = parsed_req.min_tokens,
                .parallel_tool_calls = parsed_req.parallel_tool_calls,
                .call_id_prefix = call_prefix,
            }) }
        else
            .{ .generic = tool_parser.StreamParser.initWithOptions(self.allocator, .{
                .user_stops = parsed_req.stop_sequences,
                .include_chat_stops = true,
                .parse_tool_calls = parse_tools_enabled,
                .declared_tools = if (parse_tools_enabled) declared_names else &.{},
                .tool_schemas = if (parse_tools_enabled) parsed_req.tool_defs else &.{},
                .prompt_opened_think = prep.prompt_opened_think,
                .parse_reasoning = true,
                .enable_repetition_guard = true,
                .call_id_prefix = call_prefix,
            }) catch {
                return self.sendAnthropicErrorJson(request, .internal_server_error, "api_error", "Out of memory", &.{});
            } };
        defer parser.deinit();

        if (parsed_req.stream) {
            return self.streamMessagesSse(request, stream, job, &parser, &parsed_req, resp_num, start_ns);
        }

        var full_content: std.ArrayList(u8) = .empty;
        defer full_content.deinit(self.allocator);
        var full_reasoning: std.ArrayList(u8) = .empty;
        defer full_reasoning.deinit(self.allocator);
        var all_calls: std.ArrayList(tool_parser.ParsedToolCall) = .empty;
        defer {
            for (all_calls.items) |*tc| tc.deinit(self.allocator);
            all_calls.deinit(self.allocator);
        }

        var hit_stop_token = false;
        var seen_tokens: usize = 0;
        var timed_out = false;
        var last_token_ns = self.monotonicNs();
        const stall_limit_ms = self.config.stall_timeout_ms;
        var ev_buf: [64]JobTokenEvent = undefined;

        while (true) {
            const now_ns = self.monotonicNs();
            const elapsed_since_tok = elapsedMsBetween(now_ns, last_token_ns);
            if (stall_limit_ms > 0 and elapsed_since_tok >= stall_limit_ms) {
                timed_out = true;
                self.metrics.recordTimedOut();
                self.notifyCancel(job);
                break;
            }
            const wait_ms: u64 = if (stall_limit_ms > 0) @min(stall_limit_ms - elapsed_since_tok, 1_000) else 1_000;
            switch (job.drainTokensTimeout(wait_ms, &ev_buf)) {
                .timeout => continue,
                .done => break,
                .tokens => |count| {
                    last_token_ns = self.monotonicNs();
                    var stop_loop = false;
                    for (ev_buf[0..count]) |ev| {
                        if (self.shouldStopOnToken(job, ev.token, seen_tokens, true)) {
                            hit_stop_token = true;
                            self.notifyCancel(job);
                            stop_loop = true;
                            break;
                        }
                        seen_tokens += 1;
                        const delta = parser.pushTokenBorrowed(self, ev.token) catch {
                            stop_loop = true;
                            break;
                        };
                        if (delta.reasoning_content.len > 0) {
                            full_reasoning.appendSlice(self.allocator, delta.reasoning_content) catch {
                                stop_loop = true;
                                break;
                            };
                        }
                        if (delta.content.len > 0) {
                            full_content.appendSlice(self.allocator, delta.content) catch {
                                stop_loop = true;
                                break;
                            };
                        }
                        for (delta.tool_calls) |tc| {
                            if (!parsed_req.parallel_tool_calls and all_calls.items.len >= 1) continue;
                            const dup_tc = dupParsedToolCall(self.allocator, tc) catch {
                                stop_loop = true;
                                break;
                            };
                            all_calls.append(self.allocator, dup_tc) catch {
                                stop_loop = true;
                                break;
                            };
                        }
                        if (stop_loop) break;
                        if (delta.stopped) {
                            self.notifyCancel(job);
                            stop_loop = true;
                            break;
                        }
                    }
                    if (stop_loop) break;
                },
            }
        }
        job.waitUntilDone();

        if (timed_out) return self.sendAnthropicErrorJson(request, .gateway_timeout, "api_error", "Generation stalled past timeout", &.{});
        if (job.failed) {
            const err_type: []const u8 = if (job.error_status == .bad_request) "invalid_request_error" else "api_error";
            return self.sendAnthropicErrorJson(request, job.error_status, err_type, job.error_message, &.{});
        }

        const final_delta = parser.finishBorrowed() catch return false;
        if (final_delta.reasoning_content.len > 0) full_reasoning.appendSlice(self.allocator, final_delta.reasoning_content) catch return false;
        if (final_delta.content.len > 0) full_content.appendSlice(self.allocator, final_delta.content) catch return false;
        for (final_delta.tool_calls) |tc| {
            if (!parsed_req.parallel_tool_calls and all_calls.items.len >= 1) continue;
            const dup_tc = dupParsedToolCall(self.allocator, tc) catch return false;
            all_calls.append(self.allocator, dup_tc) catch return false;
        }
        if (parser.wasRepetitionStopped()) self.metrics.recordRepetitionStopped();

        const stop_reason: []const u8 = if (all_calls.items.len > 0)
            "tool_use"
        else if (parser.hitStopSequence())
            "stop_sequence"
        else if (hit_stop_token or parser.isStopped() or job.stop_reason == .eos)
            "end_turn"
        else
            "max_tokens";

        const msg_tcs = req_arena.alloc(messages_mod.MessageToolCall, all_calls.items.len) catch return false;
        for (all_calls.items, 0..) |tc, i| {
            msg_tcs[i] = .{ .id = tc.id, .name = tc.name, .arguments = tc.arguments };
        }
        const cache_creation: usize = if (parsed_req.has_cache_control) (job.prompt_tokens -| job.cached_prompt_tokens) else 0;

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);
        messages_mod.writeMessageResponseJson(self.allocator, &out, .{
            .req_id = resp_num,
            .model_id = self.config.model_id,
            .content = full_content.items,
            .reasoning_content = full_reasoning.items,
            .tool_calls = msg_tcs,
            .parallel_tool_calls = parsed_req.parallel_tool_calls,
            .stop_reason = stop_reason,
            .stop_sequence = parser.matchedStopSequence(),
            .input_tokens = job.prompt_tokens,
            .output_tokens = job.completion_tokens,
            .cache_read_input_tokens = job.cached_prompt_tokens,
            .cache_creation_input_tokens = cache_creation,
        }) catch return false;

        self.metrics.recordGenerationComplete(
            self.elapsedMsSince(start_ns),
            job.prompt_tokens,
            job.cached_prompt_tokens,
            job.completion_tokens,
            parser.reasoningTokenCount(),
            all_calls.items.len,
        );
        return self.sendJsonResponse(request, .ok, out.items, true, &.{});
    }

    fn streamMessagesSse(
        self: *RefractServer,
        request: *http.Server.Request,
        stream: Io.net.Stream,
        job: *GenerationJob,
        parser: *UnifiedStreamParser,
        parsed_req: *const messages_mod.ParsedMessagesRequest,
        resp_num: u64,
        start_ns: i96,
    ) bool {
        const keep_alive = request.head.keep_alive;
        const headers = [_]http.Header{
            .{ .name = "content-type", .value = "text/event-stream; charset=utf-8" },
            .{ .name = "cache-control", .value = "no-cache" },
            .{ .name = "x-accel-buffering", .value = "no" },
            .{ .name = "access-control-allow-origin", .value = "*" },
        };
        var body_buf: [16384]u8 = undefined;
        var bw = request.respondStreaming(&body_buf, .{
            .respond_options = .{
                .status = .ok,
                .keep_alive = keep_alive,
                .extra_headers = &headers,
            },
        }) catch {
            self.notifyCancel(job);
            return false;
        };
        self.metrics.recordHttpStatus(200);
        bw.flush() catch {
            self.metrics.recordCancelled();
            self.notifyCancel(job);
            return false;
        };

        var st = messages_mod.MessagesStreamState.init(
            self.allocator,
            &bw,
            resp_num,
            self.config.model_id,
            parsed_req.parallel_tool_calls,
        ) catch {
            self.notifyCancel(job);
            return false;
        };
        defer st.deinit();

        st.emitMessageStart(job.prompt_tokens) catch {
            self.metrics.recordCancelled();
            self.notifyCancel(job);
            return false;
        };
        if (st.write_failed) {
            self.metrics.recordCancelled();
            self.notifyCancel(job);
            return false;
        }

        var hit_stop_token = false;
        var seen_tokens: usize = 0;
        var now_ns = self.monotonicNs();
        var last_write_ns = now_ns;
        var last_token_ns = now_ns;
        const keepalive_ms = self.config.keepalive_interval_ms;
        const stall_limit_ms = self.config.stall_timeout_ms;
        var ev_buf: [64]JobTokenEvent = undefined;

        while (true) {
            const since_tok = elapsedMsBetween(now_ns, last_token_ns);
            if (stall_limit_ms > 0 and since_tok >= stall_limit_ms) {
                self.metrics.recordTimedOut();
                self.notifyCancel(job);
                break;
            }
            var since_write = elapsedMsBetween(now_ns, last_write_ns);
            if (keepalive_ms > 0 and since_write >= keepalive_ms) {
                if (!st.writeKeepalive()) {
                    self.metrics.recordCancelled();
                    self.notifyCancel(job);
                    return false;
                }
                self.metrics.recordSseKeepalive();
                now_ns = self.monotonicNs();
                last_write_ns = now_ns;
                since_write = 0;
            }

            var wait_ms: u64 = 1_000;
            if (keepalive_ms > 0) wait_ms = @min(wait_ms, @max(@as(u64, 1), keepalive_ms -| since_write));
            if (stall_limit_ms > 0) wait_ms = @min(wait_ms, @max(@as(u64, 1), stall_limit_ms -| since_tok));

            switch (job.drainTokensTimeout(wait_ms, &ev_buf)) {
                .timeout => {
                    now_ns = self.monotonicNs();
                    continue;
                },
                .done => break,
                .tokens => |count| {
                    now_ns = self.monotonicNs();
                    last_token_ns = now_ns;
                    st.beginBatch();
                    var stop_loop = false;
                    var cancel_on_stop = false;
                    for (ev_buf[0..count]) |ev| {
                        if (self.shouldStopOnToken(job, ev.token, seen_tokens, true)) {
                            hit_stop_token = true;
                            cancel_on_stop = true;
                            stop_loop = true;
                            break;
                        }
                        seen_tokens += 1;
                        const delta = parser.pushTokenBorrowed(self, ev.token) catch {
                            stop_loop = true;
                            break;
                        };
                        if (!st.pushStreamDelta(delta)) {
                            cancel_on_stop = true;
                            stop_loop = true;
                            break;
                        }
                        if (delta.stopped) {
                            cancel_on_stop = true;
                            stop_loop = true;
                            break;
                        }
                    }
                    if (!st.endBatch()) {
                        self.metrics.recordCancelled();
                        self.notifyCancel(job);
                        return false;
                    }
                    last_write_ns = now_ns;
                    if (cancel_on_stop) self.notifyCancel(job);
                    if (stop_loop) break;
                },
            }
        }
        job.waitUntilDone();

        const final_delta = parser.finishBorrowed() catch return false;
        st.beginBatch();
        _ = st.pushStreamDelta(final_delta);
        _ = st.endBatch();
        if (parser.wasRepetitionStopped()) self.metrics.recordRepetitionStopped();

        const stop_reason: []const u8 = if (st.tool_call_count > 0 or parser.hasEmittedToolCalls())
            "tool_use"
        else if (parser.hitStopSequence())
            "stop_sequence"
        else if (hit_stop_token or parser.isStopped() or job.stop_reason == .eos)
            "end_turn"
        else
            "max_tokens";

        const cache_creation: usize = if (parsed_req.has_cache_control) (job.prompt_tokens -| job.cached_prompt_tokens) else 0;
        st.finish(
            stop_reason,
            parser.matchedStopSequence(),
            job.prompt_tokens,
            job.completion_tokens,
            job.cached_prompt_tokens,
            cache_creation,
        ) catch return false;

        if (!keep_alive) self.gracefulSseEofDrain(stream);

        self.metrics.recordGenerationComplete(
            self.elapsedMsSince(start_ns),
            job.prompt_tokens,
            job.cached_prompt_tokens,
            job.completion_tokens,
            parser.reasoningTokenCount(),
            st.tool_call_count,
        );
        return keep_alive;
    }

    fn gpuWorkerMain(self: *RefractServer) void {
        switch (self.backend) {
            .rfrt => |r| self.gpuWorkerMainRfrt(r.kernels, r.weights, r.meta_stride),
            .q38p => |eng| self.gpuWorkerMainQ38p(eng),
            .qwen4 => |eng| self.gpuWorkerMainQwen4(eng),
            .muse => |eng| self.gpuWorkerMainMuse(eng),
            .inkling2 => |eng| self.gpuWorkerMainInkling2(eng),
        }
    }

    fn updateHealthInkling2(
        self: *RefractServer,
        active_count: usize,
        queued_pending: usize,
        total_served: u64,
        engine: *inkling2_backend.Inkling2ServeEngine,
    ) void {
        const snap = engine.statsSnapshot();
        const cache_bytes = engine.prefixCacheGpuBytes();
        self.stats_mutex.lockUncancelable(self.io);
        defer self.stats_mutex.unlock(self.io);
        self.health = .{
            .active_requests = active_count,
            .queued_requests = queued_pending,
            .prefix_cache_entries = snap.cached_prefix_slots,
            .prefix_cache_hits = snap.prefix_reuse_hits,
            .prefix_cache_misses = snap.prefix_reuse_misses,
            .prefix_cache_evictions = 0,
            .prefix_cache_gpu_bytes = cache_bytes,
            .cached_prompt_tokens = snap.total_cached_prompt_tokens,
            .total_requests_served = total_served,
            .spec_proposed = snap.total_spec_proposed,
            .spec_accepted = snap.total_spec_accepted,
            .guest_requests = 0,
        };
    }

    fn buildInkling2Extras(job: *const GenerationJob) inkling2_backend.Inkling2RunExtras {
        return .{
            .image_embeds = job.inkling2_image_embeds,
            .image_hash = job.inkling2_image_hash,
            .strict_determinism = job.inkling2_strict_determinism,
        };
    }

    fn gpuWorkerMainInkling2(self: *RefractServer, engine: *inkling2_backend.Inkling2ServeEngine) void {
        var pending: std.ArrayList(*GenerationJob) = .empty;
        defer pending.deinit(self.allocator);

        var total_served: u64 = 0;

        while (true) {
            self.worker_mutex.lockUncancelable(self.io);
            while (self.inbox.items.len == 0 and pending.items.len == 0 and !self.stopping.load(.acquire)) {
                self.worker_cond.waitUncancelable(self.io, &self.worker_mutex);
            }
            if (self.inbox.items.len > 0) {
                for (self.inbox.items) |job| {
                    pending.append(self.allocator, job) catch {
                        job.markFailed("Out of memory queuing request");
                    };
                }
                self.inbox.clearRetainingCapacity();
                self.inbox_len_atomic.store(0, .release);
                self.worker_pending_count.store(pending.items.len, .release);
            }

            // Adaptive burst-coalescing window (0 ms for single-stream clients).
            if (!self.stopping.load(.acquire) and pending.items.len >= 1 and pending.items.len < inkling2_backend.MAX_BATCH_SLOTS) {
                const active_gen_reqs = self.active_gen_reqs_atomic.load(.acquire);
                const peers_init: usize = @min(
                    active_gen_reqs + self.pending_accept_handshakes.load(.acquire),
                    inkling2_backend.MAX_BATCH_SLOTS,
                );
                if (peers_init > pending.items.len or pending.items.len >= 2 or active_gen_reqs >= 2) {
                    const start_ns = self.monotonicNs();
                    const hard_deadline_ns = start_ns + 10 * std.time.ns_per_ms;
                    var last_activity_ns = start_ns;
                    var max_seen_peers = peers_init;
                    while (!self.stopping.load(.acquire) and pending.items.len < inkling2_backend.MAX_BATCH_SLOTS) {
                        const now_ns = self.monotonicNs();
                        if (now_ns >= hard_deadline_ns) break;
                        const peers_now: usize = @min(
                            self.active_gen_reqs_atomic.load(.acquire) + self.pending_accept_handshakes.load(.acquire),
                            inkling2_backend.MAX_BATCH_SLOTS,
                        );
                        if (peers_now > max_seen_peers) {
                            max_seen_peers = peers_now;
                            last_activity_ns = now_ns;
                        }
                        const quiet_ns: i96 = if (pending.items.len >= 2 or peers_now >= 2) 1_000_000 else 400_000;
                        const quiet_deadline_ns = last_activity_ns + quiet_ns;
                        if (pending.items.len >= peers_now and now_ns >= quiet_deadline_ns) break;
                        const target_deadline_ns = if (pending.items.len < peers_now) hard_deadline_ns else @min(quiet_deadline_ns, hard_deadline_ns);
                        const rem_ns: i64 = @intCast(@max(@as(i96, 100_000), @min(target_deadline_ns - now_ns, 250_000)));
                        self.worker_cond.waitTimeout(self.io, &self.worker_mutex, .{
                            .duration = .{ .raw = .fromNanoseconds(rem_ns), .clock = .awake },
                        }) catch {};
                        if (self.inbox.items.len > 0) {
                            for (self.inbox.items) |job| {
                                pending.append(self.allocator, job) catch {
                                    job.markFailed("Out of memory queuing request");
                                };
                            }
                            self.inbox.clearRetainingCapacity();
                            self.inbox_len_atomic.store(0, .release);
                            self.worker_pending_count.store(pending.items.len, .release);
                            last_activity_ns = self.monotonicNs();
                        }
                    }
                }
            }

            const is_stopping = self.stopping.load(.acquire);
            self.worker_mutex.unlock(self.io);

            if (is_stopping) {
                for (pending.items) |job| job.markFailed("Server shutting down");
                pending.clearRetainingCapacity();
                self.worker_pending_count.store(0, .release);
                self.updateHealthInkling2(0, 0, total_served, engine);
                break;
            }

            const pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

            while (pending.items.len > 0 and pending.items[0].cancel_requested.load(.acquire)) {
                const cj = pending.orderedRemove(0);
                cj.markDone(.cancelled, 0);
                self.worker_pending_count.store(pending.items.len, .release);
            }
            if (pending.items.len == 0) {
                self.updateHealthInkling2(0, 0, total_served, engine);
                continue;
            }

            var batchable_count: usize = 0;
            for (pending.items) |pj| {
                if (pj.cancel_requested.load(.acquire)) continue;
                if (pj.mask != null or pj.session_config.return_logprobs) break;
                batchable_count += 1;
            }
            if (batchable_count >= 2) {
                self.runInkling2ContinuousBatch(engine, &pending, &total_served, null, null);
                continue;
            }

            const job = pending.orderedRemove(0);
            self.worker_pending_count.store(pending.items.len, .release);

            if (job.cancel_requested.load(.acquire)) {
                job.markDone(.cancelled, 0);
                self.updateHealthInkling2(0, pending.items.len, total_served, engine);
                continue;
            }

            self.updateHealthInkling2(1, pending.items.len, total_served, engine);
            const run_req = self.buildEngineRunRequest(job);
            const extras = buildInkling2Extras(job);

            if (!inkling2_backend.Inkling2ContinuousBatch.canAdmit(run_req)) {
                if (engine.runRequest(run_req, extras)) |outcome| {
                    total_served += 1;
                    job.markDone(outcome.stop_reason, outcome.cached_prompt_tokens);
                } else |err| {
                    total_served += 1;
                    failJobWithEngineError(job, err);
                }
                self.updateHealthInkling2(0, pending.items.len, total_served, engine);
                continue;
            }

            if (engine.runRequestWithPeerWatch(run_req, extras, &self.inbox_len_atomic)) |step_out| {
                switch (step_out) {
                    .completed => |outcome| {
                        total_served += 1;
                        job.markDone(outcome.stop_reason, outcome.cached_prompt_tokens);
                        self.updateHealthInkling2(0, pending.items.len, total_served, engine);
                    },
                    .handed_over => |handover_val| {
                        var handover = handover_val;
                        self.runInkling2ContinuousBatch(engine, &pending, &total_served, &handover, job);
                    },
                }
            } else |err| {
                total_served += 1;
                failJobWithEngineError(job, err);
                self.updateHealthInkling2(0, pending.items.len, total_served, engine);
            }
        }
    }

    fn runInkling2ContinuousBatch(
        self: *RefractServer,
        engine: *inkling2_backend.Inkling2ServeEngine,
        pending: *std.ArrayList(*GenerationJob),
        total_served: *u64,
        initial_handover: ?*inkling2_backend.Inkling2BatchHandoverState,
        handover_job: ?*GenerationJob,
    ) void {
        var batch = inkling2_backend.Inkling2ContinuousBatch.init(engine);
        defer batch.deinit();
        var inbox_local: std.ArrayList(*GenerationJob) = .empty;
        defer inbox_local.deinit(self.allocator);

        if (initial_handover) |ho| {
            const hjob = handover_job.?;
            _ = batch.adoptHandover(ho, @ptrCast(hjob)) catch |err| {
                ho.deinit(engine);
                total_served.* += 1;
                failJobWithEngineError(hjob, err);
                return;
            };
        }

        while (true) {
            const step_pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(step_pool);

            const is_stopping = self.drainInboxToPending(&inbox_local, pending);
            if (is_stopping) {
                var active_ctxs: [inkling2_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                const n_act = batch.failAllActive(&active_ctxs);
                for (active_ctxs[0..n_act]) |ctx| {
                    const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                    job.markFailed("Server shutting down");
                }
                for (pending.items) |pj| pj.markFailed("Server shutting down");
                pending.clearRetainingCapacity();
                self.worker_pending_count.store(0, .release);
                break;
            }

            var stopping_during_admit = false;
            while (batch.hasFreeSlot()) {
                if (pending.items.len == 0) {
                    if (self.inbox_len_atomic.load(.acquire) > 0) {
                        if (self.drainInboxToPending(&inbox_local, pending)) {
                            stopping_during_admit = true;
                            break;
                        }
                    }
                    if (pending.items.len == 0) break;
                }
                const front = pending.items[0];
                if (front.cancel_requested.load(.acquire)) {
                    _ = pending.orderedRemove(0);
                    self.worker_pending_count.store(pending.items.len, .release);
                    front.markDone(.cancelled, 0);
                    continue;
                }
                if (front.mask != null or front.session_config.return_logprobs) break;
                const job = pending.orderedRemove(0);
                self.worker_pending_count.store(pending.items.len, .release);

                const run_req = self.buildEngineRunRequest(job);
                const extras = buildInkling2Extras(job);
                // Hold every newly admitted slot's first token until all burst peers finish prefill;
                // `stepDecode` flushes all held first tokens together right before GPU decode starts.
                const hold_first = true;
                if (batch.admitRequest(run_req, extras, @ptrCast(job), hold_first)) |fin_opt| {
                    if (fin_opt) |fin| {
                        const fjob: *GenerationJob = @ptrCast(@alignCast(fin.user_ctx));
                        total_served.* += 1;
                        fjob.markDone(fin.outcome.stop_reason, fin.outcome.cached_prompt_tokens);
                    }
                } else |err| {
                    total_served.* += 1;
                    failJobWithEngineError(job, err);
                    continue;
                }
            }
            if (stopping_during_admit) {
                var active_ctxs: [inkling2_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                const n_act = batch.failAllActive(&active_ctxs);
                for (active_ctxs[0..n_act]) |ctx| {
                    const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                    job.markFailed("Server shutting down");
                }
                for (pending.items) |pj| pj.markFailed("Server shutting down");
                pending.clearRetainingCapacity();
                self.worker_pending_count.store(0, .release);
                break;
            }

            if (batch.active_count == 0) break;

            self.updateHealthInkling2(batch.active_count, pending.items.len, total_served.*, engine);

            if (self.config.test_tick_delay_ms > 0) {
                self.io.sleep(.fromMilliseconds(@intCast(self.config.test_tick_delay_ms)), .awake) catch {};
            }

            var finished_buf: [inkling2_backend.MAX_BATCH_SLOTS]q38p_backend.BatchStepFinished = undefined;
            if (batch.stepDecode(&finished_buf)) |n_fin| {
                for (finished_buf[0..n_fin]) |fin| {
                    const job: *GenerationJob = @ptrCast(@alignCast(fin.user_ctx));
                    total_served.* += 1;
                    job.markDone(fin.outcome.stop_reason, fin.outcome.cached_prompt_tokens);
                }
            } else |err| {
                var active_ctxs: [inkling2_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                const n_act = batch.failAllActive(&active_ctxs);
                for (active_ctxs[0..n_act]) |ctx| {
                    const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                    total_served.* += 1;
                    failJobWithEngineError(job, err);
                }
                break;
            }
        }

        self.updateHealthInkling2(0, pending.items.len, total_served.*, engine);
    }

    fn updateHealthMuse(
        self: *RefractServer,
        active_count: usize,
        queued_pending: usize,
        total_served: u64,
        engine: *muse_backend.MuseServeEngine,
    ) void {
        const snap = engine.statsSnapshot();
        const cache_bytes = engine.prefixCacheGpuBytes();
        self.stats_mutex.lockUncancelable(self.io);
        defer self.stats_mutex.unlock(self.io);
        self.health = .{
            .active_requests = active_count,
            .queued_requests = queued_pending,
            .prefix_cache_entries = snap.cached_prefix_slots,
            .prefix_cache_hits = snap.prefix_reuse_hits,
            .prefix_cache_misses = snap.prefix_reuse_misses,
            .prefix_cache_evictions = engine.prefix_evictions,
            .prefix_cache_gpu_bytes = cache_bytes,
            .cached_prompt_tokens = snap.total_cached_prompt_tokens,
            .total_requests_served = total_served,
            .spec_proposed = snap.total_spec_proposed,
            .spec_accepted = snap.total_spec_accepted,
            .guest_requests = snap.guest_requests_served,
        };
    }

    /// Dedicated GPU worker thread for `Muse Glimmer 1.5` serving:
    /// - Single-stream (`in_flight == 1`): 0 ms coalescing delay, runs on the full-speed
    ///   `DFlash-2 + Suffix` + 4-slot GPU-budgeted prefix cache + tail-split path!
    /// - Multi-stream burst (`in_flight >= 2` or `pending >= 2`) or mid-flight peer arrival:
    ///   runs true continuous batched speculative decode (`MuseContinuousBatch`, `B = 2..8`) +
    ///   packed multi-slot prefill over the lazy batch-slot pool without evicting the prefix cache!
    fn gpuWorkerMainMuse(self: *RefractServer, engine: *muse_backend.MuseServeEngine) void {
        var pending: std.ArrayList(*GenerationJob) = .empty;
        defer pending.deinit(self.allocator);

        var total_served: u64 = 0;
        const can_batch = engine.supportsContinuousBatching();

        while (true) {
            self.worker_mutex.lockUncancelable(self.io);
            while (self.inbox.items.len == 0 and pending.items.len == 0 and !self.stopping.load(.acquire)) {
                self.worker_cond.waitUncancelable(self.io, &self.worker_mutex);
            }
            if (self.inbox.items.len > 0) {
                for (self.inbox.items) |job| {
                    pending.append(self.allocator, job) catch {
                        job.markFailed("Out of memory queuing request");
                    };
                }
                self.inbox.clearRetainingCapacity();
                self.inbox_len_atomic.store(0, .release);
                self.worker_pending_count.store(pending.items.len, .release);
            }

            // Adaptive burst-coalescing window (0.000 ms for single-stream & exact prefix cache hits).
            if (can_batch and !self.stopping.load(.acquire) and pending.items.len >= 1 and pending.items.len < muse_backend.MAX_BATCH_SLOTS) {
                const active_gen_reqs = self.active_gen_reqs_atomic.load(.acquire);
                const peers_init: usize = @min(
                    active_gen_reqs + self.pending_accept_handshakes.load(.acquire),
                    muse_backend.MAX_BATCH_SLOTS,
                );
                const multi_req_hint = active_gen_reqs >= 2 and
                    (pending.items.len >= 2 or
                        (pending.items[0].muse_images.len == 0 and !engine.hasExactPrefixCacheHit(pending.items[0].prompt)));
                if (peers_init > pending.items.len or pending.items.len >= 2 or multi_req_hint) {
                    const start_ns = self.monotonicNs();
                    const hard_deadline_ns = start_ns + 25 * std.time.ns_per_ms;
                    var last_activity_ns = start_ns;
                    var max_seen_peers = peers_init;
                    while (!self.stopping.load(.acquire) and pending.items.len < muse_backend.MAX_BATCH_SLOTS) {
                        const now_ns = self.monotonicNs();
                        if (now_ns >= hard_deadline_ns) break;
                        const peers_now: usize = @min(
                            self.active_gen_reqs_atomic.load(.acquire) + self.pending_accept_handshakes.load(.acquire),
                            muse_backend.MAX_BATCH_SLOTS,
                        );
                        if (peers_now > max_seen_peers) {
                            max_seen_peers = peers_now;
                            last_activity_ns = now_ns;
                        }
                        const quiet_ns: i96 = if (pending.items.len >= 2 or peers_now >= 2)
                            1_200_000
                        else
                            500_000;
                        const quiet_deadline_ns = last_activity_ns + quiet_ns;
                        if (pending.items.len >= peers_now and now_ns >= quiet_deadline_ns) break;
                        const target_deadline_ns = if (pending.items.len < peers_now)
                            hard_deadline_ns
                        else
                            @min(quiet_deadline_ns, hard_deadline_ns);
                        const rem_ns: i64 = @intCast(@max(@as(i96, 100_000), @min(target_deadline_ns - now_ns, 250_000)));
                        self.worker_cond.waitTimeout(self.io, &self.worker_mutex, .{
                            .duration = .{ .raw = .fromNanoseconds(rem_ns), .clock = .awake },
                        }) catch {};
                        if (self.inbox.items.len > 0) {
                            for (self.inbox.items) |job| {
                                pending.append(self.allocator, job) catch {
                                    job.markFailed("Out of memory queuing request");
                                };
                            }
                            self.inbox.clearRetainingCapacity();
                            self.inbox_len_atomic.store(0, .release);
                            self.worker_pending_count.store(pending.items.len, .release);
                            last_activity_ns = self.monotonicNs();
                        }
                    }
                }
            }

            const is_stopping = self.stopping.load(.acquire);
            self.worker_mutex.unlock(self.io);

            if (is_stopping) {
                for (pending.items) |job| job.markFailed("Server shutting down");
                pending.clearRetainingCapacity();
                self.worker_pending_count.store(0, .release);
                self.updateHealthMuse(0, 0, total_served, engine);
                break;
            }

            const pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

            while (pending.items.len > 0 and pending.items[0].cancel_requested.load(.acquire)) {
                const cj = pending.orderedRemove(0);
                cj.markDone(.cancelled, 0);
                self.worker_pending_count.store(pending.items.len, .release);
            }
            if (pending.items.len == 0) {
                self.updateHealthMuse(0, 0, total_served, engine);
                continue;
            }

            if (can_batch and pending.items[0].muse_images.len == 0) {
                var batchable_count: usize = 0;
                for (pending.items) |pj| {
                    if (pj.cancel_requested.load(.acquire)) continue;
                    if (pj.muse_images.len > 0) break;
                    batchable_count += 1;
                }
                if (batchable_count >= 2) {
                    self.runMuseContinuousBatch(engine, &pending, &total_served, null, null);
                    continue;
                }
            }

            const job = pending.orderedRemove(0);
            self.worker_pending_count.store(pending.items.len, .release);

            if (job.cancel_requested.load(.acquire)) {
                job.markDone(.cancelled, 0);
                self.updateHealthMuse(0, pending.items.len, total_served, engine);
                continue;
            }

            self.updateHealthMuse(1, pending.items.len, total_served, engine);
            const run_req = self.buildEngineRunRequest(job);

            if (!can_batch or job.muse_images.len > 0) {
                if (engine.runRequest(run_req, job.muse_images)) |outcome| {
                    total_served += 1;
                    job.markDone(outcome.stop_reason, outcome.cached_prompt_tokens);
                } else |err| {
                    total_served += 1;
                    failJobWithEngineError(job, err);
                }
                self.updateHealthMuse(0, pending.items.len, total_served, engine);
                continue;
            }

            if (engine.runRequestWithPeerWatch(run_req, job.muse_images, &self.inbox_len_atomic)) |step_out| {
                switch (step_out) {
                    .completed => |outcome| {
                        total_served += 1;
                        job.markDone(outcome.stop_reason, outcome.cached_prompt_tokens);
                        self.updateHealthMuse(0, pending.items.len, total_served, engine);
                    },
                    .handed_over => |handover_val| {
                        var handover = handover_val;
                        self.runMuseContinuousBatch(engine, &pending, &total_served, &handover, job);
                    },
                }
            } else |err| {
                total_served += 1;
                failJobWithEngineError(job, err);
                self.updateHealthMuse(0, pending.items.len, total_served, engine);
            }
        }
    }

    fn runMuseContinuousBatch(
        self: *RefractServer,
        engine: *muse_backend.MuseServeEngine,
        pending: *std.ArrayList(*GenerationJob),
        total_served: *u64,
        initial_handover: ?*muse_backend.MuseBatchHandoverState,
        handover_job: ?*GenerationJob,
    ) void {
        var batch = muse_backend.MuseContinuousBatch.init(engine) catch |err| {
            if (initial_handover) |ho| {
                ho.deinit(self.allocator);
                total_served.* += 1;
                failJobWithEngineError(handover_job.?, err);
            } else if (pending.items.len > 0) {
                const job = pending.orderedRemove(0);
                self.worker_pending_count.store(pending.items.len, .release);
                total_served.* += 1;
                failJobWithEngineError(job, err);
            }
            return;
        };
        defer batch.deinit();
        var inbox_local: std.ArrayList(*GenerationJob) = .empty;
        defer inbox_local.deinit(self.allocator);

        if (initial_handover) |ho| {
            const hjob = handover_job.?;
            _ = batch.adoptHandover(ho, @ptrCast(hjob)) catch |err| {
                ho.deinit(self.allocator);
                total_served.* += 1;
                failJobWithEngineError(hjob, err);
                return;
            };
        }

        var initial_burst_prefill = (initial_handover == null);

        while (true) {
            const step_pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(step_pool);

            const is_stopping = self.drainInboxToPending(&inbox_local, pending);
            if (is_stopping) {
                var active_ctxs: [muse_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                const n_act = batch.failAllActive(&active_ctxs);
                for (active_ctxs[0..n_act]) |ctx| {
                    const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                    job.markFailed("Server shutting down");
                }
                for (pending.items) |pj| pj.markFailed("Server shutting down");
                pending.clearRetainingCapacity();
                self.worker_pending_count.store(0, .release);
                break;
            }

            // Admit text-only jobs in FIFO order; stop at any waiting multimodal job so it
            // never starves under sustained text traffic.
            while (batch.hasFreeSlot() and pending.items.len > 0) {
                const front = pending.items[0];
                if (front.cancel_requested.load(.acquire)) {
                    _ = pending.orderedRemove(0);
                    self.worker_pending_count.store(pending.items.len, .release);
                    front.markDone(.cancelled, 0);
                    continue;
                }
                if (front.muse_images.len > 0) break;
                const job = pending.orderedRemove(0);
                self.worker_pending_count.store(pending.items.len, .release);

                const run_req = self.buildEngineRunRequest(job);
                _ = batch.admitRequest(run_req, @ptrCast(job)) catch |err| {
                    total_served.* += 1;
                    failJobWithEngineError(job, err);
                    continue;
                };
            }

            if (batch.active_count == 0) break;

            self.updateHealthMuse(batch.active_count, pending.items.len, total_served.*, engine);

            const has_pref = (batch.nextPrefillingSlot() != null);
            const has_dec_before_pref = batch.hasDecodingSlots();
            var did_interleaved_pref = false;
            if (initial_burst_prefill and has_pref and (!has_dec_before_pref or batch.hasShortPrefillOnly())) {
                var finished_pref: [muse_backend.MAX_BATCH_SLOTS]q38p_backend.BatchStepFinished = undefined;
                if (batch.stepPrefillBatch(engine.config.prefill_chunk, &finished_pref)) |n_fin| {
                    for (finished_pref[0..n_fin]) |fin| {
                        const job: *GenerationJob = @ptrCast(@alignCast(fin.user_ctx));
                        total_served.* += 1;
                        job.markDone(fin.outcome.stop_reason, fin.outcome.cached_prompt_tokens);
                    }
                } else |err| {
                    var active_ctxs: [muse_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                    const n_act = batch.failAllActive(&active_ctxs);
                    for (active_ctxs[0..n_act]) |ctx| {
                        const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                        total_served.* += 1;
                        failJobWithEngineError(job, err);
                    }
                    break;
                }
                // Only exit burst-prefill early when a long prompt (> short cap) is co-scheduled
                // so short prompts never HOL-block behind 32K-64K prefills, while all-short bursts
                // finish prefilling every slot before entering decode.
                const more_pref = (batch.nextPrefillingSlot() != null);
                if (batch.hasDecodingSlots() and more_pref and !batch.hasShortPrefillOnly()) {
                    initial_burst_prefill = false;
                } else if (more_pref or (batch.hasFreeSlot() and self.inbox_len_atomic.load(.acquire) > 0)) {
                    continue;
                } else {
                    initial_burst_prefill = false;
                }
            } else if (has_pref) {
                initial_burst_prefill = false;
                // Only throttle prefill chunks when another slot is actively decoding so
                // solo/all-prefilling batches retain full `prefill_chunk` speed while
                // concurrent streaming/sidecar slots (e.g. title-fork) never starve!
                const pref_budget = if (has_dec_before_pref)
                    @min(
                        engine.config.prefill_chunk,
                        if (batch.hasShortPrefillOnly())
                            muse_backend.BATCH_SHORT_PREFILL_FAST_CAP
                        else
                            muse_backend.BATCH_INTERLEAVE_PREFILL_CHUNK,
                    )
                else
                    engine.config.prefill_chunk;
                did_interleaved_pref = has_dec_before_pref;
                var finished_pref: [muse_backend.MAX_BATCH_SLOTS]q38p_backend.BatchStepFinished = undefined;
                if (batch.stepPrefillBatch(pref_budget, &finished_pref)) |n_fin| {
                    for (finished_pref[0..n_fin]) |fin| {
                        const job: *GenerationJob = @ptrCast(@alignCast(fin.user_ctx));
                        total_served.* += 1;
                        job.markDone(fin.outcome.stop_reason, fin.outcome.cached_prompt_tokens);
                    }
                } else |err| {
                    var active_ctxs: [muse_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                    const n_act = batch.failAllActive(&active_ctxs);
                    for (active_ctxs[0..n_act]) |ctx| {
                        const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                        total_served.* += 1;
                        failJobWithEngineError(job, err);
                    }
                    break;
                }
            } else {
                initial_burst_prefill = false;
            }

            if (batch.hasDecodingSlots()) {
                // When interleaving a long prefill chunk alongside active decoding slots,
                // run 2 decode steps per chunk so short sidecar streams (e.g. 200-token
                // title-fork) make steady progress and finish well within tight timeouts!
                const dec_iters: usize = if (did_interleaved_pref and batch.nextPrefillingSlot() != null) 2 else 1;
                var dec_failed = false;
                for (0..dec_iters) |_| {
                    if (!batch.hasDecodingSlots() or self.stopping.load(.acquire)) break;
                    if (self.config.test_tick_delay_ms > 0) {
                        self.io.sleep(.fromMilliseconds(@intCast(self.config.test_tick_delay_ms)), .awake) catch {};
                    }
                    var finished_buf: [muse_backend.MAX_BATCH_SLOTS]q38p_backend.BatchStepFinished = undefined;
                    if (batch.stepDecode(&finished_buf)) |n_fin| {
                        for (finished_buf[0..n_fin]) |fin| {
                            const job: *GenerationJob = @ptrCast(@alignCast(fin.user_ctx));
                            total_served.* += 1;
                            job.markDone(fin.outcome.stop_reason, fin.outcome.cached_prompt_tokens);
                        }
                    } else |err| {
                        var active_ctxs: [muse_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                        const n_act = batch.failAllActive(&active_ctxs);
                        for (active_ctxs[0..n_act]) |ctx| {
                            const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                            total_served.* += 1;
                            failJobWithEngineError(job, err);
                        }
                        dec_failed = true;
                        break;
                    }
                }
                if (dec_failed) break;
            }
        }

        self.updateHealthMuse(0, pending.items.len, total_served.*, engine);
    }

    fn makeJobEmitter(job: *GenerationJob) q38p_backend.TokenEmitter {
        var emitter: q38p_backend.TokenEmitter = .{
            .ctx = @ptrCast(job),
            .push_fn = pushJobTokenCallback,
        };
        if (@hasField(q38p_backend.TokenEmitter, "push_batch_fn")) {
            emitter.push_batch_fn = pushJobTokensBatchCallback;
        }
        return emitter;
    }

    fn buildEngineRunRequest(self: *RefractServer, job: *GenerationJob) q38p_backend.Q38pRunRequest {
        return .{
            .prompt = job.prompt,
            .preprocessed_images = job.q38p_images,
            .preencoded_images = job.q38p_preencoded,
            .muse_preencoded = job.muse_preencoded_views,
            .vision_cache = &self.vision_cache,
            .image_cache_keys = job.image_cache_keys,
            .max_new_tokens = job.max_new_tokens,
            .sampling = job.session_config.sampling,
            .eos_token_id = job.session_config.eos_token_id,
            .ignore_eos = job.session_config.ignore_eos,
            .min_tokens = job.session_config.min_tokens,
            .stop_token_ids = job.session_config.stop_token_ids,
            .return_logprobs = job.session_config.return_logprobs,
            .top_logprobs = job.session_config.top_logprobs,
            .mask = if (job.mask) |*m| m else null,
            .think_budget = job.think_budget,
            .think_open_token_id = job.think_open_token_id,
            .cancel_requested = &job.cancel_requested,
            .server_stopping = &self.stopping,
            .emitter = makeJobEmitter(job),
            .io = self.io,
            .test_tick_delay_ms = self.config.test_tick_delay_ms,
        };
    }

    fn failJobWithEngineError(job: *GenerationJob, err: anyerror) void {
        switch (err) {
            error.EmptyPrompt => job.markFailedWithStatus(.bad_request, "Prompt must contain at least one token"),
            error.ContextLengthExceeded => job.markFailedWithStatusAndCode(.bad_request, "context_length_exceeded", "This model's maximum context length was exceeded."),
            error.InvalidTokenId => job.markFailedWithStatus(.bad_request, "Prompt contains token ID out of model vocabulary range"),
            error.ImageCountMismatch, error.InvalidImageGrid, error.EmbeddingSizeMismatch => job.markFailedWithStatus(.bad_request, "Invalid multimodal image input"),
            else => job.markFailedWithStatus(.internal_server_error, "Inference failed"),
        }
    }

    fn qwen4HasShortPrefillOnly(batch: *const q4_backend.Qwen4ContinuousBatch) bool {
        var found = false;
        for (batch.slots) |sl| {
            if (sl.phase != .prefilling) continue;
            found = true;
            if (sl.req.prompt.len -| sl.prefill_off > 512) return false;
        }
        return found;
    }

    fn drainInboxToPending(
        self: *RefractServer,
        inbox_local: *std.ArrayList(*GenerationJob),
        pending: *std.ArrayList(*GenerationJob),
    ) bool {
        inbox_local.clearRetainingCapacity();
        self.worker_mutex.lockUncancelable(self.io);
        if (self.inbox.items.len > 0) {
            std.mem.swap(std.ArrayList(*GenerationJob), &self.inbox, inbox_local);
            self.inbox_len_atomic.store(0, .release);
        }
        const is_stopping = self.stopping.load(.acquire);
        self.worker_mutex.unlock(self.io);

        if (inbox_local.items.len > 0) {
            for (inbox_local.items) |job| {
                pending.append(self.allocator, job) catch {
                    job.markFailed("Out of memory queuing request");
                };
            }
            self.worker_pending_count.store(pending.items.len, .release);
        }
        return is_stopping;
    }

    /// Dedicated GPU worker thread for `Qwen4-MoE` serving:
    /// - Single-stream (`in_flight == 1`): 0 ms coalescing delay, runs on our untouched ultra-fast
    ///   `SAM + DFlash-2-Agent` + 4-slot prefix cache + `GuestScope` path!
    /// - Multi-stream burst (`in_flight >= 2` or `pending >= 2`) or mid-flight peer arrival:
    ///   seamlessly runs true continuous batched MoE decode (`B = 2..8`) + interleaved chunked prefill
    ///   over the lazy `BatchSlotPool` without evicting the main prefix cache!
    fn gpuWorkerMainQwen4(self: *RefractServer, engine: *q4_backend.Qwen4ServeEngine) void {
        var pending: std.ArrayList(*GenerationJob) = .empty;
        defer pending.deinit(self.allocator);

        var total_served: u64 = 0;

        while (true) {
            self.worker_mutex.lockUncancelable(self.io);
            while (self.inbox.items.len == 0 and pending.items.len == 0 and !self.stopping.load(.acquire)) {
                self.worker_cond.waitUncancelable(self.io, &self.worker_mutex);
            }
            if (self.inbox.items.len > 0) {
                for (self.inbox.items) |job| {
                    pending.append(self.allocator, job) catch {
                        job.markFailed("Out of memory queuing request");
                    };
                }
                self.inbox.clearRetainingCapacity();
                self.inbox_len_atomic.store(0, .release);
                self.worker_pending_count.store(pending.items.len, .release);
            }

            // Adaptive burst-coalescing window:
            // - 0.000 ms overhead for single-stream clients and exact prefix-cache hits.
            // - When a multi-stream burst is active (newly accepted peers, >=2 in-flight/pending
            //   requests, or multi-connection generation pool on a non-cached prompt), slide a short
            //   quiet window (1.0-1.2 ms quiet, 10 ms hard cap) so all concurrent prompts pack into
            //   ONE `prefillBatchSlots` sweep instead of splitting into staggered waves.
            if (!self.stopping.load(.acquire) and pending.items.len >= 1 and pending.items.len < q4_backend.MAX_BATCH_SLOTS) {
                const active_gen_reqs = self.active_gen_reqs_atomic.load(.acquire);
                const peers_init: usize = @min(
                    active_gen_reqs + self.pending_accept_handshakes.load(.acquire),
                    q4_backend.MAX_BATCH_SLOTS,
                );
                const multi_req_hint = active_gen_reqs >= 2 and
                    (pending.items.len >= 2 or
                        (pending.items[0].q38p_images.len == 0 and !engine.hasExactPrefixCacheHit(pending.items[0].prompt)));
                if (peers_init > pending.items.len or pending.items.len >= 2 or multi_req_hint) {
                    const start_ns = self.monotonicNs();
                    const hard_deadline_ns = start_ns + 10 * std.time.ns_per_ms;
                    var last_activity_ns = start_ns;
                    var max_seen_peers = peers_init;
                    while (!self.stopping.load(.acquire) and pending.items.len < q4_backend.MAX_BATCH_SLOTS) {
                        const now_ns = self.monotonicNs();
                        if (now_ns >= hard_deadline_ns) break;
                        const peers_now: usize = @min(
                            self.active_gen_reqs_atomic.load(.acquire) + self.pending_accept_handshakes.load(.acquire),
                            q4_backend.MAX_BATCH_SLOTS,
                        );
                        if (peers_now > max_seen_peers) {
                            max_seen_peers = peers_now;
                            last_activity_ns = now_ns;
                        }
                        const quiet_ns: i96 = if (pending.items.len >= 2 or peers_now >= 2)
                            1_000_000
                        else
                            400_000;
                        const quiet_deadline_ns = last_activity_ns + quiet_ns;
                        if (pending.items.len >= peers_now and now_ns >= quiet_deadline_ns) break;
                        const target_deadline_ns = if (pending.items.len < peers_now)
                            hard_deadline_ns
                        else
                            @min(quiet_deadline_ns, hard_deadline_ns);
                        const rem_ns: i64 = @intCast(@max(@as(i96, 100_000), @min(target_deadline_ns - now_ns, 250_000)));
                        self.worker_cond.waitTimeout(self.io, &self.worker_mutex, .{
                            .duration = .{ .raw = .fromNanoseconds(rem_ns), .clock = .awake },
                        }) catch {};
                        if (self.inbox.items.len > 0) {
                            for (self.inbox.items) |job| {
                                pending.append(self.allocator, job) catch {
                                    job.markFailed("Out of memory queuing request");
                                };
                            }
                            self.inbox.clearRetainingCapacity();
                            self.inbox_len_atomic.store(0, .release);
                            self.worker_pending_count.store(pending.items.len, .release);
                            last_activity_ns = self.monotonicNs();
                        }
                    }
                }
            }

            const is_stopping = self.stopping.load(.acquire);
            self.worker_mutex.unlock(self.io);

            if (is_stopping) {
                for (pending.items) |job| job.markFailed("Server shutting down");
                pending.clearRetainingCapacity();
                self.worker_pending_count.store(0, .release);
                self.updateHealthEngine(0, 0, total_served, engine);
                break;
            }

            const pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

            // Prune cancelled jobs at the front
            while (pending.items.len > 0 and pending.items[0].cancel_requested.load(.acquire)) {
                const cj = pending.orderedRemove(0);
                cj.markDone(.cancelled, 0);
                self.worker_pending_count.store(pending.items.len, .release);
            }
            if (pending.items.len == 0) {
                self.updateHealthEngine(0, 0, total_served, engine);
                continue;
            }

            // Count leading batchable (text-only) jobs in FIFO order; stop at any multimodal job.
            if (pending.items[0].q38p_images.len == 0) {
                var batchable_count: usize = 0;
                for (pending.items) |pj| {
                    if (pj.cancel_requested.load(.acquire)) continue;
                    if (pj.q38p_images.len > 0) break;
                    batchable_count += 1;
                }
                if (batchable_count >= 2) {
                    self.runQwen4ContinuousBatch(engine, &pending, &total_served, null, null);
                    continue;
                }
            }

            // Single-stream path (`B = 1` with full SAM + DFlash-2-Agent + 4-slot prefix cache + GuestScope)
            const job = pending.orderedRemove(0);
            self.worker_pending_count.store(pending.items.len, .release);

            if (job.cancel_requested.load(.acquire)) {
                job.markDone(.cancelled, 0);
                self.updateHealthEngine(0, pending.items.len, total_served, engine);
                continue;
            }

            self.updateHealthEngine(1, pending.items.len, total_served, engine);
            const run_req = self.buildEngineRunRequest(job);

            if (job.q38p_images.len > 0) {
                // Multimodal requests run serially on the main vision path
                if (engine.runRequest(run_req)) |outcome| {
                    total_served += 1;
                    job.markDone(outcome.stop_reason, outcome.cached_prompt_tokens);
                } else |err| {
                    total_served += 1;
                    failJobWithEngineError(job, err);
                }
                self.updateHealthEngine(0, pending.items.len, total_served, engine);
                continue;
            }

            const shadow_tok = if (job.shadow_prompt_tail.len > 0) self.tokenizer else null;
            const res = engine.runRequestWithPeerWatch(run_req, shadow_tok, job.shadow_prompt_tail, &self.inbox_len_atomic);
            if (res) |step_out| {
                switch (step_out) {
                    .completed => |outcome| {
                        total_served += 1;
                        job.markDone(outcome.stop_reason, outcome.cached_prompt_tokens);
                        self.updateHealthEngine(0, pending.items.len, total_served, engine);
                    },
                    .handed_over => |handover_val| {
                        var handover = handover_val;
                        self.runQwen4ContinuousBatch(engine, &pending, &total_served, &handover, job);
                    },
                }
            } else |err| {
                total_served += 1;
                failJobWithEngineError(job, err);
                self.updateHealthEngine(0, pending.items.len, total_served, engine);
            }
        }
    }

    fn runQwen4ContinuousBatch(
        self: *RefractServer,
        engine: *q4_backend.Qwen4ServeEngine,
        pending: *std.ArrayList(*GenerationJob),
        total_served: *u64,
        initial_handover: ?*q4_backend.BatchHandoverState,
        handover_job: ?*GenerationJob,
    ) void {
        var batch = q4_backend.Qwen4ContinuousBatch.init(engine);
        defer batch.deinit();
        var inbox_local: std.ArrayList(*GenerationJob) = .empty;
        defer inbox_local.deinit(self.allocator);

        if (initial_handover) |ho| {
            const hjob = handover_job.?;
            _ = batch.adoptHandover(ho, @ptrCast(hjob)) catch |err| {
                ho.deinit(self.allocator);
                total_served.* += 1;
                failJobWithEngineError(hjob, err);
                return;
            };
        }

        var initial_burst_prefill = (initial_handover == null);

        while (true) {
            const step_pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(step_pool);

            const is_stopping = self.drainInboxToPending(&inbox_local, pending);
            if (is_stopping) {
                var active_ctxs: [q4_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                const n_act = batch.failAllActive(&active_ctxs);
                for (active_ctxs[0..n_act]) |ctx| {
                    const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                    job.markFailed("Server shutting down");
                }
                for (pending.items) |pj| pj.markFailed("Server shutting down");
                pending.clearRetainingCapacity();
                self.worker_pending_count.store(0, .release);
                break;
            }

            // Admit compatible text-only jobs in FIFO order; stop at any waiting multimodal job
            // so vision requests never starve under sustained text batches.
            while (batch.hasFreeSlot() and pending.items.len > 0) {
                const front = pending.items[0];
                if (front.cancel_requested.load(.acquire)) {
                    _ = pending.orderedRemove(0);
                    self.worker_pending_count.store(pending.items.len, .release);
                    front.markDone(.cancelled, 0);
                    continue;
                }
                if (front.q38p_images.len > 0) break;
                const job = pending.orderedRemove(0);
                self.worker_pending_count.store(pending.items.len, .release);

                const run_req = self.buildEngineRunRequest(job);
                _ = batch.admitRequest(run_req, @ptrCast(job)) catch |err| {
                    total_served.* += 1;
                    failJobWithEngineError(job, err);
                    continue;
                };
            }

            if (batch.active_count == 0) break;

            self.updateHealthEngine(batch.active_count, pending.items.len, total_served.*, engine);

            // Prefill phase:
            // - Initial burst: packed multi-slot prefill (`stepPrefillBatch`) concatenates ALL
            //   admitted prompts into ONE forward pass; exits early ONLY when a long prompt (>512
            //   remaining tokens) is co-scheduled so short prompts never HOL-block behind 32K-64K
            //   prompts, while all-short bursts finish prefilling all slots before decoding.
            // - Mid-batch admission (other slots already decoding): interleave `BATCH_INTERLEAVE_PREFILL_CHUNK`
            //   tokens with multi-step decode so active streams keep crisp ITL/TTFT!
            const has_pref = (batch.nextPrefillingSlot() != null);
            const has_dec_before_pref = batch.hasDecodingSlots();
            var did_interleaved_pref = false;
            if (initial_burst_prefill and has_pref and (!has_dec_before_pref or qwen4HasShortPrefillOnly(&batch))) {
                var finished_pref: [q4_backend.MAX_BATCH_SLOTS]q4_backend.BatchStepFinished = undefined;
                if (batch.stepPrefillBatch(engine.config.prefill_chunk, &finished_pref)) |n_fin| {
                    for (finished_pref[0..n_fin]) |fin| {
                        const job: *GenerationJob = @ptrCast(@alignCast(fin.user_ctx));
                        total_served.* += 1;
                        job.markDone(fin.outcome.stop_reason, fin.outcome.cached_prompt_tokens);
                    }
                } else |err| {
                    var active_ctxs: [q4_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                    const n_act = batch.failAllActive(&active_ctxs);
                    for (active_ctxs[0..n_act]) |ctx| {
                        const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                        total_served.* += 1;
                        failJobWithEngineError(job, err);
                    }
                    break;
                }
                const more_pref = (batch.nextPrefillingSlot() != null);
                if (batch.hasDecodingSlots() and more_pref and !qwen4HasShortPrefillOnly(&batch)) {
                    initial_burst_prefill = false;
                } else if (more_pref or (batch.hasFreeSlot() and self.inbox_len_atomic.load(.acquire) > 0)) {
                    continue;
                } else {
                    initial_burst_prefill = false;
                }
            } else if (has_pref) {
                initial_burst_prefill = false;
                const pref_budget = if (has_dec_before_pref)
                    @min(engine.config.prefill_chunk, q4_backend.BATCH_INTERLEAVE_PREFILL_CHUNK)
                else
                    engine.config.prefill_chunk;
                did_interleaved_pref = has_dec_before_pref;
                var finished_pref: [q4_backend.MAX_BATCH_SLOTS]q4_backend.BatchStepFinished = undefined;
                if (batch.stepPrefillBatch(pref_budget, &finished_pref)) |n_fin| {
                    for (finished_pref[0..n_fin]) |fin| {
                        const job: *GenerationJob = @ptrCast(@alignCast(fin.user_ctx));
                        total_served.* += 1;
                        job.markDone(fin.outcome.stop_reason, fin.outcome.cached_prompt_tokens);
                    }
                } else |err| {
                    var active_ctxs: [q4_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                    const n_act = batch.failAllActive(&active_ctxs);
                    for (active_ctxs[0..n_act]) |ctx| {
                        const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                        total_served.* += 1;
                        failJobWithEngineError(job, err);
                    }
                    break;
                }
            } else {
                initial_burst_prefill = false;
            }

            if (batch.hasDecodingSlots()) {
                const dec_iters: usize = if (did_interleaved_pref and batch.nextPrefillingSlot() != null) 2 else 1;
                var dec_failed = false;
                var dstep: usize = 0;
                while (dstep < dec_iters and batch.hasDecodingSlots() and !self.stopping.load(.acquire)) : (dstep += 1) {
                    if (dstep > 0 and batch.hasFreeSlot() and self.inbox_len_atomic.load(.acquire) > 0) break;
                    if (self.config.test_tick_delay_ms > 0) {
                        self.io.sleep(.fromMilliseconds(@intCast(self.config.test_tick_delay_ms)), .awake) catch {};
                    }
                    var finished_buf: [q4_backend.MAX_BATCH_SLOTS]q4_backend.BatchStepFinished = undefined;
                    if (batch.stepDecode(&finished_buf)) |n_fin| {
                        for (finished_buf[0..n_fin]) |fin| {
                            const job: *GenerationJob = @ptrCast(@alignCast(fin.user_ctx));
                            total_served.* += 1;
                            job.markDone(fin.outcome.stop_reason, fin.outcome.cached_prompt_tokens);
                        }
                    } else |err| {
                        var active_ctxs: [q4_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                        const n_act = batch.failAllActive(&active_ctxs);
                        for (active_ctxs[0..n_act]) |ctx| {
                            const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                            total_served.* += 1;
                            failJobWithEngineError(job, err);
                        }
                        dec_failed = true;
                        break;
                    }
                }
                if (dec_failed) break;
            }
        }

        self.updateHealthEngine(0, pending.items.len, total_served.*, engine);
    }

    fn pushJobTokenCallback(ctx: *anyopaque, tok: u32, lp: ?generation.TokenLogprob) anyerror!void {
        const job: *GenerationJob = @ptrCast(@alignCast(ctx));
        try job.pushToken(tok, lp);
    }

    fn pushJobTokensBatchCallback(
        ctx: *anyopaque,
        toks: []const u32,
        lps: ?[]const generation.TokenLogprob,
    ) anyerror!void {
        const job: *GenerationJob = @ptrCast(@alignCast(ctx));
        try job.pushTokensBatch(toks, lps);
    }

    /// Dedicated GPU worker thread for `Q38P` (`Qwen3.8-27B` / `Qwen3.5`) serving:
    /// - Single-stream (`in_flight == 1`): 0 ms coalescing delay, runs on the untouched
    ///   `DFlash-2 + Suffix + MTP-1 + 4-slot prefix cache + GuestScope` fast path!
    /// - Multi-stream burst (`in_flight >= 2` or `pending >= 2`): runs true packed multi-slot
    ///   prefill + Batched Continuous Speculative Verification (`Q38pContinuousBatch`, `B = 2..8`)
    ///   over the lazy slot pool without touching the main prefix cache!
    fn gpuWorkerMainQ38p(self: *RefractServer, engine: *q38p_backend.Q38pServeEngine) void {
        if (!engine.supportsContinuousBatching()) {
            return self.gpuWorkerMainEngine(engine);
        }

        var pending: std.ArrayList(*GenerationJob) = .empty;
        defer pending.deinit(self.allocator);

        var total_served: u64 = 0;

        while (true) {
            self.worker_mutex.lockUncancelable(self.io);
            while (self.inbox.items.len == 0 and pending.items.len == 0 and !self.stopping.load(.acquire)) {
                self.worker_cond.waitUncancelable(self.io, &self.worker_mutex);
            }
            if (self.inbox.items.len > 0) {
                for (self.inbox.items) |job| {
                    pending.append(self.allocator, job) catch {
                        job.markFailed("Out of memory queuing request");
                    };
                }
                self.inbox.clearRetainingCapacity();
                self.inbox_len_atomic.store(0, .release);
                self.worker_pending_count.store(pending.items.len, .release);
            }

            // Adaptive burst-coalescing window (0.000 ms for single-stream & exact prefix cache hits).
            if (!self.stopping.load(.acquire) and pending.items.len >= 1 and pending.items.len < q38p_backend.MAX_BATCH_SLOTS) {
                const active_gen_reqs = self.active_gen_reqs_atomic.load(.acquire);
                const peers_init: usize = @min(
                    active_gen_reqs + self.pending_accept_handshakes.load(.acquire),
                    q38p_backend.MAX_BATCH_SLOTS,
                );
                const multi_req_hint = active_gen_reqs >= 2 and
                    (pending.items.len >= 2 or
                        (pending.items[0].q38p_images.len == 0 and !engine.hasExactPrefixCacheHit(pending.items[0].prompt)));
                if (peers_init > pending.items.len or pending.items.len >= 2 or multi_req_hint) {
                    const start_ns = self.monotonicNs();
                    const hard_deadline_ns = start_ns + 10 * std.time.ns_per_ms;
                    var last_activity_ns = start_ns;
                    var max_seen_peers = peers_init;
                    while (!self.stopping.load(.acquire) and pending.items.len < q38p_backend.MAX_BATCH_SLOTS) {
                        const now_ns = self.monotonicNs();
                        if (now_ns >= hard_deadline_ns) break;
                        const peers_now: usize = @min(
                            self.active_gen_reqs_atomic.load(.acquire) + self.pending_accept_handshakes.load(.acquire),
                            q38p_backend.MAX_BATCH_SLOTS,
                        );
                        if (peers_now > max_seen_peers) {
                            max_seen_peers = peers_now;
                            last_activity_ns = now_ns;
                        }
                        const quiet_ns: i96 = if (pending.items.len >= 2 or peers_now >= 2)
                            1_000_000
                        else
                            400_000;
                        const quiet_deadline_ns = last_activity_ns + quiet_ns;
                        if (pending.items.len >= peers_now and now_ns >= quiet_deadline_ns) break;
                        const target_deadline_ns = if (pending.items.len < peers_now)
                            hard_deadline_ns
                        else
                            @min(quiet_deadline_ns, hard_deadline_ns);
                        const rem_ns: i64 = @intCast(@max(@as(i96, 100_000), @min(target_deadline_ns - now_ns, 250_000)));
                        self.worker_cond.waitTimeout(self.io, &self.worker_mutex, .{
                            .duration = .{ .raw = .fromNanoseconds(rem_ns), .clock = .awake },
                        }) catch {};
                        if (self.inbox.items.len > 0) {
                            for (self.inbox.items) |job| {
                                pending.append(self.allocator, job) catch {
                                    job.markFailed("Out of memory queuing request");
                                };
                            }
                            self.inbox.clearRetainingCapacity();
                            self.inbox_len_atomic.store(0, .release);
                            self.worker_pending_count.store(pending.items.len, .release);
                            last_activity_ns = self.monotonicNs();
                        }
                    }
                }
            }

            const is_stopping = self.stopping.load(.acquire);
            self.worker_mutex.unlock(self.io);

            if (is_stopping) {
                for (pending.items) |job| job.markFailed("Server shutting down");
                pending.clearRetainingCapacity();
                self.worker_pending_count.store(0, .release);
                self.updateHealthEngine(0, 0, total_served, engine);
                break;
            }

            const pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

            while (pending.items.len > 0 and pending.items[0].cancel_requested.load(.acquire)) {
                const cj = pending.orderedRemove(0);
                cj.markDone(.cancelled, 0);
                self.worker_pending_count.store(pending.items.len, .release);
            }
            if (pending.items.len == 0) {
                self.updateHealthEngine(0, 0, total_served, engine);
                continue;
            }

            if (pending.items[0].q38p_images.len == 0) {
                var batchable_count: usize = 0;
                for (pending.items) |pj| {
                    if (pj.cancel_requested.load(.acquire)) continue;
                    if (pj.q38p_images.len > 0) break;
                    batchable_count += 1;
                }
                if (batchable_count >= 2) {
                    self.runQ38pContinuousBatch(engine, &pending, &total_served, null, null);
                    continue;
                }
            }

            // Single-stream fast path (`B = 1`) with mid-flight handover when a concurrent peer arrives!
            const job = pending.orderedRemove(0);
            self.worker_pending_count.store(pending.items.len, .release);

            if (job.cancel_requested.load(.acquire)) {
                job.markDone(.cancelled, 0);
                self.updateHealthEngine(0, pending.items.len, total_served, engine);
                continue;
            }

            self.updateHealthEngine(1, pending.items.len, total_served, engine);
            const run_req = self.buildEngineRunRequest(job);
            if (!engine.supportsContinuousBatching() or job.q38p_images.len > 0) {
                if (engine.runRequest(run_req)) |outcome| {
                    total_served += 1;
                    job.markDone(outcome.stop_reason, outcome.cached_prompt_tokens);
                } else |err| {
                    total_served += 1;
                    failJobWithEngineError(job, err);
                }
                self.updateHealthEngine(0, pending.items.len, total_served, engine);
                continue;
            }

            if (engine.runRequestWithPeerWatch(run_req, &self.inbox_len_atomic)) |step_out| {
                switch (step_out) {
                    .completed => |outcome| {
                        total_served += 1;
                        job.markDone(outcome.stop_reason, outcome.cached_prompt_tokens);
                        self.updateHealthEngine(0, pending.items.len, total_served, engine);
                    },
                    .handed_over => |handover_val| {
                        var handover = handover_val;
                        self.runQ38pContinuousBatch(engine, &pending, &total_served, &handover, job);
                    },
                }
            } else |err| {
                total_served += 1;
                failJobWithEngineError(job, err);
                self.updateHealthEngine(0, pending.items.len, total_served, engine);
            }
        }
    }

    fn runQ38pContinuousBatch(
        self: *RefractServer,
        engine: *q38p_backend.Q38pServeEngine,
        pending: *std.ArrayList(*GenerationJob),
        total_served: *u64,
        initial_handover: ?*q38p_backend.Q38pServeEngine.Q38pBatchHandoverState,
        handover_job: ?*GenerationJob,
    ) void {
        var batch = q38p_backend.Q38pContinuousBatch.init(engine) catch |err| {
            if (initial_handover) |ho| {
                ho.deinit(self.allocator);
                total_served.* += 1;
                failJobWithEngineError(handover_job.?, err);
            } else if (pending.items.len > 0) {
                const job = pending.orderedRemove(0);
                self.worker_pending_count.store(pending.items.len, .release);
                total_served.* += 1;
                failJobWithEngineError(job, err);
            }
            return;
        };
        defer batch.deinit();
        var inbox_local: std.ArrayList(*GenerationJob) = .empty;
        defer inbox_local.deinit(self.allocator);

        if (initial_handover) |ho| {
            const hjob = handover_job.?;
            _ = batch.adoptHandover(ho, @ptrCast(hjob)) catch |err| {
                ho.deinit(self.allocator);
                total_served.* += 1;
                failJobWithEngineError(hjob, err);
                return;
            };
        }

        var initial_burst_prefill = (initial_handover == null);

        while (true) {
            const step_pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(step_pool);

            const is_stopping = self.drainInboxToPending(&inbox_local, pending);
            if (is_stopping) {
                var active_ctxs: [q38p_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                const n_act = batch.failAllActive(&active_ctxs);
                for (active_ctxs[0..n_act]) |ctx| {
                    const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                    job.markFailed("Server shutting down");
                }
                for (pending.items) |pj| pj.markFailed("Server shutting down");
                pending.clearRetainingCapacity();
                self.worker_pending_count.store(0, .release);
                break;
            }

            // Admit text-only jobs in FIFO order; stop at any waiting multimodal job so vision
            // requests never starve under sustained text traffic.
            while (batch.hasFreeSlot() and pending.items.len > 0) {
                const front = pending.items[0];
                if (front.cancel_requested.load(.acquire)) {
                    _ = pending.orderedRemove(0);
                    self.worker_pending_count.store(pending.items.len, .release);
                    front.markDone(.cancelled, 0);
                    continue;
                }
                if (front.q38p_images.len > 0) break;
                const job = pending.orderedRemove(0);
                self.worker_pending_count.store(pending.items.len, .release);

                const run_req = self.buildEngineRunRequest(job);
                _ = batch.admitRequest(run_req, @ptrCast(job)) catch |err| {
                    total_served.* += 1;
                    failJobWithEngineError(job, err);
                    continue;
                };
            }

            if (batch.active_count == 0) break;

            self.updateHealthEngine(batch.active_count, pending.items.len, total_served.*, engine);

            const has_pref = (batch.nextPrefillingSlot() != null);
            const had_decoders_before_pref = batch.hasDecodingSlots();
            var did_interleaved_prefill = false;
            if (initial_burst_prefill and has_pref and (!had_decoders_before_pref or batch.hasShortPrefillOnly())) {
                var finished_pref: [q38p_backend.MAX_BATCH_SLOTS]q38p_backend.BatchStepFinished = undefined;
                if (batch.stepPrefillBatch(engine.config.prefill_chunk_tokens, &finished_pref)) |n_fin| {
                    for (finished_pref[0..n_fin]) |fin| {
                        const job: *GenerationJob = @ptrCast(@alignCast(fin.user_ctx));
                        total_served.* += 1;
                        job.markDone(fin.outcome.stop_reason, fin.outcome.cached_prompt_tokens);
                    }
                } else |err| {
                    var active_ctxs: [q38p_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                    const n_act = batch.failAllActive(&active_ctxs);
                    for (active_ctxs[0..n_act]) |ctx| {
                        const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                        total_served.* += 1;
                        failJobWithEngineError(job, err);
                    }
                    break;
                }
                // Only exit burst-prefill early when a long prompt (> short cap) is co-scheduled
                // so short prompts never HOL-block behind 32K-64K prefills, while all-short bursts
                // finish prefilling every slot before entering decode.
                const more_pref = (batch.nextPrefillingSlot() != null);
                if (batch.hasDecodingSlots() and more_pref and !batch.hasShortPrefillOnly()) {
                    initial_burst_prefill = false;
                } else if (more_pref or (batch.hasFreeSlot() and self.inbox_len_atomic.load(.acquire) > 0)) {
                    continue;
                } else {
                    initial_burst_prefill = false;
                }
            } else if (has_pref) {
                initial_burst_prefill = false;
                const pref_budget = if (had_decoders_before_pref)
                    (if (batch.hasShortPrefillOnly())
                        q38p_backend.BATCH_SHORT_PREFILL_FAST_CAP
                    else
                        q38p_backend.BATCH_INTERLEAVE_PREFILL_CHUNK)
                else
                    engine.config.prefill_chunk_tokens;
                did_interleaved_prefill = had_decoders_before_pref;
                var finished_pref: [q38p_backend.MAX_BATCH_SLOTS]q38p_backend.BatchStepFinished = undefined;
                if (batch.stepPrefillBatch(pref_budget, &finished_pref)) |n_fin| {
                    for (finished_pref[0..n_fin]) |fin| {
                        const job: *GenerationJob = @ptrCast(@alignCast(fin.user_ctx));
                        total_served.* += 1;
                        job.markDone(fin.outcome.stop_reason, fin.outcome.cached_prompt_tokens);
                    }
                } else |err| {
                    var active_ctxs: [q38p_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                    const n_act = batch.failAllActive(&active_ctxs);
                    for (active_ctxs[0..n_act]) |ctx| {
                        const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                        total_served.* += 1;
                        failJobWithEngineError(job, err);
                    }
                    break;
                }
            } else {
                initial_burst_prefill = false;
            }

            if (batch.hasDecodingSlots()) {
                // Prevent long concurrent prefills (e.g. 5K+ tool output) from starving active
                // streaming decoders (e.g. `title-fork` on a 15s deadline) by granting a small
                // multi-step decode burst after each interleaved prefill chunk.
                const decode_burst: usize = if (did_interleaved_prefill and batch.nextPrefillingSlot() != null)
                    q38p_backend.BATCH_INTERLEAVE_DECODE_STEPS
                else
                    1;
                var decode_err = false;
                var dstep: usize = 0;
                while (dstep < decode_burst and batch.hasDecodingSlots() and !self.stopping.load(.acquire)) : (dstep += 1) {
                    if (dstep > 0 and batch.hasFreeSlot() and self.inbox_len_atomic.load(.acquire) > 0) break;
                    if (self.config.test_tick_delay_ms > 0) {
                        self.io.sleep(.fromMilliseconds(@intCast(self.config.test_tick_delay_ms)), .awake) catch {};
                    }
                    var finished_buf: [q38p_backend.MAX_BATCH_SLOTS]q38p_backend.BatchStepFinished = undefined;
                    if (batch.stepDecode(&finished_buf)) |n_fin| {
                        for (finished_buf[0..n_fin]) |fin| {
                            const job: *GenerationJob = @ptrCast(@alignCast(fin.user_ctx));
                            total_served.* += 1;
                            job.markDone(fin.outcome.stop_reason, fin.outcome.cached_prompt_tokens);
                        }
                    } else |err| {
                        var active_ctxs: [q38p_backend.MAX_BATCH_SLOTS]*anyopaque = undefined;
                        const n_act = batch.failAllActive(&active_ctxs);
                        for (active_ctxs[0..n_act]) |ctx| {
                            const job: *GenerationJob = @ptrCast(@alignCast(ctx));
                            total_served.* += 1;
                            failJobWithEngineError(job, err);
                        }
                        decode_err = true;
                        break;
                    }
                }
                if (decode_err) break;
            }
        }

        self.updateHealthEngine(0, pending.items.len, total_served.*, engine);
    }

    /// Dedicated single GPU worker thread for `Q38P` (`Qwen3.8`/`Qwen3.5`) fallback (vanilla/coarse modes).
    fn gpuWorkerMainEngine(self: *RefractServer, engine: anytype) void {
        var pending: std.ArrayList(*GenerationJob) = .empty;
        defer pending.deinit(self.allocator);
        var inbox_local: std.ArrayList(*GenerationJob) = .empty;
        defer inbox_local.deinit(self.allocator);

        var total_served: u64 = 0;

        while (true) {
            inbox_local.clearRetainingCapacity();
            self.worker_mutex.lockUncancelable(self.io);
            while (self.inbox.items.len == 0 and pending.items.len == 0 and !self.stopping.load(.acquire)) {
                self.worker_cond.waitUncancelable(self.io, &self.worker_mutex);
            }
            if (self.inbox.items.len > 0) {
                std.mem.swap(std.ArrayList(*GenerationJob), &self.inbox, &inbox_local);
                self.inbox_len_atomic.store(0, .release);
            }
            const is_stopping = self.stopping.load(.acquire);
            self.worker_mutex.unlock(self.io);

            if (inbox_local.items.len > 0) {
                for (inbox_local.items) |job| {
                    pending.append(self.allocator, job) catch {
                        job.markFailed("Out of memory queuing request");
                    };
                }
                self.worker_pending_count.store(pending.items.len, .release);
            }

            if (is_stopping) {
                for (pending.items) |job| job.markFailed("Server shutting down");
                pending.clearRetainingCapacity();
                self.worker_pending_count.store(0, .release);
                self.updateHealthEngine(0, 0, total_served, engine);
                break;
            }

            const pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

            if (pending.items.len == 0) continue;

            const job = pending.orderedRemove(0);
            self.worker_pending_count.store(pending.items.len, .release);

            if (job.cancel_requested.load(.acquire)) {
                job.markDone(.cancelled, 0);
                self.updateHealthEngine(0, pending.items.len, total_served, engine);
                continue;
            }

            self.updateHealthEngine(1, pending.items.len, total_served, engine);

            const run_req = self.buildEngineRunRequest(job);
            const res = if (@TypeOf(engine) == *q4_backend.Qwen4ServeEngine and job.shadow_prompt_tail.len > 0)
                engine.runRequestWithShadow(run_req, self.tokenizer, job.shadow_prompt_tail)
            else
                engine.runRequest(run_req);

            if (res) |outcome| {
                total_served += 1;
                job.markDone(outcome.stop_reason, outcome.cached_prompt_tokens);
            } else |err| {
                total_served += 1;
                failJobWithEngineError(job, err);
            }

            self.updateHealthEngine(0, pending.items.len, total_served, engine);
        }
    }

    fn updateHealthEngine(
        self: *RefractServer,
        active_count: usize,
        queued_pending: usize,
        total_served: u64,
        engine: anytype,
    ) void {
        const st = engine.statsSnapshot();
        self.stats_mutex.lockUncancelable(self.io);
        defer self.stats_mutex.unlock(self.io);
        self.health = .{
            .active_requests = active_count,
            .queued_requests = queued_pending,
            .prefix_cache_entries = st.cached_prefix_slots,
            .prefix_cache_hits = st.prefix_reuse_hits,
            .prefix_cache_misses = st.prefix_reuse_misses,
            .prefix_cache_evictions = 0,
            .prefix_cache_gpu_bytes = 0,
            .cached_prompt_tokens = st.total_cached_prompt_tokens,
            .total_requests_served = total_served,
            .spec_proposed = st.total_spec_proposed,
            .spec_accepted = st.total_spec_accepted,
            .guest_requests = st.guest_requests_served,
        };
    }

    /// Dedicated single GPU worker thread running continuous batching over
    /// `ConcurrentScheduler` (`ExecutionMode.batched_nax`) + `CoarsePrefixCache`.
    fn gpuWorkerMainRfrt(
        self: *RefractServer,
        kernels: *const metal.PhotonKernelLib,
        weights: *const metal.MetalPhotonWeights,
        meta_stride: usize,
    ) void {
        const exec_mode: scheduler_mod.ExecutionMode = if ((weights.config.num_levels == 1 and
            weights.config.d_0_enc != weights.config.d0Dec()) or weights.config.isHeterogeneous())
            .batched_command_buffer
        else
            .batched_nax;

        var owned_int8_lib: ?metal.int8_kernels.Int8KernelLib = if (self.config.borrowed_int8_kernels == null and
            (weights.precision.isQuantizedI8() or weights.has_hint8_weights))
            (metal.int8_kernels.Int8KernelLib.init(self.device) catch {
                self.stopping.store(true, .release);
                self.failAllPending("Failed to initialize Metal INT8 kernel library");
                return;
            })
        else
            null;
        defer if (owned_int8_lib) |*ik| ik.deinit();

        const effective_int8_kernels: ?*const metal.int8_kernels.Int8KernelLib = self.config.borrowed_int8_kernels orelse
            if (owned_int8_lib) |*ik| ik else null;

        var sched = scheduler_mod.ConcurrentScheduler.init(
            self.allocator,
            self.device,
            kernels,
            weights,
            .{
                .max_concurrency = self.config.max_concurrency,
                .max_budget_bytes = self.config.max_gpu_budget_bytes,
                .execution_mode = exec_mode,
                .queue_on_backpressure = false,
                .kv_precision = self.config.kv_precision,
                .borrowed_int8_kernels = effective_int8_kernels,
                .fused_greedy_steps = 1,
                .prefill_chunk_tokens = self.config.prefill_chunk_tokens,
            },
        ) catch {
            self.stopping.store(true, .release);
            self.failAllPending("Failed to initialize Metal GPU scheduler");
            return;
        };
        defer sched.deinit();

        var prefix_cache = prefix_cache_mod.CoarsePrefixCache.init(self.allocator, self.config.prefix_cache);
        defer prefix_cache.deinit();

        var pending: std.ArrayList(*GenerationJob) = .empty;
        defer pending.deinit(self.allocator);

        var active: std.ArrayList(*GenerationJob) = .empty;
        defer active.deinit(self.allocator);

        var total_served: u64 = 0;

        while (true) {
            self.worker_mutex.lockUncancelable(self.io);
            while (self.inbox.items.len == 0 and pending.items.len == 0 and active.items.len == 0 and !self.stopping.load(.acquire)) {
                self.worker_cond.waitUncancelable(self.io, &self.worker_mutex);
            }
            if (self.inbox.items.len > 0) {
                for (self.inbox.items) |job| {
                    pending.append(self.allocator, job) catch {
                        job.markFailed("Out of memory queuing request");
                    };
                }
                self.inbox.clearRetainingCapacity();
                self.inbox_len_atomic.store(0, .release);
                self.worker_pending_count.store(pending.items.len, .release);
            }
            const is_stopping = self.stopping.load(.acquire);
            self.worker_mutex.unlock(self.io);

            if (is_stopping) {
                for (pending.items) |job| job.markFailed("Server shutting down");
                pending.clearRetainingCapacity();
                self.worker_pending_count.store(0, .release);
                for (active.items) |job| {
                    if (job.sched_id) |sid| {
                        sched.cancel(sid) catch {};
                        sched.removeFinished(sid);
                    }
                    job.markDone(.cancelled, job.cached_prompt_tokens);
                }
                active.clearRetainingCapacity();
                self.updateHealth(&sched, &prefix_cache, 0, total_served);
                break;
            }

            const pool = metal.c_abi.refract_metal_autorelease_pool_push();
            defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

            while (pending.items.len > 0) {
                if (sched.activeCount() >= self.config.max_concurrency) break;
                const job = pending.items[0];
                if (job.cancel_requested.load(.acquire)) {
                    _ = pending.orderedRemove(0);
                    self.worker_pending_count.store(pending.items.len, .release);
                    job.markDone(.cancelled, 0);
                    continue;
                }

                const is_multimodal = job.multimodal_segments.len > 0;
                const allow_prefix_cache = !is_multimodal and !weights.config.hasAnyGdnLayer();
                const need_idx_k = blk: {
                    const k = job.session_config.sparse_recall_top_k_override orelse weights.config.sparse_recall_top_k;
                    break :blk k > 0;
                };
                const match_opt = if (allow_prefix_cache)
                    prefix_cache.matchLongestAligned(job.prompt, meta_stride, self.config.kv_precision, need_idx_k)
                else
                    null;

                // Dynamic unified-memory LRU prefix-cache eviction (zero-alloc): reclaim GPU buffers
                // from unused snapshots BEFORE memory-budget rejection. Active unstarted prefills are
                // already refcount-pinned (`pin_count > 0`, always skipped by `evictOldestExcept`),
                // and `exclude_prefix_id` protects the snapshot matched for this request.
                const exclude_prefix_id: ?u64 = if (match_opt) |m| m.entry_id else null;

                const est_dtype: core.DType = if (self.config.kv_precision == .i8) .i8 else .f32;
                const req_est_opt = scheduler_mod.SessionMemoryEstimate.estimate(&weights.config, job.session_config, est_dtype) catch null;
                if (req_est_opt) |est| {
                    while (sched.budget.reserved_bytes + prefix_cache.total_gpu_bytes + est.admission_peak_bytes > sched.budget.max_budget_bytes) {
                        if (!prefix_cache.evictOldestExcept(exclude_prefix_id)) break;
                    }
                }

                const should_capture = allow_prefix_cache and job.prompt.len >= meta_stride and
                    (match_opt == null or (job.prompt.len / meta_stride) * meta_stride > match_opt.?.matched_tokens);

                const spec = scheduler_mod.RequestSpec{
                    .prompt = job.prompt,
                    .max_new_tokens = job.max_new_tokens,
                    .session_config = job.session_config,
                    .logit_processor = if (job.mask) |*m| m.logitProcessor() else null,
                    .prefix_snapshot = if (match_opt) |m| m.snapshot else null,
                    .prefix_match_len = if (match_opt) |m| m.matched_tokens else 0,
                    .capture_prefix_out = if (should_capture) &job.captured_snapshot else null,
                    .multimodal_segments = if (is_multimodal) job.multimodal_segments else null,
                };

                var submit_res = sched.submit(spec);
                while (submit_res == error.MemoryBudgetExceeded and prefix_cache.evictOldestExcept(exclude_prefix_id)) {
                    submit_res = sched.submit(spec);
                }
                const sid = submit_res catch |err| {
                    if (err == error.MemoryBudgetExceeded and active.items.len > 0) {
                        break;
                    }
                    _ = pending.orderedRemove(0);
                    self.worker_pending_count.store(pending.items.len, .release);
                    const fail_status: http.Status = if (err == error.MemoryBudgetExceeded) .service_unavailable else .internal_server_error;
                    job.markFailedWithStatus(fail_status, "GPU memory budget or session admission failed");
                    continue;
                };

                _ = pending.orderedRemove(0);
                self.worker_pending_count.store(pending.items.len, .release);
                job.sched_id = sid;
                if (match_opt) |m| {
                    prefix_cache.pin(m.entry_id);
                    job.pinned_prefix_id = m.entry_id;
                }

                // Enqueue into `active` without blocking on monolithic prefill so `sched.stepTick()`
                // interleaves chunked prefill cleanly with any active decoding streams!
                active.append(self.allocator, job) catch {
                    if (job.pinned_prefix_id) |pid| {
                        prefix_cache.unpin(pid);
                        job.pinned_prefix_id = null;
                    }
                    sched.cancel(sid) catch {};
                    sched.removeFinished(sid);
                    job.markFailed("Out of memory tracking active job");
                };
            }

            var a_idx: usize = 0;
            while (a_idx < active.items.len) {
                const job = active.items[a_idx];
                if (job.cancel_requested.load(.acquire)) {
                    if (job.pinned_prefix_id) |pid| {
                        prefix_cache.unpin(pid);
                        job.pinned_prefix_id = null;
                    }
                    if (job.sched_id) |sid| {
                        sched.cancel(sid) catch {};
                        sched.removeFinished(sid);
                    }
                    _ = active.swapRemove(a_idx);
                    total_served += 1;
                    job.markDone(.cancelled, job.cached_prompt_tokens);
                } else {
                    a_idx += 1;
                }
            }

            if (active.items.len > 0) {
                if (self.config.test_tick_delay_ms > 0) {
                    self.io.sleep(.fromMilliseconds(@intCast(self.config.test_tick_delay_ms)), .awake) catch {};
                }
                _ = sched.stepTick() catch {
                    for (active.items) |job| {
                        if (job.pinned_prefix_id) |pid| {
                            prefix_cache.unpin(pid);
                            job.pinned_prefix_id = null;
                        }
                        if (job.sched_id) |sid| {
                            sched.cancel(sid) catch {};
                            sched.removeFinished(sid);
                        }
                        job.markFailed("GPU prefill or decode step failed");
                    }
                    active.clearRetainingCapacity();
                };

                var j_idx: usize = 0;
                while (j_idx < active.items.len) {
                    const job = active.items[j_idx];
                    const sid = job.sched_id.?;
                    if (job.captured_snapshot) |snap| {
                        job.captured_snapshot = null;
                        prefix_cache.insert(snap) catch {};
                    }
                    const tick_st = sched.requestTickState(sid) catch scheduler_mod.ConcurrentScheduler.RequestTickState{
                        .status = .completed,
                        .stop_reason = .max_tokens,
                        .cached_prompt_tokens = job.cached_prompt_tokens,
                        .emitted_tokens = &.{},
                        .emitted_logprobs = &.{},
                    };
                    job.cached_prompt_tokens = tick_st.cached_prompt_tokens;

                    const toks = tick_st.emitted_tokens;
                    const lps = tick_st.emitted_logprobs;
                    if (job.emitted_pushed < toks.len) {
                        const new_toks = toks[job.emitted_pushed..];
                        const new_lps = if (job.emitted_pushed < lps.len)
                            lps[job.emitted_pushed..@min(lps.len, toks.len)]
                        else
                            &[_]?generation.TokenLogprob{};
                        job.pushTokensBatchOptLps(new_toks, new_lps) catch {};
                        job.emitted_pushed = toks.len;
                    }

                    if (tick_st.status != .prefilling) {
                        if (job.pinned_prefix_id) |pid| {
                            prefix_cache.unpin(pid);
                            job.pinned_prefix_id = null;
                        }
                    }
                    if (tick_st.status == .completed or tick_st.status == .cancelled) {
                        const reason = tick_st.stop_reason orelse .max_tokens;
                        sched.removeFinished(sid);
                        _ = active.swapRemove(j_idx);
                        total_served += 1;
                        job.markDone(reason, job.cached_prompt_tokens);
                    } else {
                        j_idx += 1;
                    }
                }
            }

            self.updateHealth(&sched, &prefix_cache, pending.items.len, total_served);
        }
    }

    fn failAllPending(self: *RefractServer, msg: []const u8) void {
        self.worker_mutex.lockUncancelable(self.io);
        defer self.worker_mutex.unlock(self.io);
        for (self.inbox.items) |job| job.markFailed(msg);
        self.inbox.clearRetainingCapacity();
        self.worker_pending_count.store(0, .release);
    }

    fn updateHealth(
        self: *RefractServer,
        sched: *const scheduler_mod.ConcurrentScheduler,
        cache: *const prefix_cache_mod.CoarsePrefixCache,
        queued_pending: usize,
        total_served: u64,
    ) void {
        const cs = cache.stats();
        self.stats_mutex.lockUncancelable(self.io);
        defer self.stats_mutex.unlock(self.io);
        self.health = .{
            .active_requests = sched.activeCount(),
            .queued_requests = queued_pending + sched.queuedCount(),
            .prefix_cache_entries = cs.entries,
            .prefix_cache_hits = cs.hits,
            .prefix_cache_misses = cs.misses,
            .prefix_cache_evictions = cs.evictions,
            .prefix_cache_gpu_bytes = cs.gpu_bytes,
            .cached_prompt_tokens = cs.cached_prompt_tokens,
            .total_requests_served = total_served,
        };
    }
};

/// Fast SIMD-accelerated O(N) pre-scanner that enforces `max_depth` on JSON container
/// nesting (`{`, `[`) before invoking recursive JSON parsing.
pub fn validateJsonDepth(bytes: []const u8, max_depth: usize) bool {
    const V16 = @Vector(16, u8);
    const v_quote: V16 = @splat('"');
    const v_bslash: V16 = @splat('\\');
    const v_lbrace: V16 = @splat('{');
    const v_rbrace: V16 = @splat('}');
    const v_lbrack: V16 = @splat('[');
    const v_rbrack: V16 = @splat(']');

    var depth: usize = 0;
    var in_string = false;
    var escaped = false;
    var i: usize = 0;
    while (i < bytes.len) {
        if (in_string) {
            if (!escaped) {
                while (i + 16 <= bytes.len) {
                    const chunk: V16 = bytes[i..][0..16].*;
                    const special = (chunk == v_quote) | (chunk == v_bslash);
                    const mask: u16 = @bitCast(special);
                    if (mask == 0) {
                        i += 16;
                        continue;
                    }
                    i += @ctz(mask);
                    break;
                }
                if (i >= bytes.len) break;
            }
            const b = bytes[i];
            i += 1;
            if (escaped) {
                escaped = false;
            } else if (b == '\\') {
                escaped = true;
            } else if (b == '"') {
                in_string = false;
            }
            continue;
        }
        while (i + 16 <= bytes.len) {
            const chunk: V16 = bytes[i..][0..16].*;
            const special = (chunk == v_quote) | (chunk == v_lbrace) | (chunk == v_rbrace) |
                (chunk == v_lbrack) | (chunk == v_rbrack);
            const mask: u16 = @bitCast(special);
            if (mask == 0) {
                i += 16;
                continue;
            }
            i += @ctz(mask);
            break;
        }
        if (i >= bytes.len) break;
        const b = bytes[i];
        i += 1;
        switch (b) {
            '"' => in_string = true,
            '{', '[' => {
                depth += 1;
                if (depth > max_depth) return false;
            },
            '}', ']' => {
                if (depth > 0) depth -= 1;
            },
            else => {},
        }
    }
    return true;
}

/// Truncates `s` to at most `max_bytes` strictly on a valid UTF-8 codepoint boundary.
pub fn truncateUtf8Boundary(s: []const u8, max_bytes: usize) []const u8 {
    if (s.len <= max_bytes) return s;
    var end = max_bytes;
    while (end > 0 and (s[end] & 0xC0) == 0x80) : (end -= 1) {}
    return s[0..end];
}

fn dupParsedToolCall(allocator: std.mem.Allocator, tc: tool_parser.ParsedToolCall) !tool_parser.ParsedToolCall {
    const id = try allocator.dupe(u8, tc.id);
    errdefer allocator.free(id);
    const name = try allocator.dupe(u8, tc.name);
    errdefer allocator.free(name);
    const args = try allocator.dupe(u8, tc.arguments);
    return .{ .id = id, .name = name, .arguments = args };
}

pub fn parseChatMessages(arena: std.mem.Allocator, obj: std.json.ObjectMap) ![]template.ChatMessage {
    const mv = obj.get("messages") orelse return error.MissingMessages;
    const arr = switch (mv) {
        .array => |a| a,
        else => return error.InvalidMessages,
    };

    var out = try arena.alloc(template.ChatMessage, arr.items.len);
    for (arr.items, 0..) |item, i| {
        const mobj = switch (item) {
            .object => |o| o,
            else => return error.InvalidMessages,
        };
        const role_v = mobj.get("role") orelse return error.InvalidMessages;
        const role_str = switch (role_v) {
            .string => |s| s,
            else => return error.InvalidMessages,
        };
        const role = try template.Role.parse(role_str);

        var content: []const u8 = "";
        var parts: []template.ContentPart = &.{};
        if (mobj.get("content")) |cv| {
            switch (cv) {
                .null => {},
                .string => |s| content = s,
                .array => |carr| {
                    var plist: std.ArrayList(template.ContentPart) = .empty;
                    for (carr.items) |part_v| {
                        if (part_v == .string) {
                            try plist.append(arena, .{ .text = part_v.string });
                            continue;
                        }
                        const pobj = switch (part_v) {
                            .object => |o| o,
                            else => return error.InvalidMessages,
                        };
                        const ptype: []const u8 = if (pobj.get("type")) |tv| switch (tv) {
                            .string => |s| s,
                            else => return error.InvalidMessages,
                        } else "";
                        if (std.mem.eql(u8, ptype, "text") or std.mem.eql(u8, ptype, "input_text") or ptype.len == 0) {
                            const tv = pobj.get("text") orelse return error.InvalidMessages;
                            if (tv != .string) return error.InvalidMessages;
                            try plist.append(arena, .{ .text = tv.string });
                        } else if (std.mem.eql(u8, ptype, "image_url") or std.mem.eql(u8, ptype, "image") or std.mem.eql(u8, ptype, "input_image")) {
                            const iv = pobj.get("image_url") orelse return error.InvalidMessages;
                            const uri: []const u8 = switch (iv) {
                                .string => |s| s,
                                .object => |io_obj| blk: {
                                    const uv = io_obj.get("url") orelse return error.InvalidMessages;
                                    if (uv != .string) return error.InvalidMessages;
                                    break :blk uv.string;
                                },
                                else => return error.InvalidMessages,
                            };
                            try plist.append(arena, .{ .image_url = uri });
                        }
                    }
                    parts = try plist.toOwnedSlice(arena);
                },
                else => return error.InvalidMessages,
            }
        }

        var tcalls: []template.ToolCall = &.{};
        if (mobj.get("tool_calls")) |tcv| {
            if (tcv == .array) {
                var tlist: std.ArrayList(template.ToolCall) = .empty;
                for (tcv.array.items) |tc_item| {
                    const tc_obj = switch (tc_item) {
                        .object => |o| o,
                        else => return error.InvalidMessages,
                    };
                    const fn_obj = switch (tc_obj.get("function") orelse return error.InvalidMessages) {
                        .object => |o| o,
                        else => return error.InvalidMessages,
                    };
                    const fn_name = switch (fn_obj.get("name") orelse return error.InvalidMessages) {
                        .string => |s| s,
                        else => return error.InvalidMessages,
                    };
                    var args_str: []const u8 = "{}";
                    if (fn_obj.get("arguments")) |av| {
                        switch (av) {
                            .string => |s| args_str = s,
                            else => {
                                var abuf: std.ArrayList(u8) = .empty;
                                try tool_parser.serializeJsonValue(&abuf, arena, av);
                                args_str = try abuf.toOwnedSlice(arena);
                            },
                        }
                    }
                    const id_str: []const u8 = if (tc_obj.get("id")) |idv|
                        if (idv == .string) idv.string else ""
                    else
                        "";
                    try tlist.append(arena, .{
                        .id = id_str,
                        .name = fn_name,
                        .arguments = args_str,
                    });
                }
                tcalls = try tlist.toOwnedSlice(arena);
            }
        }

        const tc_id: ?[]const u8 = if (mobj.get("tool_call_id")) |v| if (v == .string) v.string else null else null;
        const msg_name: ?[]const u8 = if (mobj.get("name")) |v| if (v == .string) v.string else null else null;
        const reasoning_content: ?[]const u8 = blk: {
            if (mobj.get("reasoning_content")) |v| {
                if (v == .string) break :blk v.string;
            }
            if (mobj.get("reasoning")) |v| {
                if (v == .string) break :blk v.string;
            }
            break :blk null;
        };

        out[i] = .{
            .role = role,
            .content = content,
            .reasoning_content = reasoning_content,
            .parts = parts,
            .tool_calls = tcalls,
            .tool_call_id = tc_id,
            .name = msg_name,
        };
    }
    return out;
}

pub fn parseTools(arena: std.mem.Allocator, obj: std.json.ObjectMap) ![]template.ToolDefinition {
    return parseToolsWithOptions(arena, obj, true);
}

fn parseToolsWithOptions(
    arena: std.mem.Allocator,
    obj: std.json.ObjectMap,
    serialize_json: bool,
) ![]template.ToolDefinition {
    const tv = obj.get("tools") orelse return &.{};
    if (tv == .null) return &.{};
    const arr = switch (tv) {
        .array => |a| a,
        else => return error.InvalidTools,
    };
    var list: std.ArrayList(template.ToolDefinition) = .empty;
    try list.ensureTotalCapacity(arena, arr.items.len);
    for (arr.items) |item| {
        const tobj = switch (item) {
            .object => |o| o,
            else => return error.InvalidTools,
        };
        const fn_obj = if (tobj.get("function")) |fv| switch (fv) {
            .object => |o| o,
            else => return error.InvalidTools,
        } else tobj;

        const name = switch (fn_obj.get("name") orelse return error.InvalidTools) {
            .string => |s| if (s.len > 0) s else return error.InvalidTools,
            else => return error.InvalidTools,
        };
        const desc: []const u8 = if (fn_obj.get("description")) |dv|
            if (dv == .string) dv.string else ""
        else
            "";
        const params_val = fn_obj.get("parameters");
        var params_json: []const u8 = "{}";
        var raw_json: ?[]const u8 = null;
        if (serialize_json) {
            if (params_val) |pv| {
                var pbuf: std.ArrayList(u8) = .empty;
                try tool_parser.serializeJsonValue(&pbuf, arena, pv);
                params_json = try pbuf.toOwnedSlice(arena);
            }
            var raw_buf: std.ArrayList(u8) = .empty;
            try tool_parser.serializeJsonValue(&raw_buf, arena, item);
            raw_json = try raw_buf.toOwnedSlice(arena);
        }
        list.appendAssumeCapacity(.{
            .name = name,
            .description = desc,
            .parameters_json = params_json,
            .raw_json = raw_json,
            .raw_value = item,
            .parameters_value = params_val,
        });
    }
    return list.toOwnedSlice(arena);
}

fn parseToolChoice(obj: std.json.ObjectMap) !template.ToolChoice {
    const cv = obj.get("tool_choice") orelse return .auto;
    switch (cv) {
        .null => return .auto,
        .string => |s| {
            if (std.mem.eql(u8, s, "auto")) return .auto;
            if (std.mem.eql(u8, s, "none")) return .none;
            if (std.mem.eql(u8, s, "required")) return .required;
            return error.InvalidToolChoice;
        },
        .object => |co| {
            const fv = co.get("function") orelse return error.InvalidToolChoice;
            const fo = switch (fv) {
                .object => |o| o,
                else => return error.InvalidToolChoice,
            };
            const nv = fo.get("name") orelse return error.InvalidToolChoice;
            const fn_name = switch (nv) {
                .string => |s| if (s.len > 0) s else return error.InvalidToolChoice,
                else => return error.InvalidToolChoice,
            };
            return .{ .function = fn_name };
        },
        else => return error.InvalidToolChoice,
    }
}

fn parseResponseFormatExtended(
    arena: std.mem.Allocator,
    obj: std.json.ObjectMap,
) !RefractServer.ParsedResponseFormat {
    const rv = obj.get("response_format") orelse return .text;
    switch (rv) {
        .null => return .text,
        .object => |ro| {
            const tv = ro.get("type") orelse return error.InvalidResponseFormat;
            const tstr = switch (tv) {
                .string => |s| s,
                else => return error.InvalidResponseFormat,
            };
            if (std.mem.eql(u8, tstr, "text")) return .text;
            if (std.mem.eql(u8, tstr, "json_object")) return .json_object;
            if (std.mem.eql(u8, tstr, "json_schema")) {
                const jsv = ro.get("json_schema") orelse return error.InvalidResponseFormat;
                const jso = switch (jsv) {
                    .object => |o| o,
                    else => return error.InvalidResponseFormat,
                };
                const schema_v = jso.get("schema") orelse return error.InvalidResponseFormat;
                if (schema_v != .object) return error.InvalidResponseFormat;
                var sbuf: std.ArrayList(u8) = .empty;
                try tool_parser.serializeJsonValue(&sbuf, arena, schema_v);
                return .{ .json_schema = .{
                    .raw_json = try sbuf.toOwnedSlice(arena),
                    .object = schema_v.object,
                } };
            }
            return error.InvalidResponseFormat;
        },
        else => return error.InvalidResponseFormat,
    }
}

test "SERVE-INKLING: completions integer logprobs, effort normalization, and thinking-to-content logprob alignment" {
    const allocator = std.testing.allocator;

    // 1. `/v1/completions` accepts integer `logprobs: 0..20`, while `/v1/chat/completions` requires bool.
    {
        var parsed_int = try std.json.parseFromSlice(std.json.Value, allocator, "{\"logprobs\":20}", .{});
        defer parsed_int.deinit();
        try std.testing.expectError(error.InvalidSamplingParam, RefractServer.parseSamplingParams(parsed_int.value.object));
        const p = try RefractServer.parseSamplingParamsWithOptions(parsed_int.value.object, true);
        try std.testing.expect(p.logprobs);
        try std.testing.expectEqual(@as(u8, 20), p.top_logprobs);

        var parsed_oob = try std.json.parseFromSlice(std.json.Value, allocator, "{\"logprobs\":21}", .{});
        defer parsed_oob.deinit();
        try std.testing.expectError(error.InvalidSamplingParam, RefractServer.parseSamplingParamsWithOptions(parsed_oob.value.object, true));

        var parsed_bool = try std.json.parseFromSlice(std.json.Value, allocator, "{\"logprobs\":true,\"top_logprobs\":4}", .{});
        defer parsed_bool.deinit();
        const pb = try RefractServer.parseSamplingParams(parsed_bool.value.object);
        try std.testing.expect(pb.logprobs);
        try std.testing.expectEqual(@as(u8, 4), pb.top_logprobs);
    }

    // 2. Inkling effort normalization maps off/disabled/0/none -> "none"
    try std.testing.expectEqualStrings("none", RefractServer.normalizeInklingEffort(false, "high", "low").?);
    try std.testing.expectEqualStrings("none", RefractServer.normalizeInklingEffort(null, "off", "low").?);
    try std.testing.expectEqualStrings("none", RefractServer.normalizeInklingEffort(null, "disabled", "low").?);
    try std.testing.expectEqualStrings("none", RefractServer.normalizeInklingEffort(null, "0", "low").?);
    try std.testing.expectEqualStrings("none", RefractServer.normalizeInklingEffort(null, "NONE", "low").?);
    try std.testing.expectEqualStrings("low", RefractServer.normalizeInklingEffort(null, null, "low").?);
    try std.testing.expectEqualStrings("high", RefractServer.normalizeInklingEffort(true, "high", "low").?);

    // 3. Thinking -> control transitions -> content logprobs filter never leaks thinking/control tokens
    const pieces = [_][]const u8{
        inkling2.chat_format.MSG_MODEL,
        inkling2.chat_format.CONTENT_THINKING,
        inkling2.chat_format.CONTENT_TEXT,
        inkling2.chat_format.CONTENT_TOOL_JSON,
        inkling2.chat_format.END_MESSAGE,
        inkling2.chat_format.END_SAMPLING,
        "Plan",
        ".",
        "Let",
        " us",
    };
    var tok = try model.Tokenizer.tableTokenizer(allocator, &pieces, .{ .eos_id = 5 });
    defer tok.deinit();
    const ctrl = inkling2_backend.InklingControlTokens.detect(&tok);

    var parser = UnifiedStreamParser{
        .inkling = inkling2_backend.InklingStreamParser.init(allocator, &tok, ctrl, .{
            .prefill_mode = .thinking,
        }),
    };
    defer parser.deinit();

    var content_lps: std.ArrayList(u32) = .empty;
    defer content_lps.deinit(allocator);
    var pending_lps: std.ArrayList(u32) = .empty;
    defer pending_lps.deinit(allocator);

    // Sequence: "Plan", ".", <|end_message|>, <|message_model|>, <|content_text|>, "Let", " us", <|end_message|>, <|content_model_end_sampling|>
    const seq = [_]u32{ 6, 7, 4, 0, 2, 8, 9, 4, 5 };
    for (seq) |t| {
        const started_in_think = parser.isInThinkBlock();
        const delta = try parser.inkling.pushTokenBorrowed(t);
        const tok_emits_content_lp = !ctrl.isControl(t) and !tok.isSpecialId(t) and parser.isInContentPhase();
        if (delta.reasoning_content.len > 0) {
            pending_lps.clearRetainingCapacity();
        }
        if (delta.content.len > 0) {
            if (pending_lps.items.len > 0) {
                try content_lps.appendSlice(allocator, pending_lps.items);
                pending_lps.clearRetainingCapacity();
            }
            if (tok_emits_content_lp) {
                try content_lps.append(allocator, t);
            }
        } else if (delta.reasoning_content.len > 0 or delta.tool_calls.len > 0 or parser.isInThinkBlock() or parser.isInToolCall() or started_in_think or !tok_emits_content_lp) {
            pending_lps.clearRetainingCapacity();
        } else if (!delta.stopped) {
            try pending_lps.append(allocator, t);
        }
    }
    try std.testing.expectEqualSlices(u32, &.{ 8, 9 }, content_lps.items);
}
